"""CPU replay of a projected 6544 forecast issued inside the preceding group."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os

from .common import atomic_json, check_lease, read_json, sha_file


ROOT = Path('/opt/moe/data/results/deepseek_projected_group_early_replay_v1')
EXECUTION = ROOT.parents[1] / 'execution' / ROOT.name
REF = ROOT.parent / 'deepseek_wildchat_lru24g_paired_residual_6788_v1'
ANCHORS = (2, 6, 10, 14, 18, 22, 26)


def bridge(history, selected, previous_scale, target, actual_z):
    """Predict the one as-yet unrevealed residual addition from a prior winner."""
    from .idle_twoahead_predict import _raw_pair, _finite

    if selected is None or not previous_scale:
        return actual_z, 'no_increment'
    m, a = _raw_pair(history, selected, target)
    if previous_scale != 1.:
        m, a = m * previous_scale, a * previous_scale
    estimated = (actual_z + m) + a
    return (estimated, 'matched') if _finite(estimated) else (actual_z, 'nonfinite')


def publish_real_anchor_key(req, target, z):
    """Publish the original target's real key; never publish a bridge estimate."""
    proj = req.predictor.projections[target]
    keys, valid, zero = proj.residual_key(proj.base(z))
    li = target - 1
    req.ka[li], req.km[li] = keys.numpy()
    req.valid[li], req.zero[li] = valid, zero
    req.predicted.add(target)


def run_request(predictor, row, trace, supplement, early, guard):
    from . import paired_residual_6544_runtime as grouped
    from .coarse1000_layer1_eval import Request26
    from .warm_block3_policy import history_keys

    req = Request26(predictor.state, predictor, row)
    state = req.state
    counts = defaultdict(lambda: [0, 0, 0, 0])
    bridge_reasons = defaultdict(int)
    forecast_by_step = {}
    begin_by_input = {anchor - (early and anchor != 2): anchor for anchor in ANCHORS}
    original_match = state.match

    def capture_match(li, qa, qm, **identity):
        nonlocal winner, matches
        winner = original_match(li, qa, qm, **identity)
        matches += 1
        return winner

    def emit(target, ids, ranked):
        if target in forecast_by_step:
            raise ValueError('A target was forecast more than once')
        forecast_by_step[target] = (tuple(ids), tuple(ranked))

    session = SimpleNamespace(state=state, _pending=None, events=[],
                              publish=lambda e: emit(e['target'], e['predicted_ids'], e['ranked_ids']))
    with patch.object(state, 'match', capture_match):
        for step in range(row['n_decode']):
            guard()
            req.begin_token(step)
            req.reveal('e', 0, supplement['embedding'][step])
            req.reveal('a', 0, supplement['attention_a0'][step])
            z = req.current['e', 0] + req.current['a', 0]
            history_keys(req, 1)
            forecast_by_step = {}
            previous, scale, winner, matches = None, 1., None, 0
            for target in range(2, 27):
                real_m = trace['dense_m0'][step] if target == 2 else trace['ffn'][step, target - 3]
                real_a = trace['a'][step, target - 2]
                req.reveal('m', target - 2, real_m)
                req.reveal('a', target - 1, real_a)
                z = (z + real_m) + real_a
                group = begin_by_input.get(target)
                if group is not None:
                    if group == target:
                        prediction = req.first(group, z)
                        projected_z = z
                    else:
                        projected_z, reason = bridge(state, previous, scale, target, z)
                        bridge_reasons[reason] += 1
                        # The residual-only variant does not consume the two branch arguments.
                        # Passing None makes accidental access to unavailable future values fail.
                        prediction = predictor.predict(group, projected_z, None, None, request_id=req.id,
                            group=req.group, step=req.step, cutoff=state.sequence)
                    if matches != ANCHORS.index(group) + 1:
                        raise RuntimeError('Each group must issue one history lookup')
                    prediction['group_anchor'] = projected_z
                    emit(group, prediction['ids'], prediction['schedule_ids'])
                    session._pending = (req.id, step, group, state.sequence, winner) if group != 26 else None
                    grouped.after_anchor(session, req, group, prediction)
                    session.events.clear()
                    previous = winner if prediction['candidate'] is not None and not prediction['projected_fallback'] else None
                    scale = prediction['scale']
                if target not in req.predicted:
                    if target in ANCHORS:
                        publish_real_anchor_key(req, target, z)
                    else:
                        history_keys(req, target)
            req.reveal('m', 25, trace['ffn'][step, 24])
            req.reveal('a', 26, trace['a'][step, 25])
            if matches != 7 or set(forecast_by_step) != set(range(2, 27)):
                raise ValueError('Incomplete, repeated or misplaced group prediction')
            req.finish_token()
            labels = trace['expert_ids'][step].tolist()
            for target, (ids, ranked) in forecast_by_step.items():
                position = (target - 2) % 4
                truth = set(labels[target - 1])
                hits = len(truth.intersection(ids))
                r = counts[('main' if step else 'first', target)]
                r[0] += 1
                r[1] += hits
                r[2] += hits == 6
                r[3] += len(truth.intersection(ranked[:grouped.handoff.CAPS[position]]))
        req.end_request()
    return counts, dict(bridge_reasons)


def budget(extra=0):
    from .paper_wildchat_supervisor import budget as project_budget
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def worker(lease):
    import csv
    import torch
    from statistics import fmean
    from . import history_bank_capacity as capacity, paired_residual_replay as replay
    from . import paired_residual_6544_runtime as grouped, paired_residual_speed_core as core
    from . import paired_residual_live_runtime as live
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks
    from .residual_increment_replay import request_input
    from .wildchat_ready_cpu import load as scored_load

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('Expected CPU-only fixed-image replay')
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    cfg = read_json(REF / 'config.json')
    dev = capacity.cohorts()['development']
    if len(dev) != 80 or len({r['id'] for r in dev}) != 80:
        raise ValueError('The saved 80-request development stream changed')
    guard = lambda: check_lease(lease)
    native = live.load_native(cfg['extension'])
    rule_path = Path(cfg['calibration_path'])
    if cfg['calibration_sha256'] != sha_file(rule_path):
        raise ValueError('Calibration identity changed')
    variant = core.Variant('residual', 64, projected=True)
    rules = tuple(tuple(pair) for pair in read_json(rule_path)[variant.name])
    ranks = read_json(capacity.previous.SELECTION)['representatives']
    request_counts = []
    reasons = defaultdict(int)
    with torch.inference_mode(), core.installed(), load_banks(guard=guard, budget=budget) as (
        loaded, build, _, _, embedding
    ):
        arrays, coords, _ = loaded['candidate']
        prefix = capacity.prefix(arrays, coords, ranks, 384)
        gate, module, provider = context(str(MODEL))
        if {r['document_group'] for r in dev} & {r['document_group'] for r in prefix[1]}:
            raise ValueError('Validation and coarse history contain shared groups')
        bank = replay.residual_bank(prefix, build['traces'], embedding, core.AnchorGate(gate), guard)
        projs = {layer: native.Projection(*gate.layers[layer], list(range(64)), False) for layer in replay.LAYERS}
        gammas, weights = zip(*(gate.layers[layer] for layer in replay.LAYERS), strict=True)
        projector = grouped.GroupContributions(native.TokenContributions(gammas, weights))
        m, a = (torch.from_numpy(bank[0][key]).view(torch.bfloat16) for key in ('values_m', 'values_a'))
        delta = grouped.coarse_contributions(projs, m, a, projector.zero)
        params = (gate, module, provider, scored_load())
        arms = {}
        for name in ('current', 'early'):
            history = core.History(variant, bank, native.DotProducts(*provider),
                                   coarse_delta=delta, token_projector=projector, observe=False)
            arms[name] = core.Predictor(history, params, native, projs, rules)
        for i, row in enumerate(dev):
            trace, supp = request_input('development', row, embedding, guard)
            replay.audit_trace(row, trace, supp)
            for arm, predictor in arms.items():
                measures, br = run_request(predictor, row, trace, supp, arm == 'early', guard)
                for reason, n in br.items():
                    reasons[reason] += n
                for (phase, target), (events, hits, exact, covered) in measures.items():
                    request_counts.append(dict(id=row['id'], category=row['category'], arm=arm, phase=phase,
                        target=target, group=target - (target - 2) % 4, position=(target-2)%4+1,
                        events=events, hits=hits, exact=exact, prefix_hits=covered))
            atomic_json(ROOT / 'progress.json', dict(requests=i+1, total=len(dev)))

    with (ROOT/'by_request_layer.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=request_counts[0])
        writer.writeheader()
        writer.writerows(request_counts)
    summaries = []
    for phase in ('first','main'):
        for arm in arms:
            for group in ('all', 'position1', 'position2','position3','position4','changed',
                          *(str(i) for i in ANCHORS)):
                records = defaultdict(list)
                for r in request_counts:
                    if r['arm'] != arm or r['phase'] != phase:
                        continue
                    if group == 'changed' and r['target'] < 6:
                        continue
                    if group.startswith('position') and r['position'] != int(group[-1]):
                        continue
                    if group.isdigit() and r['group'] != int(group):
                        continue
                    records[r['id']].append(r)
                measures = {}
                for name, field, scale in [('recall','hits',6),('exact','exact',1),('prefix','prefix_hits',6)]:
                    measures[name] = fmean(fmean(r[field]/(r['events'] * scale) for r in members)
                                           for members in records.values())
                summaries.append(dict(arm=arm, phase=phase, group=group, requests=len(records),
                         events=sum(r['events'] for rr in records.values() for r in rr), **measures))
    atomic_json(ROOT/'summary.json', dict(cells=summaries, bridge_counts=reasons,
                development_ids=[r['id'] for r in dev], system80_shared=len(set(cfg['full_ids']) & {r['id'] for r in dev}),
                reference_config_sha=sha_file(REF/'config.json'), source_sha=sha_file(Path(__file__)),
                counts_sha=sha_file(ROOT/'by_request_layer.csv'), native_torch=torch.__version__, cpuset=sorted(os.sched_getaffinity(0))))
    guard()


def run():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    budget(4 << 20)
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
        attempt = runtime.run_cpu(lambda lease: ['env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1',
            'OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','python3','-B','-m',
            'moe_am.projected_group_early','worker','--lease',lease], label='projected-group-early-replay')
    atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), summary_sha=sha_file(ROOT/'summary.json')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run','worker'))
    cli.add_argument('--lease')
    args = cli.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.lease)
