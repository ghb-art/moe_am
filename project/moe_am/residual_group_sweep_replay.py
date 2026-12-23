"""Replay every prefetch plan on exactly the same sealed WildChat trajectory."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from . import residual_anchor_bench as previous
from .cache_followup_live import fingerprint, write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, check_lease, digest, read_json, sha_file
from .residual_anchor_replay import branch_fields
from .residual_group_sweep_core import PLANS, RANK_BUILD, Request, load_predictors


ROOT = previous.ROOT.with_name('deepseek_residual_group_sweep_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
REPLAY_ENTRY = 'moe_am.residual_group_sweep_replay'
CPU_SOURCES = (Path(__file__), Path(__file__).with_name('residual_group_sweep_core.py'))


def budget(extra=0):
    from .paper_wildchat_supervisor import budget as check

    use = check(extra, root=ROOT, execution=EXECUTION)
    if use['new_bytes'] + extra > 64 << 20:
        raise RuntimeError('This comparison is limited to 64 MiB of new artifacts')
    return use


def configuration():
    prior = read_json(previous.ROOT/'config.json')
    seal = read_json(previous.ROOT/'complete.json')
    if not seal['passed'] or seal['config_sha256'] != sha_file(previous.ROOT/'config.json'):
        raise ValueError('The early 6544 trial is not sealed')
    replay = read_json(previous.ROOT/'replay/complete.json')
    checked_outputs(previous.ROOT/'replay', replay['files'])
    return dict(predictor=prior['predictor'], development_ids=prior['development_ids'],
                model_receipt_sha256=prior['model_receipt_sha256'],
                source_early_sha256=sha_file(previous.ROOT/'replay/requests.json'),
                rank_build_sha256=sha_file(RANK_BUILD/'build.json'),
                plans={name: list(plan.caps) for name, plan in PLANS.items()},
                sources={path.name: sha_file(path) for path in CPU_SOURCES})


def summarize(row, request, native):
    counts = defaultdict(lambda: [0, 0, 0, 0, 0])
    coordinates = [(step, layer) for step in range(len(native)) for layer in range(2, 27)]
    if [(t, l) for t, l, _ in request.forecasts] != coordinates:
        raise ValueError('A prediction was skipped, duplicated or reordered')
    if request.residual_checks != len(native) * len(request.plan.anchors):
        raise ValueError('A prediction did not use the expected true BF16 residual')
    for (step, target, top6), (t, layer, offered) in zip(request.forecasts, request.offers, strict=True):
        if ((step, target) != (t, layer) or len(top6) != 6 or len(set(top6)) != 6
                or len(offered) != request.plan.width(target)):
            raise ValueError('Wrong Top-6 or prefetch subset width')
        real = set(native[step][target - 2])
        value = counts['main' if step else 'first', target]
        hits = len(real.intersection(top6))
        coverage = len(real.intersection(offered))
        value[0] += 1
        value[1] += hits
        value[2] += int(hits == 6)
        value[3] += coverage
        value[4] += int(coverage == 6)
    fields = ('events', 'hits', 'exact', 'offer_hits', 'offer_all')
    return [dict(id=row['id'], category=row['category'], phase=scope, target=layer,
                 **dict(zip(fields, value, strict=True)))
            for (scope, layer), value in sorted(counts.items())]


def worker(lease):
    import torch

    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_increment_replay import request_input

    config = read_json(ROOT/'replay_config.json')
    if torch.cuda.is_initialized() or config != configuration() or torch.__version__ != '2.11.0+cu130':
        raise ValueError('The fixed CPU replay environment differs')
    torch.set_num_threads(1)
    guard = lambda: check_lease(lease)
    model = Path(MODEL_PATH)
    rows = cohorts()['development']
    if len(rows) != 80 or [row['id'] for row in rows] != config['development_ids']:
        raise ValueError('The paired WildChat stream differs')
    retained = {item['id']: item for item in read_json(previous.ROOT/'replay/requests.json') if item['mode'] == 'early'}
    metrics, proofs = [], []
    with (torch.inference_mode(),
          embedding_table(model, config['model_receipt_sha256'], guard=guard) as (embedding, _),
          load_predictors(config['predictor'], model, guard, budget, rows, PLANS, check_rank=True) as predictors):
        for index, row in enumerate(rows):
            guard()
            trace, supplement = request_input('development', row, embedding, guard)
            audit_trace(row, trace, supplement)
            fields = branch_fields(trace, supplement)
            states = trace['router_residual']
            native = trace['expert_ids'][:, 1:].tolist()
            requests = {m: Request(predictor, row, lambda *_: None, audit=True)
                        for m, predictor in predictors.items()}
            for step in range(len(fields)):
                for name, req in requests.items():
                    for source, anchors in PLANS[name].inputs.items():
                        req.consume(step, anchors[0], states[step, source - 1])
                    req.consume(step, None, fields[step])
            for name, req in requests.items():
                req.close()
                metrics.extend(dict(method=name, **record) for record in summarize(row, req, native))
                proofs.append(dict(method=name, id=row['id'], steps=len(fields), events=len(req.forecasts),
                    residual_checks=req.residual_checks, forecast_sha256=fingerprint(req.forecasts),
                    match_sha256=fingerprint(req.matches), offers_sha256=fingerprint(req.offers)))
            base, wide = requests['6544'], requests['6788']
            expected = retained[row['id']]
            if (base.matches != wide.matches or base.forecasts != wide.forecasts
                    or fingerprint(base.matches) != expected['match_sha256']
                    or fingerprint(base.forecasts) != expected['forecast_sha256']):
                raise ValueError(f'Widening changed the six original predictions, or 6544 replay differs for {row["id"]}')
            if (index + 1) % 10 == 0:
                atomic_json(ROOT/'replay_progress.json', dict(completed=index + 1, total=len(rows)))
                print(f'{index+1}/{len(rows)} requests, four plans', flush=True)
    if torch.cuda.is_initialized():
        raise ValueError('CPU replay initialized CUDA')
    folder = ROOT/'replay'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'request_layer.csv', metrics)
    atomic_json(folder/'proofs.json', proofs)
    counts = {name: sum(r['events'] for r in proofs if r['method'] == name) for name in PLANS}
    atomic_json(folder/'complete.json', dict(passed=True, binding=digest(config), requests=len(rows),
        events=counts, same_top6_6544_6788=True, cuda_initialized=False,
        files={name: sha_file(folder/name) for name in ('request_layer.csv', 'proofs.json')}))


def run():
    from coarse1000_sampled_v1 import runtime

    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    config, path = configuration(), ROOT/'replay_config.json'
    if path.exists() and read_json(path) != config:
        raise ValueError('The replay configuration changed')
    budget(6 << 20)
    atomic_json(path, config)
    with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
        attempt = runtime.run_cpu(lambda lease: [
            'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1', 'python3', '-B', '-m', REPLAY_ENTRY, 'worker', '--lease', str(lease),
        ], label='residual-group-sweep-replay')
    proof = ROOT/'replay/complete.json'
    receipt = read_json(proof)
    if not usable(attempt, False) or receipt['binding'] != digest(config):
        raise ValueError('Unaccepted replay worker')
    checked_outputs(proof.parent, receipt['files'])
    atomic_json(ROOT/'replay_owner.json', dict(attempt=str(attempt), proof_sha256=sha_file(proof)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.lease)
