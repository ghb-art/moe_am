"""Test skipping prefetch of rank six at the seven multi-layer group tails."""

import argparse
from inspect import getsource
from pathlib import Path

from paper80_v2.resident import _derive

from . import residual_tail_rank6_probe as weight_wait
from . import residual_transfer_validation80 as baseline
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import digest, read_json, sha_file
from .residual_tail_rank6_report import report


previous = baseline.previous
ROOT = baseline.ROOT.with_name('deepseek_residual_tail_rank6_v2')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_tail_rank6'
UNIT = 'moe-residual-tail-rank6-20261127-v2'
SOURCES = (Path(__file__), Path(weight_wait.__file__),
           Path(__file__).with_name('residual_tail_rank6_report.py'))
METHODS = ('top6', 'tail5')
ORDERS = dict(timing80=METHODS, wait80=METHODS[::-1])
GROUPS = tuple(tuple(previous.BASE.targets(a)) for a in previous.BASE.anchors)
TAILS = tuple(g[-1] for g in GROUPS if len(g) > 1)
CAPS = dict(top6=[6] * len(previous.LAYERS),
            tail5=[5 if l in TAILS else 6 for l in previous.LAYERS])
BankLayout = baseline.CappedLayout
RequestLayout = previous.CappedLayout
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    old = baseline.ROOT
    cfg = baseline.configuration()
    sealed, measured = [read_json(old/f'{name}.json') for name in ('complete', 'measurement')]
    owner = read_json(old/'owners/residual_transfer_validation80.json')
    if (cfg != read_json(old/'config.json') or cfg['groups'] != list(map(list, GROUPS))
            or not sealed['passed'] or not measured['passed']
            or measured['binding'] != digest(cfg) or measured['requests'] != 160
            or sha_file(old/'measurement.json') != owner['sha256']
            or sealed['measurement_sha256'] != owner['sha256'] or not usable(Path(owner['attempt']), True)):
        raise ValueError('The sealed 80-question Top-6 experiment differs')
    checked_outputs(old, measured['files'])
    checked_outputs(old, sealed['files'])
    dependencies = ('residual_group_sweep_ours_runtime.py', 'residual_prefetch_fill_policy.py',
                    'shared_during_copy.py', 'cpu_stream_cache.py', 'gap80_probe.py')
    paths = (*SOURCES, *(Path(__file__).with_name(n) for n in dependencies))
    return dict(cfg, methods=list(METHODS), orders={k: list(v) for k, v in ORDERS.items()},
                tail_layers=list(TAILS), caps=CAPS, traffic_reference_sha256=owner['sha256'],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in paths}})


def check_offers(events, widths):
    for event in events:
        ranked = event['ranked_prediction_ids']
        allowed = tuple(ranked[:widths[event['target'] - 2]])
        if (len(ranked) not in (0, 6) or tuple(event['prefetch_ids']) != allowed
                or not set(event.get('started_generations', ())).issubset(allowed)):
            raise ValueError('A submitted prefetch escaped the fixed rank cutoff')


def measure(ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose):
    args = ctx, components, record, metadata, record['expert_ids']
    kwargs = dict(maximum=maximum, buffers=buffers, predictor=predictor, smoke=smoke)
    if not diagnose:
        return baseline.baseline.measure('reuse', *args, **kwargs)
    with weight_wait.capture(components[5], TAILS) as probe:
        result = baseline.baseline.measure('reuse', *args, **kwargs)
    result['_weight_wait'] = probe.resolve(result)
    return result


def verify(streams, *, smoke=False):
    previous.verify_streams(streams, smoke=smoke)
    phase = 'smoke' if smoke else 'validation80'
    for i, (control, reduced) in enumerate(zip(*(streams[m] for m in METHODS), strict=True)):
        old = read_json(baseline.ROOT/phase/'reuse'/f'{i:03d}.json')
        previous.existing.balance.validate_pair(control, old, forecasts=True)
        if (not control['history']['fine_sha256'] == reduced['history']['fine_sha256'] == old['history']['fine_sha256']
                or (smoke and control['match_sha256'] != old['match_sha256'])):
            raise ValueError(f"The rank cutoff changed the saved predictions or fine history for {control['id']}")


_REQUEST_START = '                    if predictor is None:\n'
_REQUEST_END = '                    if i == 0 and not any('
_OLD_REQUEST = (_REQUEST_START + getsource(previous.worker).split(_REQUEST_START, 1)[1]
                .split(_REQUEST_END, 1)[0])
worker = _derive(previous.worker, (
    ("'layer_topk_'+job['attempt_nonce'][:12]", "'tailrank6_'+job['attempt_nonce'][:12]"),
    ('for rid in (*fit_ids, *heldout_ids)}', 'for rid in dict.fromkeys((*fit_ids, *heldout_ids))}'),
    ("loader = mixed.make_loader({'fixed': BASE})", "loader = mixed.make_loader({'fixed': BankLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('predictor.plan = CappedLayout(widths)', 'predictor.plan = RequestLayout(widths)'),
    (_OLD_REQUEST, '''                    result = measure(ctx, components, records[rid], metadata[rid],
                        maximum=9 if smoke else 65, buffers=(pool, capture), predictor=predictor,
                        smoke=smoke, diagnose=diagnose)
                    item = summarize(all_rows[rid], result, predictor.plan)
                    check_offers(result['gate_events'], widths)
                    item['transfer'] = transfer_profile(result, True)
                    item['history'] = dict(fine_sha256=result['_early_history']['fine_sha256'])
                    if diagnose:
                        item['weight_wait'] = result['_weight_wait']
'''),
    (baseline._OLD_STAGES, '''            smoke = {m: stream('smoke', m, fit_ids[:2], CAPS[m], smoke=True, diagnose=True)
                     for m in METHODS}
            verify(smoke, smoke=True)
            counts['smoke'] = sum(map(len, smoke.values()))
            for phase, order in ORDERS.items():
                runs = {m: stream(phase, m, heldout_ids, CAPS[m], diagnose=(phase == 'wait80')) for m in order}
                verify(runs)
                counts[phase] = sum(map(len, runs.values()))
'''),
    ("requests=sum(counts.values())-counts['profile']", "requests=counts['timing80']+counts['wait80']"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, CAPS=CAPS,
   BankLayout=BankLayout, RequestLayout=RequestLayout,
   measure=measure, check_offers=check_offers, transfer_profile=baseline.transfer_profile, verify=verify)


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_tail_rank6'"),
    ("run_stage('residual_layer_topk',", "run_stage('residual_tail_rank6',")),
    ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration, budget=budget,
    publish=publish, run_stage=run_stage, report=lambda cfg: report(ROOT, cfg), launch=launch)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        print(dict(groups=cfg['groups'], tail_layers=cfg['tail_layers'], caps=CAPS,
                   orders=cfg['orders'], requests=len(cfg['heldout_ids']), resources=budget(8 << 20)))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
