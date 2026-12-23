"""Ablate two CPU paths and measure safe per-layer physical prefetch counts."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_execution_options as options, residual_safe_capacity as capacity
from . import residual_history_projection_reuse as reuse, residual_layer_topk_profile as profile
from . import residual_tail_rank6 as parent
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import digest, read_json, sha_file
from .residual_path_capacity_report import report
from .residual_prefetch_balance_runtime import measure_demand, measure_forecast


previous = parent.previous
ROOT = parent.ROOT.with_name('deepseek_residual_path_capacity_v2')
EXECUTION = parent.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_path_capacity'
UNIT = 'moe-residual-path-capacity-20261128-v2'
SOURCES = (Path(__file__), Path(options.__file__), Path(capacity.__file__),
           Path(__file__).with_name('residual_path_capacity_report.py'))
METHODS = ('ref', 'wake', 'demand', 'fine')
CAP_GROUP = ('open6', 'window6')
CAPS = {**dict.fromkeys(('ref', 'wake', 'fine'), parent.CAPS['tail5']),
        **dict.fromkeys(CAP_GROUP, parent.CAPS['top6']), 'demand': None}
BankLayout, RequestLayout = parent.BankLayout, parent.RequestLayout
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = parent.configuration()
    old = parent.ROOT
    sealed, measured = [read_json(old/f'{name}.json') for name in ('complete', 'measurement')]
    owner = read_json(old/'owners/residual_tail_rank6.json')
    if (cfg != read_json(old/'config.json') or not sealed['passed'] or not measured['passed']
            or measured['binding'] != digest(cfg) or measured['requests'] != 320
            or sha_file(old/'measurement.json') != owner['sha256']
            or sealed['measurement_sha256'] != owner['sha256'] or not usable(Path(owner['attempt']), True)):
        raise ValueError('The sealed group-tail reference differs')
    checked_outputs(old, measured['files'])
    checked_outputs(old, sealed['files'])
    deps = ('prefetch_ready_probe.py', 'prefetch_two_copy.py', 'prefetch_hotpath.py',
            'residual_mixed_tail_schedule.py', 'residual_history_early_runtime.py',
            'cpu_background_cache.py', 'infinity6544_predictor.py')
    paths = (*SOURCES, *(Path(__file__).with_name(n) for n in deps))
    return dict(cfg, methods=list(METHODS), caps=CAPS, capacity_methods=list(CAP_GROUP),
                capacity_ids=[rid for e in cfg['episodes'][:2] for rid in e],
                confirmation_ids=[rid for e in cfg['episodes'][2:4] for rid in e],
                guarded_copy_window_ns=capacity.COPY_WINDOW_NS, preceding_window_history=capacity.HISTORY,
                parent_measurement_sha256=owner['sha256'],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in paths}})


def configure_buffers(pool, capture):
    plan = RequestLayout(CAPS['ref'])
    pool.early_history_types = dict(zip(reuse.METHODS, reuse.runtime.capture_types(capture, plan), strict=True))
    pool.batch_history_type = options.batched_capture(pool.early_history_types['reuse'])


def measure(arm, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose):
    if arm == 'demand':
        from .paper1600_system_worker import _cpu_memory
        result = measure_demand(ctx, components, record, metadata, maximum=maximum)
        result['_paper_cpu_memory'] = _cpu_memory()
        return result

    with ExitStack() as stack:
        if arm == 'wake':
            stack.enter_context(options.layered_wake())
        if arm == 'fine':
            pool, _ = buffers
            stack.enter_context(patch.dict(pool.early_history_types, reuse=pool.batch_history_type))
        if arm == 'window6':
            stack.enter_context(capacity.window(ctx))
        if diagnose:
            stack.enter_context(patch.object(profile, 'measure_forecast', partial(measure_forecast, probes=True)))
            stack.enter_context(patch.dict(measure_forecast.__globals__, diagnosis=capacity.capture,
                                           finish_diagnosis=lambda probe, result: probe.resolve(result)))
        return reuse.measure('reuse', ctx, components, record, metadata, record['expert_ids'],
                             maximum=maximum, buffers=buffers, predictor=predictor, smoke=smoke)


def verify(streams, *, smoke=False, independent=False):
    previous.verify_streams(streams, smoke=smoke)
    with_history = [arm for arm in streams if arm != 'demand']
    for i, matched in enumerate(zip(*(streams[arm] for arm in with_history), strict=True)):
        signatures = {row['history']['fine_sha256'] for row in matched}
        if not independent:
            filename = 'smoke' if smoke else 'timing80'
            ref = read_json(parent.ROOT/filename/'tail5'/f'{i:03d}.json')
            previous.existing.balance.validate_pair(matched[0], ref, forecasts=True)
            signatures.add(ref['history']['fine_sha256'])
            if smoke and matched[0]['match_sha256'] != ref['match_sha256']:
                raise ValueError('The short path changed the exact search result')
        if len(signatures) != 1:
            raise ValueError('The experimental path changed fine-record bytes or LRU order')


worker = _derive(previous.worker, (
    ("'layer_topk_'+job['attempt_nonce'][:12]", "'pathcapacity_'+job['attempt_nonce'][:12]"),
    ('for rid in (*fit_ids, *heldout_ids)}', 'for rid in dict.fromkeys((*fit_ids, *heldout_ids))}'),
    ("loader = mixed.make_loader({'fixed': BASE})", "loader = mixed.make_loader({'fixed': BankLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('            pool = buffers(torch, False)\n',
     '            pool = buffers(torch, False)\n            configure_buffers(pool, capture)\n'),
    ('predictor.plan = CappedLayout(widths)', 'predictor.plan = RequestLayout(widths)'),
    (parent._OLD_REQUEST, '''                    result = measure(arm, ctx, components, records[rid], metadata[rid],
                        maximum=9 if smoke else 65, buffers=(pool, capture), predictor=predictor,
                        smoke=smoke, diagnose=diagnose)
                    item = summarize(all_rows[rid], result, None if predictor is None else predictor.plan)
                    if predictor is not None:
                        check_offers(result['gate_events'], widths)
                        item['history'] = dict(fine_sha256=result['_early_history']['fine_sha256'])
                    if diagnose:
                        item['capacity'] = result['_diagnosis']
'''),
    (parent.baseline._OLD_STAGES, '''            smoke = {m: stream('smoke', m, fit_ids[:2], CAPS[m], smoke=True)
                     for m in METHODS}
            verify(smoke, smoke=True)
            counts['smoke'] = sum(map(len, smoke.values()))
            quick = {m: stream('smoke_capacity', m, fit_ids[:2], CAPS[m], smoke=True, diagnose=True)
                     for m in CAP_GROUP}
            verify(quick, smoke=True)
            counts['smoke_capacity'] = sum(map(len, quick.values()))
            runs = {m: stream('timing80', m, heldout_ids, CAPS[m]) for m in METHODS}
            verify(runs)
            counts['timing80'] = sum(map(len, runs.values()))
            capacity_runs = {m: stream('capacity', m, cfg['capacity_ids'], CAPS[m], diagnose=True)
                             for m in CAP_GROUP}
            verify(capacity_runs)
            counts['capacity'] = sum(map(len, capacity_runs.values()))
            holdout = stream('confirmation', 'window6', cfg['confirmation_ids'], CAPS['window6'], diagnose=True)
            verify(dict(window6=holdout), independent=True)
            counts['confirmation'] = len(holdout)
'''),
    ("requests=sum(counts.values())-counts['profile']",
     "requests=counts['timing80']+counts['capacity']+counts['confirmation']"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, CAP_GROUP=CAP_GROUP, CAPS=CAPS, BankLayout=BankLayout,
   RequestLayout=RequestLayout, configure_buffers=configure_buffers, measure=measure,
   check_offers=parent.check_offers, verify=verify)


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_path_capacity'"),
    ("run_stage('residual_layer_topk',", "run_stage('residual_path_capacity',")),
    ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration, budget=budget,
    publish=publish, run_stage=run_stage, report=lambda cfg: report(ROOT, cfg), launch=launch)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        print(dict(methods=METHODS, timings=len(cfg['heldout_ids']), groups=cfg['groups'],
                   calibration=len(cfg['capacity_ids']), confirmation=len(cfg['confirmation_ids']),
                   budget=budget(32 << 20)))
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
