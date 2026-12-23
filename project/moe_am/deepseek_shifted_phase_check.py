"""Compare the nine model-stream intervals and two local transport changes."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_readback_first as previous
from . import shifted_phase_probe as probe, shifted_phase_runtime as runtime
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import digest, read_json, sha_file
from .shared_during_copy import SharedDuringCopies
from .shifted_phase_report import report


trial = previous.trial
ROOT = previous.ROOT.with_name('deepseek_shifted_phase_check_13g_v2')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_phase_check'
UNIT = 'moe-deepseek-shifted-phase-check-13g-v2'
METHODS = runtime.METHODS
ORDERS = (METHODS, (*runtime.EDITED[::-1], 'full'))
SOURCES = (*previous.SOURCES, Path(__file__), Path(runtime.__file__), Path(probe.__file__),
           Path(__file__).with_name('shifted_phase_report.py'),
           Path(probe.projected_cause_host.__file__), Path(probe.projected_cause_kernels.__file__),
           Path(probe.kernel_phases.__file__))
budget = previous.previous.rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = previous.previous.rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = previous.configuration()
    for label in ('measurement', 'complete'):
        receipt = read_json(previous.ROOT/f'{label}.json')
        if not receipt['passed']:
            raise ValueError('The previous experiment is not complete')
        checked_outputs(previous.ROOT, receipt['files'])
    owner = read_json(previous.ROOT/'owners/shifted-readback-first.json')
    if not usable(Path(owner['attempt']), True) or owner['sha256'] != sha_file(previous.ROOT/'measurement.json'):
        raise ValueError('The previous worker release is unverified')
    return dict(cfg, methods=list(METHODS), orders=[list(o) for o in ORDERS],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                baseline_measurement_sha256=owner['sha256'],
                measurement_notes=[
                    'Two requests, eight real decode steps in the independent CUPTI/layer diagnostic.',
                    'Wall-clock comparison uses real 64-step requests and no diagnostic layer markers.',
                    'The three prefetch arms have a second timing order on the same four requests.',
                    'Concurrent controls retain ordinary real demand policy and use no expert prefetch.',
                ])


def measure(method, phase, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke):
    if smoke:
        scope = probe.installed(ctx)
    else:
        common = _derive(SharedDuringCopies._decode, (
            ("keys=tuple((layer,e) for e in sorted(cpu_ids));", "keys=view.order;"),
        ))
        scope = patch.object(SharedDuringCopies, '_decode', common)
    with scope as diagnostic:
        result = runtime.measure(method, ctx, components, record, metadata, maximum=maximum, buffers=buffers,
                                 predictor=predictor, smoke=smoke, probe=diagnostic if smoke else None)
    if smoke:
        result['diagnostic'] = diagnostic.finish(result)
    return result


def summarize(row, result, method, predictor):
    steps = result['decode_steps']
    physical = [r for r in result['transfers'] if r['phase'] == 'decode']
    copies = Counter(r['kind'] for r in physical)
    base = dict(id=row['id'], method=method, category=row['category'], decode_steps=steps,
                generated_ids=result['generated_token_ids'], native_sha256=result['native_expert_sha256'],
                stop_reason=result['stop_reason'], request_ms=result['request_ms'], prefill_ms=result['prefill_ms'],
                decode_ms_per_token=result['decode_ms']/steps, tail_ms=result['tail_drain_ms'],
                decode_demand_copies=copies['demand'], decode_prefetch_copies=copies['prefetch'],
                demand_copy_sha256=digest([(r['step'], r['layer'], r['expert']) for r in physical if r['kind']=='demand']),
                gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'],
                input_d2h_bytes=(result.get('queue') or {}).get('input_d2h_bytes', 0),
                head_lead_ms=[])
    if method not in ('demand', *runtime.CONCURRENT_CONTROLS):
        result['timeline'] = None
        quality = previous.previous.summarize(row, result, method, predictor)
        for k in ('recall', 'exact', 'layers', 'forecast_order_sha256', 'history_sha256'):
            base[k] = quality[k]
        changed_targets = {targets[0] for source, targets in trial.shifted.GROUPS if source}
        base['head_lead_ms'] = [None if g['native_gate_cpu_ns'] is None else
                                (g['native_gate_cpu_ns']-g['cpu_ready_ns'])/1e6
                                for g in result['gate_events'] if g['target'] in changed_targets]
    elif result['gate_events']:
        raise ValueError('A delivery-only arm emitted predictions')
    if method in ('demand', *runtime.NO_PREFETCH) and copies['prefetch']:
        raise ValueError('A no-prefetch arm started a physical expert prefetch')
    if 'diagnostic' in result:
        base['diagnostic'] = result['diagnostic']
    return base


def verify_reference(item, phase, index):
    raw_ref = previous.reference_path('smoke' if phase == 'smoke' else 'timing/0', index)
    old = read_json(raw_ref)
    trial.base.comparison.verify_native(item, old)
    if item['method'] not in ('demand', *runtime.CONCURRENT_CONTROLS):
        if any(item[k] != old[k] for k in ('forecast_order_sha256', 'history_sha256', 'layers')):
            raise ValueError(f'Forecast or history differed under {item["method"]}')


worker_source = _derive(previous.worker_source, (('result = measure(phase, ctx', 'result = measure(method, phase, ctx'),),
                        ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget, measure=measure,
                        summarize=summarize, verify_reference=verify_reference)


def worker(job):
    worker_source()(job)


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_phase_check'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-phase-check'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
