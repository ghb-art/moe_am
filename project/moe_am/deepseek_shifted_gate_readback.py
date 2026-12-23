"""Isolate native expert-ID readback latency on the current 13 GB layout."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_gate_readback_probe as probe
from . import deepseek_shifted_13g as trial
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file


ROOT = trial.ROOT.with_name('deepseek_shifted_gate_readback_13g_v1')
EXECUTION = trial.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_gate_readback'
UNIT = 'moe-deepseek-gate-readback-13g-v1'
METHODS = ('demand', 'prediction_only', 'shifted')
ORDERS = (('prediction_only', 'demand', 'shifted'),)
REQUESTS = 4
SOURCES = (*trial.SOURCES, Path(__file__), Path(probe.__file__), Path(probe.native.__file__),
           Path(probe.GPUClockProbe._run.__code__.co_filename),
           Path(probe.EventClock.bounds.__code__.co_filename))
REPLAY = trial.base.accepted.baseline.baseline.measure.__globals__['diagnosis'].baseline.diagnosis.prior
SOURCE_LAYERS = tuple(layer for layer, _ in trial.shifted.GROUPS if layer)
rebind = trial.base.rebind
budget = rebind(trial.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(trial.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    cfg = trial.configuration()
    return dict(cfg, ids=cfg['ids'][:REQUESTS], methods=list(METHODS),
                orders=[list(order) for order in ORDERS], clock_fields=list(probe.HOST_FIELDS),
                profiler_fields=list(probe.TRACE_FIELDS), prediction_source_layers=list(SOURCE_LAYERS),
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                measurement_notes=[
                    'The model stream records one marker at the Gate return hook, none at CPU copy return.',
                    'Two eight-decode smoke requests per method use CUPTI instead of the event clock.',
                    'Prediction-only keeps the input handoff, scorer, fine-history commit and forecast '
                    'publication, with no speculative copies enqueued.',
                ])


def stream_predictor(banks, method, caps):
    return trial.stream_predictor(banks, 'shifted', caps)


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose=False):
    if diagnose or method not in METHODS[1:]:
        raise ValueError('Unexpected Gate readback diagnostic mode')
    replay = REPLAY.measure_forecast

    def predict_only(*args, **kwargs):
        if kwargs['method'] != 'scan6':
            raise ValueError('Unexpected source predictor policy')
        return replay(*args, **dict(kwargs, method='prediction_only'))

    policy = patch.object(REPLAY, 'measure_forecast', predict_only) if method == 'prediction_only' else nullcontext()
    with policy, probe.capture(ctx, profiling=smoke) as capture:
        result = trial.shifted.measure(ctx, components, record, metadata, maximum=maximum, buffers=buffers,
                                       predictor=predictor, smoke=smoke)
    result['timeline'] = capture.resolve(result)
    if method == 'prediction_only' and any(x['kind'] == 'prefetch' for x in result['transfers']):
        raise ValueError('Prediction-only submitted a physical expert copy')
    return result


def measure_demand(ctx, components, record, metadata, *, maximum):
    with probe.capture(ctx, profiling=maximum == 9) as capture:
        result = trial._DEMAND(ctx, components, record, metadata, maximum=maximum)
    result['timeline'] = capture.resolve(result)
    return result


def summarize(row, result, method, predictor):
    canonical = 'demand' if method == 'demand' else 'shifted'
    item = trial.summarize(row, result, canonical, predictor)
    item['method'] = method
    if canonical == 'shifted':
        item['forecast_order_sha256'] = digest([
            (row['step'], row['target'], row['ranked_prediction_ids']) for row in result['gate_events']
        ])
        item['history_sha256'] = result['_early_history']['fine_sha256']
    return item


def verify_prediction(item, index, smoke):
    trial.verify_prediction(dict(item, method='shifted'), index, smoke)


def worker(job):
    run_worker = rebind(trial.run_worker, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget,
                        stream_predictor=stream_predictor, measure=measure, summarize=summarize,
                        verify_prediction=verify_prediction)
    with patch.object(trial.balance, 'measure_demand', measure_demand):
        run_worker(job)


def load_pairs(root, phase, ids):
    for i, rid in enumerate(ids):
        pairs = {method: read_json(root/phase/method/f'{i:03d}.json') for method in METHODS}
        base = pairs['demand']
        for method, item in pairs.items():
            if item['id'] != rid or item['method'] != method:
                raise ValueError('Native readback request identity differs')
            trial.base.comparison.verify_native(item, base)
        predicted, shifted = (pairs[method] for method in METHODS[1:])
        if (predicted['decode_prefetch_copies'] or
                any(predicted[k] != shifted[k] for k in ('forecast_order_sha256', 'history_sha256', 'layers'))):
            raise ValueError('The prediction-only boundary changed the forecast or fine history')
        if phase.startswith('timing/'):
            for method in ('demand', 'shifted'):
                archived = read_json(trial.ROOT/phase/method/f'{i:03d}.json')
                trial.base.comparison.verify_native(pairs[method], archived)
                if pairs[method].get('layers') != archived.get('layers'):
                    raise ValueError('The forecast quality differs from the 80-request trial')
        yield rid, pairs


def numeric_fields(names, rows):
    out = []
    for row in rows:
        item = dict(zip(names, row, strict=True))
        for name in names:
            if name.endswith('_lo_ns'):
                upper = name.replace('_lo_ns', '_hi_ns')
                low, high = item[name], item[upper]
                item[name.replace('_lo_ns', '_ns')] = None if low is None else (low + high) / 2
        out.append(item)
    return out


def aggregate(items, phase, *, cap_fields):
    requests, layers = [], []
    fields = [field for field in cap_fields if field.endswith('_ns')]
    fields.extend(field.replace('_lo_ns', '_ns') for field in cap_fields if field.endswith('_lo_ns'))
    for rid, pairs in items:
        rows = {m: {(r['step'], r['layer']): r for r in numeric_fields(cap_fields, d['timeline']['rows'])}
                for m, d in pairs.items()}
        match = sorted(set.intersection(*(set(r) for r in rows.values())))
        if phase == 'clock':
            match = [key for key in match if all(rows[m][key]['gate_to_host_ns'] is not None for m in METHODS)]
        steps = pairs['demand']['decode_steps']
        for method, data in pairs.items():
            current = rows[method]
            row = dict(phase=phase, method=method, id=rid, steps=steps, matched=len(match),
                       expected=steps*26, demand_copies=data['decode_demand_copies'],
                       prefetch_copies=data['decode_prefetch_copies'])
            for field in fields:
                row[field.replace('_ns', '_ms_per_token')] = (
                    sum(current[key][field] for key in match) / (steps * 1e6) if match else None)
            requests.append(row)
            for layer in range(1, 27):
                sample = [current[key] for key in match if key[1] == layer]
                if not sample:
                    continue
                layers.append(dict(phase=phase, method=method, id=rid, layer=layer, matched=len(sample),
                                   **{f.replace('_ns', '_mean_us'): fmean(r[f] for r in sample) / 1e3 for f in fields},
                                   **{f.replace('_ns', '_median_us'): median(r[f] for r in sample) / 1e3 for f in fields}))
    return requests, layers


def report(root, cfg):
    proof = read_json(root/'measurement.json')
    if proof['passed'] is not True or proof['binding'] != digest(cfg) or proof['requests'] != REQUESTS*len(METHODS):
        raise ValueError('Incomplete Gate readback comparison')
    checked_outputs(root, proof['files'])
    out = root/'report'
    out.mkdir(exist_ok=True)
    timing = list(load_pairs(root, 'timing/0', cfg['ids']))
    profiled = list(load_pairs(root, 'smoke', cfg['smoke_ids']))
    summary = {}
    for label, pairs, fields in (('clock', timing, probe.HOST_FIELDS), ('cupti', profiled, probe.TRACE_FIELDS)):
        requests, layers = aggregate(pairs, label, cap_fields=fields)
        write_csv(out/f'{label}_by_request.csv', requests)
        if layers:
            write_csv(out/f'{label}_by_layer.csv', layers)
        summary[label] = {}
        for method in METHODS:
            rows = [row for row in requests if row['method'] == method]
            summary[label][method] = dict(matched=sum(r['matched'] for r in rows),
                expected=sum(r['expected'] for r in rows),
                **{name: fmean(r[name] for r in rows) for name in rows[0]
                   if name.endswith('_ms_per_token') and all(r.get(name) is not None for r in rows)})
    summary['gpu_sample_peak_bytes'] = proof['peak_sample_bytes']
    atomic_json(out/'summary.json', summary)
    return {str(p.relative_to(root)): sha_file(p) for p in sorted(out.iterdir())}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == trial.ENTRY else arg
            for arg in trial.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_gate_readback'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-gate-readback'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
    ("str(ROOT/'report/summary.md')", "str(ROOT/'report/summary.json')"),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.job)
