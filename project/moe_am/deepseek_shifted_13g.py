"""Compare the specified eight groups with the original groups and demand LRU."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_grouped_13g_current as current
from . import deepseek_shifted_groups as shifted, deepseek_shifted_timeline as timeline
from . import residual_prefetch_balance_runtime as balance
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import read_json, sha_file


ROOT = current.ROOT.with_name('deepseek_shifted_groups_13g_80_v1')
EXECUTION = current.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_13g'
UNIT = 'moe-deepseek-shifted-groups-13g-80-v1'
METHODS = ('demand', 'group_heads', 'shifted')
LABELS = dict(demand='按需 LRU', group_heads='原八组', shifted='新八组')
SOURCES = (Path(__file__), Path(shifted.__file__), Path(timeline.__file__),
           Path(timeline.model_probe.__file__), Path(__file__).with_name('deepseek_shifted_13g_report.py'))
base = current.base
original = current.previous
budget = base.rebind(current.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = base.rebind(current.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    config = current.configuration()
    heldout = read_json(base.accepted.ROOT/'config.json')['heldout_ids']
    if len(heldout) != 80 or len(set(heldout)) != 80 or set(heldout) != set(config['full_ids']):
        raise ValueError('The original eighty WildChat requests differ')
    return dict(config, ids=heldout, methods=list(METHODS), orders=[list(METHODS)],
                readiness_methods=[], timeline_fields={k: list(v) for k, v in timeline.FIELDS.items()},
                shifted_groups=[dict(source=s, targets=list(targets)) for s, targets in shifted.GROUPS],
                shifted_caps=list(shifted.PLAN.caps), first_layer_scale=1.,
                sources={**config['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def trial_loader(original_plan):
    prepare = shifted.loader(original_plan)

    def load(*args, **kwargs):
        return prepare(*args[:-1], ('fixed', 'shifted'), **kwargs)

    return load


def stream_predictor(banks, method, caps):
    return shifted.predictor_for(banks['shifted']) if method == 'shifted' else original.stream_predictor(banks, method, caps)


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose=False):
    if diagnose:
        raise ValueError('This comparison records one common timeline per request')
    with timeline.capture(ctx) as trace:
        if method == 'shifted':
            result = shifted.measure(ctx, components, record, metadata, maximum=maximum,
                                     buffers=buffers, predictor=predictor, smoke=smoke)
        else:
            result = current.measure(method, ctx, components, record, metadata, maximum=maximum,
                                     buffers=buffers, predictor=predictor, smoke=smoke)
    result['timeline'] = trace.resolve(result)
    return result


_DEMAND = balance.measure_demand


def measure_demand(ctx, components, record, metadata, *, maximum):
    with timeline.capture(ctx) as trace:
        result = _DEMAND(ctx, components, record, metadata, maximum=maximum)
    result['timeline'] = trace.resolve(result)
    return result


def summarize(row, result, method, predictor):
    if method != 'shifted':
        item = original.summarize(row, result, method, predictor)
    else:
        steps = result['decode_steps']
        copies = Counter(x['kind'] for x in result['transfers'] if x['phase'] == 'decode')
        native = [dict(zip(shifted.TARGETS, layers, strict=True)) for layers in result['native_actual_ids']]
        events = {}
        for event in result['gate_events']:
            target = event['target']
            ranked = tuple(event['ranked_prediction_ids'])
            offered = ranked[:shifted.PLAN.width(target)]
            if (tuple(event['prefetch_ids']) != offered or
                    not set(event.get('started_generations', ())).issubset(offered)):
                raise ValueError('Shifted prefetch escaped its scored rank prefix')
            events[event['step'], target] = ranked
        item = dict(id=row['id'], category=row['category'], decode_steps=steps,
                    generated_ids=result['generated_token_ids'], native_sha256=result['native_expert_sha256'],
                    stop_reason=result['stop_reason'], request_ms=result['request_ms'], prefill_ms=result['prefill_ms'],
                    decode_ms_per_token=result['decode_ms'] / steps, tail_ms=result['tail_drain_ms'],
                    decode_demand_copies=copies['demand'], decode_prefetch_copies=copies['prefetch'],
                    gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'],
                    **base.comparison.forecast_quality(events, native, shifted.TARGETS, 6))
    item['method'] = method
    item['timeline'] = result['timeline']
    return item


def verify_prediction(item, index, smoke):
    if item['method'] == 'group_heads' and (smoke or index < 16):
        original.verify_prediction(item, index, smoke)
    elif item['method'] == 'shifted':
        layers = {row['layer'] for row in item['layers']}
        if layers != set(shifted.TARGETS) or any(row['hits'] > row['events'] * 6 for row in item['layers']):
            raise ValueError('Incomplete shifted quality statistics')


run_worker = base.rebind(original.worker, ROOT=ROOT, METHODS=METHODS, ORDERS=(METHODS,),
                         READINESS_METHODS=(), budget=budget, trial_loader=trial_loader,
                         stream_predictor=stream_predictor, measure=measure, summarize=summarize,
                         verify_prediction=verify_prediction)


def worker(job):
    with patch.object(balance, 'measure_demand', measure_demand):
        run_worker(job)


def report(root, config):
    from .deepseek_shifted_13g_report import write

    return write(root, config, LABELS)


def launch():
    return [f'--unit={UNIT}' if a.startswith('--unit=') else ENTRY if a == current.ENTRY else a
            for a in current.launch()]


run = _derive(base.control, (
    ("arm='deepseek13g'", "arm='shifted_13g_80'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-groups-13g-80'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


def export(kind, method=None, request=None):
    config = read_json(ROOT/'config.json')
    writer = csv.writer(sys.stdout)
    writer.writerow(('method', 'request_id', *timeline.FIELDS[kind]))
    for arm in (method,) if method else METHODS:
        for i, rid in enumerate(config['ids']):
            if request and rid != request:
                continue
            row = read_json(ROOT/'timing/0'/arm/f'{i:03d}.json')
            if row['id'] != rid:
                raise ValueError('Unexpected exported request identity')
            writer.writerows((arm, rid, *points) for points in timeline.unpack(kind, row['timeline'][kind]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'worker', 'run', 'status', 'export'))
    cli.add_argument('--job', type=Path)
    cli.add_argument('--kind', choices=tuple(timeline.FIELDS), default='layers')
    cli.add_argument('--method', choices=METHODS)
    cli.add_argument('--request')
    args = cli.parse_args()
    if args.action == 'audit':
        print(json.dumps(configuration(), ensure_ascii=False, indent=2))
    elif args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'export':
        export(args.kind, args.method, args.request)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
