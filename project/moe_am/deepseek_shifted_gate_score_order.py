"""Separate group scoring from native ID readback while keeping residual D2H."""

import argparse
from pathlib import Path
from statistics import fmean
from threading import Event
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_gate_readback as readback
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file


ROOT = readback.ROOT.with_name('deepseek_shifted_gate_score_order_13g_v1')
EXECUTION = readback.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_gate_score_order'
UNIT = 'moe-deepseek-gate-score-order-13g-v1'
METHODS = ('demand', 'prediction_only', 'after_readback')
SOURCES = (*readback.SOURCES, Path(__file__))
budget = readback.rebind(readback.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = readback.rebind(readback.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


class ScoreOrder:
    def __init__(self, steps, defer):
        self.defer = defer
        self.ready = {(step, layer): Event() for step in range(steps) for layer in readback.SOURCE_LAYERS}
        self.native_returns = {}
        self.background = {}

    def wrap_capture(self, normal):
        class OrderedRequest(normal.request_type):
            def consume(req, step, anchor, buffer, audit=None):
                layer = 0 if anchor is None else req.plan.source(anchor)
                if not layer:
                    return super().consume(step, anchor, buffer, audit)
                key = step, layer
                prepared = perf_counter_ns()
                if self.defer and not self.ready[key].wait(5):
                    raise RuntimeError('Native readback did not release the CPU scorer')
                started = perf_counter_ns()
                result = super().consume(step, anchor, buffer, audit)
                self.background[key] = prepared, started, perf_counter_ns()
                return result

        class OrderedCapture(normal):
            request_type = OrderedRequest

        return OrderedCapture

    def record_return(self, step, layer, ns):
        key = step, layer
        self.native_returns[key] = ns
        self.ready[key].set()

    def resolve(self, steps):
        expected = {(step, layer) for step in range(steps) for layer in readback.SOURCE_LAYERS}
        if not expected == self.native_returns.keys() == self.background.keys():
            raise ValueError('Missing paired source-layer readback/score events')
        rows = [[step, layer, self.native_returns[step, layer], *self.background[step, layer]]
                for step, layer in sorted(expected)]
        if self.defer and any(returned > started for _, _, returned, _, started, _ in rows):
            raise ValueError('CPU scorer started before the native ID tensor returned')
        return rows


def configuration():
    cfg = readback.configuration()
    return dict(cfg, ids=[], methods=list(METHODS), orders=[],
                sources={**cfg['sources'], Path(__file__).name: sha_file(Path(__file__))},
                score_order_fields=['step', 'layer', 'cpu_tensor_return_ns', 'predictor_input_ready_ns',
                                    'scoring_start_ns', 'scoring_end_ns'],
                measurement_notes=['Two short paired requests. Both prediction methods keep all D2H and '
                                   'publish the same predictions and fine history. Both use demand-only '
                                   'expert copies. Only source-layer CPU scoring order changes.'])


def measure(method, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke, diagnose=False):
    if not smoke or maximum != 9 or diagnose or method not in METHODS[1:]:
        raise ValueError('Only the eight-decode score-order diagnostic is supported')
    plan = readback.trial.shifted
    pool, _ = buffers
    _, base = plan.current.base.accepted.previous.existing.mixed_capture(plan.PLAN)
    order = ScoreOrder(maximum - 1, method == 'after_readback')
    normal = readback.probe.GateProbe.dispatch_stamp

    def note_return(probe, scope, layer, name, stamp):
        normal(probe, scope, layer, name, stamp)
        if probe.step is not None and name == 'transfer_end' and layer in readback.SOURCE_LAYERS:
            order.record_return(probe.step, layer, scope.stamps[probe.step, layer][name])

    with (patch.object(pool, 'shifted_capture', order.wrap_capture(plan.capture_type(base)), create=True),
          patch.object(readback.probe.GateProbe, 'dispatch_stamp', note_return)):
        result = readback.measure('prediction_only', ctx, components, record, metadata,
                                 maximum=maximum, buffers=buffers, predictor=predictor, smoke=smoke)
    result['timeline']['score_order'] = order.resolve(result['decode_steps'])
    return result


def worker(job):
    trial = readback.trial
    worker = readback.rebind(trial.run_worker, ROOT=ROOT, METHODS=METHODS, ORDERS=(), budget=budget,
                             stream_predictor=readback.stream_predictor, measure=measure,
                             summarize=readback.summarize, verify_prediction=readback.verify_prediction)
    with patch.object(trial.balance, 'measure_demand', readback.measure_demand):
        worker(job)


def report(root, cfg):
    proof = read_json(root/'measurement.json')
    if not proof['passed'] or proof['binding'] != digest(cfg) or proof['counts']['smoke'] != 2 * len(METHODS):
        raise ValueError('Incomplete scorer-order comparison')
    checked_outputs(root, proof['files'])
    pairs, per_request = [], []
    for i, rid in enumerate(cfg['smoke_ids']):
        items = {m: read_json(root/f'smoke/{m}/{i:03d}.json') for m in METHODS}
        a, b = (items[m] for m in METHODS[1:])
        if (any(d['id'] != rid or d['method'] != m for m, d in items.items())
                or any(a[k] != b[k] for k in ('forecast_order_sha256', 'history_sha256', 'layers'))
                or any(d['decode_prefetch_copies'] for d in items.values())
                or len({d['decode_demand_copies'] for d in items.values()}) != 1):
            raise ValueError('Scorer-order control changed the forecast, expert movement or history')
        for d in items.values():
            readback.trial.base.comparison.verify_native(d, items['demand'])
        trace = {m: {tuple(row[:2]): row[2:] for row in d['timeline']['rows']} for m, d in items.items()}
        common = set.intersection(*(set(r) for r in trace.values()))
        steps = items['demand']['decode_steps']
        for method, d in items.items():
            chosen = [trace[method][key] for key in common if key[1] in readback.SOURCE_LAYERS]
            times = d['timeline'].get('score_order', ())
            per_request.append(dict(id=rid, method=method, matched_source_layers=len(chosen),
                matched_all_layers=len(common), source_events=steps*len(readback.SOURCE_LAYERS),
                scorer_started_before_id_return=sum(started < returned for _, _, returned, _, started, _ in times),
                d2h_ready_before_id_return=sum(ready < returned for _, _, returned, ready, _, _ in times),
                source_gate_to_cpu_return_ms_per_token=sum(sum(row[:5]) for row in chosen)/(steps*1e6),
                source_dma_end_to_cpu_return_ms_per_token=sum(row[4] for row in chosen)/(steps*1e6),
                source_dma_us=fmean(row[3] for row in chosen)/1000 if chosen else None))
        pairs.append((rid, items))
    out = root/'report'
    out.mkdir(exist_ok=True)
    readback.write_csv(out/'by_request.csv', per_request)
    requests, layers = readback.aggregate(pairs, 'cupti', cap_fields=readback.probe.TRACE_FIELDS)
    readback.write_csv(out/'all_layers_by_request.csv', requests)
    if layers:
        readback.write_csv(out/'by_layer.csv', layers)
    return {str(p.relative_to(root)): sha_file(p) for p in sorted(out.iterdir())}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == readback.ENTRY else arg
            for arg in readback.launch()]


run = _derive(readback.trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_gate_score_order'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-gate-score-order'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
    ("str(ROOT/'report/summary.md')", "str(ROOT/'report/by_request.csv')"),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration, budget=budget,
   publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    else:
        worker(args.job)
