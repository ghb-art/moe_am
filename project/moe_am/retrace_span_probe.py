"""Separate, diagnostic-only DeepSeek decode probes. No trace files are written.

All *_us fields are sums, including signed ID lead (CPU publish -> Gate entry).
CUDA overlap with a blocking wait is a subset of the wait, not a causal cost.
Useful/wrong refer to the native Top-6 of the same target and decode step.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from .finemoe_428_trace import DENSE_NODES, MOE_NODES, TOL_US, Trace


def _instrument_source(name, source):
    """Layer decode events on top of the selected, already-built prompt cache."""
    from .deepseek_grouped_13g import rebind
    from .finemoe_428_trace_native import instrument
    from .finemoe_residual_copies import replace_once
    from .retrace_prefill_native import WAIT_EDGE

    if name == 'cuda_runtime.h' and 'cudaEventElapsedTime' in source:
        return source
    # The prompt probe retains its own event pair. Instrument the other branch.
    prompt = name == 'cache.cpp' and WAIT_EDGE in source
    marker = '        /* decode wait branch */'
    if prompt:
        prefix, wait = WAIT_EDGE.rsplit(' else ', 1)
        source = replace_once(source, WAIT_EDGE, marker + ' {\n        ' + wait + '\n        }')
    result = rebind(instrument, original=lambda _name, text: text)(name, source)
    return replace_once(result, marker, prefix + ' else') if prompt else result


def build(source, output):
    from .deepseek_grouped_13g import rebind
    from .finemoe_prefill_overlap_native import compile_cache

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    return rebind(compile_cache, instrument=_instrument_source)(Path(source), Path(output))


class _Trace(Trace):
    def mark(self, layer, stage, *_):
        if stage == 4 and self.step is not None:
            self.gate_ns[self.step, layer] = perf_counter_ns()
        super().mark(layer, stage)

    def measure(self, measure, row, maximum):
        engine = self.engine
        publish = engine.publish
        self.gate_ns = {}
        stamps = {}

        def record(step, target, ranked, offered, scores):
            stamps[step, target] = perf_counter_ns()
            return publish(step, target, ranked, offered, scores)

        with self.installed(), patch.object(engine, 'publish', record):
            result = measure(engine, row, maximum)
        n = result['decode_steps']
        copies = tuple(y-x for x, y in zip(engine.decode_start_copies, engine.end_copies,
                                           strict=True)) if n else (0, 0)
        trace = self.resolve(result, copies)
        if stamps.keys() != engine.forecasts.keys() or (engine.enabled and len(stamps) != n * 26):
            raise ValueError('Span probe failed to observe all published forecasts')
        leads = {key: (self.gate_ns[key] - stamp) / 1000. for key, stamp in stamps.items()}
        result['_span'] = trace, leads, engine.forecasts
        return result


def instrument(run_engine):
    """Wrap the final rebound runner, enabling probes only after its smoke."""
    from . import token_endpoint_timing as timing
    from .deepseek_grouped_13g import rebind

    def run(requests, lifetime, budget):
        original_timing = timing.timed_measure
        original_api = run_engine.__globals__['prefetch_api']
        original_smoke = run_engine.__globals__['smoke']
        probe = None

        def api(native, *args, **kwargs):
            counters = original_api(native, *args, **kwargs)
            for name in ('prepare_trace', 'begin_trace', 'mark_trace', 'read_trace'):
                setattr(counters, name, getattr(native, name))
            return counters

        def smoke(requests, engine, measure):
            nonlocal probe
            original_smoke(requests, engine, measure)
            probe = _Trace(engine, requests.cfg['max_new_tokens'] - 1)

        def timed_measure(*args, **kwargs):
            measure = original_timing(*args, **kwargs)

            def observe(engine, row, maximum):
                if probe is None:
                    return measure(engine, row, maximum)
                return probe.measure(measure, row, maximum)

            return observe

        with patch.object(timing, 'timed_measure', timed_measure):
            return rebind(run_engine, prefetch_api=api, smoke=smoke)(requests, lifetime, budget)

    return run


_FIELDS = (
    'layer_us', 'weight_wait_us', 'demand_wait_us', 'prefetch_wait_us',
    'prefetch_copies', 'demand_copies', 'wrong_prefetch', 'useful_prefetch',
    'useful_before_gate_us', 'wrong_before_gate_us', 'prefetch_before_gate_us',
    'wrong_during_demand_wait_us', 'prefetch_during_demand_wait_us',
    'lead_us', 'forecasts', 'hits', 'unknown_dependencies', 'prefetch_us', 'demand_us',
    'prefetch_wait_count', 'demand_wait_count', 'predicted_demand_copies',
    'unpredicted_demand_copies', 'completed_before_gate', 'forecasts_before_gate',
    'useful_completed_before_gate', 'late_predicted_demand_copies',
)


def _charge_wait(out, edge, positions, copies, prefetch, ends):
    step, layer, expert, index, lo, hi = edge
    if index < 0:
        out['unknown_dependencies'] += 1
        return
    copy = copies[int(index)]
    if (layer, expert) != (copy[1], copy[2]) or copy[0] > step or copy[5] > hi + TOL_US:
        raise ValueError('Invalid copy dependency for model-stream wait')
    # An inserted wait need not stall the model. Count only up to copy completion.
    left = max(lo, positions[8][0])
    right = min(hi, copy[5], positions[9][0])
    if right <= left:
        return
    kind = 'prefetch' if copy[3] else 'demand'
    out['weight_wait_us'] += right - left
    out[kind + '_wait_us'] += right - left
    out[kind + '_wait_count'] += 1
    if copy[3]:
        return
    # Only earlier submissions on this one H2D stream can overlap this wait.
    for i in range(bisect_right(ends, left), len(prefetch)):
        ordinal, start, finish, used = prefetch[i]
        if ordinal >= index or start >= right:
            break
        duration = max(0., min(right, finish) - max(left, start))
        out['prefetch_during_demand_wait_us'] += duration
        if not used:
            out['wrong_during_demand_wait_us'] += duration


def collect(item, stats):
    """Consume in-memory trace after decode, returning only per-layer sums."""
    trace, leads, forecasts = item.pop('_span')
    steps = item['decode_steps']
    routes = stats['native_ids']
    if (steps != trace['steps'] or len(routes) != steps or len(trace['layers']) != steps
            or forecasts.keys() != leads.keys()):
        raise ValueError('Missing diagnostic steps or prediction timestamps')
    copies = trace['copies']
    counts = Counter(int(copy[3]) for copy in copies)
    if (counts[0], counts[1]) != (stats['decode_demand_copies'], stats['decode_prefetch_copies']):
        raise ValueError('Physical copy counts changed between measurement and receipt')
    layers = [Counter(dict.fromkeys(_FIELDS, 0)) for _ in range(27)]
    prefetch = []
    for ordinal, (t, l, e, spec, begin, end) in enumerate(copies):
        step, layer, expert = int(t), int(l), int(e)
        if (not 0 <= step < steps or not 1 <= layer <= 26 or spec not in (0, 1)
                or begin > end or (ordinal and begin < copies[ordinal-1][5])):
            raise ValueError('Invalid or overlapping events on the H2D stream')
        data = layers[layer]
        key = step, layer
        used = expert in routes[step][layer-1]
        predicted = expert in forecasts.get(key, ())
        if not spec:
            if not used:
                raise ValueError('Native demand copy outside actual Top-6')
            data['demand_us'] += end - begin
            data['demand_copies'] += 1
            data['predicted_demand_copies' if predicted else 'unpredicted_demand_copies'] += 1
            data['late_predicted_demand_copies'] += int(predicted and leads[key] <= 0)
            continue
        if not predicted:
            raise ValueError('Speculative copy absent from published forecast')
        gate = trace['layers'][step][layer][MOE_NODES.index(4)][0]
        before = max(0., min(end, gate) - begin)
        data['prefetch_copies'] += 1
        data['prefetch_us'] += end - begin
        data['completed_before_gate'] += int(end <= gate)
        data['useful_completed_before_gate'] += int(used and end <= gate)
        data['prefetch_before_gate_us'] += before
        data['useful_before_gate_us' if used else 'wrong_before_gate_us'] += before
        data['useful_prefetch' if used else 'wrong_prefetch'] += 1
        prefetch.append((ordinal, begin, end, used))
    ends = [entry[2] for entry in prefetch]
    waits = defaultdict(list)
    for edge in trace['waits']:
        waits[int(edge[0]), int(edge[1])].append(edge)
    for step, packet in enumerate(trace['layers']):
        if len(packet) != 27 or len(routes[step]) != 26:
            raise ValueError('Missing DeepSeek layer data')
        for layer, stamps in enumerate(packet):
            positions = dict(zip(MOE_NODES if layer else DENSE_NODES, stamps, strict=True))
            data = layers[layer]
            data['layer_us'] += positions[11][0] - positions[2][0]
            key = step, layer
            if key in forecasts and forecasts[key]:
                data['forecasts'] += 1
                data['lead_us'] += leads[key]
                data['forecasts_before_gate'] += int(leads[key] > 0)
                data['hits'] += len(set(forecasts[key]).intersection(routes[step][layer-1]))
            previous = None
            for edge in waits.pop(key, []):
                if previous is not None and edge[4] < previous:
                    raise ValueError('Overlapping waits on the model stream')
                previous = edge[5]
                _charge_wait(data, edge, positions, copies, prefetch, ends)
    if waits:
        raise ValueError('Unmatched dependency outside measured requests')
    totals = Counter()
    for row in layers:
        totals.update(row)
    return dict(steps=steps, layers=layers, totals=totals)
