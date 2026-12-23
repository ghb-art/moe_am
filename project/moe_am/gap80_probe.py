"""Read-only diagnostic of physical expert transfers in the single-inflight local arm.

CUDA events are borrowed from the real transport. Only the independent diagnostic
clock stream adds events. Host timestamps use perf_counter_ns in every thread.
This measures availability of this worker's expert stream, not PCIe bus occupancy.
"""
from bisect import bisect_left
from contextlib import ExitStack, contextmanager
import math
import time
from unittest.mock import patch


# Conditional local rate allowance. Both adjacent host/device anchors must agree.
DRIFT_PPM = 200
EVENT_RESOLUTION_NS = 4_000
MAX_ANCHOR_GAP_NS = 2_500_000_000
MAX_COPIES = 26 * 64 + 64 * (26 * 6 + 25 * 6)


def _check(test, message):
    if not test:
        raise RuntimeError(message)


class EventClock:
    """Conservative host-time brackets using the two adjacent observed anchors."""

    def __init__(self, anchors, error=None):
        self.anchors = anchors
        self.offsets = [a['gpu_ns'] for a in anchors]
        self.reason = None
        if error is not None:
            self.reason = str(error)
        elif len(anchors) < 2:
            self.reason = 'missing_clock_anchors'
        elif any(a['hi_ns'] < a['lo_ns'] for a in anchors):
            self.reason = 'invalid_host_anchor'
        else:
            for a, b in zip(anchors, anchors[1:]):
                delta = b['gpu_ns'] - a['gpu_ns']
                if delta < 0 or delta > MAX_ANCHOR_GAP_NS:
                    self.reason = 'clock_anchor_spacing'
                    break
                pad = self.padding(delta) + EVENT_RESOLUTION_NS
                if a['lo_ns'] + delta - pad > b['hi_ns'] or a['hi_ns'] + delta + pad < b['lo_ns']:
                    self.reason = 'clock_anchor_disagreement'
                    break

    @staticmethod
    def padding(delta):
        return (abs(delta) * DRIFT_PPM + 999_999) // 1_000_000 + EVENT_RESOLUTION_NS

    def bounds(self, offset):
        if self.reason or offset < self.offsets[0] or offset > self.offsets[-1]:
            return None, None
        i = min(len(self.anchors) - 1, max(1, bisect_left(self.offsets, offset)))
        edges = []
        for a in self.anchors[i-1:i+1]:
            delta = offset - a['gpu_ns']
            pad = self.padding(delta)
            edges.append((a['lo_ns']+delta-pad, a['hi_ns']+delta+pad))
        lo, hi = max(v[0] for v in edges), min(v[1] for v in edges)
        return (lo, hi) if lo <= hi else (None, None)

    def receipt(self):
        return dict(valid=self.reason is None, reason=self.reason, drift_ppm=DRIFT_PPM,
                    timestamp_padding_ns=EVENT_RESOLUTION_NS, anchors=self.anchors,
                    max_allowed_anchor_gap_ns=MAX_ANCHOR_GAP_NS,
                    assumption='between-anchor GPU/host relative clock drift within recorded allowance')


def _offset(first, marker):
    value = float(first.elapsed_time(marker))
    _check(math.isfinite(value), 'Nonfinite CUDA event time')
    return round(value * 1_000_000)


class RequestProbe:
    def __init__(self, ctx, request_id):
        self.ctx = ctx
        self.request_id = request_id
        self.copies = []
        self.demands = {}
        self.inspect_end = {}
        self.active_demand = None
        self.anchors = None
        self.clock_error = None

    def _step(self):
        from .local_prefetch_13g_runtime import _step
        return _step(self.ctx.sink._bound().observer)

    def _hooks(self, stack):
        from .cpu_background_cache import ConcurrentExpertSlotCache
        from .local_prefetch_13g_pinned import TimedTransferToken
        from .shared_during_copy import DeferDemandWaits
        from paper80_v2 import batch

        token_init = TimedTransferToken.__init__

        def record_transfer(token, inner, start, end, record):
            token_init(token, inner, start, end, record)
            submitted = time.perf_counter_ns()
            _check(len(self.copies) < MAX_COPIES, 'Physical transfer count exceeded request bound')
            origin = None
            if record['kind'] == 'prefetch':
                # This is the invoking scheduler thread's immutable current intent.
                origin = self.ctx.sink._bound().arbiter._admitted
                _check(origin is not None and tuple(origin[1:]) == (record['layer'], record['expert']),
                       'Physical prefetch has no matching scheduler admission')
            # Retain only the borrowed timing events. Never retain the transfer's
            # token, source tensor, slot, lease, or previous request.
            self.copies.append((record, start, end, submitted, origin))

        begin = ConcurrentExpertSlotCache.begin_demand
        finish = ConcurrentExpertSlotCache.end_demand
        original_defer = DeferDemandWaits.defer_demand_waits

        def begin_demand(cache, keys):
            ready = time.perf_counter_ns()
            step = self._step()
            if step is not None:
                layer = keys[0][0]
                key = step, layer
                ids = [expert for l, expert in keys if l == layer]
                _check(self.active_demand is None and key not in self.demands and
                       len(ids) == len(keys) == len(set(ids)) == 6, 'Native demand identity differs')
                self.active_demand = key
                self.demands[key] = dict(step=step, layer=layer, ids=ids, ready_ns=ready)
            return begin(cache, keys)

        @contextmanager
        def defer(cache):
            with original_defer(cache):
                yield
            # The model thread has acquired all six native leases and submitted
            # any newly required H2D. Model compute need not have finished.
            if self.active_demand is not None:
                self.demands[self.active_demand].update(submitted_ns=time.perf_counter_ns(),
                                                       submit_boundary='after_last_native_lease')

        def end_demand(cache):
            result = finish(cache)
            if self.active_demand is not None:
                row = self.demands[self.active_demand]
                if 'submitted_ns' not in row:
                    row.update(submitted_ns=time.perf_counter_ns(), submit_boundary='after_native_batch')
                self.active_demand = None
            return result

        # Single-inflight policy clones _process with an isolated globals dict.
        # Bind its actual lookup, not the unapplied two-copy function.
        scope = batch._process.__globals__
        inspect = scope['_inspect']

        def inspect_batch(cache, candidate):
            states = inspect(cache, candidate)
            self.inspect_end[candidate.key] = time.perf_counter_ns()
            return states

        stack.enter_context(patch.dict(scope, {'_inspect': inspect_batch}))
        stack.enter_context(patch.object(TimedTransferToken, '__init__', record_transfer))
        stack.enter_context(patch.object(ConcurrentExpertSlotCache, 'begin_demand', begin_demand))
        stack.enter_context(patch.object(ConcurrentExpertSlotCache, 'end_demand', end_demand))
        stack.enter_context(patch.object(DeferDemandWaits, 'defer_demand_waits', defer))

    @contextmanager
    def installed(self):
        import torch
        from .history_live_clock import GPUClockProbe, take_cuda_anchor
        device = self.ctx.model_stream.device
        stream = torch.cuda.Stream(device=device)
        start = take_cuda_anchor(torch, stream)
        sampler = GPUClockProbe(torch, device, interval_seconds=0.2)
        sampler.start()
        try:
            with ExitStack() as hooks:
                self._hooks(hooks)
                yield self
        finally:
            samples = sampler.close()
            finish = take_cuda_anchor(torch, stream)
            self.anchors = [start, *samples, finish]
            if sampler.error is not None:
                self.clock_error = 'clock_sampler_failed: '+repr(sampler.error)

    def resolve(self, result, native_reference=None):
        _check(self.anchors is not None and self.active_demand is None, 'Resolve only after request drain')
        steps = result['decode_steps']
        _check(type(steps) is int and 0 <= steps <= 64, 'Invalid decode count')
        if native_reference is not None:
            _check(str(native_reference.device) == 'cpu' and native_reference.shape[0] >= steps,
                   'Native reference must be a complete CPU label tensor')
        first = self.anchors[0]['event']
        anchors = [dict(gpu_ns=_offset(first, x['event']), lo_ns=x['low_ns'], hi_ns=x['high_ns'])
                   for x in self.anchors]
        clock = EventClock(anchors, self.clock_error)
        transfers = result['transfers']
        _check(len(self.copies) == len(transfers), 'Physical H2D receipt count differs')
        rows = []
        for n, (captured, replay) in enumerate(zip(self.copies, transfers)):
            record, start, end, submitted, origin = captured
            _check(record == replay, 'Physical H2D receipt order or contents differ')
            gpu_start, gpu_end = _offset(first, start), _offset(first, end)
            gpu_ms = record['gpu_stream_ms']
            _check(gpu_ms is not None and gpu_ms >= 0 and gpu_start <= gpu_end + EVENT_RESOLUTION_NS,
                   'Invalid physical H2D timing bracket')
            slo, shi = clock.bounds(gpu_start)
            elo, ehi = clock.bounds(gpu_end)
            rows.append(dict(copy_id=n, kind=record['kind'], phase=record['phase'], step=record['step'],
                             layer=record['layer'], expert=record['expert'], submit_ns=record['submit_ns'],
                             submitted_ns=submitted, origin_step=None if origin is None else origin[0],
                             origin_layer=None if origin is None else origin[1], start_lo_ns=slo,
                             start_hi_ns=shi, end_lo_ns=elo, end_hi_ns=ehi, gpu_start_ns=gpu_start,
                             gpu_end_ns=gpu_end, gpu_ms=gpu_ms))

        expected = {(s, l) for s in range(steps) for l in range(1, 27)}
        _check(set(self.demands) == expected, 'Native demand coverage incomplete')
        if native_reference is not None:
            labels = native_reference[:steps].tolist()
            for (s, l), demand in self.demands.items():
                _check(set(demand['ids']) == set(labels[s][l-1]), 'Observed native demand differs from reference')
        for d in self.demands.values():
            _check(d['ready_ns'] <= d['submitted_ns'], 'Invalid native batch interval')

        predictions = {(p['step'], p['layer']): p for p in result['prediction_events']}
        expected = {k for k in expected if k[1] >= 2}
        _check(set(predictions) == expected == {(g['step'], g['target']) for g in result['gate_events']}
               and len(result['prediction_events']) == len(result['gate_events']) == len(expected),
               'Scored nonresident forecast coverage changed')
        forecasts = []
        for event in result['gate_events']:
            s, l = key = event['step'], event['target']
            demand = self.demands[key]
            ranked = list(event['schedule_ids'])
            states = {int(e): v for e, v in event['states_at_owner_ingest'].items()}
            p = predictions[key]
            inspected = self.inspect_end.get(key)
            _check(len(ranked) == len(set(ranked)) == 6 and set(ranked) == set(p['ids']),
                   'Scored forecast and actual scheduler rank disagree')
            _check((not states and inspected is None) or (set(ranked) == set(states) and inspected is not None),
                   'No matching frozen batch inspection for scheduler receipt')
            forecasts.append(dict(step=s, layer=l, ranked_ids=ranked, ready_ns=event['cpu_ready_ns'],
                                  worker_ready_ns=p.get('cpu_result_ready_ns'), enqueue_ns=p.get('enqueued_ns'),
                                  worker_start_ns=p.get('worker_started_ns'), ingest_ns=event['owner_ingest_ns'],
                                  inspect_end_ns=inspected, cutoff_ns=event['native_gate_cpu_ns'],
                                  native_ids_ns=demand['ready_ns'], native_ids=demand['ids'],
                                  missing_ids=([e for e in ranked if states[e]=='missing'] if states else None),
                                  states_at_owner_ingest=states, actions=event['actions']))
        self.copies.clear()
        self.anchors = None
        return dict(schema_version=1, request_id=self.request_id, decode_steps=steps, clock=clock.receipt(),
                    copies=rows, forecasts=forecasts, demands=list(self.demands.values()))


def capture(ctx, request_id):
    """Install exclusively inside one guarded, local/none diagnostic request."""
    return RequestProbe(ctx, request_id).installed()
