"""Attribute true expert misses and model-stream waits in the current 13 GB arm."""

from bisect import bisect_right
from collections import Counter
from time import perf_counter_ns
from unittest.mock import patch

from .gap80_probe import EVENT_RESOLUTION_NS, EventClock, RequestProbe, _offset
from .residual_tail_rank6_probe import exposed_span


LAYERS = tuple(range(1, 27))
IDLE_LIMITS_NS = (50_000, 100_000, 300_000, 700_000)
IDLE_NS = 100_000


def idle_gap(intervals, ends, start, stop):
    """Longest continuous gap after unioning the copy intervals in the window."""
    cursor, longest = start, 0
    for index in range(bisect_right(ends, start), len(intervals)):
        lo, hi = intervals[index]
        if lo >= stop:
            break
        longest = max(longest, lo - cursor)
        cursor = max(cursor, hi)
    return max(longest, stop - cursor)


class CopyWindows:
    def __init__(self, clock, copies):
        possible, certain = [], []
        self.valid = clock.reason is None
        for copy in copies:
            slo, shi = clock.bounds(copy['gpu_start_ns'])
            elo, ehi = clock.bounds(copy['gpu_end_ns'])
            if slo is None or elo is None:
                self.valid = False
                break
            # The earliest recorded host submission also bounds the start.
            slo, shi = max(slo, copy['submit_ns']), max(shi, copy['submit_ns'])
            if slo > ehi:
                self.valid = False
                break
            copy['host_start_bounds_ns'], copy['host_end_bounds_ns'] = (slo, shi), (elo, ehi)
            possible.append((slo, ehi))
            if shi < elo:
                certain.append((shi, elo))
        self.possible = self._merge(possible)
        self.certain = self._merge(certain)

    @staticmethod
    def _merge(intervals):
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(merged[-1][1], hi)
            else:
                merged.append((lo, hi))
        return merged, [hi for _, hi in merged]

    def gap(self, start, stop):
        if not self.valid or start >= stop:
            return None
        return (idle_gap(*self.possible, start, stop), idle_gap(*self.certain, start, stop))


def cause(rank, ready_ns, cutoff_ns, eviction, idle, threshold=IDLE_NS):
    # Current-Token ready-slot displacement takes precedence. Keep rank and
    # timing in each row so that overlapping forecast misses remain visible.
    if eviction is not None:
        return 'evicted'
    if rank is None:
        return 'missed_top6'
    if ready_ns >= cutoff_ns:
        return 'late_id'
    if cutoff_ns - ready_ns < threshold:
        return 'short_window'
    if idle is None:
        return 'unknown'
    lo, hi = idle
    if lo >= threshold:
        return 'idle_unsent'
    if hi < threshold:
        return 'busy'
    return 'unknown'


def replay_slots(initial, copies, final):
    """Reconcile physical slot replacements against the two drained cache states."""
    slots = list(initial)
    evicted, misses = {}, {}
    for copy in copies:
        slot, key = copy['slot'], (copy['layer'], copy['expert'])
        old, generation = slots[slot]
        if old is not None:
            if old == key or old[0] != key[0]:
                raise ValueError('A physical write duplicated a resident expert or crossed a layer partition')
            evicted[old] = copy
        slots[slot] = key, generation + 1
        if copy['phase'] == 'decode' and copy['kind'] == 'demand':
            coord = copy['step'], *key
            if coord in misses:
                raise ValueError('A single native demand duplicated a physical copy')
            victim_replacement = evicted.get(key)
            misses[coord] = copy, victim_replacement
    if slots != final:
        raise ValueError('The recorded H2D writes do not reproduce the drained cache mapping and generations')
    return misses


class Probe(RequestProbe):
    def __init__(self, ctx, request_id):
        super().__init__(ctx, request_id)
        engine = ctx.expert_slot_engine
        self.slot_by_pointer = {slot[0].data_ptr(): i for i, slot in enumerate(engine.slots)}
        if len(self.slot_by_pointer) != engine.slot_count:
            raise ValueError('Each expert slot must have its own first tensor address')
        self.initial = self.snapshot()
        self.copy_by_record = {}
        self.dependencies = []

    def snapshot(self):
        engine = self.ctx.expert_slot_engine
        state = engine.snapshot_metadata()
        return [(key, generation) for key, generation, _ in state['slots']] if state else [(None, 0)] * engine.slot_count

    def _marker(self):
        event = self.ctx.torch.cuda.Event(enable_timing=True)
        event.record(self.ctx.model_stream)
        return event

    def _hooks(self, stack):
        from .cpu_background_cache import ConcurrentExpertSlotCache as Cache
        from .local_prefetch_13g_pinned import TimedTransferToken
        from .shared_during_copy import PreparedLeases

        token_init = TimedTransferToken.__init__
        begin_demand, end_demand = Cache.begin_demand, Cache.end_demand
        acquire = PreparedLeases.acquire

        def record_transfer(token, inner, start, end, record):
            token_init(token, inner, start, end, record)
            submitted_ns = perf_counter_ns()
            slot = self.slot_by_pointer[inner.sources[1][0].data_ptr()]
            origin = None
            if record['kind'] == 'prefetch':
                origin = self.ctx.sink._bound().arbiter._admitted
                if origin is None or tuple(origin[1:]) != (record['layer'], record['expert']):
                    raise ValueError('A physical prefetch is missing its scheduler admission')
            index = len(self.copies)
            self.copy_by_record[id(record)] = index
            self.copies.append((record, start, end, submitted_ns, slot, origin))

        def begin(cache, keys):
            ready_ns = perf_counter_ns()
            step = self._step()
            if step is not None:
                layer = keys[0][0]
                coord = step, layer
                ids = [expert for l, expert in keys if l == layer]
                if coord in self.demands or self.active_demand is not None or len(set(ids)) != 6:
                    raise ValueError('Expected one complete true Gate batch per layer and Token')
                self.active_demand = coord
                self.demands[coord] = dict(step=step, layer=layer, ids=ids, ready_ns=ready_ns)
            return begin_demand(cache, keys)

        def end(cache):
            result = end_demand(cache)
            self.active_demand = None
            return result

        def use(leases, key):
            slot = leases.base._slots[leases.leases[leases.offset]._index]
            token = slot.transfer
            if token is None or token.finished:
                return acquire(leases, key)
            previous, start = leases.dependency_events, self._marker()
            value = acquire(leases, key)
            if leases.dependency_events != previous:
                step, layer = self.active_demand
                if layer != key[0]:
                    raise ValueError('Weight dependency was attached to the wrong native layer')
                self.dependencies.append((step, *key, self.copy_by_record[id(token.record)], start, self._marker()))
            return value

        stack.enter_context(patch.object(TimedTransferToken, '__init__', record_transfer))
        stack.enter_context(patch.object(Cache, 'begin_demand', begin))
        stack.enter_context(patch.object(Cache, 'end_demand', end))
        stack.enter_context(patch.object(PreparedLeases, 'acquire', use))

    def resolve(self, result):
        if self.active_demand is not None or self.anchors is None:
            raise ValueError('Resolve this diagnostic only after all asynchronous work drained')
        origin = self.anchors[0]['event']
        anchors = [dict(gpu_ns=_offset(origin, anchor['event']), lo_ns=anchor['low_ns'], hi_ns=anchor['high_ns'])
                   for anchor in self.anchors]
        clock = EventClock(anchors, self.clock_error)
        copies = []
        for index, (capture, expected) in enumerate(zip(self.copies, result['transfers'], strict=True)):
            record, start, end, submitted_ns, slot, intent = capture
            if record != expected:
                raise ValueError('The trace omitted or reordered a physical copy')
            copies.append(dict(copy_id=index, slot=slot, **{k: record[k] for k in (
                'layer', 'expert', 'step', 'phase', 'kind', 'submit_ns')}, submitted_ns=submitted_ns,
                origin_step=None if intent is None else intent[0],
                gpu_start_ns=_offset(origin, start), gpu_end_ns=_offset(origin, end)))
        if any(c['gpu_start_ns'] > c['gpu_end_ns'] + EVENT_RESOLUTION_NS for c in copies):
            raise ValueError('A physical copy has an invalid CUDA time bracket')
        final = self.snapshot()
        misses = replay_slots(self.initial, copies, final)
        windows = CopyWindows(clock, copies)

        forecasts = {(event['step'], event['target']): event for event in result['gate_events']}
        steps = result['decode_steps']
        expected = {(step, layer) for step in range(steps) for layer in LAYERS}
        if set(forecasts) != expected or set(self.demands) != expected:
            raise ValueError('Missing forecast or true Gate events in the 26-layer diagnostic')
        for (step, layer), demand in self.demands.items():
            if set(demand['ids']) != set(result['native_actual_ids'][step][layer - 1]):
                raise ValueError('The probe saw non-native demand IDs')
        submitted_forecasts = {(c['origin_step'], c['layer'], c['expert']) for c in copies if c['kind'] == 'prefetch'}
        if submitted_forecasts != {(s, l, e) for (s, l), row in forecasts.items()
                                   for e in row.get('started_generations', {})}:
            raise ValueError('Physical prefetch starts do not reconcile with scheduler admissions')

        waiting, other, last_end = {}, [], 0
        if len(self.dependencies) != result['shared_copy']['post_shared_dependency_events']:
            raise ValueError('The diagnostic omitted a model-stream weight dependency')
        for step, layer, expert, index, start, end in self.dependencies:
            coord = step, layer, expert
            copy = copies[index]
            if (layer, expert) != (copy['layer'], copy['expert']) or expert not in self.demands[step, layer]['ids']:
                raise ValueError('Wrong physical expert attached to a real dependency')
            span = exposed_span(_offset(origin, start), copy['gpu_end_ns'], _offset(origin, end))
            wait_ns = 0
            if span:
                if span[0] < last_end - EVENT_RESOLUTION_NS:
                    raise ValueError('Model-stream wait intervals overlap')
                wait_ns, last_end = span[1] - max(last_end, span[0]), span[1]
            if coord in misses and copy['kind'] == 'demand' and misses[coord][0]['copy_id'] == index:
                if coord in waiting:
                    raise ValueError('Repeated wait on the same real demand and copy')
                waiting[coord] = wait_ns
            else:
                other.append(dict(step=step, layer=layer, expert=expert, copy_id=index,
                                  kind=copy['kind'], wait_ns=wait_ns))

        rows = []
        gaps = {}
        for coord, (copy, victim_replacement) in sorted(misses.items()):
            step, layer, expert = coord
            event, demand = forecasts[step, layer], self.demands[step, layer]
            if expert not in demand['ids'] or demand['ready_ns'] > copy['submit_ns']:
                raise ValueError('A demand copy preceded real native IDs or loaded a non-native expert')
            cutoff, ready = event['native_gate_cpu_ns'], event['cpu_ready_ns']
            if cutoff is None or cutoff > demand['ready_ns']:
                raise ValueError('The target did not close speculation before native demand')
            ids = tuple(event['ranked_prediction_ids'])
            rank = ids.index(expert) + 1 if expert in ids else None
            action = event['actions'].get(expert)
            offered = expert in event['prefetch_ids']
            # A speculative reservation can only choose a ready victim, and the
            # same-layer actual Gate batch protects all its true IDs afterwards.
            replaced = (victim_replacement is not None and victim_replacement['kind'] == 'prefetch'
                        and victim_replacement['origin_step'] == step
                        and victim_replacement['submitted_ns'] <= demand['ready_ns'])
            eviction = victim_replacement['copy_id'] if replaced else None
            if rank is not None and (step, layer) not in gaps:
                gaps[step, layer] = windows.gap(ready, cutoff)
            idle = gaps.get((step, layer)) if rank is not None else None
            rows.append(dict(step=step, layer=layer, expert=expert, copy_id=copy['copy_id'],
                             predicted_rank=rank, offered=offered, action=action,
                             ready_ns=ready, cutoff_ns=cutoff, native_ready_ns=demand['ready_ns'],
                             idle_bounds_ns=idle, eviction_copy_id=eviction,
                             previous_eviction_copy_id=None if victim_replacement is None else victim_replacement['copy_id'],
                             dependency=coord in waiting, wait_ns=waiting.get(coord, 0),
                             cause=cause(rank, ready, cutoff, eviction, idle)))
        if len(rows) != sum(c['phase'] == 'decode' and c['kind'] == 'demand' for c in copies):
            raise ValueError('The demand attribution does not account for every physical decode miss')
        if len(waiting) + len(other) != len(self.dependencies):
            raise ValueError('Weight dependency attribution did not reconcile')
        return dict(decode_steps=steps, clock=clock.receipt(), copy_bounds_valid=windows.valid,
                    copies=copies, native_demands=list(self.demands.values()),
                    forecast_events=[dict(step=s, layer=l, ready_ns=p['cpu_ready_ns'],
                                           cutoff_ns=p['native_gate_cpu_ns'], ids=p['ranked_prediction_ids'],
                                           offered=p['prefetch_ids'], actions=p['actions'],
                                           at_ingest=p['states_at_owner_ingest']) for (s, l), p in sorted(forecasts.items())],
                    misses=rows, other_dependencies=other,
                    counts=dict(Counter(row['cause'] for row in rows)))
