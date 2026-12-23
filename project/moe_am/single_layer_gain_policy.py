"""Schedule a grouped forecast one layer and one complete expert at a time."""

from collections import Counter
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2 import batch
from paper80_v2.resident import _derive

from . import deepseek_shifted_handoff as handoff
from . import prefetch_two_copy, shifted_rank6_cost_runtime as cost
from .common import digest
from .warm_block_native_ids import NativeIds


COPY_NS = 700_000


def gain_ns(probability, remaining_ns):
    remaining_ns = max(0, remaining_ns)
    return (probability * min(remaining_ns, COPY_NS)
            - (1 - probability) * max(0, COPY_NS - remaining_ns))


def demand_tail(cache):
    records = cache.transport.records
    if records and records[-1][0]['kind'] == 'demand':
        token = records[-1][1]
        if not token.query():
            return token
    return None


def defer_at_submission(cache, key):
    # Called with the same submission and metadata locks as ordinary demand.
    arbiter = cache.coordinator
    step, layer, expert = arbiter._admitted
    if (layer, expert) != key:
        raise RuntimeError('The admitted expert changed before submission')
    return (arbiter.pending.head().key != (step, layer)
            or demand_tail(cache) is not None
            or perf_counter_ns() >= arbiter.events[step, layer]['gain_expiry_ns'])


submit_reserved = _derive(prefetch_two_copy.submit_reserved, ((
    'or deadline_passed(self,ticket.key)):',
    'or deadline_passed(self,ticket.key) or defer_at_submission(self,ticket.key)):',
),), defer_at_submission=defer_at_submission)


class LayerGain:
    def __init__(self, calibration):
        self.calibration = calibration
        self.native_ready = {}
        self.counts = Counter()

    def prepare(self, arbiter, target, states):
        row = target.record
        step, layer = target.key
        ranked = row['prefetch_ids']
        probabilities = {
            expert: self.calibration.probability(layer, rank, score)
            for rank, (expert, score) in enumerate(zip(ranked, row['prefetch_scores'], strict=True), 1)
            if states[expert] == 'missing'
        }
        row['gain_probabilities'] = probabilities
        # Python's stable sort preserves the predictor order on probability ties.
        target.experts = tuple(sorted(probabilities, key=probabilities.get, reverse=True))
        samples = []
        for past in range(max(0, step - 3), step):
            key = past, layer
            cutoff, previous = self.native_ready.get(key), arbiter.events.get(key)
            if cutoff is not None and previous and previous['ranked_prediction_ids']:
                samples.append(cutoff - previous['cpu_ready_ns'])
        window = median(samples) if samples else self.calibration.window_ns(layer)
        row['gain_deadline_ns'] = row['cpu_ready_ns'] + window
        self.counts['recent_windows' if samples else 'cold_windows'] += 1

    def process(self, arbiter):
        while True:
            with arbiter.condition:
                if arbiter.stopping:
                    return
                if not arbiter.pending:
                    arbiter.condition.wait()
                    continue
                arbiter.pending.retire_completed()
                if not arbiter.pending:
                    continue
                target = arbiter.pending.head()
                if target.key in arbiter.closed_gates:
                    batch._expire(arbiter, target)
                    continue

            token = arbiter.inflight
            if token is not None:
                if not token.query():
                    arbiter._wait_copy_completion(token)
                arbiter.inflight = None
                continue
            tail = demand_tail(arbiter.cache)
            if tail is not None:
                self.counts['demand_completion_waits'] += 1
                arbiter._wait_copy_completion(tail)
                continue

            row = target.record
            if not target.inspected:
                now = perf_counter_ns()
                states = batch._inspect(arbiter.cache, target)
                with arbiter.condition:
                    row.update(owner_ingest_ns=now, states_at_owner_ingest=states)
                    if target.key in arbiter.closed_gates:
                        batch._expire(arbiter, target)
                        continue
                    row['actions'].update((e, 'merged_'+s) for e, s in states.items() if s != 'missing')
                    self.prepare(arbiter, target, states)
                    target.inspected = True
                    arbiter.pending.retire_completed()
                continue

            with arbiter.condition:
                if arbiter.stopping or arbiter.pending.head() is not target:
                    continue
                if target.key in arbiter.closed_gates:
                    batch._expire(arbiter, target)
                    continue
                expert = target.experts[target.cursor]
                probability = row['gain_probabilities'][expert]
                now = perf_counter_ns()
                if gain_ns(probability, row['gain_deadline_ns'] - now) <= 0:
                    suffix = target.experts[target.cursor:]
                    row['actions'].update(dict.fromkeys(suffix, 'nonpositive_gain'))
                    self.counts['skipped_by_gain'] += len(suffix)
                    target.cursor = len(target.experts)
                    arbiter.pending.retire_completed()
                    continue
                # Recheck the same inequality after reserving a physical slot.
                row['gain_expiry_ns'] = row['gain_deadline_ns'] - (1 - probability) * COPY_NS
                arbiter._admitted = (*target.key, expert)
                row.setdefault('admitted_ns', {})[expert] = now
                arbiter._count(row, batch.COUNTERS[2])

            key = target.key[1], expert
            started = arbiter.cache.prefetch(key, protected=target.protected)
            submission = arbiter.cache.last_prefetch_submission if started else None
            state = None if started else arbiter.cache.resident(key)
            with arbiter.condition:
                arbiter._admitted = None
                if started:
                    if submission is None or submission[0] != key:
                        raise RuntimeError('The H2D submission changed identity')
                    _, generation, token = submission
                    row['actions'][expert] = 'started'
                    row['new_prefetch_copies_started'] += 1
                    row.setdefault('started_generations', {})[expert] = generation
                    arbiter.inflight = token
                    arbiter.max_prefetch_inflight = 1
                    if generation is not None:
                        arbiter.origins[key, generation] = (*target.key, 0)
                elif target.key in arbiter.closed_gates:
                    batch._expire(arbiter, target)
                    continue
                elif state != 'missing':
                    row['actions'][expert] = 'merged_'+state
                else:
                    arbiter._count(row, batch.COUNTERS[1])
                    self.counts['admission_retries'] += 1
                    if not arbiter.stopping and arbiter.pending.head() is target:
                        arbiter.condition.wait(arbiter.RETRY_SECONDS)
                    continue
                target.cursor += 1
                arbiter.pending.retire_completed()


def measure_case(ctx, components, record, metadata, *, buffers, predictor, smoke):
    from .shifted_compact_history import retained_digest
    from . import single_layer_gain_wide as wide
    from .single_layer_gain_calibration import load

    model = LayerGain(load())
    observe = NativeIds.observe

    def observe_ready(reader, layer, tensor, cpu_ids):
        observe(reader, layer, tensor, cpu_ids)
        if reader.observer.phase == 'decode':
            model.native_ready[(len(reader.rows) - 1) // 26, layer] = perf_counter_ns()

    scheduler = _derive(batch._run, (), _process=model.process)
    with (patch.object(NativeIds, 'observe', observe_ready),
          patch.object(cost.score.scheduler, 'run_scheduler', scheduler),
          patch.object(prefetch_two_copy, 'submit_reserved', submit_reserved), wide.installed()):
        result = handoff.prior.measure_delivery('readback_handoff', ctx, components, record, metadata,
                    maximum=9 if smoke else 65, buffers=buffers, predictor=predictor, smoke=smoke)
    item = wide.summarize(record, result, handoff.DEFAULT_PREFETCH)
    if len(model.native_ready) != item['decode_steps'] * 26:
        raise ValueError('A native readback was missed')
    selected = result['native_actual_ids']
    starts, hits = Counter(), Counter()
    recall_hits = recall_total = 0
    for event in result['gate_events']:
        true_ids = set(selected[event['step']][event['target'] - 1])
        if event['step'] > 0:
            recall_hits += len(true_ids.intersection(event['prefetch_ids']))
            recall_total += len(true_ids)
        for expert in event.get('started_generations', ()):
            rank = event['prefetch_ids'].index(expert) + 1
            starts[rank] += 1
            hits[rank] += int(expert in true_ids)
    if sum(starts.values()) != item['decode_prefetch_copies']:
        raise ValueError('Scheduled starts differ from physical copies')
    item.update(method='gain', delivery=result['queue'], fine_rows=predictor.state.size,
                retained_history_sha256=retained_digest(predictor.state),
                scheduling=dict(model.counts, starts_by_rank=dict(starts), hits_by_rank=dict(hits),
                                top8_hits=recall_hits, top8_actual=recall_total),
                demand_copy_sha256=digest([(r['step'], r['layer'], r['expert'])
                    for r in result['transfers'] if r['kind'] == 'demand' and r['phase'] == 'decode']))
    return item
