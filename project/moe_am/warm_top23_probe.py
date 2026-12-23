"""Independent scored prefetch and model-stream wait diagnostics for Top-2/3."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from unittest.mock import patch

from .cache_followup_live import require
from .gap80_probe import RequestProbe
from .missing_wait80_probe import MIN_WAIT_MS, capture as capture_wait


WAIT_COLUMNS = (
    'decode_step', 'layer', 'expert_id', 'exposed_wait_ms', 'model_wait_bracket_ms',
    'in_prediction_top6', 'in_prediction_and_before_gate_start',
    'consumed_prefetch_for_target', 'latest_copy_kind', 'model_expert_dependency',
)
_COUNT_FIELDS = (
    'forecast_events', 'eligible_experts', 'inspected_events', 'uninspected_events',
    'eligible_ready', 'eligible_inflight', 'eligible_missing', 'eligible_unknown',
    'eligible_target_hits', 'eligible_missing_target_hits', 'all_eligible_ready_events',
    'zero_eligible_missing_events', 'zero_copy_events', 'zero_copy_with_native_demand_events',
    'all_eligible_ready_with_native_demand_events', 'eligible_prediction_late_events',
    'eligible_deadline_before_start', 'prefetch_copies', 'prefetch_target_hits',
    'prefetch_target_misses', 'prefetch_consumed_for_target',
    'prefetch_hit_done_before_native_ids', 'prefetch_hit_done_after_native_ids',
    'prefetch_hit_completion_uncertain', 'demand_copies', 'exposed_wait_events',
    'demand_origin_wait_events', 'prefetch_origin_wait_events',
)
_TIME_FIELDS = (
    'prefetch_copy_ms', 'demand_copy_ms', 'exposed_wait_ms', 'demand_origin_wait_ms',
    'prefetch_origin_wait_ms',
)
_RANK_FIELDS = (
    'eligible_experts', 'eligible_ready', 'eligible_inflight', 'eligible_missing',
    'eligible_unknown', 'eligible_target_hits', 'eligible_missing_target_hits',
    'eligible_deadline_before_start', 'prefetch_copies', 'prefetch_target_hits',
    'prefetch_target_misses', 'prefetch_consumed_for_target', 'prefetch_hit_done_before_native_ids',
    'prefetch_hit_done_after_native_ids', 'prefetch_hit_completion_uncertain',
)


def _metrics():
    return dict.fromkeys(_COUNT_FIELDS, 0) | dict.fromkeys(_TIME_FIELDS, 0.)


def _add(parts, field, value=1):
    for part in parts:
        part[field] += value


def _completion(copy, native_ids_ns):
    low, high = copy['end_lo_ns'], copy['end_hi_ns']
    if high is not None and high <= native_ids_ns:
        return 'before_native_ids'
    if low is not None and low > native_ids_ns:
        return 'after_native_ids'
    return 'completion_uncertain'


def _summarize(trace, gate_events, scores, wait_rows, k):
    summary = _metrics()
    rank = {str(i): dict.fromkeys(_RANK_FIELDS, 0) for i in range(1, k + 1)}
    layers = {str(i): _metrics() for i in range(1, 27)}
    forecasts = {(row['step'], row['layer']): row for row in trace['forecasts']}
    actual = {(row['step'], row['target']): row for row in gate_events}
    require(forecasts.keys() == actual.keys() == scores.keys(), 'Scored forecast coverage differs')

    prefetch_targets = set()
    demand_targets = set()
    prefetch_copies = set()
    consumed = {tuple(row[:3]) for row in wait_rows if row[7]}
    for copy in trace['copies']:
        require(copy['layer'] != 1, 'Fully resident routed layer issued expert H2D')
        if copy['phase'] != 'decode':
            continue
        parts = summary, layers[str(copy['layer'])]
        if copy['kind'] == 'demand':
            demand_targets.add((copy['step'], copy['layer']))
            _add(parts, 'demand_copies')
            _add(parts, 'demand_copy_ms', copy['gpu_ms'])
            continue
        require(copy['kind'] == 'prefetch', 'Unknown expert copy kind')
        key = copy['origin_step'], copy['origin_layer']
        expert = copy['expert']
        forecast = forecasts[key]
        raw_rank = forecast['ranked_ids'].index(expert) + 1
        require(1 <= raw_rank <= k, 'Copy exceeds the permitted raw score rank')
        require((*key, expert) not in prefetch_copies, 'An expert was prefetched twice for one target')
        require(forecast['actions'].get(expert, forecast['actions'].get(str(expert))) == 'started',
                'Physical prefetch lacks its matching launch record')
        prefetch_copies.add((*key, expert))
        prefetch_targets.add(key)
        hit = expert in forecast['native_ids']
        used = (*key, expert) in consumed
        require(not used or hit, 'A consumed prefetch was not selected by the native gate')
        completion = _completion(copy, forecast['native_ids_ns'])
        copy.update(original_rank=raw_rank, score=scores[key][expert], target_hit=hit,
                    completion_at_native_ids=completion, consumed_for_target=used)
        rank_parts = (*parts, rank[str(raw_rank)])
        _add(rank_parts, 'prefetch_copies')
        _add(rank_parts, 'prefetch_target_hits' if hit else 'prefetch_target_misses')
        _add(rank_parts, 'prefetch_consumed_for_target', int(used))
        if hit:
            _add(rank_parts, 'prefetch_hit_done_'+completion if completion.startswith(('before', 'after'))
                 else 'prefetch_hit_completion_uncertain')
        _add(parts, 'prefetch_copy_ms', copy['gpu_ms'])

    require(consumed <= prefetch_copies, 'A consumed target prefetch is missing from the copy ledger')
    for key, forecast in forecasts.items():
        result = actual[key]
        ranked = forecast['ranked_ids']
        require(actual[key]['prefetch_top_k'] == k and len(ranked) == 6
                and set(ranked) == set(scores[key]), 'Expected unchanged full forecast and explicit rank cap')
        require(ranked == sorted(ranked, key=lambda exp: (-scores[key][exp], exp)), 'Score order changed')
        state = forecast['states_at_owner_ingest']
        eligible = ranked[:k]
        forecast['ranked_scores'] = [scores[key][expert] for expert in ranked]
        forecast['eligible_ids'] = eligible
        forecast['eligible_states'] = [state.get(expert, state.get(str(expert), 'unknown'))
                                       for expert in eligible]
        parts = summary, layers[str(key[1])]
        _add(parts, 'forecast_events')
        _add(parts, 'zero_copy_events', int(key not in prefetch_targets))
        _add(parts, 'zero_copy_with_native_demand_events', int(key not in prefetch_targets and key in demand_targets))
        if state:
            _add(parts, 'inspected_events')
            require(set(forecast['eligible_states']) <= {'ready', 'inflight', 'missing'}, 'Incomplete cache snapshot')
            if all(status == 'ready' for status in forecast['eligible_states']):
                _add(parts, 'all_eligible_ready_events')
                _add(parts, 'all_eligible_ready_with_native_demand_events', int(key in demand_targets))
            if all(status != 'missing' for status in forecast['eligible_states']):
                _add(parts, 'zero_eligible_missing_events')
        else:
            _add(parts, 'uninspected_events')
        _add(parts, 'eligible_prediction_late_events', int(result['deadline_passed']))
        for i, (expert, status) in enumerate(zip(eligible, forecast['eligible_states'], strict=True), start=1):
            rank_parts = (*parts, rank[str(i)])
            _add(rank_parts, 'eligible_experts')
            _add(rank_parts, 'eligible_'+status)
            hit = expert in forecast['native_ids']
            _add(rank_parts, 'eligible_target_hits', int(hit))
            _add(rank_parts, 'eligible_missing_target_hits', int(hit and status == 'missing'))
            action = forecast['actions'].get(expert, forecast['actions'].get(str(expert)))
            _add(rank_parts, 'eligible_deadline_before_start', int(action in ('deadline_before_start', 'late_prediction')))

    for _, layer, _, wait, _, _, _, _, origin, _ in wait_rows:
        if wait <= MIN_WAIT_MS:
            continue
        parts = summary, layers[str(layer)]
        _add(parts, 'exposed_wait_events')
        _add(parts, 'exposed_wait_ms', wait)
        require(origin in ('demand', 'prefetch'), 'Exposed expert wait without a physical copy origin')
        _add(parts, origin+'_origin_wait_events')
        _add(parts, origin+'_origin_wait_ms', wait)
    return dict(summary, rank=rank, layer=layers)


@dataclass
class _Probe:
    k: int
    scores: dict
    wait: object
    timing: RequestProbe

    def resolve(self, result):
        trace = self.timing.resolve(result)
        waits = self.wait.resolve(result)
        summary = _summarize(trace, result['gate_events'], self.scores, waits, self.k)
        return dict(trace, prefetch_rank_cap=self.k, summary=summary,
                    wait_columns=WAIT_COLUMNS, wait_rows=waits)


@contextmanager
def capture(ctx, request_id, labels, *, k):
    """Capture one request; call resolve after the model drains and this scope exits."""
    from .paper1600_local import ScoredPredictor26

    require(k in (2, 3), 'Only Top-2/3 are under test')
    if hasattr(labels, 'tolist'):
        labels = labels.tolist()
    scores = {}
    original = ScoredPredictor26.predict

    def scored(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
        row = original(self, target, z, query_a, query_m, request_id=request_id, group=group,
                       step=step, cutoff=cutoff)
        key = step, target
        if target >= 2:
            require(key not in scores, 'Duplicate predictor score row')
            probs = dict(zip(row['ids'], row['prediction_scores'], strict=True))
            require(len(probs) == 6 and all(isfinite(p) and 0 <= p <= 1 for p in probs.values()),
                    'Invalid scored prediction')
            scores[key] = probs
        return row

    timing = RequestProbe(ctx, request_id)
    with (patch.object(ScoredPredictor26, 'predict', scored),
          capture_wait(ctx, request_id, labels, arm='B') as wait,
          timing.installed()):
        yield _Probe(k, scores, wait, timing)
