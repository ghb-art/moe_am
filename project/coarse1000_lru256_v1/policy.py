"""History-policy adapters; the frozen predictor and source traces stay intact.

The two arms share one read-only coarse bank. Each arm owns independent fine
slots, starts empty at the beginning of the request stream, and retains them
between requests. LRU refreshes a fine record whenever a layer matcher selects
it, following the existing ReplacementFineState definition.
"""
from __future__ import annotations

from time import perf_counter_ns


ARMS = ('fifo64', 'lru256')
GEOMETRY = {'fifo64': ('fifo', 64), 'lru256': ('lru', 256)}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def make_state(arrays, coordinates, arm, *, bindings=None):
    """Borrow the same immutable coarse arrays, allocate only this arm's slots."""
    from moe_am import coarse1000_layer1_eval as core
    from moe_am.fine_replacement_policy import make_fine_state

    _need(arm in GEOMETRY, 'Expected fifo64 or lru256')
    policy, capacity = GEOMETRY[arm]
    return make_fine_state(arrays, coordinates, policy=policy, capacity=capacity,
        target_layers=core.TARGETS, value_layers=core.INTERNAL_VALUES,
        bindings=dict(bindings or {}))


def accuracy_request(state, predictor, row, trace, supplement, *,
                     source_schema='wildchat_validation', guard=lambda: None):
    """Run the audited original causal loop and retain events/commit outcomes."""
    from moe_am import coarse1000_layer1_eval as core

    result = core.replay_request(state, predictor, row, trace, supplement,
                                source_schema=source_schema, guard=guard)
    layer, span = core.summarize_request(row, result['events'])
    return dict(result, by_layer=layer, by_span=span)


def _quiet_inputs(state, row, trace, supplement, schema):
    """Check static tensor geometry before the replay clock; no hash or scans."""
    import torch

    _need(schema in ('wildchat_validation', 'oneahead'), 'Unknown trace schema')
    h = state.hidden
    a, m = trace['a'], trace['ffn']
    count = int(a.shape[0])
    _need(0 <= count <= 64 and row.get('n_decode', count) == count,
          'Decode length differs from the original request')
    shapes = {'a': (count, 26, h), 'ffn': (count, 26, h)}
    if schema == 'wildchat_validation':
        shapes['dense_m0'] = (count, h)
    for name, shape in shapes.items():
        value = trace[name]
        _need(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
              and value.dtype == torch.bfloat16 and tuple(value.shape) == shape,
              'Invalid CPU BF16 trace field: ' + name)
    for name in ('embedding', 'attention_a0'):
        value = supplement[name]
        _need(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
              and value.dtype == torch.bfloat16 and tuple(value.shape) == (count, h),
              'Invalid revealed CPU BF16 field: ' + name)
    return count, a, m


def quiet_replay(state, predictor, row, trace, supplement, *,
                 source_schema='wildchat_validation', collect_timing=True,
                 capture_events=False, capture_states=False):
    """Replay only legal reveals, prediction, and real-token history maintenance.

    Inputs must already have passed accuracy_request or equivalent source,
    residual, and routing verification. Unlike the audit loop this function
    does not hash arrays, compare every residual with a saved one, compute
    quality metrics, or format per-event dictionaries during formal timing.
    Request26 still enforces causal reveals, exactly-once targets and commits,
    first-layer BF16 z0, and the predictor's native finite/fallback semantics.

    Prediction time starts after required real branches are available and
    ends when Request26.first has returned CPU expert IDs. Token wall time is
    measured independently, includes reveals and the one completed-token
    commit, and must not be reconstructed by summing nested measurements.
    Request wall time also includes construction and closure of Request26.
    Set capture_events only for a separate equivalence run, not main timing.
    """
    import torch
    from moe_am import coarse1000_layer1_eval as core

    _need(not capture_states or capture_events, 'State capture needs event capture')
    count, a, m = _quiet_inputs(state, row, trace, supplement, source_schema)
    prediction_times = [None] * (count * 26) if collect_timing else None
    token_times = [None] * count if collect_timing else None
    events = [None] * (count * 26) if capture_events else None
    dense = trace['dense_m0'] if source_schema == 'wildchat_validation' else m[:, 0]

    def physical_m(step, layer):
        return dense[step] if layer == 0 else (
            m[step, layer - 1] if source_schema == 'wildchat_validation' else m[step, layer])

    clock = perf_counter_ns
    request_start = clock()
    request = core.Request26(state, predictor, row)
    setup_end = clock()
    try:
        with torch.inference_mode():
            for step in range(count):
                token_start = clock() if collect_timing else 0
                request.begin_token(step)
                e = supplement['embedding'][step]
                a0 = supplement['attention_a0'][step]
                request.reveal('e', 0, e)
                request.reveal('a', 0, a0)
                z = e + a0
                for target in core.TARGETS:
                    if target >= 2:
                        real_m = physical_m(step, target - 2)
                        real_a = a[step, target - 2]
                        z = (z + real_m) + real_a
                        request.reveal('m', target - 2, real_m)
                        request.reveal('a', target - 1, real_a)
                    start = clock() if collect_timing else 0
                    value = request.first(target, z)
                    end = clock() if collect_timing else 0
                    index = step * 26 + target - 1
                    if collect_timing:
                        prediction_times[index] = (step, target, end - start)
                    if capture_events:
                        event = {'request_id': row['id'], 'decode_step': step,
                                 'target_layer': target, 'ids': list(value['ids']),
                                 'candidate': value.get('candidate'),
                                 'candidate_source': value.get('source'),
                                 'score': value.get('score'),
                                 'fallback_reason': value.get('fallback_reason'),
                                 'candidate_publish_seq': value.get('publish_seq'),
                                 'legal_publish_cutoff': state.sequence}
                        if capture_states:
                            event['state'] = value['state'].clone()
                        events[index] = event
                request.reveal('m', 25, physical_m(step, 25))
                request.reveal('a', 26, a[step, 25])
                commit_start = clock() if collect_timing else 0
                request.finish_token()
                token_end = clock() if collect_timing else 0
                if collect_timing:
                    token_times[step] = (step, token_end - token_start,
                                        token_end - commit_start)
        request.end_request()
        request_end = clock()
    except BaseException:
        # No attempt to resume a partly committed Token in a live state.
        # The request owner must discard/rebuild this arm after any failure.
        raise
    return {'passed': True, 'request_id': row['id'], 'decode_steps': count,
            'events': events, 'prediction_ns': prediction_times,
            'token_ns': token_times, 'request_wall_ns': request_end - request_start,
            'request_setup_ns': setup_end - request_start,
            'timing_endpoint': 'CPU expert IDs available',
            'contains_diagnostic_capture': bool(capture_events),
            'empty': count == 0}
