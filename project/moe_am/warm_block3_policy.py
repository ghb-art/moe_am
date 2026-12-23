"""Predict disjoint groups of three layers on the warm DeepSeek path."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

from paper80_v2 import batch, resident

from . import warm_lookahead_policy as rolling


ANCHORS = tuple(range(2, 27, 3))
CAPS = rolling.CAPS


def horizon(target):
    return (target - 2) % 3 + 1


def history_keys(request, target):
    """Keep the real fine-history input, without querying or touching LRU."""
    request.guard()
    needed = (('a', target - 1), ('e', 0) if target == 1 else ('m', target - 2))
    if (request.step is None or target != len(request.predicted) + 1
            or any(key not in request.current for key in needed)):
        raise ValueError('A history-only input is unavailable or out of sequence')
    a, m = (request.current[k] for k in needed)
    features = request.predictor.native.match(target, a, m, 0)
    keys = features.keys.numpy()
    if tuple(keys.shape) != (2, request.state.experts):
        raise ValueError('Invalid real-history key geometry')
    offset = target - 1
    request.ka[offset], request.km[offset] = keys
    request.valid[offset] = tuple(bool(x) for x in features.valid)
    request.zero[offset] = tuple(bool(x) for x in features.zero)
    # Request26 uses this set as the cursor for legal reveals and Token commit.
    request.predicted.add(target)


class BlockPreviews(rolling.Previews):
    # Reuse the tested BF16 composition and preserve the real scores for the
    # ordinary typed CPU sink. The sink receives each target exactly once.
    after = resident._derive(rolling.Previews.after, (
        ('        ranked = ()', '        ranked, native_ids, probabilities = (), [], []'),
        ('                    ranked = tuple(scheduling_order(ids.tolist(), scores.tolist()))',
         '                    native_ids, probabilities = ids.tolist(), scores.tolist()\n'
         '                    ranked = scheduling_order(native_ids, probabilities)'),
        ('ranked_ids=ranked, ready_ns=ready, core_ns=ready - started)',
         'ranked_ids=ranked, predicted_ids=native_ids, prediction_scores=probabilities,\n'
         '                         ready_ns=ready, core_ns=ready - started)'),
    ))

    def matched(self, layer_index, request_id, step, cutoff, winner):
        if layer_index + 1 not in ANCHORS:
            raise ValueError('A non-anchor attempted a history lookup')
        super().matched(layer_index, request_id, step, cutoff, winner)

    def verify(self, steps):
        expected = ((s, l, h) for s in range(steps) for l in range(2, 27)
                    if (h := horizon(l)) > 1)
        if self._pending is not None or any(
                (e['step'], e['target'], e['horizon']) != key
                for e, key in zip(self.events, expected, strict=True)):
            raise ValueError('Incorrect three-layer group coverage')


def _after(request, target, value):
    request.state._block3_session.after(request, target, value)


@lru_cache(maxsize=1)
def _actor_scope():
    from . import first_layer_prefetch_runtime as first

    loop = resident._derive(first.run_packets, (
        ('                    else:\n                        if (p.step, target) in self._seen:',
         '                    elif target not in ANCHORS:\n'
         '                        history_keys(self.predictor.inner, target)\n'
         '                        self._next_target += 1\n'
         '                    else:\n                        if (p.step, target) in self._seen:'),
        ("fallback_reason=value.get('fallback_reason')))",
         "fallback_reason=value.get('fallback_reason'), candidate_source=value.get('source'), "
         "candidate_publish_seq=value.get('publish_seq'), legal_publish_cutoff=value.get('legal_publish_cutoff'), "
         "score=value.get('score')))\n"
         "                        _after(self.predictor.inner, target, value)"),
    ), ANCHORS=ANCHORS, history_keys=history_keys, _after=_after)
    with patch.object(resident, '_packet_loop', return_value=loop):
        return resident._first_scope()


@contextmanager
def installed(ctx):
    """Apply within the existing bounded runtime for one drained request."""
    from . import paper1600_local as local

    state = ctx.cpu_history.state

    def publish(event):
        if event['ranked_ids']:
            ctx.sink(dict(request_id=event['request_id'], decode_step=event['step'],
                          target_layer=event['target'], schedule_ids=event['ranked_ids'],
                          prediction_scores=event['prediction_scores'],
                          schedule_score_source='same_native_unsorted_topk_values'), event['predicted_ids'])

    session = BlockPreviews(state, publish)
    original = state.match

    def match(li, qa, qm, *, request_id, group, step, cutoff):
        result = original(li, qa, qm, request_id=request_id, group=group, step=step, cutoff=cutoff)
        session.matched(li, request_id, step, cutoff, result)
        return result

    with patch.object(state, '_block3_session', session, create=True), patch.object(state, 'match', match), \
            patch.object(local, '_adapt_first_layer_scope', return_value=_actor_scope()):
        yield session


def _delivered(ctx, rows, steps):
    session = ctx.cpu_history.state._block3_session
    session.verify(steps)
    actual = [(row['step'], row['layer']) for row in rows]
    if actual != [(step, anchor) for step in range(steps) for anchor in ANCHORS]:
        raise ValueError('Actual retrieval count differs from one call per group')
    expected = len(actual) + sum(bool(e['ranked_ids']) for e in session.events)
    if ctx.sink.count != expected:
        raise ValueError('Missing, duplicate or unexpected block forecast delivery')
    return expected


def runner():
    from . import first_layer_prefetch_live as first, paper1600_live as live

    return resident._derive(first.run, (
        ('ctx.sink.release(expected_predictions=steps*26)',
         'ctx.sink.release(expected_predictions=_delivered(ctx, rows, steps))'),
        ("'decode_ms':(model_done-start_decode)/1e6", "'decode_ms':decode_ms(model_done,start_decode)"),
        ("'prefill_ms':(start_decode-observer.prefill_start_ns)/1e6",
         "'prefill_ms':prefill_ms(model_done,start_decode,observer.prefill_start_ns)"),
    ), _delivered=_delivered, decode_ms=live.decode_ms, prefill_ms=live.prefill_ms)


def submit():
    # The existing worker's heap orders by Token/layer. The same demand-priority
    # reservation, duplicate check, completion wait and Gate cutoff apply.
    return resident._derive(batch._submit, (
        ('    key = step, layer', '    key = step, layer\n    cap = CAPS[horizon(layer)]'),
        ('prefetch_top_k=6', 'prefetch_top_k=cap'),
        ("dict.fromkeys(order, 'late_prediction')", "dict.fromkeys(order[:cap], 'late_prediction')"),
        ('        self.pending.add(Batch(key, record))',
         '        candidate = Batch(key, record)\n'
         '        candidate.experts = order[:cap]\n'
         '        candidate.protected = candidate.protected[:cap]\n'
         '        self.pending.add(candidate)'),
    ), CAPS=CAPS, horizon=horizon)
