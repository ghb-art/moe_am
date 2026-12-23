"""Extend the warm WildChat actor with one additional target from its existing winner."""
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter_ns
from unittest.mock import patch


def _raw_pair(state, winner, layer):
    import torch

    m, a = state.values(winner, layer)
    return torch.from_numpy(m).view(torch.bfloat16), torch.from_numpy(a).view(torch.bfloat16)


def _finite(tensor):
    import torch

    return bool(torch.isfinite(tensor).all().item())


def _preview_route(request, layer, winner, first_value):
    from .wildchat_ready_cpu import scheduling_order

    if layer == 1:
        # Only the actual embedding and a0 have arrived. Preserve all BF16 additions.
        z0 = request.current['e', 0] + request.current['a', 0]
        m0, a1 = _raw_pair(request.state, winner, 1)
        z = (z0 + m0) + a1
        if not _finite(z):
            return [], [], [], 'nonfinite_resident_intermediate'
    else:
        z = first_value['state']

    target = layer + 1
    m, a = _raw_pair(request.state, winner, target)
    # Use the same borrowed native gamma-only route, without disturbing the
    # ordinary predictor's one-call assertion or its last_scores delivery slot.
    route = request.predictor.native.routes[target]
    try:
        _, ids, finite, probabilities = route.route(z, m, a, True)
    except ValueError as error:
        # This is the scored CPU route's explicit numerical guard. Dimension,
        # dtype, device and stale-slot failures must still fail the request.
        if str(error) != 'Nonfinite gamma-only router logits':
            raise
        return [], [], [], 'nonfinite_twoahead_logits'
    if not finite:
        return [], [], [], 'nonfinite_twoahead_composition'
    ids, probabilities = ids.tolist(), probabilities.tolist()
    return ids, probabilities, scheduling_order(ids, probabilities), None


class Previews:
    """Worker-owned state for a single request. Records hold no tensor or slot views."""

    def __init__(self, state, publish):
        self.state = state
        self.publish = publish
        self.events = []
        self._pending = None

    def matched(self, layer_index, request_id, step, cutoff, winner):
        layer = layer_index + 1
        if self._pending is not None:
            raise RuntimeError('Unconsumed one-layer match')
        if layer < 26:
            self._pending = (request_id, step, layer, cutoff, winner)

    def after(self, request, layer, first_value):
        if layer == 26:
            return
        start = perf_counter_ns()
        if self._pending is None or self.state is not request.state:
            raise RuntimeError('Missing one-layer match for auxiliary forecast')
        request_id, step, locked_layer, cutoff, winner = self._pending
        self._pending = None
        if ((request.id, request.step, layer, self.state.sequence) !=
                (request_id, step, locked_layer, cutoff)):
            raise RuntimeError('Stale one-layer match for auxiliary forecast')
        candidate = first_value['candidate']
        reason = first_value['fallback_reason']
        if reason is None and (candidate is None or candidate != winner['coordinate']):
            raise RuntimeError('One-layer winning coordinate has changed')
        ids, probabilities, ranked = [], [], []
        if reason is None:
            ids, probabilities, ranked, reason = _preview_route(request, layer, winner, first_value)
        ready = perf_counter_ns()
        event = dict(request_id=request_id, step=step, source_layer=layer-1, target=layer+1,
                     candidate=candidate, candidate_source=winner['source'] if candidate is not None else None,
                     candidate_generation=winner['generation'] if candidate is not None else None,
                     candidate_publish_seq=winner['publish_seq'] if candidate is not None else None,
                     legal_publish_cutoff=cutoff, fallback_reason=reason,
                     top6_ids=ids, prediction_scores=probabilities, ranked_ids=ranked,
                     started_ns=start, ready_ns=ready, core_ns=ready-start)
        self.events.append(event)
        self.publish(event)

    def verify(self, steps):
        if type(steps) is not int or not 0 <= steps <= 64 or self._pending is not None:
            raise RuntimeError('Incomplete auxiliary forecast stream')
        if len(self.events) != 25 * steps:
            raise RuntimeError('Wrong auxiliary forecast count')
        for index, event in enumerate(self.events):
            if (event['step'], event['target']) != (index // 25, 2 + index % 25):
                raise RuntimeError('Auxiliary forecast outside frozen order')
        return len(self.events)


def _after(request, layer, value):
    request.state._idle_twoahead_session.after(request, layer, value)


@lru_cache(maxsize=1)
def _actor_scope():
    from paper80_v2 import resident

    # Retain the current resident actor, its packet checks, D2H and commit.
    # Add the two notifications only after the existing result was delivered
    # and its CPU-ready time was recorded by that actor.
    original = resident._derive
    resident_line = 'self.resident_matches.append(resident_match(self.predictor.inner))'
    result_line = "score=value.get('score')))"

    def with_notifications(fn, changes, **bindings):
        if fn is resident.first.run_packets:
            changes = (*changes,
                       (resident_line, resident_line +
                        '\n                        _after(self.predictor.inner, 1, self.resident_matches[-1])'),
                       (result_line, result_line + '\n                        _after(self.predictor.inner, target, value)'))
            bindings['_after'] = _after
        return original(fn, changes, **bindings)

    with patch.object(resident, '_derive', with_notifications):
        return resident._first_scope()


@contextmanager
def installed(ctx, publish):
    """Enter outside followup.local_request, after the outer resident worker setup."""
    from . import paper1600_local as local

    state = ctx.cpu_history.state
    if hasattr(state, '_idle_twoahead_session'):
        raise RuntimeError('Nested auxiliary prediction on one history')
    session = Previews(state, publish)
    original_match = state.match

    def match(li, qa, qm, *, request_id, group, step, cutoff):
        result = original_match(li, qa, qm, request_id=request_id, group=group, step=step, cutoff=cutoff)
        session.matched(li, request_id, step, cutoff, result)
        return result

    scope = _actor_scope()
    with patch.object(state, '_idle_twoahead_session', session, create=True), \
            patch.object(state, 'match', match), \
            patch.object(local, '_adapt_first_layer_scope', lambda: scope):
        yield session
