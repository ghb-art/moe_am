"""Causal packet adapter for the new, single-search lookahead experiment.

Prepare ``cpu_direct_lookahead.make_history`` once, outside request timing.
This module only adapts the existing source0 producer/actor/sink protocol. It
does not rebuild keys, load a model, allocate GPU storage or launch a worker.
The history passed here has a NEW prediction definition at distance2/3: one
historical row supplies the complete ordered branch path. Its CPU reference
must therefore be measured separately, never borrowed from rolling lookahead.
"""
from contextlib import contextmanager

from .cpu_direct_lookahead import source_for, targets_at_source


def decorate(value, *, source, lead):
    """Describe one actual search, without inventing intermediate searches."""
    target = value['target_layer']
    if (target not in targets_at_source(source, lead)
            or value['source_layer'] != source or value['distance'] != target-source
            or value['max_lead'] != lead or value['matching_calls'] != 1):
        raise ValueError('Direct result crossed its source or single-search definition')
    value.update(hop_records=(dict(layer=target, candidate=value['candidate'],
        fallback_reason=value['fallback_reason'], raw_candidates=value['raw_candidates'],
        valid_candidates=value['valid_candidates'], score=value['score'], matched=True),),
        intermediate_candidate=None, intermediate_fallback_reason=None, failed_hop=None)
    return value


class PacketRequest:
    """Translate source packets1..26 to physical sources0..25 exactly once."""
    def __init__(self, inner, lead, owner=None):
        source_for(2, lead)
        if lead == 1:
            raise ValueError('Direct packet adapter is for source0 lookahead2/3 only')
        self.inner, self.lead, self.owner = inner, lead, owner
        self.next_packet = None
        self._open = self._broken = self._retired = False

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def begin_token(self, step):
        if self.next_packet is not None or self._broken or self._retired:
            raise RuntimeError('Previous direct packet token did not drain')
        self.inner.begin_token(step)
        self.next_packet = 1

    def reveal(self, branch, layer, value):
        return self.inner.reveal(branch, layer, value)

    def advance(self, packet, z):
        if (type(packet) is not int or packet != self.next_packet
                or not 1 <= packet <= 26 or self._open or self._broken or self._retired):
            raise ValueError('Missing, duplicated or out-of-order direct source packet')
        source = packet-1
        expected = targets_at_source(source, self.lead)
        self.next_packet += 1
        self._open = True
        complete = False
        iterator = iter(self.inner.advance(source, z))
        try:
            count = 0
            for value in iterator:
                if count >= len(expected) or value['target_layer'] != expected[count]:
                    raise ValueError('Direct source delivered an unexpected target sequence')
                yield decorate(value, source=source, lead=self.lead)
                count += 1
            if count != len(expected):
                raise ValueError('Direct source did not deliver all of its targets')
            complete = True
        finally:
            self._open = False
            if not complete:
                self._broken = True
                close = getattr(iterator, 'close', None)
                if close is not None:
                    close()

    def finish_token(self):
        if self._open or self._broken or self._retired or self.next_packet != 27:
            raise ValueError('Cannot publish an incomplete direct source token')
        result = self.inner.finish_token()
        self.next_packet = None
        return result

    def end_request(self):
        if self._retired:
            raise RuntimeError('Direct packet request was already retired')
        # The existing actor must have drained before this method is called.
        result = self.inner.end_request()
        self._retired = True
        if self.owner is not None:
            self.owner.retired += 1
        return result


class PacketHistory:
    """Small shared view over the one prepared history; no second bank."""
    def __init__(self, direct):
        self.direct, self.requests, self.retired = direct, 0, 0

    def __getattr__(self, name):
        return getattr(self.direct, name)

    def for_request(self, record, *, audit=False):
        result = PacketRequest(self.direct.for_request(record, audit=audit), self.direct.lead, self)
        self.requests += 1
        return result


@contextmanager
def installed(ctx, history):
    """Reuse original producer, incremental real residual, FIFO, and sink.

    Enter in place of ``prefetch_multihop_live.installed``, after the existing
    source0/direct-input scopes. The caller owns prebuilt target-specific keys
    and native CPU composer. Only use this history during this worker segment;
    changing the key plan requires a drained, separately measured preparation.
    """
    from .prefetch_multihop_live import installed as original
    base, lead = ctx.cpu_history, history.lead
    if (lead not in (2, 3) or history.base is not base
            or getattr(base, '_direct_key_lead', None) != lead
            or getattr(base, '_direct_active_requests', 0)):
        raise ValueError('Expected one prepared, inactive direct target-key bank')
    result = dict(mechanism='same_row_direct_path', lead=lead, predictions_per_token=25,
        matcher_calls_per_prediction=1, intermediate_gate_calls=0,
        new_GPU_history_storage_bytes=0)
    with original(ctx, lead):
        previous = ctx.cpu_history
        wrapped = PacketHistory(history)
        ctx.cpu_history = wrapped
        error = None
        try:
            yield result
        except BaseException as caught:
            error = caught
            raise
        finally:
            ctx.cpu_history = previous
            drained = (wrapped.requests == wrapped.retired
                       and getattr(base, '_direct_active_requests', 0) == 0)
            result.update(requests=wrapped.requests, retired=wrapped.retired, drained=drained)
            if not drained:
                message = 'Direct history still owns an undrained request; discard this worker'
                if error is not None:
                    error.add_note(message)
                else:
                    raise RuntimeError(message)
