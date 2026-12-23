"""Serial Graph CPU-ID delivery using one explicitly bounded pinned slot.

This independent experiment preserves the synchronous model-stream boundary.
The slot is never reused while a transfer may be outstanding.  No thread or
queued result is introduced, and the frozen Graph implementation is unchanged.
Rejected preconditions do not enqueue work and do not mutate slot state;
every error after a transfer is initiated permanently poisons the slot.
"""
from __future__ import annotations

import threading

from .local_single_graph import GraphPrediction, SingleLayerGraph


class SharedPinnedIds:
    def __init__(self, torch_module, stream, event_factory=None):
        self.torch, self.stream = torch_module, stream
        self.owner = threading.get_ident()
        if self.torch.cuda.current_stream(device=stream.device) != stream:
            raise ValueError('Pinned ID owner must be the active model stream')
        self.slot = self.torch.empty((6,), dtype=self.torch.int64, device='cpu', pin_memory=True)
        if not self.slot.is_pinned():
            raise RuntimeError('Pinned ID allocation is not pinned')
        self.event = (event_factory or (lambda: self.torch.cuda.Event(enable_timing=False)))()
        self.closed = self.poisoned = self.inflight = False
        self.delivered = 0
        self.drain_failed = False

    def _check_owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Pinned ID slot accessed by a different thread')
        if self.torch.cuda.current_stream(device=self.stream.device) != self.stream:
            raise RuntimeError('Pinned ID slot accessed from a different stream')

    def deliver(self, ids):
        self._check_owner()
        if self.closed or self.poisoned or self.inflight:
            raise RuntimeError('Pinned ID slot is closed, poisoned or already in use')
        if (getattr(ids, 'dtype', None) != self.torch.int64 or
                tuple(getattr(ids, 'shape', ())) != (6,) or
                getattr(ids, 'device', None) != self.stream.device):
            raise ValueError('Expected six native int64 IDs on the model CUDA device')
        self.inflight = True
        try:
            with self.torch.cuda.stream(self.stream):
                self.slot.copy_(ids, non_blocking=True)
                self.event.record(self.stream)
            self.event.synchronize()
            result = self.slot.tolist()
            if (len(result) != 6 or len(set(result)) != 6 or
                    any(type(x) is not int or x < 0 or x >= 64 for x in result)):
                raise RuntimeError('Pinned CPU-ready Top6 invalid')
            self.delivered += 1
            self.inflight = False
            return result
        except BaseException as original:
            # A copy may have been enqueued even if record() or synchronize()
            # raised. Drain before any possible retirement, never reuse a slot
            # after any error; preserve the original exception and its type.
            self.poisoned = True
            try:
                self.stream.synchronize()
                self.inflight = False
            except BaseException as drain:
                self.drain_failed = True
                original.add_note('Pinned transfer stream failed to drain: ' + repr(drain))
                raise original from drain
            raise

    def close(self):
        self._check_owner()
        if self.inflight or self.drain_failed:
            raise RuntimeError('Cannot retire an undrained pinned ID slot')
        self.closed = True


class PinnedSerialLayerGraph(SingleLayerGraph):
    def __init__(self, *args, delivery, **kwargs):
        super().__init__(*args, **kwargs)
        self.delivery = delivery

    def first(self, z, *, producer_ready):
        def run():
            if self.graph is None:
                raise ValueError('Graph has not been captured')
            self.schedule.predict()
            if (producer_ready is None or z.device != self.index.device or
                    z.dtype != self.torch.bfloat16 or z.numel() != 2048):
                raise ValueError('E0 state requires readiness and one CUDA BF16 vector')
            self.stream.wait_event(producer_ready)
            z.record_stream(self.stream)
            with self.torch.cuda.stream(self.stream):
                zv = z.detach().reshape(-1)
                self.a.copy_(self.current[('a', self.layer-1)])
                self.m.copy_(self.current[('ffn', self.layer-2)])
                self.z.copy_(zv)
                self.graph.replay()
                ids = self.delivery.deliver(self.out['ids'])
            if len(ids) != 6 or len(set(ids)) != 6 or any(x < 0 or x >= 64 for x in ids):
                raise RuntimeError('Graph CPU-ready Top6 invalid')
            return GraphPrediction(ids, self.out['state'], self.out['area'], self.out['index'],
                self.out['reason'], self.out['score'],
                self.allowed_count + max(0, self.schedule.completed-1), self.out['valid_candidates'],
                self.out['query_keys'], self.out['query_valid'], self.out['query_zero'])
        return self._checked(run)
