"""Descriptor-driven owner-thread arbitration for explicitly supported architectures.

The prediction worker may only publish immutable CPU IDs.  The model/cache
owner drains those messages and is the sole thread allowed to touch the cache.
This module does not launch a model, access CUDA, or assume a transfer exists.
"""
from __future__ import annotations

from .architecture_contracts import ArchitectureDescriptor

from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
import threading
import time


@dataclass(frozen=True)
class PredictionMessage:
    request_id: str
    step: int
    target: int
    experts: tuple[int, ...]
    cpu_ready_ns: int


def actual_batch_ready(cache, protected):
    """Speculation must not get ahead of unsatisfied actual Gate demand."""
    return all(PrefetchArbiter._resident(cache, key) == 'ready' for key in protected)


class PrefetchArbiter:
    """Bounded FIFO prefetch intents with an explicit native-Gate deadline."""

    def __init__(self, request_id, cache, descriptor, *, max_steps, targets=None):
        if not isinstance(descriptor, ArchitectureDescriptor):
            raise TypeError('An inspected architecture descriptor is required')
        self.layer_specs = {layer.layer_id: layer for layer in descriptor.moe_layers}
        targets = tuple(self.layer_specs) if targets is None else tuple(targets)
        if (not isinstance(request_id, str) or not request_id or type(max_steps) is not int
                or max_steps < 1 or not targets or len(set(targets)) != len(targets)
                or any(type(x) is not int or x not in self.layer_specs for x in targets)):
            raise ValueError('Invalid architecture-specific prefetch geometry')
        if not callable(getattr(cache, 'prefetch', None)) or not hasattr(cache, '_by_key'):
            raise TypeError('A reviewed owner-thread cache is required')
        self.request_id, self.cache = request_id, cache
        self.max_steps, self.targets = max_steps, frozenset(targets)
        self.max_intents = max_steps * sum(self.layer_specs[layer].top_k for layer in targets)
        self.owner = threading.get_ident()
        self.inbox = Queue(maxsize=max_steps * len(targets))
        self._producer_lock = threading.Lock()
        self._submitted = set()
        self.events, self.closed_gates = {}, set()
        self.demand_events = []
        self.origins = {}
        self.used_origins = set()
        self.prefetch_evictions = []
        self.pending = deque()
        self.inflight = None
        self.closed = False

    def _check_owner(self):
        if threading.get_ident() != self.owner or self.closed:
            raise RuntimeError('Only the live cache owner can arbitrate prefetch')

    def submit(self, metadata, ids):
        """Nonblocking worker callback; no cache or GPU operations occur here."""
        step, target = metadata.get('decode_step'), metadata.get('target_layer')
        experts = tuple(ids)
        if (self.closed or metadata.get('request_id') != self.request_id
                or type(step) is not int or not 0 <= step < self.max_steps
                or type(target) is not int or target not in self.targets
                or len(experts) != self.layer_specs[target].top_k
                or len(set(experts)) != len(experts)
                or any(type(x) is not int or not 0 <= x < self.layer_specs[target].num_experts
                       for x in experts)):
            raise ValueError('Invalid predicted expert set')
        event = (step, target)
        with self._producer_lock:
            if event in self._submitted:
                raise ValueError('Duplicate prediction event')
            try:
                self.inbox.put_nowait(PredictionMessage(self.request_id, step, target,
                                                        tuple(sorted(experts)), time.perf_counter_ns()))
            except Full as exc:
                raise RuntimeError('Prediction inbox exhausted; discard request') from exc
            self._submitted.add(event)

    @staticmethod
    def _resident(cache, key):
        slot = cache._by_key.get(key)
        if slot is None:
            return 'missing'
        transfer = getattr(slot, 'transfer', None)
        return 'inflight' if transfer is not None and not transfer.query() else 'ready'

    def _ingest(self):
        while True:
            try:
                message = self.inbox.get_nowait()
            except Empty:
                return
            event = (message.step, message.target)
            if event in self.events:
                raise RuntimeError('Prediction was ingested twice')
            rec = {'request_id': message.request_id, 'step': message.step,
                   'target': message.target, 'predicted_ids': message.experts,
                   'cpu_ready_ns': message.cpu_ready_ns, 'owner_ingest_ns': time.perf_counter_ns(),
                   'deadline_passed': event in self.closed_gates,
                   'actions': {}, 'states_at_owner_ingest': {}}
            self.events[event] = rec
            if event in self.closed_gates:
                rec['actions'] = {expert: 'late_prediction' for expert in message.experts}
                continue
            for expert in message.experts:
                state = self._resident(self.cache, (message.target, expert))
                rec['states_at_owner_ingest'][expert] = state
                rec['actions'][expert] = state if state != 'missing' else 'queued'
                if state == 'missing':
                    self.pending.append((event, expert))
            if len(self.pending) > self.max_intents:
                raise RuntimeError('Prefetch-intent capacity exhausted; discard request')

    def pump(self, *, protected=()):
        """Drain ready IDs and launch at most one speculative transfer."""
        self._check_owner()
        self._ingest()
        if self.inflight is not None:
            if not self.inflight.query():
                return
            self.inflight = None
        while self.pending:
            event, expert = self.pending[0]
            rec = self.events[event]
            if event in self.closed_gates:
                rec['actions'][expert] = 'deadline_before_start'
                self.pending.popleft()
                continue
            key = (event[1], expert)
            state = self._resident(self.cache, key)
            if state != 'missing':
                rec['actions'][expert] = 'merged_' + state
                self.pending.popleft()
                continue
            protected_keys = set(protected)
            protected_keys.update((event[1], value) for value in rec['predicted_ids'])
            if not self.cache.prefetch(key, protected=tuple(sorted(protected_keys))):
                # A busy slot/transport is not an admission success. Keep the
                # intent for a later owner pump rather than silently skipping.
                return
            slot = self.cache._by_key.get(key)
            token = None if slot is None else getattr(slot, 'transfer', None)
            if token is None or not callable(getattr(token, 'query', None)):
                raise RuntimeError('Started prefetch lacks its transfer token')
            rec['actions'][expert] = 'started'
            rec.setdefault('started_generations', {})[expert] = getattr(slot, 'generation', None)
            self.origins[(key, getattr(slot, 'generation', None))] = event
            self.pending.popleft()
            self.inflight = token
            return

    def record_demand(self, step, layer, expert, state, elapsed_ns, *, origin=None):
        """Record a real native Gate expert access, after its acquire returns."""
        self._check_owner()
        if (step is not None and (type(step) is not int or not 0 <= step < self.max_steps)
                or type(layer) is not int or layer not in self.layer_specs
                or type(expert) is not int or not 0 <= expert < self.layer_specs[layer].num_experts
                or state not in ('ready', 'inflight', 'missing')
                or type(elapsed_ns) is not int or elapsed_ns < 0):
            raise ValueError('Invalid actual expert demand')
        self.demand_events.append({'phase': 'prefill' if step is None else 'decode',
            'step': step, 'layer': layer, 'expert': expert, 'state_before_acquire': state,
            'acquire_wall_ns': elapsed_ns, 'prefetch_origin': origin})
        if origin is not None:
            key = (layer, expert)
            slot = self.cache._by_key.get(key)
            if slot is None:
                raise RuntimeError('Prefetched expert disappeared during acquire')
            self.used_origins.add((key, getattr(slot, 'generation', None)))

    def prefetch_origin(self, key):
        self._check_owner()
        slot = self.cache._by_key.get(key)
        if slot is None:
            return None
        return self.origins.get((key, getattr(slot, 'generation', None)))

    def record_eviction(self, key, generation):
        self._check_owner()
        marker = (key, generation)
        origin = self.origins.get(marker)
        if origin is not None:
            self.prefetch_evictions.append({'layer': key[0], 'expert': key[1],
                'generation': generation, 'prefetch_origin': origin,
                'used_before_eviction': marker in self.used_origins})

    def close_gate(self, step, layer):
        """Last opportunity to launch this target before its native Gate."""
        self._check_owner()
        if (type(step) is not int or not 0 <= step < self.max_steps
                or type(layer) is not int or layer not in self.layer_specs):
            raise ValueError('Invalid native Gate coordinate')
        self.pump()
        if layer in self.targets:
            event = (step, layer)
            if event in self.closed_gates:
                raise ValueError('Native Gate closed twice')
            self.closed_gates.add(event)
            rec = self.events.get(event)
            if rec is not None:
                rec['native_gate_cpu_ns'] = time.perf_counter_ns()
                rec['at_gate'] = {expert: self._resident(self.cache, (layer, expert))
                                  for expert in rec['predicted_ids']}

    def finish(self, *, expected_predictions):
        """After worker, model and copies drain, seal all late results."""
        self._check_owner()
        self._ingest()
        if self.inbox.qsize() or len(self._submitted) != expected_predictions:
            raise RuntimeError('Incomplete prediction delivery')
        while self.pending:
            event, expert = self.pending.popleft()
            if event not in self.closed_gates:
                raise RuntimeError('Target Gate did not execute before request finish')
            self.events[event]['actions'][expert] = 'deadline_before_start'
        self.closed = True
        return tuple(self.events[key] for key in sorted(self.events))
