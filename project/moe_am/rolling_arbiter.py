"""Owner-thread arbitration for versioned rolling expert prefetch."""
from dataclasses import dataclass
import time

from .local_prefetch_13g_core import PrefetchArbiter


@dataclass(frozen=True)
class RollingMessage:
    step: int
    target: int
    version: int
    experts: tuple
    ready_ns: int


class RollingArbiter(PrefetchArbiter):
    """Latest-wins mailbox and at most one physical speculative copy.

    The producer only publishes immutable CPU IDs; all cache operations remain
    on the model owner thread.  Already launched copies are never cancelled.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mailbox = {}
        self.latest_published = {}
        self.latest_applied = {}
        self.first = {}
        self.revisions = {}
        self.pending = {}
        self.invalidations = {}
        self.coalesced = 0
        self.cancelled = 0

    def submit(self, metadata, ids):
        step, target, version = (metadata.get('decode_step'), metadata.get('target_layer'),
                                 metadata.get('version'))
        experts = tuple(ids)
        if (self.closed or metadata.get('request_id') != self.request_id or
            type(step) is not int or not 0 <= step < self.max_steps or target not in self.targets or
            type(version) is not int or version < 0 or len(experts) != 6 or
            len(set(experts)) != 6 or any(type(x) is not int or not 0 <= x < 64 for x in experts)):
            raise ValueError('Invalid rolling prediction')
        key = (step, target)
        with self._producer_lock:
            if version <= self.latest_published.get(key, -1):
                raise ValueError('Prediction versions must increase')
            self.latest_published[key] = version
            self.first.setdefault(key, tuple(sorted(experts)))
            if key in self.mailbox:
                self.coalesced += 1
            self.mailbox[key] = RollingMessage(step, target, version, tuple(sorted(experts)),
                                                time.perf_counter_ns())
            if len(self.mailbox) > self.max_steps * len(self.targets):
                raise RuntimeError('Rolling mailbox capacity exceeded')

    def invalidate(self, step, target, version):
        if (self.closed or type(step) is not int or not 0 <= step < self.max_steps or
                target not in self.targets or type(version) is not int or version < 0):
            raise ValueError('Invalid rolling invalidation')
        key = (step, target)
        with self._producer_lock:
            self.invalidations[key] = max(version, self.invalidations.get(key, -1))

    def _ingest(self):
        with self._producer_lock:
            messages, self.mailbox = self.mailbox, {}
            invalidations, self.invalidations = self.invalidations, {}
        for key, version in invalidations.items():
            for intent, old_version in tuple(self.pending.items()):
                if intent[:2] == key and old_version < version:
                    del self.pending[intent]; self.cancelled += 1
            self.latest_applied[key] = max(self.latest_applied.get(key, -1), version - 1)
        for key, msg in sorted(messages.items()):
            if msg.version <= self.latest_applied.get(key, -1):
                continue
            self.latest_applied[key] = msg.version
            self.revisions[key] = self.revisions.get(key, 0) + 1
            for intent in tuple(self.pending):
                if intent[:2] == key:
                    del self.pending[intent]; self.cancelled += 1
            rec = {'request_id': self.request_id, 'step': msg.step, 'target': msg.target,
                   'version': msg.version, 'predicted_ids': msg.experts,
                   'cpu_ready_ns': msg.ready_ns, 'owner_ingest_ns': time.perf_counter_ns(),
                   'deadline_passed': key in self.closed_gates, 'actions': {},
                   'states_at_owner_ingest': {}}
            self.events[key] = rec
            if key in self.closed_gates:
                rec['actions'] = {e: 'late_prediction' for e in msg.experts}
                continue
            for expert in msg.experts:
                state = self._resident(self.cache, (msg.target, expert))
                rec['states_at_owner_ingest'][expert] = state
                rec['actions'][expert] = state if state != 'missing' else 'queued'
                if state == 'missing':
                    self.pending[(msg.step, msg.target, expert)] = msg.version
        if len(self.pending) > self.max_steps * len(self.targets) * 6:
            raise RuntimeError('Rolling prefetch intent capacity exceeded')

    def pump(self, *, protected=()):
        self._check_owner(); self._ingest()
        if self.inflight is not None:
            if not self.inflight.query(): return
            self.inflight = None
        while self.pending:
            intent = min(self.pending, key=lambda x: (x[0], x[1], x[2]))
            step, target, expert = intent; key = (step, target)
            rec = self.events.get(key)
            if key in self.closed_gates or rec is None or self.pending[intent] != rec['version']:
                del self.pending[intent]; self.cancelled += 1; continue
            cache_key = (target, expert)
            state = self._resident(self.cache, cache_key)
            if state != 'missing':
                rec['actions'][expert] = 'merged_' + state
                del self.pending[intent]; continue
            protected_keys = set(protected)
            protected_keys.update((target, value) for value in rec['predicted_ids'])
            if not self.cache.prefetch(cache_key, protected=tuple(sorted(protected_keys))): return
            slot = self.cache._by_key.get(cache_key)
            token = None if slot is None else getattr(slot, 'transfer', None)
            if token is None or not callable(getattr(token, 'query', None)):
                raise RuntimeError('Started prefetch lacks a transfer token')
            rec['actions'][expert] = 'started'
            generation = getattr(slot, 'generation', None)
            rec.setdefault('started_generations', {})[expert] = generation
            self.origins[(cache_key, generation)] = (step, target, rec['version'])
            del self.pending[intent]; self.inflight = token
            return

    def close_gate(self, step, layer):
        """Close first: arriving at a native Gate is already the deadline."""
        self._check_owner()
        if (type(step) is not int or not 0 <= step < self.max_steps or
                type(layer) is not int or not 1 <= layer <= 26):
            raise ValueError('Invalid native Gate coordinate')
        self._ingest()
        if layer in self.targets:
            key = (step, layer)
            if key in self.closed_gates: raise ValueError('Native Gate closed twice')
            self.closed_gates.add(key)
            rec = self.events.get(key)
            if rec is not None:
                rec['native_gate_cpu_ns'] = time.perf_counter_ns()
                rec['at_gate'] = {expert: self._resident(self.cache, (layer, expert))
                                  for expert in rec['predicted_ids']}

    def finish(self, *, expected_predictions=None):
        self._check_owner(); self._ingest()
        if self.inflight is not None and not self.inflight.query():
            raise RuntimeError('A speculative copy remains in flight')
        for step, target, expert in tuple(self.pending):
            if (step, target) not in self.closed_gates:
                raise RuntimeError('Target gate remains open')
            del self.pending[(step, target, expert)]; self.cancelled += 1
        self.closed = True
        return tuple(self.events[key] for key in sorted(self.events))
