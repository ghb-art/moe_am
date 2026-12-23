"""Demand-only integration of the sealed trained-transition cache policy.

This module does not load a model or start an experiment.  The model owner
must delimit prefill and every decode forward and must call ``finish_decode``
*after* the complete forward has been submitted on its actual model stream.
The latter records and synchronizes an event, and its time is part of the
real measurement.  No prediction or prefetch path is installed here.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import time

from . import trajectory_expert_cache_sim as sim

ROOT = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
SPLIT_SHA256 = '3de40cf974d1c0f8a84bf790197e80da2b1e620c1faf389c7233d524aee930cf'
TABLE_SHA256 = '4adba3ae18d33cdecd984f2397370c2c1797f2ebec441f130f2dd8ade79848c4'
ROUTES_SHA256 = '3f24ade8e65c49e36e16afbe4353b2fd6f3ccdd8d903148e638cb987bc0ac37b'
SIM_SHA256 = '104991f8c8a4d4eec8d31a88dc8408a0a8bfc0b43ef90a8cdd4718433ccf1753'


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def table_sha256(prior):
    h = hashlib.sha256()
    for layer in prior.layers:
        h.update(prior.table.counts[layer].tobytes())
        h.update(prior.table.denominators[layer].tobytes())
    return h.hexdigest()


def load_sealed_prior(root=ROOT):
    """Rebuild the 288-request prior and bind the exact sealed split/table."""
    from . import trajectory_cache_controller as ctl
    root = Path(root)
    split_path, routes = root / 'split.json', root / 'native_routes.jsonl.gz'
    if (_sha(split_path) != SPLIT_SHA256 or _sha(routes) != ROUTES_SHA256 or
            _sha(sim.__file__) != SIM_SHA256):
        raise RuntimeError('Sealed split, native route or policy source identity changed')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    parts = ctl.partition(ctl.read_routes(routes))
    if (split['route_sha256'] != ROUTES_SHA256 or
            any(ctl.identity_rows(parts[k]) != split[k] for k in parts)):
        raise RuntimeError('Reconstructed data split differs from sealed split')
    prior = sim.fit_training_prior(parts['train'])
    if (ctl._training_identity(prior) != split['training'] or
            table_sha256(prior) != TABLE_SHA256 or prior.requests != 288):
        raise RuntimeError('Training transition table differs from sealed table')
    return prior


class CudaForwardCompletion:
    """One reusable event, recorded on the stream that submitted the forward.

    Construct once outside timed requests.  The owner must pass the actual
    model stream; recording on an unrelated stream does not prove completion.
    Every ``wait`` includes a necessary CUDA synchronization and is timed by
    the caller.  It is deliberately used by *both* comparison arms.
    """
    def __init__(self, torch, model_stream):
        if model_stream is None:
            raise ValueError('Actual model stream is required')
        self.torch = torch
        self.stream = model_stream
        self.event = torch.cuda.Event(enable_timing=False, blocking=False)

    def wait(self):
        current = self.torch.cuda.current_stream(self.stream.device)
        if (current.device != self.stream.device or
                current.cuda_stream != self.stream.cuda_stream):
            raise RuntimeError('Forward completion must be recorded on the active model stream')
        self.event.record(self.stream)
        self.event.synchronize()


class LivePolicy:
    """Request-local causal policy; no data from an unfinished token is fitted."""
    def __init__(self, prior, request_id, document_group, *, mode='trained_transition',
                 expected_table_sha256=TABLE_SHA256):
        if mode not in ('lru', 'recent', 'online_transition', 'trained_transition'):
            raise ValueError('Unknown demand-only victim policy')
        if not isinstance(request_id, str) or not request_id or not isinstance(document_group, str) or not document_group:
            raise ValueError('Request and document group must be explicit')
        if (prior.layers != tuple(sim.DEFAULT_CAPACITIES) or
                table_sha256(prior) != expected_table_sha256):
            raise ValueError('Training prior layers or table SHA differ')
        if request_id in prior.request_ids or document_group in prior.document_groups:
            raise ValueError('Evaluation request or group overlaps training')
        self.prior = prior
        self.request_id, self.document_group, self.mode = request_id, document_group, mode
        self.policy = sim._Policy(mode, sim.DEFAULT_CAPACITIES, prior=prior)
        self.phase = 'new'
        self.pending = {}
        self.step = -1
        self.current_layer = None
        self.sync_ns = 0
        self.history_ns = 0
        self.completed = 0
        self.selection_count = 0

    def begin_prefill(self):
        if self.phase != 'new':
            raise RuntimeError('Prefill may begin only once')
        self.phase = 'prefill'

    def begin_decode(self, step):
        if self.phase not in ('prefill', 'between') or type(step) is not int or step != self.step + 1:
            raise RuntimeError('Decode sequence is not contiguous or previous token is unfinished')
        self.step, self.phase, self.pending, self.current_layer = step, 'decode', {}, None

    def observe_gate(self, layer, ids):
        if self.phase != 'decode' or layer != len(self.pending) + 1 or layer not in sim.DEFAULT_CAPACITIES:
            self.phase = 'poisoned'
            raise RuntimeError('Native layers must appear exactly once in physical order')
        if (not isinstance(ids, (list, tuple)) or len(ids) != 6 or
                any(type(e) is not int or not 0 <= e < 64 for e in ids) or len(set(ids)) != 6):
            self.phase = 'poisoned'
            raise ValueError('Expected six unique actual CPU native Gate IDs')
        self.pending[layer] = frozenset(ids)
        self.current_layer = layer

    def finish_decode(self, completion):
        """Publish after a real forward completion event; return wait duration."""
        if self.phase != 'decode' or tuple(self.pending) != tuple(sim.DEFAULT_CAPACITIES):
            self.phase = 'poisoned'
            raise RuntimeError('Cannot publish a partial real token')
        start = time.perf_counter_ns()
        try:
            completion.wait()
        except BaseException:
            self.phase = 'poisoned'
            raise
        elapsed = time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        try:
            self.policy.finish_token(dict(self.pending))
        except BaseException:
            self.phase = 'poisoned'
            raise
        self.history_ns += time.perf_counter_ns() - start
        self.sync_ns += elapsed
        self.completed += 1
        self.pending = {}
        self.current_layer = None
        self.phase = 'between'
        return elapsed

    def close_request(self):
        if self.phase not in ('prefill', 'between'):
            raise RuntimeError('A partial or poisoned request cannot be reused')
        self.phase = 'closed'

    def best_victims(self, cache, layer, protected, busy):
        """Rank only legal same-layer slots; retain ready/fallback semantics."""
        if self.phase != 'decode' or self.current_layer != layer:
            raise RuntimeError('Victim selection requires the current actual Gate')
        actual = self.pending[layer]
        expected = {(layer, e) for e in actual}
        protected = set(protected)
        active = getattr(cache, '_active_demand', None)
        if active is not None:
            if not expected.issubset(active):
                raise RuntimeError('Native active-demand batch is incomplete')
            protected.update(active)
        if not expected.issubset(protected):
            raise RuntimeError('The entire current native Top-6 must remain protected')
        eligible = []
        for index, slot in enumerate(cache._layer_slots[layer]):
            if slot.key is not None and slot.key[0] != layer:
                raise RuntimeError('Expert mapping escaped its layer partition')
            if not slot.pins and id(slot) not in busy and slot.key not in protected:
                eligible.append((index, slot))
        occupied = {slot.key[1]: slot.touched for _, slot in eligible if slot.key is not None}
        scores = None
        if occupied:
            if len(occupied) != sum(slot.key is not None for _, slot in eligible):
                raise RuntimeError('Duplicate resident expert mapping')
            self.policy.victim(layer, occupied, actual)
            scores = self.policy._score_cache[layer][1]
        # In a learned-score tie use recency then expert ID, as in the sealed
        # simulator. With no score preserve the original LRU's physical tie.
        def key(item):
            index, slot = item
            if slot.key is None:
                return (0, 0.0, slot.touched, index, index)
            return (1, 0.0 if scores is None else scores[slot.key[1]], slot.touched,
                    index if scores is None else slot.key[1], index)
        ordered = sorted(eligible, key=key)
        ready = next((slot for _, slot in ordered if cache._ready_slot(slot)), None)
        # For fallback preserve the original LRU when no learned score exists.
        fallback = (min(eligible, key=lambda x: (x[1].touched, x[0]))[1]
                    if scores is None and eligible else (ordered[0][1] if ordered else None))
        self.selection_count += 1
        return ready, fallback


@contextmanager
def installed(state, cache, *, runner_module=None, layer_class=None):
    """Temporarily intercept the existing native-ID delivery and victim method.

    Install *inside* SharedDuringCopies.installed, so its existing submit-copy /
    shared-compute implementation remains intact.  This context is process-wide;
    use one experiment model only, and restore it before another request owner.
    """
    if runner_module is None:
        from . import cpu_pooled_runner as runner_module
    if layer_class is None:
        from .layer_lru_13g_cache import LayerScopedLRU as layer_class
    # The persistent cache owner is created inside the existing generate
    # wrapper. A callable resolves it lazily only after native dispatch enters.
    get_cache = cache if callable(cache) else lambda: cache
    bound = [None]
    def target():
        owner = get_cache()
        if owner is None:
            raise RuntimeError('Native demand cache is not active')
        if dict(owner._layer_slot_counts) != sim.DEFAULT_CAPACITIES or len(owner._slots) != 256:
            raise RuntimeError('Expected the existing physical 256-slot partition')
        if bound[0] is None:
            bound[0] = owner
        elif bound[0] is not owner:
            raise RuntimeError('Request switched physical cache owners')
        return owner
    old_decode = runner_module.decode_experts_forward
    old_victims = layer_class._layer_best_victims
    old_prefetch = layer_class.prefetch
    old_reserve = layer_class._reserve_locked

    def decode(experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        if getattr(view, 'cache', None) is not target():
            raise RuntimeError('Unexpected cache owner in native Gate delivery')
        try:
            if state.phase == 'decode':
                state.observe_gate(layer, cpu_ids)
            elif state.phase != 'prefill':
                raise RuntimeError('Forward was not delimited by request lifecycle')
            return old_decode(experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        except BaseException:
            state.phase = 'poisoned'
            raise

    def victims(owner, layer, protected, busy):
        if owner is not target() or state.phase == 'prefill' or state.mode == 'lru':
            return old_victims(owner, layer, protected, busy)
        return state.best_victims(owner, layer, protected, busy)

    def prefetch(owner, *args, **kwargs):
        if owner is target():
            raise RuntimeError('This adapter is demand-only and cannot prefetch')
        return old_prefetch(owner, *args, **kwargs)

    def reserve(owner, key, protected, speculative):
        if owner is target() and speculative:
            raise RuntimeError('Speculative reservations are not allowed')
        return old_reserve(owner, key, protected, speculative)

    runner_module.decode_experts_forward = decode
    layer_class._layer_best_victims = victims
    layer_class.prefetch = prefetch
    layer_class._reserve_locked = reserve
    try:
        yield state
    finally:
        layer_class._layer_best_victims = old_victims
        layer_class.prefetch = old_prefetch
        layer_class._reserve_locked = old_reserve
        runner_module.decode_experts_forward = old_decode
