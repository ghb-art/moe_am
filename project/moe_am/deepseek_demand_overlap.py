"""One-expert lookahead for already-known native Gate demand.

No GPU allocation, model hook or service startup occurs at import. This module
reuses the supplied single-owner cache, slots and bounded staging transport.
Only the current completed native Gate's actual expert IDs are accepted; this
is not a predictor and cannot consume future routing or alter actual experts.
"""
from __future__ import annotations

from .deepseek_expert_cache_adapter import record_compute_completion
from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward
from .expert_cache_runtime import ExpertSlotCache, _key
from .expert_cache_segmented192 import SegmentedExpertSlotCache


class ActualDemandLookahead:
    """At most one next actual demand is submitted while current compute runs.

    The caller provides the complete already-known native Gate batch, invokes
    acquire/release in ascending expert order, and tries the next admission
    only after successfully launching current expert compute and fencing it.
    The cache remains single-owner. A busy victim/staging slot is never waited
    on speculatively; the actual next acquire falls back to the usual demand.
    """
    def __init__(self, cache, keys):
        if not isinstance(cache, ExpertSlotCache):
            raise TypeError('Expected an expert-slot cache')
        ordered = tuple(sorted(_key(key) for key in keys))
        if (not ordered or len(ordered) != len(set(ordered)) or len(ordered) > len(cache._slots)
                or len({key[0] for key in ordered}) != 1):
            raise ValueError('Expected a unique current native Gate batch')
        self.cache, self.order, self.protected = cache, ordered, frozenset(ordered)
        self.offset = 0
        self.lease = None
        self.scheduled = None
        self.active = False
        self.started = False
        self.may_schedule = False
        self.stats = {'attempts':0, 'started':0, 'skipped_busy':0,
                      'skipped_victim_busy':0, 'skipped_staging_busy':0,
                      'already_resident_or_inflight':0, 'ready_at_use':0,
                      'inflight_at_use':0}

    def begin(self):
        self.cache._check()
        if self.active or self.started:
            raise RuntimeError('Demand lookahead cannot be reused')
        if getattr(self.cache, '_demand_lookahead_owner', None) is not None:
            raise RuntimeError('Another demand lookahead batch is already active')
        if isinstance(self.cache, SegmentedExpertSlotCache):
            self.cache.begin_demand(self.order)
        self.cache._demand_lookahead_owner = self
        self.started = True
        self.active = True
        return self

    def acquire(self, key):
        self.cache._check()
        if (not self.active or self.lease is not None or self.offset >= len(self.order)
                or key != self.order[self.offset]):
            raise ValueError('Native experts must be acquired once in ascending order')
        if self.scheduled is not None and self.scheduled != key:
            self.cache.poisoned = True
            raise RuntimeError('Scheduled actual demand differs from native order')
        if self.scheduled == key:
            # The H2D was a native demand miss scheduled early, not a hit and
            # not speculative prefetch. Bypass SLRU hit promotion, while still
            # executing the parent's slot/fence/transfer wait exactly once.
            slot = self.cache._by_key.get(key)
            if slot is None:
                self.cache.poisoned = True
                raise RuntimeError('Scheduled actual demand disappeared')
            try:
                pending = slot.transfer is not None and not slot.transfer.query()
            except BaseException:
                self.cache.poisoned = True
                raise
            before_hits = self.cache.stats['demand_hits']
            before_inflight = self.cache.stats['demand_inflight_hits']
            if isinstance(self.cache, SegmentedExpertSlotCache):
                if (self.cache._batch_keys != self.protected or
                        self.cache._batch_offset != self.offset or
                        self.cache._batch_order[self.offset] != key or
                        key not in self.cache.probation or key in self.cache.protected):
                    self.cache.poisoned = True
                    raise RuntimeError('Segmented native batch diverged')
                lease = ExpertSlotCache.acquire(self.cache, key, protected=self.protected)
                self.cache._batch_offset += 1
            else:
                lease = self.cache.acquire(key, protected=self.protected)
            if self.cache.stats['demand_hits'] != before_hits+1:
                self.cache.poisoned = True
                raise RuntimeError('Early actual load did not produce its expected physical hit')
            # Restore logical native-demand accounting. A completed copy at
            # use is still a logical miss, not an independently warmed hit.
            self.cache.stats['demand_hits'] -= 1
            self.cache.stats['demand_misses'] += 1
            self.cache.stats['demand_inflight_hits'] = before_inflight
            self.stats['inflight_at_use' if pending else 'ready_at_use'] += 1
            self.scheduled = None
        else:
            lease = self.cache.acquire(key, protected=self.protected)
        self.lease = lease
        self.offset += 1
        self.may_schedule = False
        return lease

    def release(self, lease, completion):
        self.cache._check()
        if not self.active or lease is not self.lease:
            raise ValueError('Release must follow this batch current acquire')
        try:
            self.cache.release(lease, completion)
        except BaseException:
            self.cache.poisoned = True
            raise
        self.lease = None
        self.may_schedule = True

    def try_schedule_next(self):
        """Submit the next already-known true demand; never wait for a slot."""
        self.cache._check()
        if not self.active or not self.may_schedule or self.lease is not None:
            raise RuntimeError('Only a released successful expert may schedule ahead')
        self.may_schedule = False
        if self.offset >= len(self.order):
            return False
        if self.scheduled is not None:
            raise RuntimeError('Only one early actual load may be in flight')
        self.stats['attempts'] += 1
        key = self.order[self.offset]
        if key in self.cache._by_key:
            self.stats['already_resident_or_inflight'] += 1
            return False
        try:
            slot = self.cache._choose(self.protected, blocking=False)
            if slot is None:
                self.stats['skipped_busy'] += 1
                self.stats['skipped_victim_busy'] += 1
                return False
            if not self.cache._start(key, slot, speculative=True):
                self.stats['skipped_busy'] += 1
                self.stats['skipped_staging_busy'] += 1
                return False
        except BaseException:
            self.cache.poisoned = True
            raise
        self.scheduled = key
        self.stats['started'] += 1
        return True

    def end(self):
        self.cache._check()
        if (not self.active or self.lease is not None or self.scheduled is not None
                or self.offset != len(self.order)):
            raise RuntimeError('Native demand batch has not fully completed')
        if getattr(self.cache, '_demand_lookahead_owner', None) is not self:
            self.cache.poisoned = True
            raise RuntimeError('Demand lookahead ownership changed')
        if isinstance(self.cache, SegmentedExpertSlotCache):
            self.cache.end_demand()
        del self.cache._demand_lookahead_owner
        self.active = False
        return dict(self.stats)


def demand_overlap_forward(experts, layer, hidden_states, top_k_index, top_k_weights,
                           cache, *, decode, completion_factory=record_compute_completion,
                           on_complete=None):
    """Execute native expert math, with one lookahead only in actual decode.

    ``decode`` must be explicitly supplied by the real generation controller;
    input length one is not sufficient to distinguish a single-token prefill.
    ``on_complete`` receives non-tensor counters, not model output or truth for
    a later layer. Its work is inside the inference timing boundary.
    """
    import torch
    import torch.nn.functional as F
    if type(decode) is not bool:
        raise ValueError('Explicit real-prefill/decode phase is required')
    if on_complete is not None and not callable(on_complete):
        raise TypeError('Completion observer must be callable')
    if not decode:
        return grouped_cached_experts_forward(experts, layer, hidden_states, top_k_index,
            top_k_weights, cache, completion_factory=completion_factory)
    if (not isinstance(cache, ExpertSlotCache) or type(layer) is not int or layer < 0
            or type(getattr(experts, 'num_experts', None)) is not int
            or not callable(getattr(experts, 'act_fn', None))
            or not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2
            or hidden_states.shape[0] != 1
            or not isinstance(top_k_index, torch.Tensor) or top_k_index.ndim != 2
            or not isinstance(top_k_weights, torch.Tensor) or top_k_weights.ndim != 2
            or top_k_index.dtype != torch.int64 or top_k_index.shape != top_k_weights.shape
            or top_k_index.shape[0] != hidden_states.shape[0]
            or hidden_states.device != top_k_index.device
            or hidden_states.device != top_k_weights.device or not callable(completion_factory)):
        raise ValueError('Expected the native Gate inputs and an expert-slot cache')
    ids = top_k_index.detach().reshape(-1).to('cpu').tolist()
    if not ids or any(type(i) is not int or i < 0 or i >= experts.num_experts for i in ids):
        raise ValueError('Actual Gate expert IDs are empty or out of range')
    keys = tuple((layer, i) for i in sorted(set(ids)))
    batch = ActualDemandLookahead(cache, keys).begin()
    try:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=experts.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == experts.num_experts:
                continue
            expert_number = int(expert_idx)
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            lease = batch.acquire((layer, expert_number))
            computed = False
            try:
                if not isinstance(lease.slot, (tuple, list)) or len(lease.slot) != 2:
                    raise ValueError('Expert slot must contain gate_up and down matrices')
                gate_up_proj, down_proj = lease.slot
                if (gate_up_proj.device != hidden_states.device or down_proj.device != hidden_states.device
                        or gate_up_proj.dtype != hidden_states.dtype or down_proj.dtype != hidden_states.dtype):
                    raise ValueError('Expert slot device or precision differs from model')
                gate, up = F.linear(current_state, gate_up_proj).chunk(2, dim=-1)
                current_hidden_states = experts.act_fn(gate) * up
                current_hidden_states = F.linear(current_hidden_states, down_proj)
                current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
                computed = True
            finally:
                try:
                    batch.release(lease, completion_factory(hidden_states.device))
                except BaseException:
                    cache.poisoned = True
                    raise
                if not computed:
                    cache.poisoned = True
            if computed:
                batch.try_schedule_next()
        info = batch.end()
        if on_complete is not None:
            on_complete(layer, info)
        return final_hidden_states
    except BaseException:
        cache.poisoned = True
        raise
