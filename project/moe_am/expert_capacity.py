"""Static, byte-accounted expert-pool planning without device allocation.

The caller supplies audited unique-storage/reservation estimates. This module
does not discover free memory, inspect CUDA, quantize weights, shorten history,
or treat a sampling target as a hard device limit. Pool minima are supplied by
the validated native dispatcher and can exceed decode Top-K during prefill.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from .architecture_contracts import ArchitectureDescriptor


@dataclass(frozen=True)
class CapacityBudget:
    gpu_target_bytes: int
    fixed_nonrouted_bytes: int
    kv_bytes: int
    recurrent_bytes: int
    prediction_bytes: int
    workspace_bytes: int
    context_bytes: int
    allocator_slack_bytes: int
    cpu_target_bytes: int
    cpu_pageable_bytes: int
    cpu_pinned_reserved_bytes: int
    cpu_transient_bytes: int
    pinned_target_bytes: int

    def __post_init__(self):
        if any(type(value) is not int or value < 0 for value in vars(self).values()):
            raise ValueError('Capacity estimates must be explicit nonnegative integer bytes')
        if self.gpu_target_bytes <= 0 or self.cpu_target_bytes <= 0:
            raise ValueError('Positive GPU and CPU capacity targets are required')
        if self.cpu_pinned_reserved_bytes > self.pinned_target_bytes:
            raise ValueError('Pinned allocator reservation exceeds its separate budget')
        if self.planned_cpu_bytes > self.cpu_target_bytes:
            raise ValueError('Unique CPU storage, pinned reservation and transients exceed budget')
        if self.fixed_gpu_bytes >= self.gpu_target_bytes:
            raise ValueError('Fixed GPU allocations and reserves leave no expert capacity')

    @property
    def fixed_gpu_bytes(self):
        return (self.fixed_nonrouted_bytes + self.kv_bytes + self.recurrent_bytes
                + self.prediction_bytes + self.workspace_bytes + self.context_bytes
                + self.allocator_slack_bytes)

    @property
    def planned_cpu_bytes(self):
        return self.cpu_pageable_bytes + self.cpu_pinned_reserved_bytes + self.cpu_transient_bytes

    @property
    def expert_capacity_bytes(self):
        return self.gpu_target_bytes - self.fixed_gpu_bytes


@dataclass(frozen=True)
class PoolPlan:
    pool_key: str
    slot_bytes: int
    min_slots: int
    expert_count: int
    slots: int
    layers: tuple[int, ...]

    def __post_init__(self):
        if (not isinstance(self.pool_key, str) or not self.pool_key
                or any(type(value) is not int or value <= 0 for value in
                       (self.slot_bytes, self.min_slots, self.expert_count, self.slots))
                or not self.min_slots <= self.slots <= self.expert_count
                or not self.layers or any(type(x) is not int or x < 0 for x in self.layers)
                or tuple(sorted(set(self.layers))) != self.layers):
            raise ValueError('Invalid homogeneous pool capacity')

    @property
    def payload_bytes(self):
        return self.slots * self.slot_bytes


@dataclass(frozen=True)
class CapacityPlan:
    budget: CapacityBudget
    pools: tuple[PoolPlan, ...]
    policy: str

    def __post_init__(self):
        if (not isinstance(self.budget, CapacityBudget) or not self.pools
                or len({pool.pool_key for pool in self.pools}) != len(self.pools)
                or tuple(sorted(self.pools, key=lambda pool: pool.pool_key)) != self.pools
                or self.policy not in ('explicit', 'static_round_robin')):
            raise ValueError('Invalid capacity plan')
        if self.planned_gpu_bytes > self.budget.gpu_target_bytes:
            raise ValueError('Expert pools and GPU reserves exceed the target')

    @property
    def cache_payload_bytes(self):
        return sum(pool.payload_bytes for pool in self.pools)

    @property
    def planned_gpu_bytes(self):
        return self.budget.fixed_gpu_bytes + self.cache_payload_bytes

    @property
    def planned_cpu_bytes(self):
        return self.budget.planned_cpu_bytes

    @property
    def unallocated_gpu_bytes(self):
        return self.budget.gpu_target_bytes - self.planned_gpu_bytes

    @property
    def slot_counts(self):
        return {pool.pool_key: pool.slots for pool in self.pools}

    def pool(self, pool_key):
        for pool in self.pools:
            if pool.pool_key == pool_key:
                return pool
        raise KeyError(pool_key)

    def to_dict(self):
        return dict(asdict(self), cache_payload_bytes=self.cache_payload_bytes,
                    planned_gpu_bytes=self.planned_gpu_bytes,
                    planned_cpu_bytes=self.planned_cpu_bytes,
                    unallocated_gpu_bytes=self.unallocated_gpu_bytes,
                    sampled_target_not_hard_limit=True)


def _pool_geometry(descriptor):
    groups = {}
    for layer in descriptor.moe_layers:
        layout = descriptor.layout_for(layer.layer_id)
        key, size = layout.pool_key, layout.payload_bytes
        if (not isinstance(key, str) or not key or type(size) is not int or size <= 0
                or type(layer.num_experts) is not int or layer.num_experts <= 0
                or type(layer.top_k) is not int or not 0 < layer.top_k <= layer.num_experts
                or type(layer.max_live_experts) is not int
                or not layer.top_k <= layer.max_live_experts <= layer.num_experts):
            raise ValueError('Dispatcher must declare a valid prefill/decode live-expert bound')
        group = groups.setdefault(key, {'size': size, 'minimum': 0, 'maximum': 0, 'layers': []})
        if group['size'] != size:
            raise ValueError('One layout fingerprint cannot describe different slot sizes')
        group['minimum'] = max(group['minimum'], layer.max_live_experts)
        group['maximum'] += layer.num_experts
        group['layers'].append(layer.layer_id)
    if not groups:
        raise ValueError('At least one routed expert layer is required')
    return groups


def _distribute_remaining(groups, counts, available):
    """Deterministic byte-feasible round robin; never uses measured hotness."""
    active = [key for key in sorted(groups) if counts[key] < groups[key]['maximum']]
    while active:
        active = [key for key in active
                  if counts[key] < groups[key]['maximum'] and groups[key]['size'] <= available]
        if not active:
            break
        cycle_bytes = sum(groups[key]['size'] for key in active)
        full_cycles = min(available // cycle_bytes,
                          min(groups[key]['maximum'] - counts[key] for key in active))
        if full_cycles:
            for key in active:
                counts[key] += full_cycles
            available -= full_cycles * cycle_bytes
        else:
            for key in active:
                size = groups[key]['size']
                if size <= available:
                    counts[key] += 1
                    available -= size
    return counts


def plan_capacity(descriptor, budget: CapacityBudget, *, explicit_slots: Mapping[str, int] | None = None):
    """Plan all pools, preserving the descriptor's native execution requirements.

    ``explicit_slots`` must name every pool exactly once. With no explicit
    mapping, first admit each pool's largest simultaneous native demand, then
    distribute remaining bytes in stable fingerprint order. Extra capacity is
    bounded by the number of distinct (physical-layer, expert) identities.
    """
    if not isinstance(descriptor, ArchitectureDescriptor):
        raise TypeError('An inspected ArchitectureDescriptor is required')
    if not isinstance(budget, CapacityBudget):
        raise TypeError('An explicit CapacityBudget is required')
    groups = _pool_geometry(descriptor)
    minimum_bytes = sum(group['minimum'] * group['size'] for group in groups.values())
    if minimum_bytes > budget.expert_capacity_bytes:
        raise ValueError('GPU budget cannot hold validated simultaneous native expert demand')
    if explicit_slots is not None:
        if not isinstance(explicit_slots, Mapping) or set(explicit_slots) != set(groups):
            raise ValueError('Explicit capacity must specify every layout pool exactly once')
        counts = dict(explicit_slots)
        for key, count in counts.items():
            if (type(count) is not int
                    or not groups[key]['minimum'] <= count <= groups[key]['maximum']):
                raise ValueError('Explicit slots violate native live demand or total expert count')
        policy = 'explicit'
    else:
        counts = {key: group['minimum'] for key, group in groups.items()}
        counts = _distribute_remaining(groups, counts, budget.expert_capacity_bytes - minimum_bytes)
        policy = 'static_round_robin'
    pools = tuple(PoolPlan(key, group['size'], group['minimum'], group['maximum'],
                           counts[key], tuple(sorted(group['layers'])))
                  for key, group in sorted(groups.items()))
    return CapacityPlan(budget, pools, policy)
