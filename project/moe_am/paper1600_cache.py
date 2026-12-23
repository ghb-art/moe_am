"""895-slot layer cache with request-spanning metadata for the 1600 trial.

This module is additive: old experiments continue using cold request metadata.
Warm metadata is captured only after the request's copy/compute work has drained.
The metadata is not evidence that a checkpoint was reloaded onto a new GPU.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import inspect
import os
import textwrap
from types import FunctionType

from .persistent_expert_slots import PersistentExpertSlots
from . import prefetch_fused_grid_cache as old
from . import prefetch_p75_cache as p75
from . import cpu_incremental_24g_capacity as capacity

DEPTH = 1
SLOTS = 895
SLOT_BYTES = 17_301_504
CACHE_BYTES = 15_484_846_080
COUNTS = {layer: 64 if layer == 1 else 34 if layer <= 7 else 33
          for layer in range(1, 27)}


def slot_counts(depth=DEPTH):
    if depth != DEPTH:
        raise ValueError('Exactly the first MoE layer is resident')
    return dict(COUNTS)


def slots(depth=DEPTH):
    slot_counts(depth)
    return SLOTS


def memory_plan(depth=DEPTH):
    slot_counts(depth)
    return capacity.memory_plan()


def validate_plan(plan, depth=DEPTH):
    slot_counts(depth)
    capacity.validate_plan(plan)
    if sum(COUNTS.values()) != SLOTS or plan.cache_payload_bytes != CACHE_BYTES:
        raise ValueError('Unexpected physical layer partitions or byte budget')
    return True


def _checked_snapshot(cache):
    """Read stable physical-slot metadata after all leases and copies drain."""
    if not cache.closed or cache.poisoned or cache._untracked_transfer:
        raise RuntimeError('Warm cache snapshot requires a successful close')
    if any(s.pins or s.transfer is not None or s.fences for s in cache._slots):
        raise RuntimeError('Warm cache contains outstanding work')
    rows = tuple((slot.key, slot.generation, slot.touched) for slot in cache._slots)
    expected = {slot.key: slot for slot in cache._slots if slot.key is not None}
    if len(expected) != sum(row[0] is not None for row in rows) or expected != cache._by_key:
        raise RuntimeError('Cache identity map is inconsistent at snapshot')
    return {'clock': cache._clock, 'slots': rows}


def _restore_metadata(cache, snapshot):
    """Restore only on the same physical arena, before any request work starts."""
    rows = snapshot['slots']
    if len(rows) != len(cache._slots):
        raise RuntimeError('Warm cache slot count changed')
    current = set(cache._by_key)
    if current != {(1, expert) for expert in range(64)}:
        raise RuntimeError('New request did not start with exactly the resident prefix')
    seen = set()
    for index, (slot, row) in enumerate(zip(cache._slots, rows)):
        key, generation, touched = row
        if type(generation) is not int or generation < 0 or type(touched) is not int or touched < 0:
            raise ValueError('Invalid warm slot metadata')
        if key is not None:
            if (not isinstance(key, tuple) or len(key) != 2 or
                    any(type(x) is not int for x in key) or not 1 <= key[0] <= 26 or
                    not 0 <= key[1] < 64 or key in seen):
                raise ValueError('Invalid or duplicated expert identity')
            seen.add(key)
        if index < 64:
            if key != (1, index) or generation != 1:
                raise RuntimeError('First-layer resident mapping changed')
        else:
            if slot.key is not None or slot.pins or slot.transfer or slot.fences:
                raise RuntimeError('Nonresident slot is not fresh')
            if key is not None and not any(other is slot for other in cache._layer_slots[key[0]]):
                raise RuntimeError('Warm mapping escaped its layer partition')
            slot.key, slot.generation = key, generation
            if key is not None:
                cache._by_key[key] = slot
        slot.touched = touched
    clock = snapshot['clock']
    if type(clock) is not int or clock < max((r[2] for r in rows), default=0):
        raise ValueError('Warm LRU clock is inconsistent')
    cache._clock = clock
    cache.verify_resident()


class WarmPersistentExpertSlots(PersistentExpertSlots):
    """Keep the last drained metadata alongside the original physical arena."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._warm_snapshot = None

    def begin_request(self, request_id):
        request = super().begin_request(request_id)
        try:
            if self._warm_snapshot is not None:
                _restore_metadata(request.cache, self._warm_snapshot)
        except BaseException:
            self._poisoned = True
            raise
        return request

    def end_request(self, request, *, drain_predictor):
        cache = self._request_cache(request)
        if self.poisoned:
            raise RuntimeError('Poisoned request cannot commit warm metadata')
        self._require_no_leases(cache)
        self._drain_predictor(drain_predictor)
        self._require_no_leases(cache)
        try:
            if self.poisoned:
                raise RuntimeError('Predictor drain left a poisoned request')
            if not cache.closed:
                cache.close()
            self._require_drained_cache(cache)
            if self.poisoned:
                raise RuntimeError('Transport poisoned after drain')
            snapshot = _checked_snapshot(cache)
        except BaseException:
            self._poisoned = True
            raise
        self._warm_snapshot = snapshot
        self._drop_request(request)

    def reset_stream(self):
        self._check_open()
        if self.poisoned or self._active is not None:
            raise RuntimeError('Cannot reset active or poisoned arena')
        self._warm_snapshot = None

    def snapshot_metadata(self):
        self._check_open()
        if self._active is not None or self.poisoned:
            raise RuntimeError('Checkpoint requires an idle healthy arena')
        return self._warm_snapshot

    def restore_checkpoint(self, snapshot, *, observe=lambda: None):
        """Repopulate physical nonresident slots from pinned masters before reuse.

        A serialized snapshot alone never establishes GPU residency.  This
        performs and waits for every required copy before publishing metadata.
        It is setup/recovery work, not part of a measured request.
        """
        self._check_open()
        if self._active is not None or self.poisoned or self._warm_snapshot is not None:
            raise RuntimeError('Checkpoint restore requires a fresh idle arena')
        rows = snapshot.get('slots')
        clock = snapshot.get('clock')
        if not isinstance(rows, (tuple, list)) or len(rows) != SLOTS or type(clock) is not int or clock < 0:
            raise ValueError('Malformed checkpoint geometry')
        canonical, seen = [], set()
        layer_by_index = [layer for layer, count in COUNTS.items() for _ in range(count)]
        for index, row in enumerate(rows):
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ValueError('Malformed checkpoint slot')
            key, generation, touched = row
            if key is not None:
                if (not isinstance(key, (tuple, list)) or len(key) != 2 or
                        any(type(x) is not int for x in key)):
                    raise ValueError('Malformed checkpoint expert')
                key = tuple(key)
                if key[0] != layer_by_index[index] or not 0 <= key[1] < 64 or key in seen:
                    raise ValueError('Invalid checkpoint expert mapping')
                seen.add(key)
            if (type(generation) is not int or generation < 0 or type(touched) is not int or
                    not 0 <= touched <= clock):
                raise ValueError('Invalid checkpoint generation or LRU clock')
            if index < 64 and (key != (1, index) or generation != 1):
                raise ValueError('Checkpoint resident prefix differs')
            canonical.append((key, generation, touched))
        transport = None
        try:
            # The persistent expert tensors are allocated in inference mode.
            # Restore executes on the arena's owner thread, outside a model
            # forward, so it must enter that mode explicitly for the copies.
            import torch
            with torch.inference_mode():
                observe()
                transport = self._transport_factory('checkpoint-restore')
                copied = 0
                for index, (key, _, _) in enumerate(canonical[64:], start=64):
                    if key is not None:
                        observe()
                        transport.start(self._slots[index], key).synchronize()
                        copied += 1
                transport.close()
                observe()
        except BaseException:
            self._poisoned = True
            self._safe_to_release = False
            if transport is not None and not getattr(transport, 'closed', False):
                self._failed_transport = transport
            raise
        self._warm_snapshot = {'clock': clock, 'slots': tuple(canonical)}
        return {'experts_loaded': copied, 'bytes_loaded': copied * self.slot_bytes}


def _warm_validate_request(cache, depth):
    if depth != DEPTH:
        raise ValueError('Unexpected resident depth')
    cache.verify_resident()
    for layer, group in cache._layer_slots.items():
        if any(slot.key is not None and slot.key[0] != layer for slot in group):
            raise RuntimeError('Cache mapping escaped its layer')


def prepare():
    """Reuse the reviewed 24 GB arena code with explicit895 layer counts."""
    source = textwrap.dedent(inspect.getsource(old.previous.allocate_expert_cache))
    before = 'plan.total_gpu_limit != 13_000_000_000'
    after = 'plan.total_gpu_limit != 24_000_000_000'
    if source.count(before) != 1:
        raise RuntimeError('Original allocator budget check changed')
    namespace = dict(old.previous.allocate_expert_cache.__globals__, os=os,
                     SLOT_COUNT=SLOTS, LAYER_SLOT_COUNTS=slot_counts())
    exec(compile(source.replace(before, after, 1), __file__ + '<allocator>', 'exec'), namespace)
    allocator = namespace['allocate_expert_cache']
    def clone(fn, **bindings):
        return FunctionType(fn.__code__, dict(fn.__globals__, **bindings),
                            fn.__name__, fn.__defaults__, fn.__closure__)
    seed = clone(old.resident_seed_class, _depth=lambda n: DEPTH if n == DEPTH else _bad_depth(),
                 slots=slots)(DEPTH)
    initialize = clone(old._initialize, slots=slots, validate_plan=validate_plan,
                       PersistentExpertSlots=WarmPersistentExpertSlots)
    raw = textwrap.dedent(inspect.getsource(old._request.__wrapped__))
    raw = raw.replace('@contextmanager\n', '', 1)
    original = ("        if (set(cache._by_key)!=expected_resident_keys(depth)\n"
                "                or any(slot.key is not None for slot in cache._slots[64*depth:])):\n"
                "            raise RuntimeError('Only the explicit resident prefix may survive logical reset')\n"
                "        cache.verify_resident();state['remaining_layers_cold']=True")
    replacement = "        _warm_validate_request(cache,depth);state['remaining_layers_cold']=False"
    if raw.count(original) != 1:
        raise RuntimeError('Old request reset contract changed')
    ns = dict(old._request.__wrapped__.__globals__, slots=slots,
              _warm_validate_request=_warm_validate_request)
    exec(compile(raw.replace(original, replacement, 1), __file__+'<request>', 'exec'), ns)
    request = contextmanager(ns['_request'])
    return dict(allocator=allocator, seed=seed, initialize=initialize, request=request)


def _bad_depth():
    raise ValueError('Expected resident depth 1')


@contextmanager
def installed():
    """Inject into the existing worker while preserving its original modules."""
    from . import gamma_13g_experiment_v2 as gamma, cpu_fast_runtime as fast
    from . import layer_lru_13g_cache as layer, cpu_pooled_fences as pooled
    from . import cache_transfer_probe as probe
    if probe.enforce_device_limit is not p75.enforce_device_limit or probe.TOTAL_LIMIT_BYTES != p75.GPU_LIMIT:
        raise RuntimeError('Enter the existing 24 GB memory guard first')
    prepared = prepare()
    old_class = layer.cache_class
    def cache_class(base, policy='layer'):
        if policy != 'layer':
            raise ValueError('Only per-layer LRU is supported')
        return type('PaperResident'+base.__name__, (prepared['seed'], old_class(base, policy)),
                    {'__module__': __name__})
    bindings = ((gamma, 'memory_plan', memory_plan), (gamma, 'validate_plan', validate_plan),
        (fast, 'checked_context', partial(old._checked_context, SLOTS)),
        (old.runtime, 'initialize_persistent_slots', partial(prepared['initialize'], DEPTH, prepared['allocator'])),
        (old.runtime, 'install_persistent_lru', partial(prepared['request'], DEPTH)),
        (layer, 'allocate_expert_cache', prepared['allocator']), (layer, 'SLOT_COUNT', SLOTS),
        (layer, 'LAYER_SLOT_COUNTS', slot_counts()), (layer, 'cache_class', cache_class),
        (pooled, 'MAX_SLOTS', SLOTS))
    saved = [(module, name, getattr(module, name)) for module, name, _ in bindings]
    try:
        for module, name, selected in bindings:
            setattr(module, name, selected)
        yield {'slots': SLOTS, 'payload_bytes': CACHE_BYTES, 'layer_slot_counts': slot_counts(),
               'sample_limit_bytes': p75.GPU_LIMIT, 'resident_layers': [1]}
    finally:
        for module, name, selected in reversed(saved):
            setattr(module, name, selected)
