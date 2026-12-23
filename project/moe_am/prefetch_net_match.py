"""Bounded identity-mask reuse for the existing exact CPU joint matcher.

The frozen ``FineState.match`` still performs all per-layer flag checks,
SGEMVs, score arithmetic, stable ties and value selection.  Only the identity
part of legality is cached: coarse identities are fixed within a request and
fine identities are fixed until a complete-token publication or restore.

``installed()`` selects this state only for subsequently constructed
``fifo_capacity_core.FifoHistory`` instances.  It does not edit old modules or
old state instances, build another history, or initialize CUDA.
"""
from __future__ import annotations

from contextlib import contextmanager

from .fine_sim_lru_state import FineState


class OptimizedFineState(FineState):
    """Reuse at most one coarse and one fine identity mask, CPU bool only.

    The parent matcher mutates the array returned by ``_legal`` when applying
    layer-specific flags.  Every call therefore returns a writable *copy* of
    the cached identity mask.  Returning the cache itself would corrupt later
    layers; retaining this small copy is intentional, not an omitted shortcut.
    With the production1024+64 rows the two retained masks total1088bytes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._identity_masks = {"coarse": None, "fine": None}
        self._identity_keys = {"coarse": None, "fine": None}
        self._identity_stats = {"coarse_builds": 0, "coarse_hits": 0,
                                "fine_builds": 0, "fine_hits": 0}

    def _clear_fine_identity(self):
        self._identity_masks["fine"] = None
        self._identity_keys["fine"] = None

    def _legal(self, source, request_id, group, step, cutoff):
        # The original private helper treats every non-coarse source as fine.
        # Preserve that behavior rather than create a new validation boundary.
        area = "coarse" if source == "coarse" else "fine"
        key = ((request_id, group) if area == "coarse" else
               (request_id, group, step, cutoff))
        mask = self._identity_masks[area]
        if mask is None or self._identity_keys[area] != key:
            mask = super()._legal(source, request_id, group, step, cutoff)
            mask.flags.writeable = False
            self._identity_masks[area] = mask
            self._identity_keys[area] = key
            self._identity_stats[area + "_builds"] += 1
        else:
            self._identity_stats[area + "_hits"] += 1
        return mask.copy()

    def commit(self, *args, **kwargs):
        # Invalid or ineligible submissions can still advance sequence/last_seen
        # in the parent.  A finally block also covers a partially failed commit.
        self._clear_fine_identity()
        try:
            return super().commit(*args, **kwargs)
        finally:
            self._clear_fine_identity()

    def restore(self, *args, **kwargs):
        # Two different restored slot sets may legitimately share a sequence.
        # A sequence-only cache key would incorrectly reuse the former mask.
        self._clear_fine_identity()
        try:
            return super().restore(*args, **kwargs)
        finally:
            self._clear_fine_identity()

    def identity_cache_stats(self):
        return dict(self._identity_stats,
                    resident_mask_bytes=sum(mask.nbytes for mask in self._identity_masks.values()
                                            if mask is not None),
                    maximum_mask_bytes=self.n + len(self._active),
                    numerical_matcher_changed=False,
                    writable_per_call_copy=True)

    def memory_bytes(self):
        result = super().memory_bytes()
        cache = self.identity_cache_stats()
        # Account for retained masks independently; no hidden full-key/value
        # library or layer-by-layer mask table is created.
        result["identity_mask_cache_bytes"] = cache["resident_mask_bytes"]
        result["identity_mask_cache_capacity_bytes"] = cache["maximum_mask_bytes"]
        result["metadata_array_bytes"] += cache["resident_mask_bytes"]
        return result


@contextmanager
def installed(enabled=True, *, module=None):
    """Select exact mask reuse while constructing FIFO histories, then restore.

    Usage::

        with installed():
            history.prepare_request(record, prefix, loader=resolver)

    The created state remains optimized after this scope.  Its predictor uses
    the unchanged parent mathematical implementation.  Enter the scope before
    the first prepare; it does not convert an already existing state in-place.
    """
    if not enabled:
        yield {"enabled": False}
        return
    if module is None:
        from . import fifo_capacity_core as module
    previous = module._new_state
    if getattr(previous, "_prefetch_net_identity_cache", False):
        raise RuntimeError("Identity-mask installation cannot be nested")

    def factory(bank, coordinates, capacity, mode, bindings):
        return OptimizedFineState(bank, coordinates,
            mode="coarse_only" if mode == "coarse" else "coarse_recent",
            capacity=capacity, bindings=bindings)

    factory._prefetch_net_identity_cache = True
    module._new_state = factory
    try:
        yield {"enabled": True, "scope": "subsequently constructed FIFO states only",
               "numerical_matcher_changed": False}
    finally:
        changed = module._new_state is not factory
        module._new_state = previous
        if changed:
            raise RuntimeError("Identity-mask factory changed during its scope")
