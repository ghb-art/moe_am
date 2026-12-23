"""Reuse the sealed WildChat source and first-layer keys without copying values.

Call only inside a single-purpose worker.  Source/sidecar/model receipts and
request coordinates are checked by the existing v2 adapter.  The adapter's
computational callback is replaced only in this process and restored even if
loading fails; no frozen project file or prior receipt is modified.
"""
from __future__ import annotations

import threading

_LOCK = threading.Lock()


def load_pool(config=None, *, guard, budget):
    """Return original CPU keys, original row metadata, validity and audit.

    ``config`` is the verified ``coarse1000_select_v2.runner.read_config()``
    identity. ``guard`` and ``budget`` are the active owner's callbacks. The
    returned keys have FP32 shape [26, N, 64]; invalid rows remain present and
    are identified by ``valid_mask``. Rows and indices retain original order.
    No model forward or CUDA initialization occurs in this function.
    """
    if not callable(guard) or not callable(budget):
        raise ValueError('Explicit lease and storage callbacks required')
    from coarse1000_select_v2 import adapter, core, runner
    from coarse1000_resume_v2.mixed_join import prepare_join_mixed, legacy_arrays_from_catalog
    from moe_am.coarse1000_layer1_population import summarize_population
    from moe_am.coarse1000_layer1_select import valid_rows

    if config is None:
        config = runner.read_config()

    def capture(*, keys25, rows, source_items, source_counts, legacy_catalog,
                load_legacy, load_resumed, load_source_coordinates,
                verified_evidence, guard, budget, **kwargs):
        guard(); budget(0)
        dictionary = legacy_arrays_from_catalog(legacy_catalog)
        keys, flags, join = prepare_join_mixed(
            keys25, rows, source_items, load_legacy=load_legacy,
            load_resumed=load_resumed, load_source_coordinates=load_source_coordinates,
            legacy_dictionary=dictionary, guard=guard, prefix_count=711)
        valid = valid_rows(keys, flags, guard=guard)
        population = summarize_population(source_counts['by_request'], rows, flags, valid)
        guard()
        return ({'keys': keys, 'rows': rows, 'valid_mask': valid,
                 'audit': {'source_counts': source_counts, 'join': join,
                           'population': population, 'parent_evidence': verified_evidence}}, None)

    with _LOCK:
        previous = core.build_and_select
        core.build_and_select = capture
        try:
            pool, _ = adapter.compute(config, guard=guard, budget=budget,
                                      checkpoint=None, resume_state=None)
        finally:
            core.build_and_select = previous
    return pool
