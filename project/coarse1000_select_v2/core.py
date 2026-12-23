"""DRAFT CPU selection adapter; does not launch, authenticate, or publish.

An independently guarded owner must bind current sources, validate model and
all old/new receipts, load the original keys via frozen ``source_pool``, and
provide lease and storage guards plus exclusive atomic output publication.
No code here creates or modifies the old supplement completion marker.
"""
from __future__ import annotations

from copy import deepcopy

from moe_am.common import digest
from moe_am.coarse1000_layer1_population import summarize_population
from moe_am.coarse1000_layer1_select import valid_rows
from moe_am.coarse1000_layer1_select_worker import run_selection
from coarse1000_resume_v2.mixed_join import prepare_join_mixed, legacy_arrays_from_catalog

from .binding import make_binding


def build_and_select(*, keys25, rows, source_items, source_counts, legacy_catalog,
                     load_legacy, load_resumed, load_source_coordinates,
                     verified_evidence, guard, budget, checkpoint=None,
                     resume_state=None, capacity=1000, quota=25):
    """Run unchanged exact selector after a provenance-checked mixed join.

    This is a computational primitive, *not* a launcher or completion proof.
    Owner must separately verify all 711 old and 89 new request receipts,
    hash/cgroup/source and the released continuation GPU owner. The prefix
    catalog must already be checked against the fixed checkpoint's embeddings.
    The injected loaders must independently bind every row to verified hashes.
    """
    if not callable(guard) or not callable(budget):
        raise ValueError('Explicit resource and lease guards required')
    if not isinstance(verified_evidence,dict) or verified_evidence.get('identity') != digest(
            {k:v for k,v in verified_evidence.items() if k!='identity'}):
        raise ValueError('Selection evidence binding differs')
    if (capacity != verified_evidence.get('capacity') or quota != verified_evidence.get('quota')
            or verified_evidence.get('target_layers') != list(range(1,27))):
        raise ValueError('Selection parameters differ from frozen binding')
    if not isinstance(source_counts,dict) or not isinstance(source_counts.get('by_request'),list):
        raise ValueError('Source population audit is missing')
    guard(); budget(2 << 20)
    dictionary=legacy_arrays_from_catalog(legacy_catalog)
    keys26, valid, join_audit=prepare_join_mixed(keys25, rows, source_items,
        load_legacy=load_legacy,load_resumed=load_resumed,
        load_source_coordinates=load_source_coordinates,legacy_dictionary=dictionary,
        guard=guard,prefix_count=711)
    # This intentionally uses the same final filter as frozen run_selection;
    # nonfinite values and zero-norm keys are never silently made valid.
    final_valid=valid_rows(keys26,valid,guard=guard)
    population=summarize_population(source_counts['by_request'],rows,valid,final_valid)
    del final_valid
    output,coverage=run_selection(keys26,rows,valid,
        source_manifest_sha256=verified_evidence['build_manifest_sha256'],
        binding=verified_evidence['identity'],guard=guard,checkpoint=checkpoint,
        resume_state=resume_state,capacity=capacity,quota=quota)
    guard()
    counts=deepcopy(source_counts);counts.pop('by_request')
    output.update(run_identity=verified_evidence['identity'], selection_evidence=verified_evidence,
                  source_counts=counts,population=population,join_audit=join_audit,
                  validation_manifest_sha256=verified_evidence['validation_manifest_sha256'],
                  legacy_supplement_marker_created=False,
                  continuation_keys='original request/decode-position FP32 bits')
    return output,coverage
