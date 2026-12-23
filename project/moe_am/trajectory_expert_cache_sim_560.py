"""Logical 560-slot replay for the existing, fixed 24 GB expert layout.

Physical MoE layers 1--3 each start with their 64 routed experts resident;
layers 4--26 each have 16 empty slots at the beginning of every request.  This
models an already completed one-time initialization. Its 192 initial transfers
are reported separately and excluded from decode misses/loads.  It has no
prefill, prefetch, timed H2D, GPU execution, or cross-request warm-cache model.

The frozen 256-slot simulator is reused with the 560-slot capacities.  Its
policy state and victim selection are strictly per-layer, so replacing the
first three layers' cold-start counts by always-resident counts cannot affect
any other layer.  Those first layers have capacity 64 and can never evict;
their native route observations still update history exactly as before.  The
frozen source identity is checked before calling it so the independence
argument cannot silently become stale.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import trajectory_expert_cache_sim as base

BASE_SHA256 = '104991f8c8a4d4eec8d31a88dc8408a0a8bfc0b43ef90a8cdd4718433ccf1753'
CAPACITIES = {layer: (64 if layer <= 3 else 16) for layer in range(1, 27)}
RESIDENT_LAYERS = (1, 2, 3)
NONRESIDENT_LAYERS = tuple(range(4, 27))
EXPERT_BYTES_BF16 = 17_301_504
INITIAL_EXPERTS = 3 * 64


def _check_frozen_base():
    path = Path(base.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA256:
        raise RuntimeError('Frozen layer-independent base simulator changed')


def _aggregate(rows, request, *, selected_layers):
    selected = [r for r in rows if r['request_id'] == request['request_id']
                and r['policy'] == request['policy'] and r['scope'] == request['scope']
                and r['layer'] in selected_layers]
    if len(selected) != len(selected_layers):
        raise RuntimeError('Missing or duplicate physical layer result')
    totals = {key: sum(r[key] for r in selected) for key in base._metrics()}
    return {'request_id': request['request_id'], 'document_group': request['document_group'],
            'category': request['category'], 'policy': request['policy'], 'scope': request['scope'],
            'decode_steps': request['decode_steps'], 'physical_layers': len(selected_layers), **totals,
            'hit_rate': totals['hits'] / totals['expert_requests'] if totals['expert_requests'] else None,
            'all_six_ready_rate': totals['all_six_ready'] / totals['tokens'] if totals['tokens'] else None}


def replay(rows, *, prior, policies=base.POLICIES, recent_window=8, audit_sink=None):
    """Replay identical native routes and causal policies on the 560 layout.

    ``prior`` is the sealed independent training prior with layers 1--26.  The
    original request/doc-group exclusion and all causal rules remain in force.
    ``request_rows`` covers all layers; ``nonresident_request_rows`` excludes
    the three permanent layers. ``layer_rows`` provides full physical detail.
    No output is a measured expert copy, live ready time, or model latency.
    """
    _check_frozen_base()
    if sum(CAPACITIES.values()) != 560 or any(CAPACITIES[l] != 64 for l in RESIDENT_LAYERS):
        raise RuntimeError('The frozen 560-slot layout changed')
    out = base.replay(rows, prior=prior, capacities=CAPACITIES, policies=policies,
                      recent_window=recent_window, audit_sink=audit_sink)
    for result in out['layer_rows']:
        if result['layer'] not in RESIDENT_LAYERS:
            continue
        # 64 available experts and a complete 64-slot permanent partition imply
        # every valid native Top-6 is a hit; no transfer or victim is needed.
        if result['capacity'] != 64 or result['evictions'] or result['victim_management_ns']:
            raise RuntimeError('A permanent expert layer unexpectedly had an eviction')
        n = result['expert_requests']
        result.update(hits=n, misses=0, modeled_demand_loads=0,
                      all_six_ready=result['tokens'],
                      hit_rate=1.0 if n else None,
                      all_six_ready_rate=1.0 if result['tokens'] else None)
    original_requests = out['request_rows']
    out['request_rows'] = [_aggregate(out['layer_rows'], r, selected_layers=tuple(CAPACITIES))
                           for r in original_requests]
    out['nonresident_request_rows'] = [_aggregate(out['layer_rows'], r, selected_layers=NONRESIDENT_LAYERS)
                                       for r in original_requests]
    out['schema'] = 'trajectory-expert-cache-sim-560-v1'
    out['layout'] = {'physical_layers': list(CAPACITIES), 'slots': 560,
                     'resident_layers': list(RESIDENT_LAYERS),
                     'nonresident_layers': list(NONRESIDENT_LAYERS),
                     'initial_resident_experts': INITIAL_EXPERTS,
                     'initial_expert_payloads_not_in_decode_loads': INITIAL_EXPERTS,
                     'theoretical_initial_payload_bytes_not_in_decode_loads': INITIAL_EXPERTS * EXPERT_BYTES_BF16,
                     'all_slots_payload_bytes_bf16': 560 * EXPERT_BYTES_BF16,
                     'nonresident_slots_cold_each_request': True,
                     'resident_slots_persist_each_request': True,
                     'actual_physical_transfers_measured': False}
    out['assumptions'].update(initial_resident_three_layers=True,
        cold_each_request='only layers 4--26; permanent layers remain logically resident',
        physical_copy_or_time_measured=False,
        first_three_counts_method='mathematically equivalent full residency; per-layer state is independent')
    return out
