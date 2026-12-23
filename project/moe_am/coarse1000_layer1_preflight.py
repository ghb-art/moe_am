"""Read-only resource and input preflight for the 1--26 layer coarse bank.

This module never creates an experiment directory, starts a worker, deletes a
file, or grants a platform lease. A successful budget check is necessary but
is not an authorization to run: the normal platform guard remains required.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

FLOOR = 20 << 30
RUN_LIMIT = 56 << 20
GLOBAL_LIMIT = 36 << 30
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
BUILD = SOURCE / 'collection/build/trace_manifest_0800.json'
VALIDATION = SOURCE / 'collection/validation/trace_manifest.json'
RESULTS = Path('/opt/moe/data/results')
EXECUTION = Path('/opt/moe/data/execution')


def input_counts(build: dict, validation: dict) -> dict:
    """Check sealed manifest identities and compute sidecar payload bounds."""
    for obj, kind, count in ((build, 'build', 800), (validation, 'validation', 80)):
        traces = obj.get('traces')
        if (obj.get('passed') is not True or obj.get('kind') != kind
                or obj.get('model_revision') != REVISION or not isinstance(traces, list)
                or obj.get('request_count') != count or len(traces) != count):
            raise ValueError('Source manifest identity/count mismatch: ' + kind)
        if any(type(row.get('n_decode')) is not int or not 0 <= row['n_decode'] <= 64
               or not row.get('id') or not row.get('document_group') for row in traces):
            raise ValueError('Invalid request identity, group or decode count')
        if len({r['id'] for r in traces}) != count:
            raise ValueError('Duplicate request identity')
    bt, vt = build['traces'], validation['traces']
    if ({r['id'] for r in bt} & {r['id'] for r in vt}
            or {r['document_group'] for r in bt} & {r['document_group'] for r in vt}):
        raise ValueError('Build and validation sets overlap')
    decode = sum(r['n_decode'] for r in bt)
    return {'build_requests': len(bt), 'build_decode': decode,
            'validation_requests': len(vt), 'validation_decode': sum(r['n_decode'] for r in vt),
            'layer1_two_fp32_keys_max_bytes': decode * 2 * 64 * 4,
            'selected_m0_union_max_bytes': 2000 * 2048 * 2}


def check_budget(*, free_bytes: int, global_bytes: int, planned_bytes: int = RUN_LIMIT) -> dict:
    """Require the complete proposed output reserve above the 20 GiB floor."""
    if any(type(n) is not int or n < 0 for n in (free_bytes, global_bytes, planned_bytes)):
        raise ValueError('Budget values must be nonnegative integer bytes')
    if planned_bytes > RUN_LIMIT:
        raise ValueError('Requested output exceeds approved 56 MiB')
    free_shortfall = max(0, FLOOR + planned_bytes - free_bytes)
    global_shortfall = max(0, global_bytes + planned_bytes - GLOBAL_LIMIT)
    return {'passed': free_shortfall == 0 and global_shortfall == 0,
            'free_bytes': free_bytes, 'floor_bytes': FLOOR, 'planned_bytes': planned_bytes,
            'free_shortfall_bytes': free_shortfall, 'global_bytes': global_bytes,
            'global_limit_bytes': GLOBAL_LIMIT, 'global_shortfall_bytes': global_shortfall}


def inspect() -> dict:
    """Inspect current state without writing or starting any process."""
    from .gamma_gc_budget_guard_v1 import tree_bytes
    with BUILD.open(encoding='utf-8') as stream:
        build = json.load(stream)
    with VALIDATION.open(encoding='utf-8') as stream:
        validation = json.load(stream)
    total = tree_bytes(RESULTS) + tree_bytes(EXECUTION)
    return {'inputs': input_counts(build, validation),
            'budget': check_budget(free_bytes=shutil.disk_usage('/data').free, global_bytes=total),
            'platform_admission_checked': False}
