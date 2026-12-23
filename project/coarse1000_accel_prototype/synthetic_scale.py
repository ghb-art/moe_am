"""CPU-only geometry smoke for the conservative blocked-gain prototype.

The values and source identities are synthetic.  This is not a formal
benchmark, a substitute for full-pool validation, or a model experiment.
Run only in the active experiment's existing CPU/4-GiB cgroup with its lease.
"""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from .exact_blocked import original_row_gains_with_shared_queries
from moe_am.coarse1000_layer1_select import CoverageEngine
from moe_am.common import check_lease
from moe_am.wildchat_bank import CATEGORIES


def main():
    lease = os.environ['COARSE1000_LEASE']
    guard = lambda: check_lease(lease)
    guard()
    maximum = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    if maximum == 'max':
        raise RuntimeError('Expected a bounded CPU experiment cgroup')
    current = int(Path('/sys/fs/cgroup/memory.current').read_text())
    if int(maximum) - current < 1_300_000_000:
        raise RuntimeError('Insufficient cgroup headroom for synthetic keys')
    rows, layers, width, patterns = 50_076, 26, 64, 128
    candidate_count = int(os.environ.get('COARSE1000_SYNTHETIC_CANDIDATES', '8'))
    if not 1 <= candidate_count <= 64:
        raise ValueError('Synthetic candidate count must be in 1..64')
    random = np.random.default_rng(17)
    keys = {}
    for branch in ('a', 'm'):
        guard()
        base = random.normal(size=(layers, patterns, width)).astype(np.float32)
        base = (base / np.linalg.norm(base.astype(np.float64), axis=-1, keepdims=True)).astype(np.float32)
        out = np.empty((layers, rows, width), dtype=np.float32)
        for start in range(0, rows, 2048):
            guard()
            stop = min(rows, start + 2048)
            indices = (np.arange(start, stop) // 63) % patterns
            out[:, start:stop] = base[:, indices]
        keys[branch] = out
    coords, cats, groups = [], [], []
    for i in range(rows):
        request, position = divmod(i, 63)
        coords.append((f'r{request:04d}', position + 1))
        cats.append(CATEGORIES[request % len(CATEGORIES)])
        groups.append(f'g{request:04d}')
    engine = CoverageEngine(keys, coords, cats, groups,
        layers=tuple(range(1, layers + 1)), guard=guard,
        query_block=256, candidate_block=64)
    for index in (0, 63, 126):
        engine.apply(index)
    candidates = np.array([1 + i*63 for i in range(candidate_count)], np.int64)
    started = time.perf_counter()
    single = np.asarray([engine.gains([int(i)])[0] for i in candidates])
    original_seconds = time.perf_counter() - started
    started = time.perf_counter()
    shared = original_row_gains_with_shared_queries(engine, candidates)
    shared_seconds = time.perf_counter() - started
    started = time.perf_counter()
    batch = engine.gains(candidates)
    batch_seconds = time.perf_counter() - started
    guard()
    print(json.dumps({'scope': 'synthetic geometry; not formal or real-pool selection',
        'rows':rows, 'layers':layers, 'width':width, 'candidate_count':len(candidates),
        'original_seconds':original_seconds, 'shared_seconds':shared_seconds,
        'batch_seconds':batch_seconds,
        'bitwise_equal':bool(np.array_equal(single.view(np.uint64), shared.view(np.uint64))),
        'batch_bitwise_equal':bool(np.array_equal(single.view(np.uint64), batch.view(np.uint64))),
        'max_abs_difference':float(np.max(np.abs(single - shared))),
        'process_peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        'cgroup_memory_current_bytes':int(Path('/sys/fs/cgroup/memory.current').read_text()),
        'cgroup_memory_max_bytes':int(maximum),
        'official_acceptance':False}, sort_keys=True))


if __name__ == '__main__':
    main()
