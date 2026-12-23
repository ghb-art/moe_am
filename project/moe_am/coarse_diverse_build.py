"""Build and audit the CPU-only diverse split bank from a frozen selection.

Only new source records are written. The sealed original bank remains shared.
The caller must provide the private lease and enforce the CPU/memory/I/O limits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import time

import numpy as np

from .common import atomic_json, check_lease, now, read_json, sha_file
from .coarse_diverse_storage import _old_files, export_split_bank, load_split_bank
from .fine_sim_lru_replay import load_fixed_bank, stable_coordinate
from .fine_sim_lru_state import FineState
from .wildchat_bank import _selected_arrays, _trace_keys, raw_bf16

ROOT = Path('/opt/moe/data/results/deepseek_coarse_diverse_2000_v1')
OLD = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/bank_1024')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'


def _memory():
    result = {'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024}
    try:
        for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
            if line.startswith(('Rss:', 'Pss:')):
                key, value, _ = line.split()
                result[key[:-1].lower() + '_bytes'] = int(value) * 1024
    except FileNotFoundError:
        pass
    for label, choices in {
        'cgroup_memory_current': ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
        'cgroup_memory_peak': ('/sys/fs/cgroup/memory.peak', '/sys/fs/cgroup/memory/memory.max_usage_in_bytes'),
        'cgroup_memory_max': ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'),
        'cgroup_memory_events': ('/sys/fs/cgroup/memory.events', '/sys/fs/cgroup/memory/memory.failcnt'),
    }.items():
        result[label] = None
        for name in choices:
            path = Path(name)
            if path.is_file():
                result[label] = {'path': name, 'value': path.read_text().strip()}
                break
    return result


def _selection(path, old):
    doc = read_json(path)
    rows = doc.get('representatives')
    if (not doc.get('passed') or doc.get('threshold_strict') != .9
            or doc.get('capacity_requested') != 2000 or doc.get('model_revision') != REVISION
            or not isinstance(rows, list) or len(rows) != doc.get('selected_count')
            or not 1 <= len(rows) <= 2000):
        raise ValueError('Selection identity, strict threshold or count differs')
    source_path = Path(doc['source_manifest'])
    if sha_file(source_path) != doc['source_manifest_sha256']:
        raise ValueError('Source manifest identity changed')
    source = read_json(source_path)
    if (not source.get('passed') or source.get('model_revision') != REVISION
            or source.get('request_count') != 800 or len(source['traces']) != 800):
        raise ValueError('Source manifest is not the frozen 800-request pool')
    if sha_file(old / 'manifest.json') != doc['source_bank_manifest_sha256']:
        raise ValueError('Original bank manifest differs from selection')
    if sha_file(old / 'coordinates.json') != doc['source_coordinates_sha256']:
        raise ValueError('Original bank coordinates differ from selection')
    originals = read_json(old / 'coordinates.json')
    sources = {str(x['id']): x for x in source['traces']}
    if len(sources) != len(source['traces']):
        raise ValueError('Source request IDs are not unique')
    coordinates, retained, added = set(), [], []
    for rank, row in enumerate(rows):
        coordinate = stable_coordinate(row)
        if (coordinate in coordinates or row.get('selection_rank') != rank
                or type(row.get('decode_step')) is not int or row['decode_step'] < 1):
            raise ValueError('Selection has duplicated or malformed coordinates/ranks')
        coordinates.add(coordinate)
        item = sources.get(row['request_id'])
        if item is None or row['decode_step'] >= item['n_decode']:
            raise ValueError('Selection is outside the frozen source request')
        for field in ('category', 'document_group', 'trace_path', 'trace_sha256'):
            if row.get(field) != item.get(field):
                raise ValueError('Selected row source differs: ' + field)
        index = row.get('old_bank_row')
        if index is None:
            added.append(row)
        else:
            if type(index) is not int or not 0 <= index < len(originals):
                raise ValueError('Bad original row index')
            saved = originals[index]
            if stable_coordinate(saved) != coordinate or any(saved.get(k) != row.get(k) for k in
                    ('category', 'document_group', 'trace_path', 'trace_sha256')):
                raise ValueError('Original row reference differs from selection')
            retained.append(index)
    if len(set(retained)) != len(retained):
        raise ValueError('Repeated original source row')
    return doc, rows, retained, added


def _source_audit(bank, coords, selected, guard):
    by_coord = {stable_coordinate(x): x for x in selected}
    if len(by_coord) != len(selected) or len(coords) != len(selected):
        raise ValueError('Selection and loaded bank sizes differ')
    grouped = defaultdict(list)
    for i, c in enumerate(coords):
        row = by_coord.get(stable_coordinate(c))
        if row is None:
            raise ValueError('Loaded bank contains an unselected coordinate')
        for name in ('category', 'document_group', 'trace_path', 'trace_sha256'):
            if c.get(name) != row.get(name):
                raise ValueError('Loaded bank provenance differs: ' + name)
        grouped[row['trace_path']].append((i, row))
    trace_shas = {}
    for path, members in sorted(grouped.items()):
        guard()
        digest = sha_file(path)
        if any(x['trace_sha256'] != digest for _, x in members):
            raise ValueError('Source trace SHA mismatch: ' + path)
        trace_shas[path] = digest
        a, m = raw_bf16(path, 'a'), raw_bf16(path, 'ffn')
        ka, km, flags = _trace_keys(path, len(a))
        for i, row in members:
            u = row['decode_step']
            checks = ((bank['values_a'][i], a[u]), (bank['values_m'][i], m[u]),
                      (bank['keys_a'][:, i].view(np.uint32), ka[u].view(np.uint32)),
                      (bank['keys_m'][:, i].view(np.uint32), km[u].view(np.uint32)),
                      (bank['flags'][:, i], flags[u]))
            if any(not np.array_equal(left, right) for left, right in checks):
                raise ValueError('Loaded row differs bitwise from source: ' + repr(stable_coordinate(row)))
        del a, m, ka, km, flags
    return {'rows_checked': len(coords), 'distinct_trace_count': len(grouped),
            'trace_sha256': trace_shas, 'fields': ['values_a_bf16', 'values_m_bf16',
                                                    'keys_a_fp32', 'keys_m_fp32', 'flags']}


def _similarity(bank, coords, guard, threshold=.9, block=64):
    """Independently examine all runtime keys, in bounded FP64 blocks."""
    n = len(coords)
    if n < 2:
        return {'pairs_checked': 0, 'nearest_mean': None, 'nearest_max': None}
    norms = []
    for name in ('keys_a', 'keys_m'):
        key = bank[name]
        norm = np.empty((25, n), np.float64)
        for layer in range(25):
            guard()
            for start in range(0, n, block):
                x = key[layer, start:start+block].astype(np.float64)
                norm[layer, start:start+len(x)] = np.sqrt(np.einsum('ij,ij->i', x, x, optimize=False))
        if not np.isfinite(norm).all() or (norm == 0).any():
            raise ValueError('Loaded bank contains invalid match keys')
        norms.append(norm)
    nearest = np.full(n, -np.inf, np.float64)
    pair_count = 0
    # Work with one source block and one target block, avoiding N x N storage.
    for i in range(0, n, block):
        guard()
        ni = min(block, n-i)
        for j in range(i, n, block):
            guard()
            nj = min(block, n-j)
            score = np.zeros((ni, nj), np.float64)
            for branch, name in enumerate(('keys_a', 'keys_m')):
                for layer in range(25):
                    x = bank[name][layer, i:i+ni].astype(np.float64)
                    y = bank[name][layer, j:j+nj].astype(np.float64)
                    score += (x @ y.T) / (norms[branch][layer, i:i+ni, None]
                                           * norms[branch][layer, None, j:j+nj])
            score *= 1.0 / 50.0
            if not np.isfinite(score).all():
                raise ValueError('Nonfinite runtime bank similarity')
            if i == j:
                np.fill_diagonal(score, -np.inf)
                pair_count += ni * (ni - 1) // 2
            else:
                pair_count += ni * nj
            if np.max(score, initial=-np.inf) >= threshold:
                raise ValueError('Runtime bank includes a pair at or above strict 0.9')
            nearest[i:i+ni] = np.maximum(nearest[i:i+ni], score.max(axis=1))
            if i != j:
                nearest[j:j+nj] = np.maximum(nearest[j:j+nj], score.max(axis=0))
    if pair_count != n*(n-1)//2 or not np.isfinite(nearest).all():
        raise ValueError('Incomplete all-pairs similarity audit')
    return {'pairs_checked': pair_count, 'nearest_mean': float(nearest.mean()),
            'nearest_max': float(nearest.max()), 'threshold_strict': threshold,
            'formula': 'FP64 mean of 25 attention and 25 MoE normalized key cosines'}


def _consumer_audit(bank, coords, guard):
    """Compare real FineState selection/value views with a separate FP32 oracle."""
    state = FineState(bank, coords, mode='coarse_only')
    n = len(coords)
    queries = sorted({int(x) for x in np.linspace(0, n-1, min(4, n), dtype=np.int64)})
    checked = 0
    for li in range(25):
        guard()
        for index in queries:
            qa, qm = bank['keys_a'][li, index], bank['keys_m'][li, index]
            for exclude_source in (False, True):
                request = coords[index]['request_id'] if exclude_source else '__audit_request__'
                group = coords[index]['document_group'] if exclude_source else '__audit_group__'
                scores = (np.dot(bank['keys_a'][li], qa) + np.dot(bank['keys_m'][li], qm)) * np.float32(.5)
                legal = np.array([c['request_id'] != request and c['document_group'] != group for c in coords])
                if not legal.any():
                    continue
                scores[~legal] = -np.inf
                best = int(np.argmax(scores))  # bank is canonical coordinate order
                actual = state.match(li, qa, qm, request_id=request, group=group, step=1)
                if (actual['source'] != 'coarse' or actual['row'] != best
                        or stable_coordinate(actual['coordinate']) != stable_coordinate(coords[best])
                        or actual['score'] != float(scores[best])):
                    raise ValueError('FineState match differs from independent query oracle')
                m, a = state.values(actual, li+2)
                if not (np.array_equal(m, bank['values_m'][best, li])
                        and np.array_equal(a, bank['values_a'][best, li+1])):
                    raise ValueError('FineState selected values differ from source row')
                checked += 1
    return {'checked_queries': checked, 'layers_checked': 25, 'queries_per_layer': len(queries),
            'includes_request_and_group_exclusion': True,
            'scope': 'sampled real FineState matching and raw BF16 value retrieval; no model forward'}


def run(lease):
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only build cannot start with initialized CUDA')
    guard = lambda: check_lease(lease)
    guard()
    started = time.monotonic()
    selection_path, bank_dir = ROOT / 'selection.json', ROOT / 'bank'
    selection_hash = sha_file(selection_path)
    _, rows, retained, added = _selection(selection_path, OLD)
    before = _old_files(OLD)
    if not bank_dir.exists():
        guard()
        if added:
            new_coords, new_arrays = _selected_arrays(added, guard=guard)
        else:
            import torch
            new_coords, new_arrays = [], {'keys_a': torch.empty((25, 0, 64), dtype=torch.float32),
                'keys_m': torch.empty((25, 0, 64), dtype=torch.float32),
                'values_a': torch.empty((0, 26, 2048), dtype=torch.bfloat16),
                'values_m': torch.empty((0, 26, 2048), dtype=torch.bfloat16),
                'flags': torch.empty((25, 0), dtype=torch.uint8)}
        export_split_bank(bank_dir, OLD, retained, new_arrays, new_coords)
        del new_arrays, new_coords
    guard()
    bank, coords, storage = load_split_bank(bank_dir)
    source = _source_audit(bank, coords, rows, guard)
    similarity = _similarity(bank, coords, guard)
    consumer = _consumer_audit(bank, coords, guard)
    guard()
    after = _old_files(OLD)
    if before != after or sha_file(selection_path) != selection_hash:
        raise ValueError('Original bank or frozen selection changed during build')
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU-only build unexpectedly initialized CUDA')
    result = {'passed': True, 'at': now(), 'model_revision': REVISION,
              'selection_sha256': selection_hash, 'worker_sha256': sha_file(__file__),
              'selected_count': len(rows), 'retained_old_count': len(retained),
              'new_count': len(added), 'old_bank_files_before_after': before,
              'old_bank_unchanged': True, 'old_bank_reused_without_disk_copy': True,
              'storage': storage, 'source_audit': source, 'similarity': similarity,
              'consumer_audit': consumer, 'memory': _memory(),
              'elapsed_seconds': time.monotonic()-started,
              'cuda_initialized': bool(torch.cuda.is_initialized())}
    report = ROOT / 'build_report.json'
    if report.exists():
        raise FileExistsError('Build report already exists; preserve previous result')
    atomic_json(report, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lease', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.lease)
    print(json.dumps({'passed': result['passed'], 'selected_count': result['selected_count'],
                      'nearest_max': result['similarity']['nearest_max']}))


if __name__ == '__main__':
    main()
