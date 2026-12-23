"""BF16 WildChat fixed banks; original exact coverage/query mathematics.

The full candidate values remain request-sharded on disk. Only FP32 keys are
materialized during selection. This module never loads a language model or
starts CUDA, and it never creates an online/fine history.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import resource
import time

import numpy as np

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .coarse_selection import _Selection, _key_views
from .history_bitwidth_codec import raw_bf16

LAYERS = tuple(range(2, 27))
CATEGORIES = ('knowledge', 'math', 'code', 'writing', 'summary',
              'translation', 'planning', 'chat')
ROW_BYTES = 225_792
REPRESENTATIVES = 1024
BANK_LIMIT = 500_000_000
SCHEMA = 'wildchat-bf16-fp32-fixed-bank-v1'


def _spec():
    from . import wildchat_spec
    return wildchat_spec


def _guard(lease):
    check_lease(lease)


def read_input_jsonl(path):
    """Read LF/CRLF records without splitting Unicode inside JSON strings."""
    with Path(path).open('r', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_name('.' + path.name + '.partial')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                                if isinstance(v, (dict, list, tuple)) else v)
                             for k, v in row.items()})
    os.replace(temporary, path)


def memory_snapshot():
    out = {'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
           'gpu': 'not applicable: CPU-only selection/replay'}
    try:
        for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
            if line.startswith(('Rss:', 'Pss:')):
                key, value, _ = line.split()
                out[key[:-1].lower() + '_bytes'] = int(value) * 1024
    except FileNotFoundError:
        pass
    return out


class EightClassSelection(_Selection):
    """Only population/eligibility differ from the frozen three-domain engine.

    Gains, pairwise FP64 dot products and application of a selected record are
    inherited unchanged. All candidates are complete across the supplied layers.
    """
    def __init__(self, keys, valid, coords, request_ids, domains, *,
                 document_groups=None, layers=LAYERS, query_block=256,
                 candidate_block=64, guard=None):
        self.a, self.m = _key_views(keys)
        self.l, self.n, self.e = self.a.shape
        self.valid = np.asarray(valid)
        if self.valid.shape != (self.l, self.n) or self.valid.dtype != np.bool_:
            raise ValueError('Validity must be bool[layer,row]')
        if not self.valid.all():
            raise ValueError('Selection pool must contain only complete valid records')
        self.request_ids = [str(x) for x in request_ids]
        self.domains = [str(x) for x in domains]
        if len(self.request_ids) != self.n or len(self.domains) != self.n:
            raise ValueError('Population labels must identify every source row')
        self.domain_names = sorted(set(self.domains))
        if set(self.domain_names) != set(CATEGORIES):
            raise ValueError('All eight fixed categories must have valid candidates')
        if any(not x for x in self.request_ids):
            raise ValueError('Request ID must be nonempty')
        request_classes = {}
        for rid, category in zip(self.request_ids, self.domains):
            if rid in request_classes and request_classes[rid] != category:
                raise ValueError('A request cannot change category')
            request_classes[rid] = category
        if len(coords) != self.n:
            raise ValueError('Coordinates must identify every source row')
        self.coords = []
        for i, coord in enumerate(coords):
            if isinstance(coord, dict):
                coord = (coord.get('request_id'), coord.get('decode_step'))
            if (not isinstance(coord, (list, tuple)) or len(coord) != 2
                    or str(coord[0]) != self.request_ids[i]
                    or not isinstance(coord[1], (int, np.integer))
                    or isinstance(coord[1], bool) or not 1 <= int(coord[1]) <= 63):
                raise ValueError('Expected original request/decode1..63 coordinates')
            self.coords.append((str(coord[0]), int(coord[1])))
        if any(a >= b for a, b in zip(self.coords, self.coords[1:])):
            raise ValueError('Coordinates must be unique and canonical-sorted')
        self.groups = None if document_groups is None else [str(x) for x in document_groups]
        if self.groups is not None:
            if len(self.groups) != self.n or any(not x for x in self.groups):
                raise ValueError('A group must identify every source row')
            request_groups = {}
            for rid, group in zip(self.request_ids, self.groups):
                if rid in request_groups and request_groups[rid] != group:
                    raise ValueError('A request cannot change group')
                request_groups[rid] = group
        self.layers = tuple(layers)
        if len(self.layers) != self.l or len(set(self.layers)) != self.l:
            raise ValueError('Each physical target layer must have one label')
        if type(query_block) is not int or type(candidate_block) is not int or min(query_block, candidate_block) < 1:
            raise ValueError('Positive tile dimensions required')
        self.qblock, self.cblock = query_block, candidate_block
        self.guard = guard or (lambda: None)
        self.weights = np.zeros((self.l, self.n), np.float64)
        self.best = np.zeros((self.l, self.n), np.float64)
        self.layer_population = []
        self._make_weights()
        self._check_valid_keys()
        self.eligible = np.arange(self.n, dtype=np.int64)
        self.candidate_evaluations = 0

    def _make_weights(self):
        buckets = {category: {} for category in self.domain_names}
        for row, (rid, category) in enumerate(zip(self.request_ids, self.domains)):
            buckets[category].setdefault(rid, []).append(row)
        for layer in range(self.l):
            self.guard()
            for category, requests in buckets.items():
                for rows in requests.values():
                    self.weights[layer, rows] = 1. / (8 * self.l * len(requests) * len(rows))
            self.layer_population.append({'layer': self.layers[layer],
                'valid_queries': self.n,
                'valid_requests_by_domain': {k: len(v) for k, v in buckets.items()},
                'unobserved_domains': []})

    def coverage(self, selected_indices):
        """Original nearest per-layer cosine, augmented with class frequencies."""
        selected = sorted(map(int, selected_indices))
        rank = {int(row): i for i, row in enumerate(selected_indices)}
        self.best.fill(-np.inf)
        owners = np.full((self.l, self.n), -1, np.int32)
        rows, layers = [], []
        for layer in range(self.l):
            for start in range(0, self.n, self.qblock):
                self.guard()
                queries = np.arange(start, min(start + self.qblock, self.n))
                for cs in range(0, len(selected), self.cblock):
                    candidates = np.asarray(selected[cs:cs + self.cblock], np.int64)
                    scores = self._similarity(layer, queries, candidates)
                    pos = np.argmax(scores, axis=1)
                    best = scores[np.arange(len(queries)), pos]
                    proposed = candidates[pos]
                    previous = self.best[layer, queries]
                    old_owner = owners[layer, queries]
                    use = ((best > previous) | ((best == previous)
                           & ((old_owner < 0) | (proposed < old_owner))))
                    self.best[layer, queries[use]] = best[use]
                    owners[layer, queries[use]] = proposed[use]
            for candidate in selected_indices:
                candidate = int(candidate)
                assigned = np.flatnonzero(owners[layer] == candidate)
                similarities = self.best[layer, assigned]
                weights = self.weights[layer, assigned]
                mass = float(weights.sum(dtype=np.float64))
                q = np.quantile(similarities, [.05, .5, .95]) if len(assigned) else (None,) * 3
                rows.append({'layer': self.layers[layer], 'source_row': candidate,
                    'selection_rank': rank[candidate], 'coverage_count': len(assigned),
                    'unique_requests': len({self.request_ids[i] for i in assigned}),
                    'unique_groups': None if self.groups is None else len({self.groups[i] for i in assigned}),
                    'category_counts': dict(Counter(self.domains[i] for i in assigned)),
                    'cos_mean': float(similarities.mean()) if len(assigned) else None,
                    'cos_min': float(similarities.min()) if len(assigned) else None,
                    'cos_max': float(similarities.max()) if len(assigned) else None,
                    'cos_p05': None if not len(assigned) else float(q[0]),
                    'cos_median': None if not len(assigned) else float(q[1]),
                    'cos_p95': None if not len(assigned) else float(q[2]),
                    'weighted_coverage_mass': mass,
                    'weighted_cos_mean': float(np.sum(weights * similarities) / mass) if mass else None})
            scores = self.best[layer]
            distances = np.sqrt(np.maximum(0., 2. - 2. * scores))
            layers.append({**self.layer_population[layer], 'assigned_queries': self.n,
                'uncovered_queries': int((owners[layer] < 0).sum()),
                'cos_mean': float(scores.mean()),
                'weighted_cos_mean': float(np.sum(scores * self.weights[layer]) / self.weights[layer].sum()),
                'cos_p05': float(np.quantile(scores, .05)), 'cos_median': float(np.median(scores)),
                'cos_p95': float(np.quantile(scores, .95)),
                'distance_mean': float(distances.mean()),
                'distance_p95': float(np.quantile(distances, .95))})
        return {'coverage_rows': rows, 'coverage_summary': {
            'layers': layers, 'assignment': 'Nearest raw per-layer joint cosine; canonical coordinate ties',
            'frequency_usage': 'Descriptive only; no frequency term in runtime query score',
            'self_coverage_allowed': True}}


def choose(keys, coords, categories, groups, capacity=REPRESENTATIVES, *,
           guard=None, method='lazy', folder=None, binding=None):
    """Exact greedy, resumable initial gains and lazy heap; no NxN cache."""
    if method not in ('lazy', 'full') or type(capacity) is not int or capacity < 1:
        raise ValueError('Positive capacity and exact lazy/full method required')
    n = len(coords)
    if n < capacity:
        raise ValueError(f'Only {n} complete candidates; need {capacity} distinct representatives')
    engine = EightClassSelection(keys, np.ones((len(keys['a']), n), bool), coords,
                [c[0] for c in coords], categories, document_groups=groups,
                layers=LAYERS if len(keys['a']) == 25 else tuple(range(len(keys['a']))), guard=guard)
    folder = None if folder is None else Path(folder)
    state_path = None if folder is None else folder / 'greedy_checkpoint.json'
    chosen, steps, heap, objective = [], [], [], 0.
    clock = time.perf_counter()

    def checkpoint():
        if folder is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        payload = {'binding': binding, 'chosen': chosen, 'steps': steps,
                   'heap': heap, 'objective': objective,
                   'candidate_evaluations': engine.candidate_evaluations}
        # One atomic publication covers both state and its digest. Python JSON
        # float round-tripping preserves the exact original finite binary64.
        atomic_json(state_path, {'schema': 'wildchat-greedy-checkpoint-v2',
                    'payload': payload, 'payload_sha256': digest(payload),
                    'selected': len(chosen), 'capacity': capacity, 'at': now()})

    if state_path is not None and state_path.exists():
        envelope = read_json(state_path)
        state = envelope.get('payload')
        if (envelope.get('schema') != 'wildchat-greedy-checkpoint-v2'
                or not isinstance(state, dict)
                or envelope.get('payload_sha256') != digest(state)
                or state.get('binding') != binding
                or envelope.get('capacity') != capacity):
            raise ValueError('Greedy checkpoint identity differs')
        chosen, steps, heap, objective = state['chosen'], state['steps'], state['heap'], state['objective']
        # JSON arrays become lists; heap entries must all remain comparable
        # tuples when later pushes use the original (bound,row,version) form.
        heap = [tuple(entry) for entry in heap]
        engine.candidate_evaluations = state['candidate_evaluations']
        for row in chosen:
            engine.apply(row)
    elif method == 'lazy':
        gains_path = None if folder is None else folder / 'initial_gains.npy'
        progress_path = None if folder is None else folder / 'initial_gains.json'
        done = 0
        progress = read_json(progress_path) if progress_path is not None and progress_path.exists() else None
        if progress is not None:
            if progress.get('binding') != binding or progress.get('candidate_count') != n:
                raise ValueError('Initial-gain identity differs')
            done = progress.get('completed_candidates')
            if (type(done) is not int or not 0 <= done <= n
                    or (done != n and done % engine.cblock)):
                raise ValueError('Invalid committed initial-gain prefix')
        if folder is not None and done == 0:
            # No block has been accepted. A kill after scratch creation but
            # before progress publication may leave an incomplete NPY header.
            # Preserve that uncommitted initialization, then recreate scratch;
            # never apply this recovery to a nonzero accepted prefix.
            existing = [p for p in (gains_path, progress_path) if p.exists()]
            if existing:
                evidence = folder / 'uncommitted_initialization'
                evidence.mkdir(exist_ok=True)
                generation = 1
                while (evidence / str(generation)).exists():
                    generation += 1
                target = evidence / str(generation)
                target.mkdir()
                for path in existing:
                    os.replace(path, target / path.name)
                atomic_json(target / 'recovery.json', {'binding': binding,
                    'accepted_candidates': 0, 'reason': 'No accepted initial-gain block',
                    'files': {p.name: sha_file(p) for p in target.iterdir() if p.is_file()}, 'at': now()})
        if folder is not None and done > 0:
            if not gains_path.exists():
                raise ValueError('Accepted initial-gain prefix has missing storage; refusing to restart it')
            gains = np.load(gains_path, mmap_mode='r+')
            if gains.dtype != np.float64 or gains.shape != (n,) or not np.isfinite(gains[:done]).all():
                raise ValueError('Accepted initial-gain storage shape/data differs')
        elif folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            gains = np.lib.format.open_memmap(gains_path, mode='w+', shape=(n,), dtype=np.float64)
            atomic_json(progress_path, {'binding': binding, 'candidate_count': n,
                        'completed_candidates': 0, 'at': now()})
        else:
            gains = np.empty(n, np.float64)
        for start in range(done, n, engine.cblock):
            engine.guard()
            stop = min(n, start + engine.cblock)
            gains[start:stop] = engine.gains(np.arange(start, stop))
            if folder is not None:
                gains.flush()
                atomic_json(progress_path, {'binding': binding, 'candidate_count': n,
                    'completed_candidates': stop, 'elapsed_this_attempt_s': time.perf_counter() - clock,
                    'at': now(), 'note': 'Exact initial gains entail all candidate pairs, no NxN storage'})
        heap = [(-float(gains[i]), int(i), 0) for i in range(n)]
        heapq.heapify(heap)
        checkpoint()
    remaining = np.ones(n, bool)
    remaining[chosen] = False
    try:
        for iteration in range(len(chosen), capacity):
            engine.guard()
            if method == 'full':
                candidates = np.flatnonzero(remaining)
                values = engine.gains(candidates)
                pos = int(np.argmax(values))
                row, gain = int(candidates[pos]), float(values[pos])
            else:
                while True:
                    upper, row, version = heapq.heappop(heap)
                    if version == iteration:
                        gain = -upper
                        break
                    try:
                        gain = float(engine.gains([row])[0])
                        if gain > -upper:
                            raise ArithmeticError('Exact lazy marginal bound increased')
                    except BaseException:
                        # A revoked lease may interrupt a tiled gain. The
                        # popped candidate is still unselected and must remain
                        # in the resumable heap with its previous valid bound.
                        heapq.heappush(heap, (upper, row, version))
                        raise
                    heapq.heappush(heap, (-gain, row, iteration))
            # Record before apply: interruption midway is recovered by replaying
            # the selected prefix from an empty best vector, never a partial one.
            chosen.append(row)
            remaining[row] = False
            objective += gain
            steps.append({'selection_rank': iteration, 'source_row': row,
                          'coordinate': list(coords[row]), 'gain': gain,
                          'cumulative_gain': objective})
            engine.apply(row)
            if (iteration + 1) % 16 == 0 or iteration + 1 == capacity:
                checkpoint()
    except BaseException:
        checkpoint()
        raise
    coverage = engine.coverage(chosen)
    return {'selected_indices': chosen, 'selection_steps': steps, **coverage,
            'selection_summary': {'method': 'exact lazy facility-location' if method == 'lazy' else 'exact full greedy',
                'selected_records': len(chosen), 'eligible_candidates': n,
                'objective': objective, 'population_weight_mass': float(engine.weights.sum()),
                'candidate_gain_evaluations': engine.candidate_evaluations,
                'weighting': 'category1/8, target1/L, requests equal, eligible Tokens equal within request',
                'keys': 'Original FP32; FP64 two-branch dot/equal-mean in selection only',
                'ties': 'request ID lexical, actual decode position',
                'storage': 'FP32 key pool plus O(L*N+N) auxiliaries and bounded score tiles; no NxN cache',
                'elapsed_this_attempt_s': time.perf_counter() - clock,
                'auxiliary_numeric_bytes': int(engine.weights.nbytes + engine.best.nbytes + engine.l * n * 4)}}


def _items(kind, stage=None):
    spec = _spec()
    filename = f'trace_manifest_{stage:04d}.json' if kind == 'build' and stage is not None else 'trace_manifest.json'
    path = spec.ROOT / 'collection' / kind / filename
    manifest = read_json(path)
    if not manifest.get('passed') or manifest.get('model_revision') != spec.REVISION:
        raise ValueError('Committed pinned WildChat trace manifest required')
    rows = sorted(manifest['traces'], key=lambda x: str(x['id']))
    if len({str(row['id']) for row in rows}) != len(rows):
        raise ValueError('Duplicate collected request')
    return rows


def stage_items(stage):
    spec = _spec()
    if stage not in spec.STAGES:
        raise ValueError('Unknown cumulative stage')
    prompts = {row['id']: row for row in read_input_jsonl(spec.ROOT / 'inputs' / 'build.jsonl') if row}
    wanted = {rid for rid, row in prompts.items() if row['stage_rank'] <= stage // 8}
    if len(wanted) != stage:
        raise ValueError('Input stage is not eight equal nested categories')
    items = [dict(row, category=prompts[row['id']]['category'],
                  stage_rank=prompts[row['id']]['stage_rank']) for row in _items('build', stage) if row['id'] in wanted]
    if {row['id'] for row in items} != wanted:
        raise ValueError(f'Stage{stage} collection incomplete')
    return items


def _trace_check(item):
    path = Path(item['trace_path'])
    if path.is_symlink() or sha_file(path) != item['trace_sha256']:
        raise ValueError('Raw trace identity differs: ' + str(item['id']))
    return path


def _trace_keys(path, count):
    from safetensors import safe_open
    with safe_open(path, framework='np') as stream:
        a, m, flags = (stream.get_tensor(name) for name in ('keys_a', 'keys_m', 'flags'))
    if (a.dtype != np.float32 or m.dtype != np.float32 or flags.dtype != np.uint8
            or a.shape != (count, 25, 64) or m.shape != a.shape or flags.shape != (count, 25)):
        raise ValueError('Native FP32 key/status geometry differs')
    return a, m, flags


def pool(items, *, guard=lambda: None):
    """Materialize keys only; inspect source BF16 bit patterns in one request."""
    records, totals = [], Counter()
    for item in items:
        guard()
        path = _trace_check(item)
        d = item['n_decode']
        a, m, flags = _trace_keys(path, d)
        va, vm = raw_bf16(path, 'a'), raw_bf16(path, 'ffn')
        if va.shape != (d, 26, 2048) or vm.shape != va.shape:
            raise ValueError('BF16 physical1..26 branch layout differs')
        finite_a = ((va & np.uint16(0x7f80)) != np.uint16(0x7f80)).all(axis=(1, 2))
        finite_m = ((vm & np.uint16(0x7f80)) != np.uint16(0x7f80)).all(axis=(1, 2))
        keyfinite = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(m).all(axis=(1, 2))
        complete = (flags == np.uint8(0x55)).all(axis=1) & finite_a & finite_m & keyfinite
        totals['recorded_decode'] += d
        totals['excluded_decode0'] += int(d > 0)
        totals['nonfinite_original_value'] += int((~(finite_a & finite_m))[1:].sum())
        totals['invalid_or_incomplete_keys'] += int((~((flags == 0x55).all(axis=1) & keyfinite))[1:].sum())
        valid = np.flatnonzero(complete & (np.arange(d) >= 1))
        records.append((item, valid))
        totals['eligible_candidates'] += len(valid)
        del va, vm, a, m
    n = totals['eligible_candidates']
    ka, km = np.empty((25, n, 64), np.float32), np.empty((25, n, 64), np.float32)
    coordinates, offset = [], 0
    for item, steps in records:
        guard()
        a, m, _ = _trace_keys(item['trace_path'], item['n_decode'])
        size = len(steps)
        ka[:, offset:offset + size] = a[steps].transpose(1, 0, 2)
        km[:, offset:offset + size] = m[steps].transpose(1, 0, 2)
        for step in steps:
            coordinates.append({'request_id': str(item['id']), 'decode_step': int(step),
                'category': item['category'], 'document_group': item['document_group'],
                'trace_path': str(item['trace_path']), 'trace_sha256': item['trace_sha256'],
                'source_metadata_path': item.get('metadata_path')})
        offset += size
        del a, m
    # Only one full key pool is resident. Source keys are reread one request
    # at a time rather than retained as a second library during concatenation.
    records.clear()
    return {'a': ka, 'm': km}, coordinates, dict(totals)


def _selected_arrays(coordinates, *, guard=lambda: None):
    """Copy only chosen whole rows; runtime tie order is coordinate order."""
    import torch
    coordinates = sorted(coordinates, key=lambda c: (c['request_id'], c['decode_step']))
    n = len(coordinates)
    values_a, values_m = np.empty((n, 26, 2048), np.uint16), np.empty((n, 26, 2048), np.uint16)
    keys_a, keys_m = np.empty((25, n, 64), np.float32), np.empty((25, n, 64), np.float32)
    by_path = defaultdict(list)
    for i, row in enumerate(coordinates):
        by_path[row['trace_path']].append((i, row))
    for path, rows in by_path.items():
        guard()
        if sha_file(path) != rows[0][1]['trace_sha256']:
            raise ValueError('Selected source trace changed')
        a, m = raw_bf16(path, 'a'), raw_bf16(path, 'ffn')
        ka, km, flags = _trace_keys(path, len(a))
        for i, row in rows:
            u = row['decode_step']
            if not (flags[u] == 0x55).all():
                raise ValueError('Selected representative became invalid')
            values_a[i] = a[u]
            values_m[i] = m[u]
            keys_a[:, i], keys_m[:, i] = ka[u], km[u]
        del a, m, ka, km
    return coordinates, {'values_a': torch.from_numpy(values_a).view(torch.bfloat16),
        'values_m': torch.from_numpy(values_m).view(torch.bfloat16),
        'keys_a': torch.from_numpy(keys_a), 'keys_m': torch.from_numpy(keys_m),
        'flags': torch.full((25, n), 0x55, dtype=torch.uint8)}


def _directory_bytes(path):
    total = 0
    for p in Path(path).rglob('*'):
        if p.is_symlink():
            raise ValueError('A fixed bank must be self-contained, without symlinks')
        if p.is_file():
            total += p.stat().st_size
    return total


def export_bank(folder, coordinates, binding, *, coverage_rows, coverage_layers,
                guard=lambda: None):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ranked = [dict(row, selection_rank=row.get('selection_rank', i))
              for i, row in enumerate(coordinates)]
    ranks = {row['selection_rank'] for row in ranked}
    if ranks != set(range(len(ranked))):
        raise ValueError('Representative selection ranks must be unique0..K-1')
    pairs = {(row['layer'], row['selection_rank']) for row in coverage_rows}
    if (len(pairs) != len(coverage_rows)
            or pairs != {(layer, rank) for layer in LAYERS for rank in ranks}
            or {row['layer'] for row in coverage_layers} != set(LAYERS)
            or len(coverage_layers) != len(LAYERS)):
        raise ValueError('Final frequency metadata must cover every representative and target layer')
    ordered, arrays = _selected_arrays(ranked, guard=guard)
    temporary = folder / '.bank.safetensors.partial'
    save_file(arrays, str(temporary), metadata={'schema': SCHEMA, 'raw_values': 'BF16 physical1..26'})
    os.replace(temporary, folder / 'bank.safetensors')
    atomic_json(folder / 'coordinates.json', ordered)
    # These are the already-computed statistics, serialized unchanged. Their
    # frequency is descriptive metadata, never a runtime matching weight.
    _csv(folder / 'coverage_by_representative_layer.csv', coverage_rows)
    _csv(folder / 'coverage_by_layer.csv', coverage_layers)
    contents = {name: {'bytes': (folder / name).stat().st_size, 'sha256': sha_file(folder / name)}
                for name in ('bank.safetensors', 'coordinates.json',
                             'coverage_by_representative_layer.csv', 'coverage_by_layer.csv')}
    body = {'passed': True, 'schema': SCHEMA, 'model_revision': _spec().REVISION,
        'records': len(ordered), 'physical_value_layers': list(range(1, 27)),
        'target_layers': list(LAYERS), 'values_dtype': 'BF16', 'keys_dtype': 'FP32',
        'row_payload_bytes_excluding_status_metadata': ROW_BYTES,
        'bare_payload_bytes': ROW_BYTES * len(ordered), 'binding': binding, 'files': contents,
        'runtime_dependencies': 'Only bank.safetensors, coordinates.json and the two coverage CSV files in this directory; no original candidate pool',
        'frequency_metadata': {
            'representative_file': 'coverage_by_representative_layer.csv',
            'layer_file': 'coverage_by_layer.csv',
            'representative_layer_rows': len(coverage_rows),
            'layer_rows': len(coverage_layers),
            'coordinate_join': 'coverage.selection_rank equals coordinates[].selection_rank; coordinate list is canonical query order',
            'source_category': 'coordinates[].category',
            'coverage_categories': 'coverage.category_counts',
            'usage': 'Descriptive coverage counts, unique requests/groups and similarity summaries only; never added to query scores'},
        'online_history': False, 'budget_bytes': BANK_LIMIT,
        'numerical_tensor_bytes': sum(x.numel() * x.element_size() for x in arrays.values())}
    atomic_json(folder / 'manifest.json', body)
    size = _directory_bytes(folder)
    if size > BANK_LIMIT:
        raise RuntimeError('Self-contained representative bank exceeds500000000B')
    return {'path': str(folder), 'directory_bytes': size,
            'manifest_sha256': sha_file(folder / 'manifest.json'),
            'numerical_tensor_bytes': body['numerical_tensor_bytes']}


def select(stage, lease=None):
    spec = _spec()
    guard = lambda: _guard(lease)
    items = stage_items(stage)
    binding = {'schema': SCHEMA, 'stage': stage, 'model_revision': spec.REVISION,
        'source_code_sha256': sha_file(__file__),
        'stage_manifest_sha256': sha_file(spec.ROOT / 'collection' / 'build' / f'trace_manifest_{stage:04d}.json'),
        'requests': [{k: r[k] for k in ('id', 'trace_sha256', 'n_decode', 'category', 'document_group')} for r in items],
        'input_sha256': sha_file(spec.ROOT / 'inputs' / 'build.jsonl'), 'capacity': REPRESENTATIVES}
    binding_id = digest(binding)
    folder = spec.ROOT / 'selection' / str(stage)
    seal = folder / 'complete.json'
    if seal.exists():
        proof = read_json(seal)
        if not proof.get('passed') or proof.get('binding_id') != binding_id:
            raise ValueError('Completed selection identity changed')
        for name, expected in proof['outputs'].items():
            if sha_file(folder / name) != expected:
                raise ValueError('Completed selection output changed')
        return proof
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    keys, coordinates, counts = pool(items, guard=guard)
    coords = [(c['request_id'], c['decode_step']) for c in coordinates]
    result = choose(keys, coords, [c['category'] for c in coordinates],
        [c['document_group'] for c in coordinates], guard=guard,
        folder=folder, binding=binding_id)
    selected = [dict(coordinates[index], selection_rank=i) for i, index in enumerate(result['selected_indices'])]
    atomic_json(folder / 'representatives.json', selected)
    selection_record = {**result, 'source_counts': counts,
        'binding': binding, 'binding_id': binding_id,
        'representative_request_count': len({r['request_id'] for r in selected}),
        'representative_category_counts': dict(Counter(r['category'] for r in selected)),
        'candidate_key_bytes': keys['a'].nbytes + keys['m'].nbytes}
    _csv(folder / 'coverage_by_representative_layer.csv', result['coverage_rows'])
    _csv(folder / 'coverage_by_layer.csv', result['coverage_summary']['layers'])
    final_bank = None
    if stage == 1000:
        final_bank = export_bank(spec.ROOT / 'bank_1024', selected, binding_id,
            coverage_rows=result['coverage_rows'],
            coverage_layers=result['coverage_summary']['layers'], guard=guard)
    # ru_maxrss retains any temporary peak after export releases its arrays.
    # Sample at the same post-work boundary for every stage, so stage1000
    # includes BF16 materialization and first Torch import rather than hiding it.
    selection_record['memory'] = memory_snapshot()
    atomic_json(folder / 'selection.json', selection_record)
    names = ('representatives.json', 'selection.json', 'coverage_by_representative_layer.csv', 'coverage_by_layer.csv')
    proof = {'passed': True, 'stage': stage, 'binding_id': binding_id, 'at': now(),
        'requests': len(items), 'candidate_count': len(coordinates), 'representatives': len(selected),
        'elapsed_s': time.perf_counter() - started,
        'outputs': {name: sha_file(folder / name) for name in names}, 'final_bank': final_bank}
    atomic_json(seal, proof)
    return proof


class FixedBF16Request:
    """Use frozen native CPU matching/route functions, no online row at all."""
    def __init__(self, arrays, coordinates, gate, module, provider, request_id, group):
        self.arrays, self.coordinates, self.gate = arrays, coordinates, gate
        self.allowed_bool = np.asarray([c['request_id'] != request_id and c['document_group'] != group
                                        for c in coordinates], bool)
        self.allowed = np.packbits(self.allowed_bool.astype(np.uint8), bitorder='little')
        self.raw_count = int(self.allowed_bool.sum())
        self.native = module.Matcher(*provider, 32)
        empty_key, empty_factor, empty_flag = np.empty((0, 64), np.float32), np.empty(0, np.float32), np.empty(0, np.uint8)
        empty = (empty_key, empty_key, empty_factor, empty_factor, empty_flag, empty_flag)
        self.key_a, self.key_m = arrays['keys_a'].numpy(), arrays['keys_m'].numpy()
        self.flags = arrays['flags'].numpy()
        for li, layer in enumerate(LAYERS):
            gamma, weight = gate.layers[layer]
            self.native.add_layer(layer, gamma, weight,
                (self.key_a[li], self.key_m[li], empty_factor, empty_factor,
                 self.flags[li], self.allowed), empty)

    def predict(self, layer, z, query_a, query_m):
        matched = self.native.match(layer, query_a, query_m, 0)
        reason = next(('zero_query' if matched.zero[i] else 'nonfinite_query'
                       for i in range(2) if not matched.valid[i]), None)
        winner = matched.winners[0]
        index = int(winner.index) if reason is None else -1
        if index < 0:
            reason = reason or ('no_history' if not self.raw_count else 'no_valid_candidate')
            state, ids, finite = self.native.route(layer, z, z, z, False)
            coordinate, score = None, None
        else:
            # Stored value index0 is physical1, so m[l-1] uses l-2,
            # and a[l] uses l-1. Both come from this same representative.
            state, ids, finite = self.native.route(layer, z,
                    self.arrays['values_m'][index, layer - 2],
                    self.arrays['values_a'][index, layer - 1], True)
            coordinate, score = self.coordinates[index], float(winner.score)
        if not finite:
            reason, coordinate = 'nonfinite_composed_state', None
        return {'ids': ids.tolist(), 'state': state, 'candidate': coordinate,
            'fallback_reason': reason, 'score': score,
            'raw_candidates': self.raw_count, 'valid_candidates': int(matched.valid_candidates),
            'query_keys': matched.keys}


def reference_prediction(pred, layer, z, query_a, query_m):
    """Independent NumPy SGEMV + NumPy arithmetic + original gamma Gate."""
    import torch
    from .history_bitwidth_codec import sum64
    gamma, weight = pred.gate.layers[layer]
    with torch.inference_mode():
        projected = torch.nn.functional.linear(
            torch.stack((query_a.reshape(-1), query_m.reshape(-1))).float() * gamma.float(), weight).numpy()
    centered = projected - sum64(projected)[:, None] / np.float32(64)
    norms = np.sqrt(sum64(centered * centered)).astype(np.float32)
    valid = np.isfinite(projected).all(axis=1) & np.isfinite(norms) & (norms > 0)
    coordinate = None
    if valid.all():
        queries = centered / norms[:, None]
        li = layer - 2
        sa = pred.key_a[li] @ queries[0]
        sm = pred.key_m[li] @ queries[1]
        scores = (sa + sm) * np.float32(.5)
        mask = pred.allowed_bool & (pred.flags[li] == np.uint8(0x55)) & np.isfinite(scores)
        scores[~mask] = -np.inf
        index = int(np.argmax(scores)) if mask.any() else -1
        if index >= 0:
            coordinate = pred.coordinates[index]
            state = (z + pred.arrays['values_m'][index, layer - 2]) + pred.arrays['values_a'][index, layer - 1]
            if not bool(torch.isfinite(state).all()):
                state, coordinate = z, None
        else:
            state = z
    else:
        state = z
    ids = pred.gate.native_details(layer, state)[2].reshape(-1).tolist()
    return coordinate, state, ids


def _loaded_bank(stage, guard):
    spec = _spec()
    if stage != 1000:
        coordinates = read_json(spec.ROOT / 'selection' / str(stage) / 'representatives.json')
        return _selected_arrays(coordinates, guard=guard)
    from safetensors.torch import load_file
    folder = spec.ROOT / 'bank_1024'
    manifest = read_json(folder / 'manifest.json')
    if manifest.get('schema') != SCHEMA or not manifest.get('passed') or manifest['records'] != REPRESENTATIVES:
        raise ValueError('Final BF16 bank identity differs')
    required = {'bank.safetensors', 'coordinates.json',
                'coverage_by_representative_layer.csv', 'coverage_by_layer.csv'}
    if not required.issubset(manifest['files']) or not manifest.get('frequency_metadata'):
        raise ValueError('Final bank lacks self-contained frequency metadata')
    for name, entry in manifest['files'].items():
        if sha_file(folder / name) != entry['sha256']:
            raise ValueError('Final BF16 bank file changed')
    if _directory_bytes(folder) > BANK_LIMIT:
        raise ValueError('Final bank exceeds500000000B')
    return read_json(folder / 'coordinates.json'), load_file(str(folder / 'bank.safetensors'), device='cpu')


def request_metrics(rows, rid, category):
    out = []
    for scope in ('main', 'cold'):
        for layer in LAYERS:
            events = [r for r in rows if r['scope'] == scope and r['target_layer'] == layer]
            out.append({'request_id': rid, 'category': category, 'scope': scope,
                'target_layer': layer, 'events': len(events),
                **{name: float(np.mean([r[name] for r in events])) if events else None
                   for name in ('recall_at6', 'exact_set', 'fallback', 'valid_candidates')},
                'nearest_joint_cosine': float(np.mean([r['score'] for r in events if r['score'] is not None]))
                     if any(r['score'] is not None for r in events) else None})
    return out


def validate(stage, lease=None):
    import torch
    from safetensors import safe_open
    from .coarse_replay import context
    spec = _spec()
    guard = lambda: _guard(lease)
    selection = spec.ROOT / 'selection' / str(stage) / 'complete.json'
    if not read_json(selection).get('passed'):
        raise ValueError('Stage selection not complete')
    items = _items('validation')
    if len(items) != 80 or Counter(x['category'] for x in items) != Counter({c: 10 for c in CATEGORIES}):
        raise ValueError('Exactly80 balanced held-out validation requests required')
    coordinates, arrays = _loaded_bank(stage, guard)
    source_groups = {c['document_group'] for c in coordinates}
    source_ids = {c['request_id'] for c in coordinates}
    if any(i['document_group'] in source_groups or i['id'] in source_ids for i in items):
        raise ValueError('Held-out validation intersects representative source groups')
    gate, module, provider = context(spec.MODEL)
    folder = spec.ROOT / 'validation' / str(stage)
    folder.mkdir(parents=True, exist_ok=True)
    binding = {'selection_sha256': sha_file(selection), 'model_revision': spec.REVISION,
               'source_code_sha256': sha_file(__file__), 'online_history': False,
               'validation': [{'id': x['id'], 'trace_sha256': x['trace_sha256']} for x in items]}
    binding_id = digest(binding)
    started = time.perf_counter()
    all_metrics, receipts = [], {}
    reference_checks = 0
    for item in items:
        guard()
        out = folder / 'requests' / hashlib.sha256(item['id'].encode()).hexdigest()[:24]
        out.mkdir(parents=True, exist_ok=True)
        seal = out / 'complete.json'
        if seal.exists():
            proof = read_json(seal)
            if not proof.get('passed') or proof.get('binding_id') != binding_id:
                raise ValueError('Validation request identity differs')
            for name, expected in proof['outputs'].items():
                if sha_file(out / name) != expected:
                    raise ValueError('Validation request output changed')
        else:
            path = _trace_check(item)
            with safe_open(path, framework='pt', device='cpu') as stream:
                record = {name: stream.get_tensor(name) for name in (
                    'a', 'ffn', 'dense_m0', 'router_residual', 'expert_ids')}
            d = item['n_decode']
            if record['a'].shape != (d, 26, 2048) or record['router_residual'].shape != (d, 26, 2048):
                raise ValueError('Validation true branch/E0 shapes differ')
            prediction = FixedBF16Request(arrays, coordinates, gate, module, provider,
                                         str(item['id']), item['document_group'])
            rows, checked = [], 0
            with torch.inference_mode():
                for step in range(d):
                    guard()
                    for layer in LAYERS:
                        z = record['router_residual'][step, layer - 2]
                        qa = record['a'][step, layer - 2]
                        qm = (record['dense_m0'][step] if layer == 2 else record['ffn'][step, layer - 3])
                        rebuilt = (z + record['ffn'][step, layer - 2]) + record['a'][step, layer - 1]
                        if not torch.equal(rebuilt.view(torch.uint16), record['router_residual'][step, layer - 1].view(torch.uint16)):
                            raise ValueError('Actual BF16 residual reconstruction mismatch')
                        value = prediction.predict(layer, z, qa, qm)
                        # Independent arithmetic on shallow/mid/deep and early/
                        # late positions, outside any timing claim.
                        if layer in (2, 12, 25) and step in (0, 1, max(0, d - 1)):
                            coordinate, state, ids = reference_prediction(prediction, layer, z, qa, qm)
                            if (coordinate != value['candidate'] or set(ids) != set(value['ids'])
                                    or not torch.equal(state.view(torch.uint16), value['state'].view(torch.uint16))):
                                raise ValueError('Independent CPU matching/state/Top6 reference differs')
                            checked += 1
                        truth = record['expert_ids'][step, layer - 1].tolist()
                        if len(set(truth)) != 6 or any(not 0 <= i < 64 for i in truth):
                            raise ValueError('Native Top6 label invalid')
                        hits = len(set(truth) & set(value['ids']))
                        candidate = value['candidate']
                        rows.append({'request_id': item['id'], 'category': item['category'],
                            'decode_step': step, 'target_layer': layer, 'scope': 'cold' if step == 0 else 'main',
                            'predicted_ids': value['ids'], 'truth_ids': truth,
                            'recall_at6': hits / 6, 'exact_set': int(hits == 6),
                            'fallback': int(value['fallback_reason'] is not None),
                            'fallback_reason': value['fallback_reason'], 'score': value['score'],
                            'raw_candidates': value['raw_candidates'], 'valid_candidates': value['valid_candidates'],
                            'candidate': candidate,
                            'predicted_state_sha256': hashlib.sha256(value['state'].view(torch.uint16).numpy().tobytes()).hexdigest(),
                            'paired_value_reference': None if candidate is None else {
                                'request_id': candidate['request_id'], 'decode_step': candidate['decode_step'],
                                'm_physical_layer': layer - 1, 'a_physical_layer': layer},
                            'validation_trace_sha256': item['trace_sha256'], 'online_history': False})
            metrics = request_metrics(rows, item['id'], item['category'])
            temporary = out / '.events.jsonl.gz.partial'
            with gzip.open(temporary, 'wt', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
            os.replace(temporary, out / 'events.jsonl.gz')
            atomic_json(out / 'metrics.json', metrics)
            proof = {'passed': True, 'binding_id': binding_id, 'request_id': item['id'],
                'events': len(rows), 'reference_checks': checked,
                'outputs': {name: sha_file(out / name) for name in ('events.jsonl.gz', 'metrics.json')}}
            atomic_json(seal, proof)
            del record, prediction, rows
        reference_checks += proof['reference_checks']
        all_metrics.extend(read_json(out / 'metrics.json'))
        receipts[item['id']] = sha_file(seal)
        print(json.dumps({'phase': 'wildchat_validate', 'stage': stage,
                          'requests': len(receipts), 'total': 80}), flush=True)
    _csv(folder / 'by_request_layer.csv', all_metrics)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU validation initializedCUDA')
    proof = {'passed': True, 'stage': stage, 'binding_id': binding_id, 'at': now(),
        'request_count': len(receipts), 'request_receipts': receipts,
        'main_events': sum(r['events'] for r in all_metrics if r['scope'] == 'main'),
        'cold_events': sum(r['events'] for r in all_metrics if r['scope'] == 'cold'),
        'reference_checks': reference_checks, 'elapsed_s': time.perf_counter() - started,
        'metrics_sha256': sha_file(folder / 'by_request_layer.csv'),
        'memory': memory_snapshot(), 'bank_numeric_bytes': sum(v.numel() * v.element_size() for v in arrays.values())}
    atomic_json(folder / 'complete.json', proof)
    return proof
