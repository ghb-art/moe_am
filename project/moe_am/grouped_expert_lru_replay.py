"""Fit layer quotas from completed native routes, then check on separate traces."""

from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from .common import read_json, sha_file
from .grouped_expert_lru import SlotLayout


ARCHIVE = Path('/opt/moe/data/results/deepseek_expert_cache_trace_v1')
INPUTS = Path('/opt/moe/data/results/deepseek_paper_wildchat1600_v1/inputs/repeat80.jsonl')


def read_splits(config):
    receipt = read_json(ARCHIVE/'extract_complete.json')
    split = read_json(ARCHIVE/'split.json')
    if (not receipt['passed'] or receipt['model_revision'] != config['model_revision']
            or config['archive_files']['native_routes.jsonl.gz'] != receipt['route_sha256']
            or split['route_sha256'] != receipt['route_sha256'] or receipt['includes_predictions']):
        raise ValueError('Wrong sealed native-route archive')
    with gzip.open(ARCHIVE/'native_routes.jsonl.gz', 'rt', encoding='utf-8') as file:
        rows = [json.loads(line) for line in file]
    by_id = {r['id']: r for r in rows}
    with INPUTS.open(encoding='utf-8') as file:
        inputs = [json.loads(line) for line in file]
    if [r['id'] for r in inputs] != config['full_ids'] or len(by_id) != len(rows) or len(rows) != receipt['requests']:
        raise ValueError('Expected frozen unique archive and GPU request streams')
    excluded_ids = {r['id'] for r in inputs}
    excluded_groups = {r['document_group'] for r in inputs}
    outputs = {}
    physical_layers = list(range(1, 27))
    for name in ('train', 'confirm'):
        selected = []
        for metadata in split[name]:
            rid, group = metadata['request_id'], metadata['document_group']
            row = by_id[rid]
            tokens = row['expert_ids']
            if (row['document_group'] != group or row['category'] != metadata['category']
                    or rid in excluded_ids or group in excluded_groups or row['physical_layers'] != physical_layers
                    or not len(tokens) == metadata['n_decode'] == row['n_decode'] <= 64
                    or row['model_revision'] != config['model_revision']):
                raise ValueError(f'Broken route or split identity for {rid}')
            steps = []
            for layers in tokens:
                if len(layers) != 26 or any(len(ids) != 6 or len(set(ids)) != 6
                                           or any(type(e) is not int or not 0 <= e < 64 for e in ids)
                                           for ids in layers):
                    raise ValueError(f'Invalid native Top-6 for {rid}')
                steps.append(tuple(tuple(sorted(ids)) for ids in layers))
            selected.append((rid, row['category'], steps))
            excluded_ids.add(rid)
            excluded_groups.add(group)
        outputs[name] = selected
    return outputs


def miss_curves(requests, nominal):
    """Reuse-distance counts measured before each protected Top-6 visit."""
    depth = max(nominal) + 1
    hist = [Counter() for _ in nominal]
    for _, _, tokens in requests:
        stack = [[] for _ in nominal]
        for token in tokens:
            for recency, ids, counts in zip(stack, token, hist, strict=True):
                rank = dict(zip(recency, range(len(recency))))
                counts.update(rank.get(expert, depth) for expert in ids)
                selected = set(ids)
                recency[:] = [*reversed(ids), *(e for e in recency if e not in selected)][:depth]
    return [{n: sum(hits for rank, hits in count.items() if rank >= n)
             for n in range(base - 1, base + 2)} for base, count in zip(nominal, hist, strict=True)]


def fit_counts(nominal, groups, curves):
    chosen = list(nominal)
    for group in groups:
        indexes = tuple(l - 1 for l in group)
        base = tuple(nominal[i] for i in indexes)
        options = (slots for slots in product(*(curves[i] for i in indexes)) if sum(slots) == sum(base))
        best = min(options, key=lambda slots: (
            sum(curves[i][n] for i, n in zip(indexes, slots, strict=True)),
            sum(abs(n - old) for n, old in zip(slots, base, strict=True)), slots))
        for i, n in zip(indexes, best, strict=True):
            chosen[i] = n
    return tuple(chosen)


def replay(requests, layout):
    """Demand-only logical comparison. Start each request with empty slots."""
    eligible = layout.eligible_slots()
    output = []
    for rid, category, tokens in requests:
        slots = [None] * sum(layout.counts)
        touches = [0] * len(slots)
        locations = {}
        copies, cross_evictions, clock = 0, 0, 0
        for token in tokens:
            for layer, experts in enumerate(token, 1):
                real_batch = {(layer, expert) for expert in experts}
                for expert in experts:
                    key = layer, expert
                    index = locations.get(key)
                    if index is None:
                        candidates = (i for i in eligible[layer] if slots[i] not in real_batch)
                        index = min(candidates, key=lambda i: (slots[i] is not None, touches[i]))
                        victim = slots[index]
                        if victim is not None:
                            del locations[victim]
                            cross_evictions += victim[0] != layer
                        slots[index] = key
                        locations[key] = index
                        copies += 1
                    clock += 1
                    touches[index] = clock
        output.append(dict(id=rid, category=category, steps=len(tokens), demands=clock,
                           misses=copies, cross_layer_evictions=cross_evictions))
    return output


def fit(config):
    if sha_file(INPUTS) != config['gpu_inputs_sha256']:
        raise ValueError('GPU input list changed before split validation')
    if any(sha_file(ARCHIVE/name) != sha for name, sha in config['archive_files'].items()):
        raise ValueError('Archived native route or split changed')
    data = read_splits(config)
    nominal = tuple(config['nominal_counts'])
    groups = tuple(map(tuple, config['cache_groups']))
    curves = miss_curves(data['train'], nominal)
    chosen = fit_counts(nominal, groups, curves)
    layouts = {'ours': SlotLayout(nominal, groups), 'static': SlotLayout(chosen, groups),
               'shared': SlotLayout(nominal, groups, shared=True)}
    for method in ('ours', 'static'):
        layout = layouts[method]
        counted = sum(row['misses'] for row in replay(data['train'], layout))
        if counted != sum(curve[n] for curve, n in zip(curves, layout.counts, strict=True)):
            raise ValueError('The miss curves did not match exact protected-batch replay')
    return dict(counts=list(chosen), fit_requests=len(data['train']), fit_steps=sum(len(r[2]) for r in data['train']),
                fit_ids=[r[0] for r in data['train']],
                curves=[dict(layer=layer, slots=n, misses=misses) for layer, curve in enumerate(curves, 1)
                        for n, misses in curve.items()],
                confirmation={method: replay(data['confirm'], layout) for method, layout in layouts.items()})
