"""Read-only, small actual-key numerical check; not a selection result.

The caller must provide the existing CPU-only 2-CPU/4-GiB container and an
active experiment lease. This program neither starts a model nor writes a
bank. Its output is exploratory and cannot prove a global FP64 error bound.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from moe_am.common import check_lease, read_json, sha_file
from moe_am.coarse1000_layer1_eval_worker import read_sidecar
from moe_am.coarse1000_layer1_select import CoverageEngine
from moe_am.coarse1000_layer1_select_worker import BUILD, source_pool
from moe_am.fine_sim_lru_state import _flags_valid
from moe_am.wildchat_bank import CATEGORIES
from .exact_blocked import original_row_gains_with_shared_queries
from .bounds import conditional_weight_sum_bound
from .certified import certified_best, upper_from_approximation


def main():
    lease = os.environ['COARSE1000_LEASE']
    positions_per_request = int(os.environ.get('COARSE1000_SAMPLE_POSITIONS', '2'))
    if not 1 <= positions_per_request <= 63:
        raise ValueError('Sample positions must be in 1..63')
    guard = lambda: check_lease(lease)
    guard()
    root = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
    manifests = glob.glob(str(root / 'supplement/continuation_v2/owner_receipt_*.json'))
    if len(manifests) != 1:
        raise ValueError('Expected exactly one continuation receipt')
    owner = read_json(manifests[0])
    proof = root / 'supplement/continuation_v2' / (
        'worker_complete_' + owner['identity'] + '_' + owner['attempt_id'] + '.json')
    if not owner.get('passed') or sha_file(proof) != owner['proof_sha256']:
        raise ValueError('Continuation proof changed')
    result = read_json(proof)['result']
    binding = result['binding']
    if sha_file(BUILD) != binding['build_manifest_sha256']:
        raise ValueError('Build manifest changed')
    build = read_json(BUILD)['traces']
    suffix = build[binding['prefix_count']:]
    items = [next(x for x in suffix if x['category'] == category
                  and x['n_decode'] > positions_per_request)
             for category in CATEGORIES]
    items.sort(key=lambda item: item['id'])
    keys25, rows, _ = source_pool(items, guard=guard)
    index_by_id = {item['id']: [] for item in items}
    for index, row in enumerate(rows):
        index_by_id[row['request_id']].append(index)
    chosen = []
    for item in items:
        indices = index_by_id[item['id']]
        if len(indices) < positions_per_request:
            raise ValueError('A sampled request lacks enough eligible positions')
        chosen.extend(indices[:positions_per_request])
    chosen.sort(key=lambda i: (rows[i]['request_id'], rows[i]['decode_step']))
    subset = [rows[i] for i in chosen]
    index = np.asarray(chosen, dtype=np.int64)
    keys = {name: np.empty((26, len(chosen), 64), np.float32) for name in ('a', 'm')}
    keys['a'][1:] = keys25['a'][:, index]
    keys['m'][1:] = keys25['m'][:, index]
    directory = root / 'supplement/build_keys_v2'
    for item in items:
        guard()
        identity = {**binding, 'request_id': item['id'], 'source_trace_sha256': item['trace_sha256']}
        tensors, _ = read_sidecar(directory, item['id'], identity,
            fields=('decode_steps', 'input_token_ids', 'keys_a1', 'keys_e1', 'flags_1'), guard=guard)
        steps = tensors['decode_steps'].numpy()
        if not np.array_equal(steps, np.arange(item['n_decode'])):
            raise ValueError('Sidecar decode positions changed')
        for row_index, row in enumerate(subset):
            if row['request_id'] != item['id']:
                continue
            step = row['decode_step']
            if not bool(_flags_valid(tensors['flags_1'].numpy()[step:step + 1])[0]):
                raise ValueError('Sampled first-layer key is invalid')
            keys['a'][0, row_index] = tensors['keys_a1'][step].numpy()
            keys['m'][0, row_index] = tensors['keys_e1'][step].numpy()
    engine = CoverageEngine(keys,
        [(row['request_id'], row['decode_step']) for row in subset],
        [row['category'] for row in subset], [row['document_group'] for row in subset],
        layers=tuple(range(1, 27)), guard=guard, query_block=256, candidate_block=64)
    for row in (0, 3, 7):
        engine.apply(row)
    candidates = np.arange(len(subset), dtype=np.int64)
    start = time.perf_counter(); batch = engine.gains(candidates); batch_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter(); single = np.asarray([engine.gains([int(i)])[0] for i in candidates]); single_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter(); shared = original_row_gains_with_shared_queries(engine, candidates); shared_ms = (time.perf_counter()-start)*1000
    weights = engine.weights
    if (not np.isfinite(weights).all() or (weights < 0).any()
            or float(weights.sum()) > 1.5 or not np.isfinite(engine.best).all()
            or float(np.max(np.abs(engine.best))) > 1024
            or any(not np.isfinite(v).all() or float(np.max(np.abs(v))) > 2 for v in keys.values())):
        raise ValueError('The conditional prototype input bounds do not hold')
    bound = conditional_weight_sum_bound(layers=engine.l, rows=engine.n,
                                         width=engine.e, query_block=engine.qblock)
    bounds = [(int(i), upper_from_approximation(float(batch[i]), bound)) for i in candidates]
    certified = certified_best(bounds, lambda row: float(engine.gains([row])[0]))
    expected = max((float(single[i]), -int(i)) for i in candidates)
    guard()
    print(json.dumps({'sample': 'eight construction requests',
        'positions_per_request': positions_per_request,
        'official_acceptance': False, 'targets': 26, 'queries': len(subset),
        'candidates': len(candidates), 'max_abs_difference': float(np.max(np.abs(batch-single))),
        'bitwise_equal': bool(np.array_equal(batch.view(np.uint64), single.view(np.uint64))),
        'shared_query_single_arithmetic_bitwise_equal': bool(np.array_equal(shared.view(np.uint64), single.view(np.uint64))),
        'conditional_bound':bound, 'conditional_exact_rows':certified[2],
        'conditional_winner_matches_single':(certified[0], -certified[1]) == expected,
        'argmax_equal': int(np.argmax(batch)) == int(np.argmax(single)),
        'batch_ms': batch_ms, 'single_ms': single_ms, 'shared_query_ms': shared_ms}, sort_keys=True))
    if os.environ.get('COARSE1000_SAMPLE_SELECT') == '1':
        import copy
        from moe_am.coarse1000_layer1_select import select
        from .exact_selection import select_blocked
        coordinates = [(row['request_id'], row['decode_step']) for row in subset]
        category = [row['category'] for row in subset]
        groups = [row['document_group'] for row in subset]
        config = dict(value_valid=np.ones(len(subset), bool), binding='exploratory-real-subset',
                      layers=tuple(range(1, 27)), capacity=16, quota=1,
                      guard=guard, query_block=256, candidate_block=64)
        old_checkpoints = []
        start = time.perf_counter()
        old_selection = select(keys, coordinates, category, groups, **config,
            checkpoint=lambda state:old_checkpoints.append(copy.deepcopy(state)))
        old_seconds = time.perf_counter() - start
        start = time.perf_counter()
        new_selection = select_blocked(keys, coordinates, category, groups, **config)
        new_seconds = time.perf_counter() - start
        guard()
        print(json.dumps({'scope':'eight real build requests; 16 selected representatives',
            'rows':len(subset), 'target_layers':26, 'old_seconds':old_seconds,
            'new_seconds':new_seconds, 'selected_indices_equal':
                old_selection['selected_indices'] == new_selection['selected_indices'],
            'all_selected_gains_and_coordinates_equal':
                old_selection['steps'] == new_selection['steps'],
            'old_checkpoint_count':len(old_checkpoints), 'official_acceptance':False},
            sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
