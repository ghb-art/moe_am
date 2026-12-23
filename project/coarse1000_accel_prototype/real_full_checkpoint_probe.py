"""Read-only full-query-pool probe of one saved greedy checkpoint.

This is an exploratory CPU probe, not an accepted selection continuation. It
does not write or change checkpoint, history, model, or experiment results.
Run only inside the active selection's bounded CPU cgroup and with its lease.
"""
from __future__ import annotations

import glob
import heapq
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from .bounds import conditional_weight_sum_bound
from .certified import certified_best, upper_from_approximation
from .conditional_batch import conditional_refresh_best, import_old_heap
from .exact_blocked import original_row_gains_with_shared_queries, refresh_heap_best
from moe_am import coarse_1000_layer1 as study
from moe_am import coarse1000_layer1_worker as legacy
from moe_am.common import check_lease, digest, read_json, sha_file
from moe_am.coarse1000_layer1_eval_worker import read_sidecar
from moe_am.coarse1000_layer1_select import CoverageEngine
from moe_am.coarse1000_layer1_select_worker import BUILD, source_eligibility
from moe_am.fine_sim_lru_state import _flags_valid
from moe_am.history_bitwidth_codec import raw_bf16
from moe_am.wildchat_bank import CATEGORIES, _trace_check, _trace_keys


def main():
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    lease = os.environ['COARSE1000_LEASE']
    cgroup = Path('/sys/fs/cgroup')
    if (cgroup / 'memory.max').read_text().strip() != '4294967296':
        raise RuntimeError('Expected the bounded 4-GiB experiment cgroup')

    def guard():
        check_lease(lease)
        if int((cgroup / 'memory.current').read_text()) > 3_700_000_000:
            raise MemoryError('Exploratory full-pool probe stopped for cgroup headroom')

    guard()
    if torch.cuda.is_initialized() or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only probe required')
    root = Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1')
    ex = Path('/opt/moe/data/execution/deepseek_coarse1000_layer1_v1')
    config = read_json(ex / 'selection_v2/config.json')
    checkpoint_bytes = (root / 'selection_v2/checkpoint.json').read_bytes()
    envelope = json.loads(checkpoint_bytes)
    state = envelope['state']
    if (envelope['identity'] != config['identity'] or
            envelope['state_sha256'] != digest(state) or state['phase'] != 'greedy' or
            state['source_count'] != state['valid_count'] or not state['chosen']):
        raise ValueError('Checkpoint identity or valid row mapping differs')
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    expected_checkpoint = os.environ.get('COARSE1000_EXPECT_CHECKPOINT_SHA')
    if expected_checkpoint and checkpoint_sha != expected_checkpoint:
        raise ValueError('The expected real checkpoint changed before the probe started')
    if sha_file(BUILD) != config['build_manifest_sha256']:
        raise ValueError('Build manifest SHA changed')
    old = study.verify_config()
    if old['identity'] != config['legacy_identity']:
        raise ValueError('Legacy run identity changed')
    manifests = glob.glob(str(root / 'supplement/continuation_v2/owner_receipt_*.json'))
    if len(manifests) != 1:
        raise ValueError('Expected one continuation receipt')
    owner = read_json(manifests[0])
    proof = root / 'supplement/continuation_v2' / (
        'worker_complete_' + owner['identity'] + '_' + owner['attempt_id'] + '.json')
    if not owner.get('passed') or sha_file(proof) != owner['proof_sha256']:
        raise ValueError('Continuation receipt differs')
    binding = read_json(proof)['result']['binding']
    if binding.get('build_manifest_sha256') != config['build_manifest_sha256']:
        raise ValueError('Continuation and selection manifests differ')
    items = read_json(BUILD)['traces']
    if len(items) != 800 or binding['prefix_count'] != 711:
        raise ValueError('Build request geometry differs')
    if int((cgroup / 'memory.max').read_text()) - int((cgroup / 'memory.current').read_text()) < 1_300_000_000:
        raise MemoryError('Insufficient cgroup headroom for real keys')

    rows = int(state['source_count'])
    keys = {name: np.empty((26, rows, 64), dtype=np.float32) for name in ('a', 'm')}
    coords, categories, groups, catalog = [], [], [], {}
    pos = 0
    old_dir = root / 'supplement/build_keys'
    new_dir = root / 'supplement/build_keys_v2'
    old_id = {'model_revision':legacy.REVISION, 'run_identity':old['identity'], 'phase':'build_keys'}
    for source_index, item in enumerate(items):
        guard()
        path = _trace_check(item)
        count = item['n_decode']
        ka, km, flags = _trace_keys(path, count)
        raw_a, raw_m = raw_bf16(path, 'a'), raw_bf16(path, 'ffn')
        mask, _ = source_eligibility(ka, km, flags, raw_a, raw_m)
        with safe_open(str(path), framework='np') as tensor_file:
            original_steps = tensor_file.get_tensor('decode_steps')
            original_ids = tensor_file.get_tensor('input_token_ids')
        if source_index < binding['prefix_count']:
            fields = ('decode_steps', 'input_token_ids', 'keys_a1', 'flags_1',
                      'embedding_new_ids', 'embedding_new_keys')
            tensors, _ = read_sidecar(old_dir, item['id'], old_id, fields=fields, guard=guard)
            side = {name: tensor.numpy() for name, tensor in tensors.items()}
            for token, key in zip(side['embedding_new_ids'], side['embedding_new_keys'], strict=True):
                token = int(token)
                if token in catalog:
                    raise ValueError('Duplicate legacy dictionary occurrence')
                catalog[token] = key.copy()
            ekeys = None
        else:
            fields = ('decode_steps', 'input_token_ids', 'keys_a1', 'keys_e1', 'flags_1')
            side_id = {**binding, 'request_id':item['id'], 'source_trace_sha256':item['trace_sha256']}
            tensors, _ = read_sidecar(new_dir, item['id'], side_id, fields=fields, guard=guard)
            side = {name: tensor.numpy() for name, tensor in tensors.items()}
            ekeys = side['keys_e1']
        if (not np.array_equal(side['decode_steps'], original_steps) or
                not np.array_equal(side['input_token_ids'], original_ids) or
                not np.array_equal(original_steps, np.arange(count))):
            raise ValueError('Source and sidecar decode coordinates differ')
        mask &= _flags_valid(side['flags_1'])
        selected_steps = np.flatnonzero(mask)
        size = len(selected_steps)
        stop = pos + size
        if stop > rows:
            raise ValueError('More candidate rows than checkpoint')
        keys['a'][1:, pos:stop] = ka[selected_steps].transpose(1, 0, 2)
        keys['m'][1:, pos:stop] = km[selected_steps].transpose(1, 0, 2)
        keys['a'][0, pos:stop] = side['keys_a1'][selected_steps]
        if ekeys is None:
            for i, step in enumerate(selected_steps):
                token = int(original_ids[step])
                if token not in catalog: raise ValueError('Missing legacy embedding key')
                keys['m'][0, pos + i] = catalog[token]
        else:
            keys['m'][0, pos:stop] = ekeys[selected_steps]
        coords.extend((item['id'], int(step)) for step in selected_steps)
        categories.extend([item['category']] * size)
        groups.extend([item['document_group']] * size)
        pos = stop
        del raw_a, raw_m, ka, km, flags, tensors, side
        if (source_index + 1) % 200 == 0:
            print('probe-loaded-requests', source_index + 1, 'rows', pos, flush=True)
    if pos != rows or len(coords) != rows:
        raise ValueError('Candidate row count differs from checkpoint')
    for i, record in zip(state['chosen'], state['steps'], strict=True):
        if list(coords[int(i)]) != record['coordinate']:
            raise ValueError('A saved selected source coordinate differs')
    engine = CoverageEngine(keys, coords, categories, groups,
        layers=tuple(range(1, 27)), guard=guard, query_block=256, candidate_block=64)
    for position, (index, record) in enumerate(zip(state['chosen'], state['steps'], strict=True)):
        index = int(index)
        if position == 0:
            # The original first winner uses the initial batch output directly.
            start = (index // engine.cblock) * engine.cblock
            block = np.arange(start, min(start + engine.cblock, engine.n))
            actual_gain = float(engine.gains(block)[index - start])
        else:
            actual_gain = float(engine.gains([index])[0])
        if np.float64(actual_gain).view(np.uint64) != np.float64(record['gain']).view(np.uint64):
            raise ValueError(f'Saved selected gain differs at position {position}')
        engine.apply(int(index))
    print('probe-checkpoint-selected-gains-bitwise-equal', len(state['chosen']), flush=True)
    iteration = len(state['chosen'])
    category = sorted(CATEGORIES)[iteration % len(CATEGORIES)] if iteration < 25*8 else sorted(CATEGORIES)[0]
    top = heapq.nsmallest(64, state['heaps'][category])
    if not top or any(int(x[2]) >= iteration for x in top):
        raise ValueError('Expected stale checkpoint rows for this probe')
    if os.environ.get('COARSE1000_PROBE_ORIGINAL_ONLY') == '1':
        old_heap = [tuple(entry) for entry in state['heaps'][category]]
        heapq.heapify(old_heap)
        count, started = 0, time.perf_counter()
        while old_heap:
            guard(); neg_upper, row, version = heapq.heappop(old_heap)
            if version == iteration:
                heapq.heappush(old_heap, (neg_upper, row, version))
                answer = (-neg_upper, row)
                break
            try:
                gain = float(engine.gains([row])[0])
                if gain > -neg_upper:
                    raise ArithmeticError('Exact lazy marginal bound increased')
            except BaseException:
                heapq.heappush(old_heap, (neg_upper, row, version))
                raise
            heapq.heappush(old_heap, (-gain, row, iteration)); count += 1
            if count % 256 == 0:
                print('probe-original-single-rows', count, flush=True)
        else:
            answer = None
        guard()
        print('probe-original-one-greedy-result', json.dumps({
            'checkpoint_sha256':checkpoint_sha, 'iteration':iteration,
            'category':category, 'selected':answer,
            'selected_coordinate':None if answer is None else coords[answer[1]],
            'candidate_recalculations':count, 'seconds':time.perf_counter()-started,
            'official_acceptance':False}, sort_keys=True), flush=True)
        return
    candidates = np.asarray([int(x[1]) for x in top], np.int64)
    print('probe-start-gains', 'checkpoint', iteration, 'category', category,
          'candidates', len(candidates), flush=True)
    started = time.perf_counter()
    single = np.asarray([engine.gains([int(row)])[0] for row in candidates])
    single_seconds = time.perf_counter() - started
    started = time.perf_counter()
    shared = original_row_gains_with_shared_queries(engine, candidates)
    shared_seconds = time.perf_counter() - started
    started = time.perf_counter()
    batch = engine.gains(candidates)
    batch_seconds = time.perf_counter() - started
    if (not np.isfinite(engine.weights).all() or (engine.weights < 0).any() or
            float(engine.weights.sum()) > 1.5 or not np.isfinite(engine.best).all() or
            float(np.max(np.abs(engine.best))) > 1024):
        raise ValueError('Conditional objective bounds do not hold')
    # Engine construction has already checked every key is finite and
    # normalized; absolute coordinate values therefore remain below 2.
    bound = conditional_weight_sum_bound(layers=engine.l, rows=engine.n,
                                         width=engine.e, query_block=engine.qblock)
    bounds = [(int(row), upper_from_approximation(float(value), bound))
              for row, value in zip(candidates, batch, strict=True)]
    selected = certified_best(bounds, lambda row: float(engine.gains([row])[0]))
    expected = max((float(value), -int(row)) for row, value in zip(candidates, single, strict=True))
    guard()
    print(json.dumps({'scope':'full real query pool, 64 saved-heap candidates; exploratory only',
        'checkpoint_sha256':checkpoint_sha, 'checkpoint_selected':iteration, 'category':category,
        'source_requests':len(items), 'query_rows':rows, 'target_layers':26,
        'replayed_selected_gains_bitwise_equal':True,
        'candidate_count':len(candidates), 'single_seconds':single_seconds,
        'shared_query_seconds':shared_seconds, 'batch_seconds':batch_seconds,
        'shared_bitwise_equal':bool(np.array_equal(shared.view(np.uint64), single.view(np.uint64))),
        'batch_bitwise_equal':bool(np.array_equal(batch.view(np.uint64), single.view(np.uint64))),
        'max_shared_abs_error':float(np.max(np.abs(shared-single))),
        'max_batch_abs_error':float(np.max(np.abs(batch-single))),
        'conditional_bound':bound, 'conditional_winner_matches_single':(selected[0], -selected[1]) == expected,
        'conditional_exact_rows':selected[2], 'official_acceptance':False,
        'process_peak_rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
        'cgroup_memory_current_bytes':int((cgroup/'memory.current').read_text())}, sort_keys=True), flush=True)
    if os.environ.get('COARSE1000_PROBE_ONE_GREEDY') == '1':
        # Compare both prospective implementations for one *complete* heap
        # selection. This is not attached to the live process and publishes
        # nothing. The conditional path is only as sound as its stated bound.
        counts = {'batch_groups':0, 'batch_rows':0, 'exact_rows':0,
                  'shared_groups':0, 'shared_rows':0}
        begin = time.perf_counter()

        def batch_gain(candidate_rows):
            counts['batch_groups'] += 1; counts['batch_rows'] += len(candidate_rows)
            if counts['batch_groups'] % 16 == 0:
                print('probe-conditional-groups', counts['batch_groups'],
                      'rows', counts['batch_rows'], flush=True)
            return engine.gains(candidate_rows)

        def exact_gain(row):
            counts['exact_rows'] += 1
            return float(engine.gains([row])[0])

        conditional = conditional_refresh_best(import_old_heap(state['heaps'][category]), iteration,
            batch_gain=batch_gain, exact_gain=exact_gain, error_bound=bound, batch_size=64)
        conditional_seconds = time.perf_counter() - begin
        print('probe-conditional-selected', json.dumps({'candidate':conditional,
              'seconds':conditional_seconds, **counts}), flush=True)
        heap = [tuple(entry) for entry in state['heaps'][category]]
        heapq.heapify(heap)

        def shared_gain(candidate_rows):
            counts['shared_groups'] += 1; counts['shared_rows'] += len(candidate_rows)
            if counts['shared_groups'] % 16 == 0:
                print('probe-single-arithmetic-groups', counts['shared_groups'],
                      'rows', counts['shared_rows'], flush=True)
            return original_row_gains_with_shared_queries(engine, candidate_rows)

        begin = time.perf_counter()
        blocked = refresh_heap_best(heap, iteration, shared_gain, batch_size=64)
        blocked_seconds = time.perf_counter() - begin
        guard()
        print('probe-one-greedy-result', json.dumps({'checkpoint_sha256':checkpoint_sha,
            'iteration':iteration, 'category':category, 'conditional':conditional,
            'single_arithmetic':blocked, 'same_winner_and_gain':conditional == blocked,
            'conditional_seconds':conditional_seconds, 'single_arithmetic_seconds':blocked_seconds,
            'counts':counts, 'official_acceptance':False}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
