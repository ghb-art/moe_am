"""Guarded anonymous CUDA allocation diagnosis for local single prediction.

This diagnostic is independent of the frozen timing implementation. It runs
matched pure and async requests and records memory block histograms, anonymous
tensor metadata and weak-reference survival only; it never saves tensor data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import queue
import secrets
import threading
import time
import warnings
import weakref

from .common import BusinessBusy, atomic_json, check_lease, read_json
from .five_core_live import assemble_input
from .five_core_prepare import TIMING_IDS
from .local_single_async_benchmark import LAYERS, _trial
from .local_single_benchmark import _inputs, _stage_receipt
from .local_single_pipeline import REVISION, budget, validate_config

MAX_REPORTED_STORAGES = 128
MAX_HISTOGRAM_ROWS = 512
MAX_REPORT_BYTES = 8 << 20


def block_histogram(segments):
    """Discard addresses and retain only sanitised stack basename/function."""
    counts = Counter(); examples = {}
    for segment in segments:
        for block in segment.get('blocks', []):
            size = int(block.get('size', 0))
            state = str(block.get('state', 'unknown'))
            counts[(state, size)] += 1
            if (state,size) not in examples and block.get('frames'):
                examples[(state,size)] = [
                    {'function':str(frame.get('name',''))[:100],
                     'file_basename':Path(str(frame.get('filename',''))).name,
                     'line':int(frame.get('line',0) or 0)}
                    for frame in block['frames'][:8]]
    rows = []
    for (state,size),n in sorted(counts.items()):
        row = {'state':state,'bytes_per_block':size,'count':n,'total_bytes':size*n}
        if (state,size) in examples: row['example_allocation_frames'] = examples[(state,size)]
        rows.append(row)
    return rows


def histogram_difference(before, after):
    old = {(x['state'],x['bytes_per_block']):x['count'] for x in before}
    new = {(x['state'],x['bytes_per_block']):x['count'] for x in after}
    rows = []
    for key in sorted(set(old)|set(new)):
        delta = new.get(key,0)-old.get(key,0)
        if delta:
            rows.append({'state':key[0], 'bytes_per_block':key[1],
                         'count_delta':delta, 'bytes_delta':key[1]*delta})
    return rows


def tensor_census(torch, *, salt, previous=None, sample_limit=256):
    """Describe Python-visible CUDA tensors without returning strong refs.

    Storage addresses are irreversibly salted and no element values, reprs,
    source paths, dictionary keys, or object IDs are persisted.
    """
    previous = previous or {}
    objects = gc.get_objects(); unique = {}; refs = {}; failures = 0; ref_samples = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for obj in objects:
            try:
                if not isinstance(obj, torch.Tensor) or obj.device.type != 'cuda': continue
                storage = obj.untyped_storage()
                size = int(storage.nbytes())
                if size <= 0: continue
                token = hashlib.sha256((salt+':'+str(storage.data_ptr())).encode()).hexdigest()[:24]
                if token in unique: continue
                shape = [int(x) for x in obj.shape]
                entry = {'storage_token': token, 'storage_bytes': size,
                         'tensor_shape': shape, 'dtype': str(obj.dtype),
                         'tensor_type': type(obj).__module__ + '.' + type(obj).__qualname__,
                         'requires_grad': bool(obj.requires_grad)}
                if token not in previous and ref_samples < sample_limit:
                    # gc.get_objects() and the current scan introduce list and
                    # frame references; record types only, never keys/values.
                    categories = Counter(type(ref).__module__+'.'+type(ref).__qualname__
                                         for ref in gc.get_referrers(obj))
                    entry['referrer_type_counts_including_census'] = dict(categories)
                    ref_samples += 1
                unique[token] = entry
                refs[token] = weakref.ref(obj)
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                failures += 1
        try: del obj, storage
        except UnboundLocalError: pass
    del objects
    return unique, refs, failures


def snapshot(torch, name, *, salt, previous=None, prior_refs=None):
    gc.collect(); torch.cuda.synchronize()
    allocated = int(torch.cuda.memory_allocated(0)); reserved = int(torch.cuda.memory_reserved(0))
    blocks = block_histogram(torch.cuda.memory_snapshot())
    inventory, refs, failures = tensor_census(torch, salt=salt, previous=previous)
    old = previous or {}
    prior_refs = prior_refs or {}
    result = {'name': name, 'gpu_allocated_bytes': allocated, 'gpu_reserved_bytes': reserved,
              'python_visible_unique_cuda_storages': len(inventory),
              'python_visible_storage_bytes': sum(x['storage_bytes'] for x in inventory.values()),
              'prior_tensor_weakrefs_alive': sum(ref() is not None for ref in prior_refs.values()),
              'prior_tensor_weakrefs_dead': sum(ref() is None for ref in prior_refs.values()),
              'new_storage_count': len(set(inventory)-set(old)),
              'new_storage_bytes': sum(inventory[k]['storage_bytes'] for k in set(inventory)-set(old)),
              'new_storages': sorted((inventory[k] for k in set(inventory)-set(old)),
                                     key=lambda x: (-x['storage_bytes'], x['storage_token']))[:MAX_REPORTED_STORAGES],
              'new_storages_report_limit': MAX_REPORTED_STORAGES,
              'removed_storage_count': len(set(old)-set(inventory)),
              'census_failures': failures, 'block_histogram': blocks}
    return result, inventory, refs


def _weakrefs_history(history, gate):
    tensors = [weakref.ref(value) for rows in history.index.layers.values()
               for value in vars(rows).values()]
    tensors.extend(weakref.ref(param) for modules in gate.layers.values()
                   for module in modules for param in module.parameters())
    return tensors


def clip_report(report):
    """Cap persisted diagnostic detail; retain complete totals/counts."""
    for row in report['snapshots']:
        for key in ('block_histogram', 'block_histogram_delta'):
            if key in row and len(row[key]) > MAX_HISTOGRAM_ROWS:
                entries = row[key]
                byte_key = 'bytes_delta' if key.endswith('_delta') else 'total_bytes'
                row[key] = sorted(entries, key=lambda x: (-abs(x[byte_key]), x['bytes_per_block']))[:MAX_HISTOGRAM_ROWS]
                row[key + '_omitted_rows'] = len(entries) - len(row[key])
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n'
    if len(encoded) > MAX_REPORT_BYTES:
        raise RuntimeError('Anonymous diagnostic metadata would exceed the 8 MiB report cap')
    return len(encoded)


def run(job):
    import torch
    from .history_capture_v2 import GateBank, validate_architecture
    from .joint_adapters import decoder_spec
    from .joint_collector import load_native
    from .local_single_adapter import DeviceHistory
    if job.get('stage') != 'async_memory_diagnostic':
        raise ValueError('Unexpected diagnostic stage')
    config = read_json(job['run_config_path'])
    _, execution, _, _ = validate_config(config['config'])
    check_lease(job['lease_path']); budget(16 << 20, execution=execution)
    records, gate, manifest, prompts, items, binding, precision, settings = _inputs(dict(job, stage='smoke'))
    model, tokenizer, _, proof = load_native({'model_key':'deepseek', 'model_path':job['model_path'],
        'revision':REVISION, 'lease_path':job['lease_path']})
    if proof != manifest['model_proof']: raise ValueError('Pinned model proof differs')
    spec, modules = decoder_spec(model, 'deepseek'); validate_architecture(model, spec, modules)
    gate = None
    stack_capture = {'enabled': False, 'error_type': None}
    try:
        torch.cuda.memory._record_memory_history(enabled='all', context='all', stacks='python', max_entries=32768)
        stack_capture['enabled'] = True
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        stack_capture['error_type'] = type(exc).__name__
    by_id = {str(r['id']): r for r in records}
    salt = secrets.token_hex(16)  # deliberately never written to output
    snapshots = []; prev = {}; prev_refs = {}

    def take(name):
        nonlocal prev, prev_refs
        check_lease(job['lease_path'])
        row, current, refs = snapshot(torch, name, salt=salt, previous=prev, prior_refs=prev_refs)
        if snapshots:
            row['gpu_allocated_delta_bytes'] = row['gpu_allocated_bytes'] - snapshots[-1]['gpu_allocated_bytes']
            row['block_histogram_delta'] = histogram_difference(snapshots[-1]['block_histogram'], row['block_histogram'])
        snapshots.append(row); prev, prev_refs = current, refs

    def execute(rid, method, maximum, label, history, *, reuse_stream=None):
        from . import local_single_async
        meta = read_json(items[rid]['metadata_path'])
        plain = assemble_input(prompts[rid], items[rid], meta)
        record = dict(by_id[rid], **plain)
        started = time.perf_counter_ns()
        streams = []
        original_factory = local_single_async.make_cuda_actor
        def observed_factory(predictor, incoming, **kwargs):
            chosen = reuse_stream if reuse_stream is not None else incoming
            streams.append({'incoming_stream_token': hashlib.sha256(
                (salt+':'+str(incoming.cuda_stream)).encode()).hexdigest()[:24],
                'actual_stream_token': hashlib.sha256(
                (salt+':'+str(chosen.cuda_stream)).encode()).hexdigest()[:24],
                'reused_by_diagnostic': reuse_stream is not None})
            if reuse_stream is not None:
                chosen.wait_stream(incoming)
            actor = original_factory(predictor, chosen, **kwargs)
            if reuse_stream is not None:
                original_finish = actor.finish
                def finish_and_wait():
                    result = original_finish()
                    chosen.synchronize()
                    return result
                actor.finish = finish_and_wait
            return actor
        local_single_async.make_cuda_actor = observed_factory
        try:
            summary, events, clocks = _trial(model, tokenizer, spec, modules, history, record,
                prompts[rid]['prompt'], meta, method=method, maximum=maximum,
                lease=job['lease_path'], round_index=0, diagnostic=False)
        finally:
            local_single_async.make_cuda_actor = original_factory
        # Summary may contain token IDs; intentionally discard it rather than
        # persisting content. The three returned objects contain no GPU tensor.
        elapsed = (time.perf_counter_ns()-started)/1e6
        del summary, events, clocks, record, plain, meta
        take(label)
        snapshots[-1]['diagnostic_trial_wall_ms'] = elapsed
        snapshots[-1]['maximum_new_tokens'] = maximum
        snapshots[-1]['method'] = method
        snapshots[-1]['stream_observations'] = streams

    take('model_no_history_initial')
    execute(TIMING_IDS[0], 'pure_no_index', 9, 'pure_short_no_history', None)
    execute(TIMING_IDS[0], 'pure_no_index', 65, 'pure_full_no_history', None)
    gate = GateBank.from_checkpoint(job['model_path'], device='cuda:0')
    history = DeviceHistory(records, gate, layers=LAYERS, capacity=64, lease_path=job['lease_path'])
    torch.cuda.synchronize(); index_refs = _weakrefs_history(history, gate)
    take('shared_device_history_loaded')
    execute(TIMING_IDS[0], 'pure_index', 9, 'pure_short_with_history', history)
    execute(TIMING_IDS[0], 'pure_index', 65, 'pure_full_with_history', history)
    execute(TIMING_IDS[0], 'device_async', 9, 'async_short_first', history)
    execute(TIMING_IDS[0], 'device_async', 65, 'async_full_first', history)
    execute(TIMING_IDS[1], 'device_async', 9, 'async_short_second', history)
    execute(TIMING_IDS[1], 'device_async', 65, 'async_full_second', history)
    reuse_stream = torch.cuda.Stream(device='cuda:0')
    execute(TIMING_IDS[0], 'device_async', 9, 'async_reuse_stream_first', history, reuse_stream=reuse_stream)
    execute(TIMING_IDS[1], 'device_async', 9, 'async_reuse_stream_second', history, reuse_stream=reuse_stream)
    history = gate = None
    gc.collect(); torch.cuda.synchronize()
    take('history_released')
    snapshots[-1]['history_tensor_weakrefs_alive'] = sum(ref() is not None for ref in index_refs)
    snapshots[-1]['history_tensor_weakrefs_dead'] = sum(ref() is None for ref in index_refs)

    # Independent synthetic GEMMs distinguish same/new stream and thread reuse.
    # Inputs contain zeros only and are not derived from model or user data.
    q = torch.zeros((2,2048), device='cuda:0', dtype=torch.float32)
    w = torch.zeros((2048,64), device='cuda:0', dtype=torch.float32)
    take('synthetic_gemm_inputs')
    def gemm(stream):
        torch.cuda.set_device(0)
        with torch.inference_mode(), torch.cuda.stream(stream):
            result = torch.mm(q, w)
        stream.synchronize()
        del result
    def stream_id(stream):
        return hashlib.sha256((salt+':'+str(stream.cuda_stream)).encode()).hexdigest()[:24]
    same_stream = torch.cuda.Stream(device='cuda:0')
    for index in range(2):
        gemm(same_stream); take('synthetic_same_stream_main_'+str(index))
        snapshots[-1]['stream_token'] = stream_id(same_stream)
    for index in range(2):
        fresh = torch.cuda.Stream(device='cuda:0'); gemm(fresh)
        take('synthetic_new_stream_main_'+str(index)); snapshots[-1]['stream_token'] = stream_id(fresh)
    for index in range(2):
        errors = []
        def invoke():
            try: gemm(same_stream)
            except BaseException as exc: errors.append(exc)
        thread = threading.Thread(target=invoke); thread.start(); thread.join(timeout=30)
        if thread.is_alive() or errors:
            raise RuntimeError('Fresh-thread synthetic GEMM failed') from (errors[0] if errors else None)
        take('synthetic_same_stream_new_thread_'+str(index)); snapshots[-1]['stream_token'] = stream_id(same_stream)
    pending, completed = queue.Queue(), queue.Queue()
    def persistent_worker():
        while True:
            if pending.get() is None: return
            try: gemm(same_stream); completed.put(None)
            except BaseException as exc: completed.put(exc)
    thread = threading.Thread(target=persistent_worker); thread.start()
    try:
        for index in range(2):
            pending.put(True)
            error = completed.get(timeout=30)
            if error is not None: raise RuntimeError('Persistent-thread synthetic GEMM failed') from error
            take('synthetic_same_stream_same_thread_'+str(index)); snapshots[-1]['stream_token'] = stream_id(same_stream)
    finally:
        pending.put(None); thread.join(timeout=30)
        if thread.is_alive(): raise RuntimeError('Persistent synthetic GEMM thread did not exit')
    report = {'passed': True, 'stage': job['stage'], 'run_config_identity': job['identity'],
        'purpose': 'anonymous allocation diagnosis; not a latency benchmark',
        'privacy': 'salted storage tokens, tensor metadata and referrer type counts only; no values, prompts, token IDs or raw addresses',
        'snapshot_notes': 'Python GC cannot enumerate all C++-held allocations; allocator block histograms capture a distinct view. Census list/frame references appear in referrer counts.',
        'history_weakrefs_cleared': next(s for s in snapshots if s['name']=='history_released')['history_tensor_weakrefs_alive'] == 0,
        'allocation_stack_capture': stack_capture,
        'stream_experiment': 'In-process diagnostic only: matched short requests with fresh vs explicitly reused actor stream; separate synthetic GEMMs vary stream and thread. No CUDA workspace clearing or precision changes.',
        'report_size_cap_bytes': MAX_REPORT_BYTES,
        'reference_delta_safety_threshold_unchanged_bytes': 32 << 20,
        'model_revision': REVISION, 'precision': precision, 'settings': settings,
        'snapshots': snapshots}
    output = Path(job['output_dir']) / 'async_memory_diagnostic' / 'allocation_diagnostic.json'
    clip_report(report)
    check_lease(job['lease_path']); budget(MAX_REPORT_BYTES, execution=execution)
    atomic_json(output, report)
    return _stage_receipt(job, [output], observations=len(snapshots),
                          history_weakrefs_cleared=report['history_weakrefs_cleared'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(read_json(args.job))
        print(json.dumps({'passed':result['passed'],'stage':result['stage']}),flush=True)
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__': main()
