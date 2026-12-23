"""Guarded cuBLAS workspace/stream lifetime diagnostic, separate from timing.

This worker loads the pinned native GateBank and runs the actual 2x2048 Gate
projection on a frozen real a/m query. It never changes CUDA math settings or
clears the allocator/workspaces. It records only scalar metadata and hashes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import os
import queue
import threading
import time
from pathlib import Path

from .common import BusinessBusy, atomic_json, check_lease, read_json
from .local_single_benchmark import _inputs, _stage_receipt
from .local_single_pipeline import budget, validate_config

DEFAULT_WORKSPACE_BYTES = 8_519_680


def block_counts(segments, size=DEFAULT_WORKSPACE_BYTES):
    counts = Counter()
    for segment in segments:
        for block in segment.get('blocks', []):
            if int(block.get('size', 0)) == size:
                counts[str(block.get('state', 'unknown'))] += 1
    return dict(counts)


def delta_row(*, scenario, iteration, before, after, result, size=DEFAULT_WORKSPACE_BYTES):
    delta = after['allocated_bytes'] - before['allocated_bytes']
    return {'scenario': scenario, 'iteration': iteration, 'thread_ordinal': result['thread_ordinal'],
            'thread_id': result['thread_id'], 'stream_handle': result['stream_handle'],
            'blas_handle': result.get('blas_handle'),
            'blas_handle_unavailable_reason': result.get('blas_handle_unavailable_reason'),
            'projection_shape': result['projection_shape'], 'projection_sha256': result['projection_sha256'],
            'allocated_before_bytes': before['allocated_bytes'],
            'allocated_after_bytes': after['allocated_bytes'], 'allocated_delta_bytes': delta,
            'reserved_before_bytes': before['reserved_bytes'], 'reserved_after_bytes': after['reserved_bytes'],
            'matches_one_default_workspace_delta': delta == size,
            'default_workspace_block_counts_before': before['workspace_block_counts'],
            'default_workspace_block_counts_after': after['workspace_block_counts']}


class SerialThread:
    """One persistent thread, configurable independent of CUDA for CPU tests."""
    def __init__(self, work, *, timeout_seconds=30):
        if timeout_seconds <= 0:
            raise ValueError('Positive worker timeout required')
        self.work = work
        self.timeout_seconds = timeout_seconds
        self.jobs, self.results = queue.Queue(), queue.Queue()
        self.worker = threading.Thread(target=self._run, name='stream-diagnostic', daemon=True)
        self.worker.start()

    def _run(self):
        while True:
            item = self.jobs.get()
            if item is None:
                return
            try:
                self.results.put((True, self.work(*item)))
            except BaseException as exc:
                self.results.put((False, exc))

    def call(self, *args):
        self.jobs.put(args)
        try:
            okay, result = self.results.get(timeout=self.timeout_seconds)
        except queue.Empty:
            raise TimeoutError('CUDA diagnostic worker did not return before its deadline') from None
        if not okay:
            raise result
        return result

    def close(self):
        self.jobs.put(None)
        self.worker.join(timeout=self.timeout_seconds)
        if self.worker.is_alive():
            raise TimeoutError('CUDA diagnostic worker did not stop before its deadline')


def snapshot(torch):
    gc.collect()
    torch.cuda.synchronize()
    return {'allocated_bytes': int(torch.cuda.memory_allocated(0)),
            'reserved_bytes': int(torch.cuda.memory_reserved(0)),
            'workspace_block_counts': block_counts(torch.cuda.memory_snapshot())}


def _project(torch, gate, vectors, stream, thread_ordinal, lease):
    check_lease(lease)
    torch.cuda.set_device(0)
    with torch.cuda.stream(stream), torch.inference_mode():
        result = gate.project(2, vectors)
        if tuple(result.shape) != (2, 64) or result.dtype != torch.float32:
            raise ValueError('Real two-row Gate projection geometry/dtype differs')
        value = result.detach().cpu().contiguous()
        digest = hashlib.sha256(value.numpy().tobytes()).hexdigest()
        try:
            handle = int(torch.cuda.current_blas_handle())
            unavailable = None
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            handle = None
            unavailable = type(exc).__name__
        del result, value
    return {'thread_ordinal': thread_ordinal, 'thread_id': threading.get_ident(),
            'stream_handle': int(stream.cuda_stream), 'blas_handle': handle,
            'blas_handle_unavailable_reason': unavailable,
            'projection_shape': [2, 64], 'projection_sha256': digest}


def _one_new_thread(work, *args):
    worker = SerialThread(work)
    try:
        return worker.call(*args)
    finally:
        worker.close()


def run(job):
    import torch
    if job.get('stage') != 'async_stream_diagnostic':
        raise ValueError('Unexpected stream diagnostic stage')
    lease = job.get('lease_path')
    check_lease(lease)
    config = read_json(job['run_config_path'])
    _, execution, _, _ = validate_config(config['config'])
    budget(8 << 20, execution=execution)
    records, gate, manifest, prompts, items, binding, precision, settings = _inputs(dict(job, stage='smoke'))
    n = job.get('iterations', 4)
    if type(n) is not int or not 2 <= n <= 8:
        raise ValueError('Iterations must be between 2 and 8 per scenario')
    record = sorted(records, key=lambda x: str(x['id']))[0]
    if record['a'].shape[0] < 2 or record['a'].shape[-1] != 2048:
        raise ValueError('Pinned history lacks the real two-component query')
    # Layer 2 E0 query is (a1, dense FFN0) from a completed real decode token.
    vectors = torch.stack((record['a'][1, 1], record['ffn'][1, 0])).to(gate.device)
    torch.cuda.synchronize()
    initial = snapshot(torch)
    rows = []
    live_streams = []
    def work(stream, ordinal):
        return _project(torch, gate, vectors, stream, ordinal, lease)
    # Each scenario's stream objects are retained for the entire diagnostic:
    # Python/CUDA may otherwise return a freed stream to the stream pool.
    same_thread_stream = torch.cuda.Stream(device=gate.device)
    live_streams.append(same_thread_stream)
    worker = SerialThread(work)
    try:
        for i in range(n):
            check_lease(lease); before = snapshot(torch)
            result = worker.call(same_thread_stream, 0)
            after = snapshot(torch)
            rows.append(delta_row(scenario='same_stream_same_thread', iteration=i,
                                  before=before, after=after, result=result))
    finally:
        worker.close()
    thread_swap_stream = torch.cuda.Stream(device=gate.device)
    live_streams.append(thread_swap_stream)
    for i in range(n):
        check_lease(lease); before = snapshot(torch)
        result = _one_new_thread(work, thread_swap_stream, i+1)
        after = snapshot(torch)
        rows.append(delta_row(scenario='same_stream_new_thread', iteration=i,
                              before=before, after=after, result=result))
    for i in range(n):
        check_lease(lease)
        stream = torch.cuda.Stream(device=gate.device); live_streams.append(stream)
        before = snapshot(torch)
        result = _one_new_thread(work, stream, n+i+1)
        after = snapshot(torch)
        rows.append(delta_row(scenario='new_stream_new_thread', iteration=i,
                              before=before, after=after, result=result))
    final = snapshot(torch)
    expected_streams = n+2
    handles = {int(x.cuda_stream) for x in live_streams}
    if len(handles) != expected_streams:
        raise RuntimeError('Diagnostic did not obtain distinct CUDA stream handles')
    digest_set = {r['projection_sha256'] for r in rows}
    summary = {'passed': True, 'stage': job['stage'], 'iterations_per_scenario': n,
        'projection': {'target_layer': 2, 'query_components': ['a1', 'dense_ffn0'],
                       'input_shape': [2, 2048], 'output_shape': [2, 64], 'precision': 'native GateBank.project FP32'},
        'initial': initial, 'final': final, 'observations': rows,
        'projection_outputs_bitwise_equal': len(digest_set) == 1,
        'distinct_stream_handles': len(handles),
        'default_workspace_bytes_reference': DEFAULT_WORKSPACE_BYTES,
        'interpretation': 'Exact size/stream association is diagnostic evidence; allocator attribution and actual async workload require independent verification.',
        'disclosure': 'Stream and BLAS handles are process-local scalar identifiers; input/outputs are not saved.',
        'changes_cuda_environment': False, 'clears_workspaces_or_allocator': False,
        'workspace_environment': {name: os.environ.get(name) for name in
                                  ('CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE')},
        'real_model_forward': False, 'runtime_precision': precision, 'precision_settings': settings}
    out = Path(job['output_dir'])/'async_stream_diagnostic'/'stream_diagnostic.json'
    check_lease(lease); budget(1 << 20, execution=execution)
    atomic_json(out, summary)
    return _stage_receipt(job, [out], observations=len(rows),
                          projection_outputs_bitwise_equal=summary['projection_outputs_bitwise_equal'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(read_json(args.job))
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
