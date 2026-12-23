"""Guarded synthetic host-to-device expert-size copy probe.

This measures only copies, not model inference, expert execution, predictor,
cache management, or host packing. The caller must launch via the shared
site-priority guard and provide a frozen local_single_pipeline job identity.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import budget, validate_config, verify

ROOT = Path('/opt/moe/data/results/deepseek_13gb_transfer_probe_v1')
STAGE = 'h2d_transfer_probe'
EXPERT_BYTES = 3 * 2048 * 1408 * 2
EXPERTS = 6
TOTAL_LIMIT_BYTES = 13_000_000_000
# This probe needs <110 MB of GPU tensor storage. The low allocator limit plus
# a low idle-device admission threshold leaves margin for CUDA context and
# non-PyTorch allocations. NVML device usage is still checked independently.
ALLOCATOR_LIMIT_BYTES = 1_000_000_000
MAX_INITIAL_DEVICE_USED_BYTES = 2_000_000_000
REPETITIONS = 30
WARMUPS = 5
SEED = 17
MODES = ('one_expert', 'six_separate', 'one_contiguous_six')
MEMORY_KINDS = ('pinned', 'pageable')


def size_for(mode):
    if mode not in MODES:
        raise ValueError('Unknown copy mode')
    return EXPERT_BYTES if mode == 'one_expert' else EXPERTS * EXPERT_BYTES


def design(repetitions=REPETITIONS, seed=SEED):
    if type(repetitions) is not int or repetitions < 1 or type(seed) is not int:
        raise ValueError('Invalid repetitions or random seed')
    items = [(memory, mode) for memory in MEMORY_KINDS for mode in MODES]
    rng = random.Random(seed)
    schedule = []
    for iteration in range(repetitions):
        order = list(items)
        rng.shuffle(order)
        schedule.extend((iteration, memory, mode) for memory, mode in order)
    return schedule


def summarise(rows):
    expected = {(memory, mode) for memory in MEMORY_KINDS for mode in MODES}
    output = []
    if {(row['memory'], row['mode']) for row in rows} != expected:
        raise ValueError('Incomplete transfer conditions')
    for memory, mode in sorted(expected):
        group = [row for row in rows if row['memory'] == memory and row['mode'] == mode]
        if (len(group) != REPETITIONS or len({r['iteration'] for r in group}) != REPETITIONS or
                any(r['payload_bytes'] != size_for(mode) for r in group)):
            raise ValueError('Repeated sample coverage or payload mismatch')
        result = {'memory': memory, 'mode': mode, 'samples': len(group),
                  'payload_bytes': size_for(mode)}
        for field in ('gpu_ms', 'cpu_wall_ms'):
            vals = sorted(float(r[field]) for r in group)
            if any(not math.isfinite(x) or x <= 0 for x in vals):
                raise ValueError('Invalid observed duration')
            result[field] = {'mean': statistics.mean(vals), 'p50': statistics.median(vals),
                             'p95': vals[math.floor(.95 * (len(vals) - 1))],
                             'min': vals[0], 'max': vals[-1]}
        result['gpu_effective_gib_s_from_mean'] = (size_for(mode) / (1 << 30)) / (result['gpu_ms']['mean'] / 1000)
        output.append(result)
    return output


def nvml_snapshot():
    """Read global device consumption; fail closed on unknown or malformed data."""
    command = ['nvidia-smi', '-i', '0', '--query-gpu=uuid,name,memory.total,memory.used,memory.free,pcie.link.gen.current,pcie.link.width.current',
               '--format=csv,noheader,nounits']
    text = subprocess.run(command, check=True, capture_output=True, text=True, timeout=8).stdout.strip()
    lines = text.splitlines()
    if len(lines) != 1:
        raise ValueError('Expected exactly one queried physical device')
    fields = [x.strip() for x in lines[0].split(',')]
    if len(fields) != 7 or not fields[0].startswith('GPU-'):
        raise ValueError('Unknown NVIDIA GPU memory observation')
    def mib(s):
        if not s.isdigit():
            raise ValueError('NVIDIA GPU memory is unavailable')
        return int(s) * (1 << 20)
    return {'uuid': fields[0], 'name': fields[1], 'total_bytes': mib(fields[2]),
            'used_bytes': mib(fields[3]), 'free_bytes': mib(fields[4]),
            'pcie_gen_current': fields[5], 'pcie_width_current': fields[6],
            'memory_granularity_bytes': 1 << 20, 'observed_at': now()}


def enforce_device_limit(snapshot, *, initial=False):
    required = ('total_bytes', 'used_bytes', 'free_bytes')
    if any(type(snapshot.get(k)) is not int or snapshot[k] < 0 for k in required):
        raise ValueError('Unknown or invalid device memory reading')
    # Leave one reported MiB as rounding headroom.
    if snapshot['used_bytes'] + (1 << 20) > TOTAL_LIMIT_BYTES:
        raise RuntimeError('13 GB total device limit exceeded or unknown')
    if initial and snapshot['used_bytes'] > MAX_INITIAL_DEVICE_USED_BYTES:
        raise RuntimeError('Initial device memory exceeds probe admission ceiling')
    return True


def validate_job(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve() or ROOT.is_symlink()
            or not job.get('identity') or not job.get('run_config_path')):
        raise ValueError('Expected the dedicated GPU-guarded probe job')
    return True


def run(job):
    validate_job(job)
    record = read_json(job['run_config_path'])
    verify(record, ROOT)
    if record.get('identity') != job['identity']:
        raise ValueError('Frozen probe identity mismatch')
    _, execution, _, _ = validate_config(record['config'])
    check_lease(job['lease_path'])
    budget(32 << 20, execution=execution)
    before = nvml_snapshot()
    enforce_device_limit(before, initial=True)

    import torch
    if torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0':
        raise RuntimeError('Fixed Torch/CUDA runtime differs')
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    fraction = ALLOCATOR_LIMIT_BYTES / int(properties.total_memory)
    if not 0 < fraction < 1:
        raise RuntimeError('Invalid GPU allocator fraction')
    # Per-process caching-allocator fraction is NOT a total GPU device limit;
    # global NVML observations above and below are a separate conservative
    # fail-closed check. Do not claim they observe all instantaneous peaks.
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    after_context = nvml_snapshot()
    enforce_device_limit(after_context)

    setup_start = time.perf_counter_ns()
    pinned = torch.empty(EXPERTS * EXPERT_BYTES, dtype=torch.uint8, device='cpu', pin_memory=True)
    pageable = torch.empty(EXPERTS * EXPERT_BYTES, dtype=torch.uint8, device='cpu', pin_memory=False)
    if not pinned.is_pinned() or pageable.is_pinned():
        raise RuntimeError('Host memory type mismatch')
    for i in range(EXPERTS):
        sl = slice(i * EXPERT_BYTES, (i + 1) * EXPERT_BYTES)
        pinned[sl].fill_(i + 1)
        pageable[sl].fill_(i + 1)
    destination = torch.empty(EXPERTS * EXPERT_BYTES, dtype=torch.uint8, device='cuda:0')
    destination.zero_()
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(0))
    stream.synchronize()
    setup_ms = (time.perf_counter_ns() - setup_start) / 1e6
    observations = [dict(phase='before_context', **before),
                    dict(phase='after_context', **after_context),
                    dict(phase='after_allocation', **nvml_snapshot())]
    for value in observations:
        enforce_device_limit(value)

    def copy(source, mode):
        if mode == 'one_expert':
            destination[:EXPERT_BYTES].copy_(source[:EXPERT_BYTES], non_blocking=True)
        elif mode == 'six_separate':
            for i in range(EXPERTS):
                s = slice(i * EXPERT_BYTES, (i + 1) * EXPERT_BYTES)
                destination[s].copy_(source[s], non_blocking=True)
        elif mode == 'one_contiguous_six':
            destination.copy_(source, non_blocking=True)
        else:
            raise ValueError('Unknown copy mode')

    def measured(memory, mode):
        source = pinned if memory == 'pinned' else pageable
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        tick = time.perf_counter_ns()
        with torch.cuda.stream(stream):
            start.record(stream)
            copy(source, mode)
            end.record(stream)
        end.synchronize()
        cpu_ms = (time.perf_counter_ns() - tick) / 1e6
        gpu_ms = float(start.elapsed_time(end))
        if not math.isfinite(gpu_ms) or gpu_ms <= 0 or cpu_ms <= 0:
            raise ValueError('Non-positive or nonfinite transfer duration')
        return {'memory': memory, 'mode': mode, 'payload_bytes': size_for(mode),
                'gpu_ms': gpu_ms, 'cpu_wall_ms': cpu_ms}

    def verify_destination(mode):
        # Diagnostic D2H sample is after timing and isn't part of the copy
        # measurement. Check each expert's distinct pattern, including ends.
        count = 1 if mode == 'one_expert' else EXPERTS
        with torch.cuda.stream(stream):
            pieces = [destination[i * EXPERT_BYTES + offset:i * EXPERT_BYTES + offset + 1].cpu().item()
                      for i in range(count) for offset in (0, EXPERT_BYTES - 1)]
        stream.synchronize()
        expected = [i + 1 for i in range(count) for _ in range(2)]
        if pieces != expected:
            raise RuntimeError('Copy pattern verification failed')

    first_use, warmups = [], []
    for memory in MEMORY_KINDS:
        for mode in MODES:
            check_lease(job['lease_path'])
            value = measured(memory, mode)
            value['scope'] = 'first_in_this_process_for_condition'
            first_use.append(value)
            verify_destination(mode)
            for _ in range(WARMUPS):
                warmups.append(measured(memory, mode))
            snapshot = dict(phase=f'condition_{memory}_{mode}', **nvml_snapshot())
            enforce_device_limit(snapshot)
            observations.append(snapshot)

    rows = []
    for iteration, memory, mode in design():
        check_lease(job['lease_path'])
        value = measured(memory, mode)
        value['iteration'] = iteration
        rows.append(value)
        if len(rows) % 30 == 0:
            snapshot = dict(phase=f'warm_sample_{len(rows)}', **nvml_snapshot())
            enforce_device_limit(snapshot)
            observations.append(snapshot)
    stream.synchronize()
    snapshot = dict(phase='after_measurement', **nvml_snapshot())
    enforce_device_limit(snapshot)
    observations.append(snapshot)
    output = ROOT / STAGE / 'summary.json'
    payload = {'schema': 'expert-h2d-microprobe-v1', 'passed': True, 'identity': job['identity'],
        'completed_at': now(), 'expert_bytes': EXPERT_BYTES, 'expert_count': EXPERTS,
        'total_limit_bytes': TOTAL_LIMIT_BYTES, 'allocator_limit_bytes': ALLOCATOR_LIMIT_BYTES,
        'allocator_fraction': fraction, 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'device_name': properties.name, 'setup_ms': setup_ms, 'seed': SEED,
        'warmups_per_condition': WARMUPS, 'repetitions_per_condition': REPETITIONS,
        'conditions': [{'memory': memory, 'mode': mode, 'payload_bytes': size_for(mode)}
                       for memory in MEMORY_KINDS for mode in MODES],
        'first_use': first_use, 'warm_summary': summarise(rows), 'warm_samples': rows,
        'memory_observations': observations, 'torch_allocated_peak_bytes': torch.cuda.max_memory_allocated(0),
        'torch_reserved_peak_bytes': torch.cuda.max_memory_reserved(0),
        'timing': {'cpu_wall': 'start event submission through end event synchronization, includes enqueue and wait',
                   'gpu': 'CUDA events on copy stream, completion synchronized before reading elapsed; '
                          'elapsed may include stream idle gaps while Python enqueues later copies',
                   'cold': 'first transfer of each condition in this process; not an isolated cold boot',
                   'warm': '5 warmups per condition, then seeded mixed order; 30 repetitions per condition'},
        'scope': 'Synthetic contiguous bytes only. No model, predictor, cache policy, model compute, '
                 'expert packing, CPU contention, pipeline overlap or end-to-end inference measured.',
        'memory_scope': 'Global NVIDIA device-used snapshots are sampled, not a continuously hard-enforced '
                        'per-process peak. PyTorch allocator fraction does not bound external CUDA allocations.',
        'transfer_geometry': 'One expert is 3 x 2048 x 1408 BF16 bytes; batched six assumes already contiguous '
                             'CPU weights and excludes any packing cost. Real checkpoint layout may differ.'}
    atomic_json(output, payload)
    check_lease(job['lease_path'])
    budget(1 << 20, execution=execution)
    receipt = {'passed': True, 'stage': STAGE, 'identity': job['identity'],
        'completed_at': now(), 'outputs': {str(output.relative_to(ROOT)): sha_file(output)}}
    atomic_json(ROOT / 'receipts' / f'{STAGE}.json', receipt)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    result = run(read_json(args.job))
    print(json.dumps({'stage': STAGE, 'passed': result['passed']}), flush=True)


if __name__ == '__main__':
    main()
