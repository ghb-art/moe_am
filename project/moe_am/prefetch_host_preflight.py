"""Read-only checkpoint-header and conservative host-memory preflight.

No Torch import, checkpoint tensor materialization, CUDA call or platform
service modification. This is diagnostic evidence, never GPU admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from .common import atomic_json, now, read_json, sha_file

MODEL = Path('/opt/moe/project/models/DeepSeek-V2-Lite-604d5664')
REVISION = '604d5664dddd88a0433dbae533b7fe9472482de0'
OUTPUT = Path('/opt/moe/data/results/deepseek_local_prefetch_13g_v2/preflight/host_memory.json')
PATTERN = re.compile(r'^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$')
MAX_HEADER_BYTES = 16 << 20


def next_power_two(value):
    if type(value) is not int or value <= 0:
        raise ValueError('A positive allocation size is required')
    return 1 << (value - 1).bit_length()


def read_header(path):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('Truncated safetensors header')
        size = struct.unpack('<Q', prefix)[0]
        if size < 2 or size > MAX_HEADER_BYTES:
            raise ValueError('Unexpected safetensors header size')
        data = stream.read(size)
        if len(data) != size:
            raise ValueError('Truncated safetensors metadata')
    return json.loads(data), hashlib.sha256(prefix + data).hexdigest()


def inventory(config, shards):
    geometry = (config.get('num_hidden_layers'), config.get('first_k_dense_replace'),
        config.get('hidden_size'), config.get('moe_intermediate_size'),
        config.get('n_routed_experts'), config.get('num_experts_per_tok'))
    if geometry != (27, 1, 2048, 1408, 64, 6):
        raise ValueError('Checkpoint geometry differs from the fixed experiment')
    expected = {'gate_proj': [1408, 2048], 'up_proj': [1408, 2048],
                'down_proj': [2048, 1408]}
    seen = set()
    header_hashes = {}
    for path in shards:
        header, header_hashes[path.name] = read_header(path)
        for name, row in header.items():
            match = PATTERN.fullmatch(name)
            if match is None:
                continue
            layer, expert, part = int(match[1]), int(match[2]), match[3]
            if (not 1 <= layer < 27 or not 0 <= expert < 64 or row.get('dtype') != 'BF16'
                    or row.get('shape') != expected[part] or name in seen):
                raise ValueError('Unexpected, duplicate or non-BF16 routed checkpoint tensor: ' + name)
            seen.add(name)
    if len(seen) != 26 * 64 * 3:
        raise ValueError('Incomplete routed-expert checkpoint tensor inventory')
    return {'checkpoint_routed_tensors': len(seen), 'header_sha256': header_hashes,
            'hidden_size': 2048, 'intermediate_size': 1408, 'expert_count': 64,
            'routed_layers': 26, 'top_k': 6}


def estimate(info):
    h, m, n, layers = (info[key] for key in
                       ('hidden_size', 'intermediate_size', 'expert_count', 'routed_layers'))
    gate_up = n * 2 * m * h * 2
    down = n * h * m * 2
    per_expert = (gate_up + down) // n
    pinned_payload = (gate_up + down) * layers
    rounded = (next_power_two(gate_up) + next_power_two(down)) * layers
    if per_expert != 17_301_504 or pinned_payload != 28_789_702_656:
        raise ValueError('Packed model expert payload differs from the frozen protocol')
    fixed_nonrouted = 2_623_266_048  # previous verified native model inspection
    baseline_lower_bound = rounded + fixed_nonrouted
    limit = 64 << 30
    return {'per_expert_bytes': per_expert, 'expert_slots': 256,
        'expert_slot_payload_bytes': 256 * per_expert,
        'packed_gate_up_bytes_per_layer': gate_up, 'packed_down_bytes_per_layer': down,
        'number_of_pinned_parameter_allocations': 2 * layers,
        'pinned_tensor_payload_bytes': pinned_payload,
        'pinned_allocator_power_of_two_estimate_bytes': rounded,
        'pinned_estimate_basis': 'Torch native host allocator source; not an observed runtime peak',
        'previously_inspected_nonrouted_cpu_storage_bytes': fixed_nonrouted,
        'pin_plus_nonrouted_accounted_bytes': baseline_lower_bound,
        'container_memory_limit_bytes': limit,
        'unallocated_remainder_before_history_and_runtime_bytes': limit - baseline_lower_bound,
        'excluded_unmeasured': ['history and index CPU storage', 'model-loading transients',
            'CUDA host allocations beyond expert masters', 'allocator fragmentation',
            'runtime, cgroup page cache and page-table overhead'],
        'actual_host_allocator_peak_measured': False,
        'complete_worker_memory_admission': False}


def run():
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_prefetch_13g_v2 import verify, PRIOR_GPU_BARRIER, EXECUTION
    from .local_single_pipeline import budget
    io = assert_host_io_cap()
    previous = verify()
    budget(4 << 20, execution=EXECUTION)
    asset = read_json(MODEL/'.moe_am_verified.json')
    if asset.get('revision') != REVISION:
        raise ValueError('Prior verified checkpoint revision differs')
    shards = tuple(sorted(MODEL.glob('model-*-of-*.safetensors')))
    if len(shards) != 4:
        raise ValueError('Expected four verified checkpoint shards')
    for shard in shards:
        record = asset['files'][shard.name]
        actual = shard.stat()
        if actual.st_size != record['size'] or actual.st_mtime_ns != record['mtime_ns']:
            raise ValueError('Checkpoint shard stat identity changed: ' + shard.name)
    config = read_json(MODEL/'config.json')
    if sha_file(MODEL/'config.json') != asset['files']['config.json']['sha256']:
        raise ValueError('Checkpoint config differs from prior verified identity')
    info = inventory(config, shards)
    data = {'schema': 'prefetch-host-preflight-v1', 'revision': REVISION,
        'scope': 'CPU-only metadata and conservative accounting; not model execution or GPU admission',
        'inventory': info, 'estimate': estimate(info), 'host_io': io,
        'verified_asset_receipt_sha256': sha_file(MODEL/'.moe_am_verified.json'),
        'shards_full_rehashed': False, 'frozen_v2_identity': previous['identity'],
        'prior_gpu_barrier_present': PRIOR_GPU_BARRIER.exists(), 'gpu_initialized': False,
        'completed_at': now()}
    if OUTPUT.exists():
        raise FileExistsError('Preserve existing host preflight receipt')
    atomic_json(OUTPUT, data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    result = run() if args.command == 'run' else (read_json(OUTPUT) if OUTPUT.exists() else {'phase': 'not_run'})
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__': main()
