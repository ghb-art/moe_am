"""Native DeepSeek WildChat capture, isolated from all sealed experiments.

This module reuses the validated observer and native generation loop.  Its
input contract and BF16 export format are new: no GSM8K length exception or
engineering-fixture flag is used.  Importing it does not import Torch or CUDA.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
import uuid

from .common import atomic_json, check_lease, digest, now, read_json, sha_file

SCHEMA = 'deepseek-wildchat-native-bf16-v1'
TARGETS = tuple(range(2, 27))
VALUE_LAYERS = tuple(range(1, 27))
KINDS = ('smoke', 'validation', 'build')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _settings():
    from . import wildchat_spec
    return wildchat_spec


def trace_stem(row):
    return hashlib.sha256(str(row['id']).encode('utf-8')).hexdigest()[:24]


def validate_row(row, *, vocab_size=None, categories=None):
    """The real input IDs are consumed directly, never decoded/re-encoded."""
    _require(isinstance(row, dict), 'Prepared WildChat request must be an object')
    for name in ('id', 'prompt', 'category', 'document_group'):
        _require(isinstance(row.get(name), str) and bool(row[name].strip()),
                 'Prepared request lacks nonempty ' + name)
    ids = row.get('input_ids')
    _require(isinstance(ids, list) and 0 < len(ids) <= 512
             and all(type(x) is int and x >= 0 for x in ids),
             'WildChat requires original input IDs of length1..512')
    if vocab_size is not None:
        _require(all(x < vocab_size for x in ids), 'Input ID outside checkpoint vocabulary')
    if categories is not None:
        _require(row['category'] in categories, 'Unknown WildChat task category')
    _require(row.get('domain', row['category']) == row['category'],
             'Domain must be the unique sampling category')
    _require(row.get('original_token_length') == len(ids)
             and row.get('truncated_token_length') == len(ids)
             and row.get('truncated') is False,
             'WildChat inputs must be complete and untruncated')
    if row.get('stage_rank') is not None:
        _require(type(row['stage_rank']) is int and 1 <= row['stage_rank'] <= 125,
                 'Invalid category-local stage rank')
    return ids


def load_rows(path, *, kind, stage=None, categories=None):
    _require(kind in KINDS, 'Unknown collection kind')
    # JSONL records end at the file's LF, not at Unicode separators inside a
    # valid JSON string (for example a literal U+2028 in the original prompt).
    with Path(path).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    seen = set()
    for row in rows:
        validate_row(row, categories=categories)
        _require(row['id'] not in seen, 'Duplicate request ID')
        seen.add(row['id'])
    _require(bool(rows), 'Prepared WildChat inputs are empty')
    if kind == 'build':
        _require(stage in (200, 400, 800, 1000), 'Build stage must be200/400/800/1000')
        _require(all(type(row.get('stage_rank')) is int for row in rows),
                 'Build inputs require category-local nested ranks')
        rows = [row for row in rows if row['stage_rank'] <= stage // 8]
        _require(len(rows) == stage, 'Nested build stage has the wrong request count')
        if categories is not None:
            _require(all(sum(r['category'] == c for r in rows) == stage // 8
                         for c in categories), 'Nested build category quota differs')
        return sorted(rows, key=lambda r: (r['stage_rank'], r['category'], r['id']))
    if kind == 'validation':
        _require(len(rows) == 80, 'Validation requires exactly80 independent requests')
        if categories is not None:
            _require(all(sum(r['category'] == c for r in rows) == 10 for c in categories),
                     'Validation category quota differs')
    return sorted(rows, key=lambda r: r['id'])


def make_arrays(native, gate, kind, *, lease=None):
    """Build FP32 keys from full native BF16 requests; never quantize values.

    m0 remains available until target2's key is constructed.  Validation
    retains it separately because a later single-event replay needs that real
    query branch; it is not part of the operational26-layer coarse payload.
    """
    import numpy as np
    import torch
    from .history_bitwidth_codec import row_states
    from .history_evaluation import _normalized_projected

    _require(kind in KINDS, 'Unknown collection kind')
    count = int(native['a'].shape[0])
    _require(0 <= count <= 64, 'Capture has more than64 real decode steps')
    for name in ('a', 'ffn'):
        value = native[name]
        _require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                 and value.dtype == torch.bfloat16 and value.shape == (count, 27, 2048),
                 'Expected native BF16[D,27,2048] ' + name)
    ka, km = [], []
    flags = np.empty((count, 25), dtype=np.uint8)
    for li, target in enumerate(TARGETS):
        check_lease(lease)
        # Deliberately identical complete-request batch path to coarse_history.
        a, av, az = _normalized_projected(gate, target, native['a'][:, target - 1], 64)
        m, mv, mz = _normalized_projected(gate, target, native['ffn'][:, target - 2], 64)
        va = torch.isfinite(native['a'][:, target].float()).all(dim=1).numpy()
        vm = torch.isfinite(native['ffn'][:, target - 1].float()).all(dim=1).numpy()
        ka.append(a); km.append(m)
        flags[:, li] = row_states(av, az, mv, mz, va, vm)
    result = {
        'a': native['a'][:, 1:].contiguous(),
        'ffn': native['ffn'][:, 1:].contiguous(),
        'keys_a': torch.from_numpy(np.stack(ka, axis=1)),
        'keys_m': torch.from_numpy(np.stack(km, axis=1)),
        'flags': torch.from_numpy(flags),
    }
    for name in ('decode_steps', 'input_token_ids', 'next_token_ids', 'absolute_positions'):
        result[name] = native[name].contiguous()
    if kind in ('smoke', 'validation'):
        result['dense_m0'] = native['ffn'][:, 0].contiguous()
        for name in ('router_residual', 'expert_ids', 'expert_weights', 'router_logits'):
            result[name] = native[name].contiguous()
    if kind == 'smoke':
        result['attention_a0'] = native['a'][:, 0].contiguous()
    validate_arrays(result, count, kind)
    return result


def validate_arrays(arrays, count, kind):
    """Check the published shape, native dtype and real decode coordinates."""
    import torch
    _require(kind in KINDS and type(count) is int and 0 <= count <= 64,
             'Invalid native trace kind/count')
    fields = {
        'a': (torch.bfloat16, (count, 26, 2048)),
        'ffn': (torch.bfloat16, (count, 26, 2048)),
        'keys_a': (torch.float32, (count, 25, 64)),
        'keys_m': (torch.float32, (count, 25, 64)),
        'flags': (torch.uint8, (count, 25)),
        **{name: (torch.int64, (count,)) for name in
           ('decode_steps', 'input_token_ids', 'next_token_ids', 'absolute_positions')},
    }
    if kind in ('smoke', 'validation'):
        fields.update(dense_m0=(torch.bfloat16, (count, 2048)),
            router_residual=(torch.bfloat16, (count, 26, 2048)),
            router_logits=(torch.float32, (count, 26, 64)),
            expert_ids=(torch.int64, (count, 26, 6)),
            expert_weights=(torch.float32, (count, 26, 6)))
    if kind == 'smoke':
        fields['attention_a0'] = (torch.bfloat16, (count, 2048))
    _require(set(arrays) == set(fields), 'Published native trace field registry differs')
    for name, (dtype, shape) in fields.items():
        value = arrays[name]
        _require(isinstance(value, torch.Tensor) and value.device.type == 'cpu'
                 and not value.requires_grad and value.dtype == dtype and tuple(value.shape) == shape,
                 'Published shape/dtype/device differs: ' + name)
    _require(arrays['decode_steps'].tolist() == list(range(count)), 'Decode numbering changed')
    _require(arrays['next_token_ids'][:-1].tolist() == arrays['input_token_ids'][1:].tolist(),
             'Actual consumed/next decode IDs do not align')
    if count:
        positions = arrays['absolute_positions']
        _require(positions.tolist() == list(range(int(positions[0]), int(positions[0]) + count)),
                 'Absolute decode positions are not consecutive')
    if 'expert_ids' in arrays:
        ids = arrays['expert_ids']
        _require(bool(((ids >= 0) & (ids < 64)).all())
                 and not bool((ids.sort(dim=-1).values.diff(dim=-1) == 0).any()),
                 'Native Top-6 IDs are duplicate or outside64 experts')
    return fields


def _source_hashes():
    names = ('wildchat_collect.py', 'history_capture_v2.py', 'joint_collector.py',
             'joint_adapters.py', 'collector.py', 'adapters.py',
             'history_evaluation.py', 'history_bitwidth_codec.py',
             'local_single_cpu_core.py', 'gamma_async_cpu_index.py')
    root = Path(__file__).parent
    return {name: sha_file(root / name) for name in names}


def enforce_capture_memory(snapshot, *, initial=False):
    """34GiB device-wide sampled target, independent of loader weight budget."""
    for name in ('total_bytes', 'used_bytes', 'free_bytes'):
        _require(type(snapshot.get(name)) is int and snapshot[name] >= 0,
                 'Unknown native GPU memory sample: ' + name)
    _require(snapshot['total_bytes'] > 0 and isinstance(snapshot.get('uuid'), str)
             and snapshot['uuid'].startswith('GPU-'), 'GPU sample identity missing')
    _require(snapshot['used_bytes'] + (1 << 20) <= (34 << 30),
             'Native capture exceeded34GiB sampled GPU target')


def _memory_guard(lease, root):
    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    _require(bool(lease), 'Admitted native GPU capture requires a business lease')
    return SampledMemoryGuard(nvml_snapshot, enforce_capture_memory, lease,
        interval=.5, stale_after=3., fault_path=Path(root) / 'memory_fault.json').start()


def _identity(job, decoder, proof, kind, prepare_sha):
    from .history_capture_v2 import runtime_precision
    s = _settings()
    body = {'schema': SCHEMA, 'kind': kind, 'model_repo': 'deepseek-ai/DeepSeek-V2-Lite',
        'model_revision': s.REVISION, 'model_path': str(Path(s.MODEL).resolve()),
        'requests_sha256': sha_file(job['requests_path']), 'prepare_sha256': prepare_sha,
        'seed': 17, 'max_input_tokens': 512, 'max_new_tokens': 9 if kind == 'smoke' else 65,
        'dtype': 'bfloat16', 'attention_backend': 'eager', 'experts_backend': 'eager',
        'gpu_memory_gib': 34, 'cpu_memory_gib': 48,
        'model_source_sha256': decoder['source_sha256'],
        'official_asset_verification': proof, 'implementation_sha256': _source_hashes(),
        'precision': runtime_precision(), 'physical_value_layers': list(VALUE_LAYERS),
        'target_key_layers': list(TARGETS), 'online_history': False,
        'key_path': 'complete-request native BF16 CPU Gate projection, FP32 center/L2; no value quantization'}
    return {'sha256': digest(body), 'binding': body}


def _checked_trace(root, row, identity, kind):
    """Only atomically committed metadata makes a request reusable."""
    from safetensors import safe_open
    root = Path(root)
    path = root / 'trace_metadata' / (trace_stem(row) + '.json')
    if not path.exists():
        return None
    value = read_json(path)
    _require(value.get('passed') is True and value.get('schema') == SCHEMA
             and value.get('id') == row['id'] and value.get('category') == row['category']
             and value.get('document_group') == row['document_group']
             and value.get('input_ids') == row['input_ids'] and value.get('identity') == identity,
             'Committed native request identity changed')
    trace = root / value['trace_path']
    _require(trace.resolve().is_relative_to(root.resolve()) and not trace.is_symlink()
             and trace.is_file() and sha_file(trace) == value['trace_sha256'],
             'Committed native request SHA changed')
    with safe_open(str(trace), framework='pt', device='cpu') as handle:
        arrays = {name: handle.get_tensor(name) for name in handle.keys()}
    validate_arrays(arrays, value['n_decode'], kind)
    del arrays
    return value


def _native_smoke_checks(native, observer, model, decoder, modules, *, lease):
    import torch
    from .adapters import input_device
    from .joint_collector import bitwise_equal
    n = int(native['a'].shape[0])
    _require(observer.residual_checks == n * 27 * 2, 'Native residual smoke coverage incomplete')
    device = input_device(model)
    residual_checks = gate_checks = 0
    with torch.inference_mode():
        for t in range(n):
            check_lease(lease)
            for layer in TARGETS:
                rebuilt = native['router_residual'][t, layer - 2].to(device)
                rebuilt = rebuilt + native['ffn'][t, layer - 1].to(device)
                rebuilt = rebuilt + native['a'][t, layer].to(device)
                _require(bitwise_equal(rebuilt, native['router_residual'][t, layer - 1]),
                         f'Native BF16 residual replay differs at t{t}/layer{layer}')
                residual_checks += 1
            for layer in VALUE_LAYERS:
                z = native['router_residual'][t, layer - 1].to(device).reshape(1, 1, -1)
                logits, weights, ids = modules[layer][2].gate(modules[layer][3](z))
                _require(bitwise_equal(logits.reshape(-1), native['router_logits'][t, layer - 1])
                         and bitwise_equal(weights.reshape(-1), native['expert_weights'][t, layer - 1])
                         and torch.equal(ids.reshape(-1).cpu(), native['expert_ids'][t, layer - 1]),
                         f'Native Gate smoke replay differs at t{t}/layer{layer}')
                gate_checks += 1
    return residual_checks, gate_checks


def _capture_request(model, row, decoder, modules, job, identity, key_gate, root, kind):
    import torch
    from safetensors.torch import save_file
    from .collector import generate_request
    from .history_capture_v2 import HistoryObserver, assemble
    s = _settings()
    old = _checked_trace(root, row, identity, kind)
    if old is not None:
        return old
    validate_row(row, vocab_size=model.config.vocab_size, categories=s.CATEGORIES)
    ids = torch.tensor([row['input_ids']], dtype=torch.int64)
    generation = {'seed': 17, 'max_new_tokens': 9 if kind == 'smoke' else 65,
                  'lease_path': job.get('lease_path')}
    original = generate_request(model, ids, generation) if kind == 'smoke' else None
    observer = HistoryObserver(model, decoder, modules, len(row['input_ids']),
        lease_path=job.get('lease_path'), validate_residual=kind == 'smoke', chunk_steps=16)
    begin = time.perf_counter()
    with observer:
        generated = generate_request(model, ids, generation, observer=observer)
    if original is not None:
        _require(original == generated, 'Native greedy generation changed with capture hooks')
    native = assemble(observer, decoder, generated, len(row['input_ids']))
    n = int(native['a'].shape[0])
    _require(observer.route_checks == n * 26, 'Native Gate/expert-argument checks incomplete')
    residual_checks = gate_checks = 0
    if kind == 'smoke':
        residual_checks, gate_checks = _native_smoke_checks(native, observer, model,
            decoder, modules, lease=job.get('lease_path'))
    arrays = make_arrays(native, key_gate, kind, lease=job.get('lease_path'))
    _require(arrays['absolute_positions'].tolist()
             == [len(row['input_ids']) + t for t in range(n)], 'Logical decode positions changed')
    # Return only native branch bits; keys add a distinct, explicitly metered payload.
    stats = {'decode_positions': n, 'candidate_endpoints_u_ge_1': max(0, n - 1),
        'fully_valid_endpoints': int((arrays['flags'][1:] == 0x55).all(dim=1).sum()),
        'invalid_target_rows': int((arrays['flags'] != 0x55).sum()),
        'tensor_payload_bytes': sum(x.numel() * x.element_size() for x in arrays.values())}
    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    _require(bool(generated), 'Native generation returned no new Token')
    stop = 'eos' if generated[-1] in eos_set else (
        'max_new_tokens' if len(generated) == generation['max_new_tokens'] else 'other')
    root = Path(root); target = root / 'traces' / (trace_stem(row) + '.safetensors')
    target.parent.mkdir(parents=True, exist_ok=True)
    s.budget(stats['tensor_payload_bytes'] + (1 << 20))
    if target.exists():
        # A payload without its atomic metadata commit is not scientific data.
        orphan = root / 'failures' / trace_stem(row) / (uuid.uuid4().hex + '.uncommitted.safetensors')
        orphan.parent.mkdir(parents=True, exist_ok=True)
        os.replace(target, orphan)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + target.stem + '.', suffix='.partial', dir=target.parent)
    os.close(descriptor)
    try:
        check_lease(job.get('lease_path')); save_file(arrays, temporary)
        with open(temporary, 'rb') as stream:
            os.fsync(stream.fileno())
        check_lease(job.get('lease_path')); s.budget()
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    metadata = {'passed': True, 'schema': SCHEMA, 'id': row['id'], 'dataset': 'wildchat',
        'category': row['category'], 'domain': row['category'], 'document_group': row['document_group'],
        'input_ids': row['input_ids'], 'prompt_length': len(row['input_ids']),
        'generated_token_ids': generated, 'n_decode': n, 'stop_reason': stop,
        'trace_path': str(target.relative_to(root)), 'trace_sha256': sha_file(target),
        'identity': identity, 'physical_value_layers': list(VALUE_LAYERS),
        'target_key_layers': list(TARGETS), 'dense_layer0_stored': kind != 'build',
        'native_router_expert_arguments_equal': True,
        'hook_generation_equal': original == generated if original is not None else None,
        'smoke_has_decode': bool(n) if kind == 'smoke' else None,
        'residual_checks': observer.residual_checks, 'route_checks': observer.route_checks,
        'residual_trace_replay_checks': residual_checks, 'native_gate_replay_checks': gate_checks,
        'cache_checks': observer.cache_checks, 'cache_kind': observer.cache_kind,
        'actual_cuda': True, 'collection_wall_seconds': time.perf_counter() - begin,
        'statistics': stats, 'source': row.get('source'), 'stage_rank': row.get('stage_rank'),
        'written_at': now()}
    check_lease(job.get('lease_path'))
    atomic_json(root / 'trace_metadata' / (trace_stem(row) + '.json'), metadata)
    s.budget()
    print(json.dumps({'phase': 'wildchat_request_committed', 'kind': kind,
        'id': row['id'], 'category': row['category'], 'n_decode': n}), flush=True)
    # All hooks are already removed.  Release the cache explicitly before another request.
    observer.cache_object = None
    del arrays, native, observer, ids
    return metadata


def _entry(root, row, value):
    metadata = Path(root) / 'trace_metadata' / (trace_stem(row) + '.json')
    trace = Path(root) / value['trace_path']
    return {'id': row['id'], 'request_id': row['id'], 'category': row['category'],
        'domain': row['category'], 'document_group': row['document_group'],
        'stage_rank': row.get('stage_rank'), 'n_decode': value['n_decode'],
        'stop_reason': value['stop_reason'], 'trace_path': str(trace.resolve()),
        'trace_sha256': value['trace_sha256'], 'metadata_path': str(metadata.resolve()),
        'metadata_sha256': sha_file(metadata), 'statistics': value['statistics']}


def collect(kind, stage=None, lease=None):
    """Run one admitted GPU stage and commit requests; never launch a container."""
    import torch
    from .collector import json_native_info
    from .history_capture_v2 import (decoder_spec, load_native, runtime_precision,
                                     validate_architecture)
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_cpu_index import CpuGammaGate

    s = _settings(); check_lease(lease)
    _require(kind in KINDS, 'Unknown collection kind')
    prepared_path = Path(s.ROOT) / 'prepare_complete.json'
    prepared = read_json(prepared_path)
    _require(prepared.get('passed') is True, 'Committed WildChat preparation required')
    requests_path = Path(s.ROOT) / 'inputs' / ('validation.jsonl' if kind == 'validation' else 'build.jsonl')
    rows = load_rows(requests_path, kind=kind, stage=stage, categories=s.CATEGORIES)
    root = Path(s.ROOT) / 'collection' / kind
    root.mkdir(parents=True, exist_ok=True)
    suffix = f'_{stage:04d}' if kind == 'build' else ''
    complete_path = root / ('complete' + suffix + '.json')
    if complete_path.exists():
        complete = read_json(complete_path)
        _require(complete.get('passed') and complete.get('prepare_sha256') == sha_file(prepared_path)
                 and complete.get('requests_sha256') == sha_file(requests_path),
                 'Completed capture stage identity changed')
        _require(sha_file(complete['manifest_path']) == complete['manifest_sha256'],
                 'Completed capture manifest SHA changed')
        for item in read_json(complete['manifest_path'])['traces']:
            _require(sha_file(item['trace_path']) == item['trace_sha256']
                     and sha_file(item['metadata_path']) == item['metadata_sha256'],
                     'Completed capture trace changed')
        return complete
    s.budget(64 << 20)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('highest')
    actual = runtime_precision()
    _require(actual['torch'] == '2.11.0+cu130' and actual['transformers'] == '5.14.1'
             and actual['cuda'] == '13.0', 'Fixed capture software differs')
    job = {'model_key': 'deepseek', 'model_path': str(Path(s.MODEL).resolve()),
        'revision': s.REVISION, 'requests_path': str(requests_path), 'output_dir': str(root),
        'seed': 17, 'max_input_tokens': 512, 'max_new_tokens': 65,
        'gpu_memory_gib': 34, 'cpu_memory_gib': 48, 'lease_path': lease}
    _require('engineering_fixture' not in job, 'Native capture cannot use fixture bypasses')
    model = tokenizer = key_gate = modules = None
    memory = _memory_guard(lease, root)
    setup_begin = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer, loading, proof = load_native(job)
        memory()
        decoder, modules = decoder_spec(model, 'deepseek')
        validate_architecture(model, decoder, modules)
        identity = _identity(job, decoder, proof, kind, sha_file(prepared_path))
        identity_path = root / 'identity.json'
        if identity_path.exists():
            _require(read_json(identity_path) == identity, 'Capture identity changed on resume')
        else:
            atomic_json(identity_path, identity)
        key_gate = CpuGammaGate(CpuGateBank.from_checkpoint(s.MODEL, layers=TARGETS))
        atomic_json(root / ('setup' + suffix + '.json'), {
            'passed': True, 'identity': identity, 'official_asset_verification': proof,
            'model_layers': decoder['layers'], 'loading': json_native_info(loading),
            'actual_device_map': json_native_info(getattr(model, 'hf_device_map', {})),
            'parameter_device_bytes': _parameter_device_bytes(model),
            'setup_seconds': time.perf_counter() - setup_begin, 'at': now()})
        traces = []
        smoke_positive = []
        attempted = rows[:8] if kind == 'smoke' else rows
        for index, row in enumerate(attempted):
            check_lease(lease); memory()
            validate_row(row, vocab_size=model.config.vocab_size, categories=s.CATEGORIES)
            _require(list(tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False))
                     == row['input_ids'], 'Prepared original Token IDs differ from the official tokenizer')
            active = {'state': 'started', 'id': row['id'], 'attempt_id': uuid.uuid4().hex,
                'kind': kind, 'stage': stage, 'identity_sha256': identity['sha256'], 'at': now()}
            atomic_json(root / 'active_request.json', active)
            try:
                value = _capture_request(model, row, decoder, modules, job, identity, key_gate, root, kind)
                memory()
            except BaseException as error:
                failure = root / 'failures' / trace_stem(row) / (active['attempt_id'] + '.json')
                atomic_json(failure, {**active, 'state': 'failed', 'error_type': type(error).__name__,
                    'error': repr(error), 'traceback': traceback.format_exc(), 'retry_same_request': True})
                raise
            traces.append(_entry(root, row, value))
            active.update(state='committed', completed_at=now())
            atomic_json(root / 'active_request.json', active)
            if kind == 'smoke' and value['n_decode'] > 0:
                smoke_positive.append(row['id'])
                if len(smoke_positive) == 2:
                    break
            atomic_json(root / 'progress.json', {'kind': kind, 'stage': stage,
                'committed_requests': index + 1, 'planned_requests': len(attempted),
                'n_decode_total': sum(t['n_decode'] for t in traces), 'at': now()})
        _require(kind != 'smoke' or len(smoke_positive) == 2,
                 'First8 prepared requests did not provide two valid native decode smoke requests')
        manifest = {'passed': True, 'schema': SCHEMA, 'model_repo': 'deepseek-ai/DeepSeek-V2-Lite',
            'model_revision': s.REVISION, 'kind': kind, 'stage': stage,
            'request_count': len(traces), 'traces': sorted(traces, key=lambda x: x['id']),
            'physical_value_layers': list(VALUE_LAYERS), 'target_key_layers': list(TARGETS),
            'identity_sha256': identity['sha256'], 'online_history': False,
            'a_definition': 'native attention after output projection, before residual addition',
            'm_definition': 'native routed plus shared MoE output at physical1..26, before residual addition',
            'layer0_definition': 'dense FFN, temporary key source for target2; validation stores it separately',
            'completed_at': now()}
        manifest_path = root / ('trace_manifest' + suffix + '.json')
        atomic_json(manifest_path, manifest)
        if suffix:
            atomic_json(root / 'trace_manifest.json', manifest)
        complete = {'passed': True, 'schema': SCHEMA, 'kind': kind, 'stage': stage,
            'request_count': len(traces), 'n_decode_total': sum(t['n_decode'] for t in traces),
            'candidate_endpoints_u_ge_1': sum(max(0, t['n_decode'] - 1) for t in traces),
            'fully_valid_endpoints': sum(t['statistics']['fully_valid_endpoints'] for t in traces),
            'manifest_path': str(manifest_path), 'manifest_sha256': sha_file(manifest_path),
            'requests_sha256': sha_file(requests_path), 'prepare_sha256': sha_file(prepared_path),
            'smoke_positive_request_ids': smoke_positive if kind == 'smoke' else None,
            'actual_cuda': True, 'completed_at': now()}
        memory()
        atomic_json(root / ('memory' + suffix + '.json'), {
            'sampled_gpu_target_bytes': 34 << 30,
            'samples': memory.samples, 'sampled_device_peak_bytes': memory.max_device_used_bytes,
            'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'torch_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'scope': 'device-wide finite-rate NVML samples; not instantaneous hard isolation',
            'at': now()})
        complete['memory_sha256'] = sha_file(root / ('memory' + suffix + '.json'))
        check_lease(lease); s.budget(); atomic_json(complete_path, complete)
        return complete
    finally:
        # Context exits already removed hooks; finish queued native work first.
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        modules = key_gate = tokenizer = model = None
        gc.collect()
        memory.stop()


def _parameter_device_bytes(model):
    """Actual unique parameter storage, rather than assuming a nonempty map."""
    result, seen = {}, set()
    for parameter in model.parameters():
        if parameter.device.type == 'meta':
            continue
        storage = parameter.untyped_storage()
        key = (str(parameter.device), storage.data_ptr(), storage.nbytes())
        if key in seen:
            continue
        seen.add(key)
        result[str(parameter.device)] = result.get(str(parameter.device), 0) + storage.nbytes()
    return result
