"""Guarded diagnostic: native DeepSeek BF16 with a bounded demand-only cache.

This is a real-checkpoint correctness smoke, not a benchmark and not a
prediction/prefetch experiment.  The fixed existing request is replayed through
the actual model.  The native Gate remains in control, all wrong/missing cache
entries are fetched on demand, and decode branch outputs are compared with the
previously captured real trajectory.  The worker is intentionally inert until
launched by the existing business-priority guard with a frozen job and a passed
tiny CUDA expert-cache receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .local_single_pipeline import REVISION, budget, check_worker_receipt, validate_config, verify

ROOT = Path('/opt/moe/data/results/deepseek_13gb_native_smoke_v5')
STAGE = 'native_13gb_smoke'
TINY_ROOT = Path('/opt/moe/data/results/expert_cache_cuda_smoke_v1')
TINY_STAGE = 'tiny_cuda_expert_smoke'
SOURCE = Path('/opt/moe/data/results/deepseek_history_prediction_v2')
REQUESTS = SOURCE/'requests.jsonl'
REQUEST_ID = 'gsm8k:test:26'
EXPERT_BYTES = 17_301_504
TOTAL_LIMIT_BYTES = 13_000_000_000
PROBE_ROOT = Path('/opt/moe/data/results/deepseek_allocator_cap_probe_v2')
PROBE_STAGE = 'allocator_cap_probe'


def validate_cap_probe_prior(config):
    """Require the separate exact-version native allocator probe to pass."""
    from .allocator_cap_probe_v2 import ALLOCATOR_LIMIT, HEADROOM, cap_roundtrip
    probe_config = PROBE_ROOT/'run_config.json'
    prior = read_json(probe_config); verify(prior, PROBE_ROOT)
    receipt = check_worker_receipt(PROBE_ROOT, PROBE_STAGE, prior['identity'])
    summary_path = PROBE_ROOT/PROBE_STAGE/'summary.json'
    summary = read_json(summary_path)
    for path in (probe_config, receipt, summary_path):
        if path.is_symlink() or config.get('inputs', {}).get(str(path)) != sha_file(path):
            raise ValueError('Allocator probe prerequisite is not SHA-bound: '+str(path))
    git = summary.get('torch_git_commit')
    if (summary.get('passed') is not True or summary.get('allocator_backend') != 'native'
            or not isinstance(git, str) or re.fullmatch('[0-9a-f]{40}', git) is None
            or prior.get('config', {}).get('worker_options', {}).get('expected_torch_git') != git
            or summary.get('cuda_nvml_device_binding', {}).get('matched') is not True):
        raise ValueError('Native allocator probe identity/backend is incomplete')
    items = summary.get('trials')
    if not isinstance(items, list) or len(items) != 2:
        raise ValueError('Allocator probe cases are incomplete')
    expected_labels = ('legacy_exact_11gb', 'headroom_1mib')
    totals = set()
    for item, label, target in zip(items, expected_labels, (ALLOCATOR_LIMIT,ALLOCATOR_LIMIT-HEADROOM)):
        computed = cap_roundtrip(item.get('device_total_bytes'), target)
        if (item.get('label') != label or item.get('matches_native_roundtrip') is not True
                or any(item.get(k) != value for k,value in computed.items())
                or item.get('observed_getter_fraction') != computed['expected_getter_fraction']):
            raise ValueError('Allocator probe arithmetic or observed getter differs')
        totals.add(item['device_total_bytes'])
    if len(totals) != 1:
        raise ValueError('Allocator probe used inconsistent device totals')
    return {'identity':prior['identity'], 'torch_git_commit':git, 'device_total_bytes':totals.pop(),
            'cuda_uuid':summary['cuda_nvml_device_binding']['cuda_uuid'],
            'receipt_sha256':sha_file(receipt), 'summary_sha256':sha_file(summary_path)}


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def source_paths(request_id):
    if not isinstance(request_id, str) or not request_id.startswith('gsm8k:test:'):
        raise ValueError('Expected a GSM8K test request identity')
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:24]
    stem = 'gsm8k_' + digest
    return SOURCE/'trace_metadata'/(stem+'.json'), SOURCE/'traces'/(stem+'.safetensors')


def read_source(request_id, *, max_prompt_tokens, decode_steps):
    if (type(max_prompt_tokens) is not int or not 1 <= max_prompt_tokens <= 512
            or type(decode_steps) is not int or not 1 <= decode_steps <= 3):
        raise ValueError('Smoke supports a full <=512-token prompt and 1..3 decode steps')
    selected = []
    with REQUESTS.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get('id') == request_id:
                    selected.append(row)
    if len(selected) != 1:
        raise ValueError('Frozen source request missing or duplicated')
    row = selected[0]
    ids = row.get('input_ids')
    if (row.get('dataset') != 'gsm8k' or not isinstance(ids, list) or not ids
            or any(type(x) is not int or x < 0 for x in ids)
            or len(ids) > max_prompt_tokens or row.get('input_ids_sha256') != ids_sha(ids)):
        raise ValueError('Input identity/length differs; no truncation is permitted')
    meta_path, trace_path = source_paths(request_id)
    meta = read_json(meta_path)
    if (meta.get('id') != request_id or meta.get('passed') is not True
            or meta.get('actual_cuda') is not True or meta.get('input_ids') != ids
            or meta.get('prompt_length') != len(ids) or meta.get('n_decode', -1) < decode_steps
            or len(meta.get('generated_token_ids', [])) < decode_steps+1
            or meta.get('native_router_expert_arguments_equal') is not True
            or meta.get('trace_path') != str(trace_path.relative_to(SOURCE))
            or trace_path.is_symlink() or not trace_path.is_file()
            or sha_file(trace_path) != meta.get('trace_sha256')):
        raise ValueError('Frozen native trace identity is incomplete or mismatched')
    return row, meta, meta_path, trace_path


def validate_tiny_prior(config):
    tiny_config_path = TINY_ROOT/'run_config.json'
    old = read_json(tiny_config_path); verify(old, TINY_ROOT)
    receipt = check_worker_receipt(TINY_ROOT, TINY_STAGE, old['identity'])
    summary_path = TINY_ROOT/TINY_STAGE/'summary.json'
    summary = read_json(summary_path)
    inputs = config.get('inputs', {})
    for path in (tiny_config_path, receipt, summary_path):
        if path.is_symlink() or inputs.get(str(path)) != sha_file(path):
            raise ValueError('Tiny CUDA evidence is not SHA-bound: ' + str(path))
    expected_sources = ('moe_am/expert_cache_runtime.py', 'moe_am/deepseek_expert_cache_adapter.py')
    for name in expected_sources:
        if (old.get('sources', {}).get(name) != config.get('sources', {}).get(name)
                or summary.get('frozen_source_sha256', {}).get(name) != config['sources'].get(name)):
            raise ValueError('Tiny CUDA source identity differs: ' + name)
    cases = summary.get('cases')
    if (summary.get('passed') is not True or summary.get('torch') != '2.11.0+cu130'
            or summary.get('transformers') != '5.14.1' or not isinstance(cases, list)
            or {c.get('name') for c in cases} != {'wrong_prefetch_eviction', 'native_prefetch_hit_and_miss',
                                                    'multi_token_duplicate_routing'}
            or any(c.get('cache_closed') is not True or c.get('transfer_closed') is not True
                   or c.get('all_events_completed') is not True or not c.get('rounds')
                   or any(r.get('bitwise') is not True for r in c['rounds']) for c in cases)):
        raise ValueError('Tiny CUDA native BF16 cache smoke is not complete')
    return {'identity': old['identity'], 'receipt_sha256': sha_file(receipt),
            'summary_sha256': sha_file(summary_path)}


def normalize_device_uuid(value):
    """Normalize only unambiguous CUDA/NVML 128-bit GPU UUID formats."""
    if isinstance(value, bytes):
        if len(value) != 16:
            raise ValueError('CUDA device UUID must have 16 bytes')
        value = value.hex()
    if not isinstance(value, str):
        raise ValueError('CUDA device UUID is not exposed by this runtime')
    text = value.strip().lower()
    if text.startswith('gpu-'):
        text = text[4:]
    text = text.replace('-', '')
    if re.fullmatch('[0-9a-f]{32}', text) is None:
        raise ValueError('CUDA/NVML UUID is not a full physical GPU UUID')
    return text


def verify_device_uuid(properties, nvml_uuid):
    actual = normalize_device_uuid(getattr(properties, 'uuid', None))
    expected = normalize_device_uuid(nvml_uuid)
    if actual != expected:
        raise RuntimeError('CUDA device and monitored NVML GPU UUID differ')
    return {'cuda_uuid': actual, 'nvml_uuid': expected, 'matched': True}


class SampledMemoryGuard:
    """Sample device-wide NVML asynchronously; stale/error state fails closed.

    This conservative device-wide measurement includes any other process, not
    just this worker, and therefore may stop even below its own 13 GB.  Neither
    polling nor its finite sample rate proves an absolute instantaneous peak.
    """
    def __init__(self, snapshot, enforce, lease_path, *, process_snapshot=None, interval=.5, stale_after=3.0,
                 fatal_exit=os._exit, fault_path=None):
        if not callable(snapshot) or not callable(enforce) or not lease_path:
            raise ValueError('Memory sampling functions and guard lease required')
        if not 0 < interval < stale_after:
            raise ValueError('Invalid memory observation freshness')
        self.snapshot, self.enforce, self.lease_path = snapshot, enforce, lease_path
        if process_snapshot is not None and not callable(process_snapshot):
            raise ValueError('Process snapshot must be callable')
        self.process_snapshot = process_snapshot
        self.interval, self.stale_after = float(interval), float(stale_after)
        if not callable(fatal_exit):
            raise ValueError('A fatal worker exit callback is required')
        self.lock = threading.Lock(); self.stop_event = threading.Event(); self.thread = None
        self.watchdog = None; self.fatal_exit = fatal_exit; self.fault_path = fault_path
        self.expected_uuid = None
        self.latest = None; self.latest_monotonic = 0.0; self.error = None
        self.samples = 0; self.max_device_used_bytes = 0; self.max_process_sum_bytes = 0
        self.guard_events = []

    def _lease_event(self):
        check_lease(self.lease_path)
        lease = read_json(self.lease_path)
        event = {'idle': lease.get('idle'), 'admission_policy': lease.get('admission_policy'),
                 'gpu_service_blockers': lease.get('gpu_service_blockers', [])}
        if not self.guard_events or self.guard_events[-1]['state'] != event:
            if len(self.guard_events) >= 64:
                raise RuntimeError('Unexpectedly many guard state changes')
            self.guard_events.append({'observed_at': now(), 'state': event})

    def _sample(self, *, initial=False):
        sample = self.snapshot()
        self.enforce(sample, initial=initial)
        uuid = normalize_device_uuid(sample.get('uuid'))
        if self.expected_uuid is not None and uuid != self.expected_uuid:
            raise RuntimeError('NVML device identity changed during monitoring')
        processes = self.process_snapshot() if self.process_snapshot is not None else []
        if not isinstance(processes, list) or any(type(x.get('pid')) is not int or x['pid'] < 1
                or type(x.get('used_bytes')) is not int or x['used_bytes'] < 0 for x in processes):
            raise ValueError('GPU process list is invalid')
        with self.lock:
            self.latest = sample; self.latest_monotonic = time.monotonic()
            if self.expected_uuid is None: self.expected_uuid = uuid
            self.samples += 1; self.max_device_used_bytes = max(self.max_device_used_bytes, sample['used_bytes'])
            self.max_process_sum_bytes = max(self.max_process_sum_bytes, sum(x['used_bytes'] for x in processes))

    def _fatal(self, error):
        with self.lock:
            if self.error is not None:
                return
            self.error = error
            observed = self.latest_monotonic
        self.stop_event.set()
        # Persistence is best effort and bounded: fault logging itself must
        # never keep a worker with an unmonitored GPU alive indefinitely.
        def persist():
            if self.fault_path is not None:
                try:
                    atomic_json(self.fault_path, {'time': now(), 'error_type': type(error).__name__,
                        'fault': str(error)[:500], 'last_sample_monotonic': observed,
                        'action': 'terminate experiment worker', 'exit_code': 73})
                except BaseException:
                    pass
        try:
            writer = threading.Thread(target=persist, name='native-13gb-fault-log', daemon=True)
            writer.start(); writer.join(timeout=.2)
        finally:
            # Even thread creation/start failures must immediately terminate
            # the GPU worker. Production callback is os._exit; only tests inject
            # a callback that returns. The controller verifies context release.
            self.fatal_exit(73)

    def start(self):
        if self.thread is not None:
            raise RuntimeError('Memory guard already started')
        self._lease_event()
        self._sample(initial=True)
        def run():
            while not self.stop_event.wait(self.interval):
                try:
                    self._sample()
                except BaseException as error:
                    self._fatal(error)
                    return
        self.thread = threading.Thread(target=run, name='native-13gb-memory-guard', daemon=True)
        def watchdog():
            while not self.stop_event.wait(min(.25, self.stale_after / 4)):
                with self.lock: at = self.latest_monotonic
                if not at or time.monotonic() - at > self.stale_after:
                    self._fatal(RuntimeError('GPU memory observer stopped producing fresh samples'))
                    return
        self.watchdog = threading.Thread(target=watchdog, name='native-13gb-memory-watchdog', daemon=True)
        self.thread.start()
        self.watchdog.start()
        return self

    def __call__(self):
        self._lease_event()
        with self.lock:
            error, latest, at = self.error, self.latest, self.latest_monotonic
        if error is not None:
            raise RuntimeError('GPU memory observation failed') from error
        if latest is None or time.monotonic()-at > self.stale_after:
            raise RuntimeError('GPU memory observation is stale or missing')
        self.enforce(latest)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError('GPU memory observer did not stop')
        if self.watchdog is not None:
            self.watchdog.join(timeout=10)
            if self.watchdog.is_alive():
                raise RuntimeError('GPU memory watchdog did not stop')
        with self.lock:
            error = self.error
        if error is not None:
            raise RuntimeError('GPU memory observation failed during work') from error
        self._sample()
        return {'samples': self.samples, 'max_sampled_device_used_bytes': self.max_device_used_bytes,
                'max_sampled_compute_process_sum_bytes': self.max_process_sum_bytes,
                'business_guard_events': self.guard_events,
                'scope': 'global GPU, finite-rate sampling; not an instantaneous peak guarantee'}


def nvml_compute_processes():
    """Read all visible GPU compute-process usage; global usage remains stricter."""
    command = ['nvidia-smi', '-i', '0', '--query-compute-apps=pid,used_gpu_memory',
               '--format=csv,noheader,nounits']
    output = subprocess.run(command, check=True, capture_output=True, text=True, timeout=8).stdout.strip()
    if not output:
        return []
    result = []
    for line in output.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1].isdigit():
            raise ValueError('NVML compute-process usage is unavailable')
        result.append({'pid': int(fields[0]), 'used_bytes': int(fields[1]) * (1 << 20)})
    return result


class TraceVerifier:
    """Diagnostic native hook comparisons only; prefill is not a decode step."""
    def __init__(self, model, reference, *, decode_steps, observe):
        self.model, self.reference, self.decode_steps, self.observe = model, reference, decode_steps, observe
        self.step = None
        self.handles, self.seen = [], set()
        self.counts = {name: 0 for name in ('attention', 'ffn', 'residual', 'router_logits',
                                            'expert_weights', 'expert_ids')}

    def _same(self, category, layer, actual, expected):
        import torch
        self.observe()
        key = (self.step, category, layer)
        if key in self.seen:
            raise RuntimeError('Duplicate native hook observation: ' + repr(key))
        if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
            raise TypeError('Native hook and reference must both contain tensors')
        value = actual.detach().reshape(-1).cpu().contiguous()
        truth = expected.detach().reshape(-1).cpu().contiguous()
        if value.dtype != truth.dtype or value.shape != truth.shape:
            raise ValueError('Native hook shape/dtype mismatch: ' + repr(key))
        dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(value.dtype)
        lhs, rhs = (value.view(dtype), truth.view(dtype)) if dtype is not None else (value, truth)
        if not torch.equal(lhs, rhs):
            raise ValueError('Native hook bitwise mismatch: ' + repr(key))
        self.seen.add(key); self.counts[category] += 1
        self.observe()

    def __enter__(self):
        from .adapters import hidden_input, tensor_output
        try:
            for layer, block in enumerate(self.model.model.layers):
                def attention(_module, _args, output, _layer=layer):
                    if self.step is not None:
                        self._same('attention', _layer, tensor_output(output), self.reference['a'][self.step, _layer])
                def ffn(_module, _args, output, _layer=layer):
                    if self.step is not None:
                        self._same('ffn', _layer, tensor_output(output), self.reference['ffn'][self.step, _layer])
                self.handles.append(block.self_attn.register_forward_hook(attention))
                self.handles.append(block.mlp.register_forward_hook(ffn))
                if layer > 0:
                    def residual(_module, args, kwargs, _layer=layer):
                        if self.step is not None:
                            self._same('residual', _layer, hidden_input(args, kwargs),
                                       self.reference['router_residual'][self.step, _layer-1])
                    def gate(_module, _args, output, _layer=layer):
                        if self.step is None:
                            return
                        if not isinstance(output, tuple) or len(output) != 3:
                            raise TypeError('Native Gate output must be (logits, weights, IDs)')
                        for name, value, key in zip(('router_logits', 'expert_weights', 'expert_ids'), output,
                                                    ('router_logits', 'expert_weights', 'expert_ids')):
                            self._same(name, _layer, value, self.reference[key][self.step, _layer-1])
                    self.handles.append(block.post_attention_layernorm.register_forward_pre_hook(residual, with_kwargs=True))
                    self.handles.append(block.mlp.gate.register_forward_hook(gate))
            return self
        except BaseException:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            raise

    def __exit__(self, _exc_type, _exc, _traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        return False

    def validate(self):
        expected = {'attention': self.decode_steps*27, 'ffn': self.decode_steps*27,
                    'residual': self.decode_steps*26, 'router_logits': self.decode_steps*26,
                    'expert_weights': self.decode_steps*26, 'expert_ids': self.decode_steps*26}
        if self.counts != expected or len(self.seen) != sum(expected.values()):
            raise RuntimeError('Incomplete native branch/Gate diagnostic coverage')
        return dict(self.counts)


def validate_job(job):
    if (job.get('stage') != STAGE or job.get('gpu') is not True or not job.get('lease_path')
            or Path(job.get('output_dir', '')).resolve() != ROOT.resolve() or ROOT.is_symlink()
            or job.get('model_revision') != REVISION or not job.get('identity')
            or not job.get('run_config_path')):
        raise ValueError('Expected the dedicated guarded 13 GB native smoke job')
    return True


def run(job):
    validate_job(job)
    record = read_json(job['run_config_path']); verify(record, ROOT)
    if record.get('identity') != job['identity']:
        raise ValueError('Frozen worker identity differs')
    _, execution, _, _ = validate_config(record['config'])
    check_lease(job['lease_path']); budget(8 << 20, execution=execution)
    prior = validate_tiny_prior(record)
    cap_prior = validate_cap_probe_prior(record)
    request_id = job.get('request_id', REQUEST_ID)
    max_prompt = job.get('max_prompt_tokens', 128)
    steps = job.get('decode_steps', 3)
    row, meta, meta_path, trace_path = read_source(request_id, max_prompt_tokens=max_prompt, decode_steps=steps)
    for path in (REQUESTS, meta_path, trace_path):
        if record.get('inputs', {}).get(str(path)) != sha_file(path):
            raise ValueError('Original request/trace input is not SHA-bound: ' + str(path))

    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .deepseek_13gb_assembly_v2 import (CachedExpertForwardContext, MemoryPlan,
        allocate_expert_cache, configure_allocator_cap, load_fixed_deepseek_cpu, move_nonrouted_to_cuda)
    guard = SampledMemoryGuard(nvml_snapshot, enforce_device_limit, job['lease_path'],
        process_snapshot=nvml_compute_processes, fault_path=ROOT/(STAGE+'_fatal.json')).start()
    model = tokenizer = layout = cache = inputs = output = past = verifier = None
    try:
        # Importing torch and choosing the admitted device do not load model
        # weights.  Cap the allocator before any model construction.
        import torch
        if torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0':
            raise RuntimeError('Pinned Torch/CUDA runtime differs')
        plan = MemoryPlan(fixed_nonrouted_bytes=3_000_000_000, per_expert_bytes=EXPERT_BYTES,
            expert_slots=job.get('expert_slots', 320), pinned_staging_slots=job.get('pinned_staging_slots', 2),
            external_context_reserve=2_000_000_000, kv_reserve=900_000_000,
            workspace_reserve=800_000_000, prediction_reserve=300_000_000,
            allocator_slack=400_000_000, total_gpu_limit=TOTAL_LIMIT_BYTES)
        guard(); cap = configure_allocator_cap(torch, 'cuda:0', plan, admitted=True,
                                                expected_torch_git=cap_prior['torch_git_commit']); guard()
        from .cuda_driver_uuid import verify_current_cuda_uuid
        torch.cuda.current_stream(device='cuda:0'); torch.cuda.synchronize('cuda:0')
        binding = verify_current_cuda_uuid(torch, guard.latest['uuid'])
        if cap.physical_bytes != cap_prior['device_total_bytes'] or binding['cuda_uuid'] != cap_prior['cuda_uuid']:
            raise RuntimeError('Current GPU does not match the verified allocator probe')
        torch.cuda.reset_peak_memory_stats(0)
        if torch.cuda.get_device_name(0) != 'NVIDIA L20':
            raise RuntimeError('Unexpected GPU model')
        from .history_capture_v2 import runtime_precision
        expected_precision = meta['identity']['binding']['precision']
        if runtime_precision() != expected_precision:
            raise RuntimeError('Runtime precision differs from the saved native trace')
        torch.manual_seed(17)
        # Explicitly preserve the old full-file SHA receipt and a fresh
        # size/mtime + metadata identity check before any model construction.
        # The loader repeats this check before and after loading.
        from .joint_collector import verify_official_assets
        preload = verify_official_assets({'model_key': 'deepseek', 'revision': REVISION,
                                          'model_path': job['model_path']})
        if record['inputs'].get(preload['receipt_path']) != preload['receipt_sha256']:
            raise ValueError('Frozen model verification receipt differs before loading')
        preload_path = ROOT/STAGE/'preload_asset_verification.json'
        guard(); atomic_json(preload_path, {'checked_at': now(), 'identity': job['identity'],
                                           'asset_identity': preload})
        model, tokenizer, layout, model_proof = load_fixed_deepseek_cpu(
            job['model_path'], revision=REVISION, plan=plan, allocator_receipt=cap)
        guard()
        move = move_nonrouted_to_cuda(model, layout, 'cuda:0', plan=plan,
                                     allocator_receipt=cap, observe=guard)
        cache, cache_proof = allocate_expert_cache(model, layout, 'cuda:0', plan=plan,
                                                    allocator_receipt=cap, move_receipt=move, observe=guard)
        guard()
        from safetensors import safe_open
        with safe_open(str(trace_path), framework='pt', device='cpu') as f:
            needed = ('a', 'ffn', 'router_residual', 'router_logits', 'expert_weights', 'expert_ids',
                      'decode_steps', 'input_token_ids', 'next_token_ids')
            if not set(needed) <= set(f.keys()):
                raise ValueError('Native trajectory lacks required fields')
            reference = {name: f.get_tensor(name)[:steps].contiguous() for name in needed}
        if (reference['decode_steps'].tolist() != list(range(steps))
                or reference['input_token_ids'].tolist() != meta['generated_token_ids'][:steps]
                or reference['next_token_ids'].tolist() != meta['generated_token_ids'][1:steps+1]):
            raise ValueError('Saved trajectory decode Token coordinates differ')

        observed_tokens = []
        with torch.inference_mode():
            with CachedExpertForwardContext(model, cache, layout=layout):
                with TraceVerifier(model, reference, decode_steps=steps, observe=guard) as verifier:
                    inputs = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda:0')
                    mask = torch.ones_like(inputs, device='cuda:0')
                    guard()
                    output = model(input_ids=inputs, attention_mask=mask, use_cache=True)
                    past = output.past_key_values
                    first = int(output.logits[:, -1, :].argmax(dim=-1).item())
                    if first != meta['generated_token_ids'][0]:
                        raise ValueError('Prefill first generated Token differs from native reference')
                    observed_tokens.append(first)
                    for step in range(steps):
                        guard(); verifier.step = step
                        ids = torch.tensor([[observed_tokens[-1]]], dtype=torch.long, device='cuda:0')
                        mask = torch.ones((1, len(row['input_ids']) + step + 1), dtype=torch.long, device='cuda:0')
                        output = model(input_ids=ids, attention_mask=mask, past_key_values=past, use_cache=True)
                        past = output.past_key_values
                        predicted = int(output.logits[:, -1, :].argmax(dim=-1).item())
                        if predicted != meta['generated_token_ids'][step+1]:
                            raise ValueError('Generated Token differs from native reference at decode step ' + str(step))
                        observed_tokens.append(predicted)
                    verifier.step = None
                    counts = verifier.validate()
        torch.cuda.synchronize(); guard()
        peaks = {'allocated_bytes': int(torch.cuda.max_memory_allocated(0)),
                 'reserved_bytes': int(torch.cuda.max_memory_reserved(0)),
                 'allocated_current_bytes': int(torch.cuda.memory_allocated(0)),
                 'reserved_current_bytes': int(torch.cuda.memory_reserved(0))}
        if peaks['reserved_bytes'] > plan.allocator_limit:
            raise RuntimeError('Allocator peak exceeded configured limit')
        cache_stats = dict(cache.stats)
        if cache_stats['prefetch_started'] != 0 or cache_stats['demand_misses'] < 1:
            raise RuntimeError('Demand-only smoke did not exercise native cache misses')
        # All GPU work is complete.  This is cleanup, not a performance trial.
        del output, past, inputs, ids, mask, verifier, model, tokenizer, cache, layout
        import gc
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        guard()
        after_release = {'allocated_bytes': int(torch.cuda.memory_allocated(0)),
                         'reserved_bytes': int(torch.cuda.memory_reserved(0))}
        memory = guard.stop()
        result_path = ROOT/STAGE/'summary.json'
        result = {'passed': True, 'identity': job['identity'], 'completed_at': now(),
            'request_id': request_id, 'prompt_tokens': len(row['input_ids']), 'decode_steps': steps,
            'request_input_ids_sha256': row['input_ids_sha256'], 'source_metadata_sha256': sha_file(meta_path),
            'source_trace_sha256': sha_file(trace_path), 'model_proof': model_proof,
            'preload_asset_verification_sha256': sha_file(preload_path),
            'tiny_cuda_prior': prior, 'allocator_cap_probe_prior': cap_prior, 'generated_token_ids': observed_tokens,
            'cuda_nvml_device_binding': binding,
            'native_reference_tokens_equal': True, 'native_bitwise_counts': counts,
            'cache_policy': 'demand_only_lru', 'prediction_or_prefetch_enabled': False,
            'cache_stats': cache_stats, 'memory_plan': vars(plan), 'allocator_cap': vars(cap),
            'move_receipt': vars(move), 'cache_allocation': cache_proof,
            'torch_peaks': peaks, 'post_cleanup_allocator': after_release,
            'sampled_memory': memory, 'runtime_precision': expected_precision,
            'memory_scope': '13e9-byte process target; PyTorch allocator cap plus device-wide NVML samples; '
                            'non-PyTorch/context reserve is explicit and instantaneous usage is not hard-isolated.',
            'scope': 'One native saved prompt, prefill and 1..3 decode steps; correctness diagnostic only, not speed.'}
        atomic_json(result_path, result)
        check_lease(job['lease_path']); budget(1 << 20, execution=execution)
        receipt = ROOT/'receipts'/(STAGE+'.json')
        atomic_json(receipt, {'passed': True, 'stage': STAGE, 'identity': job['identity'],
                              'completed_at': now(),
                              'outputs': {str(result_path.relative_to(ROOT)): sha_file(result_path),
                                          str(preload_path.relative_to(ROOT)): sha_file(preload_path)}})
        return result
    finally:
        # On any error the controller discards this entire process.  Never
        # modify platform services or resume a poisoned model in this worker.
        if guard.thread is not None and guard.thread.is_alive():
            guard.stop_event.set(); guard.thread.join(timeout=10)
        if guard.watchdog is not None and guard.watchdog.is_alive():
            guard.stop_event.set(); guard.watchdog.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args(); job = read_json(args.job)
    try:
        result = run(job)
        print(json.dumps({'stage': STAGE, 'passed': result['passed']}), flush=True)
    except BaseException as error:
        try:
            atomic_json(ROOT/(STAGE+'_error.json'), {'stage': job.get('stage'), 'identity': job.get('identity'),
                'error_type': type(error).__name__, 'error': str(error), 'time': now()})
        except BaseException:
            pass
        raise


if __name__ == '__main__':
    main()
