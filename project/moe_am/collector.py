"""Actual native cached greedy decode, with detached pre-residual branch outputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid
import re

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .adapters import decoder_spec, hidden_input, input_device, reset_request_state, tensor_output
from .common import (BusinessBusy, atomic_json, check_lease, digest, load_requests,
                     now, read_json, request_folder, sha_file)
from .spec import MODELS


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def json_native_info(value):
    """Normalize native loader bookkeeping, never tensor/weight contents.

    Transformers 5.14 returns sets for missing/unexpected keys. Their order
    carries no information, so canonical JSON order preserves the complete
    bookkeeping while keeping metadata stable across request resumes.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError('Native loader metadata requires string dictionary keys')
        return {key: json_native_info(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native_info(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [json_native_info(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
    raise TypeError(f'Unsupported native loader metadata type: {type(value).__name__}')


def disk_budget(job, additional=0):
    root = Path(job['run_root'])
    require(shutil.disk_usage(root).free >= (20 << 30) + additional, 'Disk reserve reached')
    total = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(total + additional <= (12 << 30), 'Results budget of12GiB reached')


def cache_length(cache):
    if cache is None:
        return 0
    value = cache.get_seq_length()
    return int(value.item()) if isinstance(value, torch.Tensor) else int(value)


class DecodeObserver:
    def __init__(self, model, spec, modules, prompt_length, *, lease_path=None,
                 validate_residual=False, chunk_steps=16, chunk_callback=None):
        self.model, self.spec, self.modules = model, spec, modules
        self.prompt_length = prompt_length
        self.lease_path = lease_path
        self.validate_residual = validate_residual
        self.chunk_steps = chunk_steps
        self.chunk_callback = chunk_callback
        self.handles = []
        self.calls = 0
        self.phase = 'not_started'
        self.current = {}
        self.residual = {}
        self.buffers = {}
        self.buffer_steps = []
        self.buffer_ids = []
        self.input_token_ids = []
        self.cache_object = None
        self.cache_checks = []
        self.residual_checks = 0
        self.branch_checks = 0
        self.memory_chunks = []
        self.cache_kind = None

    def __enter__(self):
        self.handles.append(self.model.register_forward_pre_hook(self._root_pre, with_kwargs=True))
        self.handles.append(self.model.register_forward_hook(self._root_post, with_kwargs=True))
        visual = getattr(getattr(self.model, 'model', None), 'visual', None)
        if visual is not None:
            def reject_visual(*unused):
                raise RuntimeError('Visual module execution is outside this text-only experiment')
            self.handles.append(visual.register_forward_pre_hook(reject_visual))
        for description in self.spec['layers']:
            layer = description['layer']
            block, attention, mlp, post_norm = self.modules[layer]
            self.handles.append(attention.register_forward_hook(self._branch(layer, 'a')))
            self.handles.append(mlp.register_forward_hook(self._branch(layer, 'm', description['ffn_type'] == 'moe')))
            if self.validate_residual:
                self.handles.append(block.register_forward_pre_hook(self._block_pre(layer), with_kwargs=True))
                self.handles.append(post_norm.register_forward_pre_hook(self._norm_pre(layer), with_kwargs=True))
                self.handles.append(block.register_forward_hook(self._block_post(layer)))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _root_pre(self, module, args, kwargs):
        check_lease(self.lease_path)
        ids = kwargs.get('input_ids', args[0] if args else None)
        require(isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.shape[0] == 1,
                'Expected batch1 input_ids')
        cache = kwargs.get('past_key_values')
        before = cache_length(cache)
        if self.calls == 0:
            self.phase = 'prefill'
            require(ids.shape[1] == self.prompt_length and before == 0, 'Fresh request prefill cache is not empty')
        else:
            self.phase = 'decode'
            require(ids.shape[1] == 1, 'A post-prefill forward is not single-token decode')
            require(cache is self.cache_object, 'Native cache object was replaced during decode')
            require(before == self.prompt_length + self.calls - 1, 'Native cache did not advance by one token')
            self.input_token_ids.append(int(ids[0, 0]))
        self.current = {}
        self.residual = {}
        self.calls += 1

    def _root_post(self, module, args, kwargs, output):
        cache = getattr(output, 'past_key_values', None)
        require(cache is not None, 'Native forward did not return its cache')
        expected = self.prompt_length + self.calls - 1
        require(cache_length(cache) == expected, 'Returned cache has wrong sequence length')
        if self.cache_object is None:
            self.cache_object = cache
            self.cache_kind = type(cache).__name__
        else:
            require(cache is self.cache_object, 'Forward returned a different cache object')
        linear = []
        for row in self.spec['layers']:
            if row['attention_type'] == 'linear_attention':
                layer = row['layer']
                require(cache.has_previous_state(layer), 'Qwen recurrent state was not retained')
                state = cache.layers[layer]
                conv = getattr(state, 'conv_states', None)
                recurrent = getattr(state, 'recurrent_states', None)
                conv = ([conv[k] for k in sorted(conv)] if isinstance(conv, dict)
                        else list(conv) if isinstance(conv, (list, tuple)) else [conv])
                recurrent = ([recurrent[k] for k in sorted(recurrent)] if isinstance(recurrent, dict)
                             else list(recurrent) if isinstance(recurrent, (list, tuple)) else [recurrent])
                require(conv and recurrent and all(isinstance(x, torch.Tensor) for x in conv + recurrent),
                        'Qwen linear cache is missing conv/recurrent tensors')
                linear.append(dict(layer=layer, conv_shapes=[list(x.shape) for x in conv],
                                   recurrent_shapes=[list(x.shape) for x in recurrent],
                                   conv_dtypes=[str(x.dtype) for x in conv],
                                   recurrent_dtypes=[str(x.dtype) for x in recurrent]))
        self.cache_checks.append(dict(phase=self.phase, sequence_length=expected, linear_states=linear))
        if self.phase == 'prefill':
            require(not self.current, 'Prefill branch vectors were incorrectly collected')
            return
        wanted = {f'a.{r["layer"]}' for r in self.spec['layers']} | {
            f'm.{r["layer"]}' for r in self.spec['layers'] if r['ffn_type'] == 'moe'}
        require(set(self.current) == wanted, 'Not exactly one output per actual valid branch')
        for key, tensor in self.current.items():
            self.buffers.setdefault(key, []).append(tensor.reshape(-1).to('cpu'))
        self.current.clear()
        self.residual.clear()
        self.buffer_steps.append(len(self.input_token_ids) - 1)
        self.buffer_ids.append(self.input_token_ids[-1])
        if len(self.buffer_steps) >= self.chunk_steps:
            self.flush()

    def _branch(self, layer, branch, save=True):
        def hook(module, args, output):
            if self.phase != 'decode':
                return
            value = tensor_output(output)
            require(tuple(value.shape) == (1, 1, self.spec['hidden_size']), 'Wrong branch shape')
            require(value.is_floating_point(), 'Branch output is not a floating vector')
            self.branch_checks += 1
            if self.validate_residual:
                self.residual[(layer, branch)] = value.detach().clone()
            if save:
                key = f'{branch}.{layer}'
                require(key not in self.current, 'Branch was called twice in one decode forward')
                self.current[key] = value.detach().clone()
        return hook

    def _block_pre(self, layer):
        def hook(module, args, kwargs):
            if self.phase == 'decode':
                self.residual[(layer, 'x')] = hidden_input(args, kwargs).detach().clone()
        return hook

    def _norm_pre(self, layer):
        def hook(module, args, kwargs):
            if self.phase == 'decode':
                actual = hidden_input(args, kwargs)
                x, a = self.residual[(layer, 'x')], self.residual[(layer, 'a')]
                expected = x.to(actual.device) + a.to(actual.device)
                require(expected.dtype == actual.dtype and torch.equal(expected, actual),
                        f'Native attention residual identity failed at layer{layer}')
                self.residual[(layer, 'y')] = actual.detach().clone()
                self.residual_checks += 1
        return hook

    def _block_post(self, layer):
        def hook(module, args, output):
            if self.phase == 'decode':
                actual = tensor_output(output)
                y, m = self.residual[(layer, 'y')], self.residual[(layer, 'm')]
                expected = y.to(actual.device) + m.to(actual.device)
                require(expected.dtype == actual.dtype and torch.equal(expected, actual),
                        f'Native MLP residual identity failed at layer{layer}')
                self.residual_checks += 1
        return hook

    def flush(self):
        if not self.buffer_steps:
            return
        arrays = {key: torch.stack(values).contiguous() for key, values in self.buffers.items()}
        arrays['decode_steps'] = torch.tensor(self.buffer_steps, dtype=torch.int64)
        arrays['input_token_ids'] = torch.tensor(self.buffer_ids, dtype=torch.int64)
        if self.chunk_callback is not None:
            self.chunk_callback(arrays)
        else:
            self.memory_chunks.append(arrays)
        self.buffers.clear()
        self.buffer_steps.clear()
        self.buffer_ids.clear()


def generation_config(model, maximum):
    existing = model.generation_config
    return GenerationConfig(
        max_new_tokens=maximum, do_sample=False, num_beams=1, num_return_sequences=1,
        use_cache=True, cache_implementation='dynamic', disable_compile=True,
        bos_token_id=existing.bos_token_id, eos_token_id=existing.eos_token_id,
        pad_token_id=existing.pad_token_id,
        repetition_penalty=1.0, no_repeat_ngram_size=0,
        return_dict_in_generate=True, output_scores=False,
    )


@torch.inference_mode()
def generate_request(model, ids, job, *, observer=None):
    reset_request_state(model)
    torch.manual_seed(job.get('seed', 42))
    device = input_device(model)
    ids = ids.to(device)
    check_lease(job.get('lease_path'))
    guard = None
    if observer is None:
        guard = model.register_forward_pre_hook(lambda *unused: check_lease(job.get('lease_path')))
    try:
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                generation_config=generation_config(model, job['max_new_tokens']))
    finally:
        if guard is not None:
            guard.remove()
    generated = output.sequences[0, ids.shape[1]:].detach().cpu().tolist()
    if observer is not None:
        observer.flush()
        require(observer.input_token_ids == generated[:-1], 'Recorded inputs do not match real generated continuation')
        require(observer.calls == len(generated), 'Forward count differs from native generated Token count')
        eos = generation_config(model, job['max_new_tokens']).eos_token_id
        eos_set = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
        require(not any(token in eos_set for token in observer.input_token_ids), 'EOS was forwarded as another decode input')
    return generated


def tokenize_request(tokenizer, row, job):
    ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
    require(0 < len(ids) <= job['max_input_tokens'], 'Prompt length exceeds common limit; no model-specific truncation allowed')
    manifest_path = Path(str(job['requests_path']) + '.manifest.json')
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        wanted = next((r for r in manifest['requests'] if str(r['id']) == row['id']), None)
        require(wanted is not None, 'Request missing in preparation manifest')
        require(wanted['prompt_sha256'] == hashlib.sha256(row['prompt'].encode()).hexdigest(), 'Prompt differs from shared manifest')
        require(ids == wanted['token_ids'][job['model_key']], 'Native tokenizer differs from shared prompt preparation')
    return torch.tensor([ids], dtype=torch.long)


def verify_official_assets(job):
    """Consume the prior CPU SHA verification, without rereading large shards.

    The asset worker checks pinned official Git/LFS hashes. The GPU worker
    requires that proof, then checks the exact file set and stat identities.
    Small metadata is independently hashed again before native model loading.
    """
    key = job.get('model_key')
    require(key in ('deepseek', 'qwen35'), 'Unknown official model key')
    expected = MODELS[key]
    require(job.get('revision') == expected['revision'], 'Job revision differs from pinned official model')
    directory = Path(job['model_path'])
    receipt_path = directory / '.moe_am_verified.json'
    require(receipt_path.is_file(), 'Official CPU model-asset verification receipt is required')
    receipt = read_json(receipt_path)
    require(receipt.get('repo') == expected['repo'] and receipt.get('revision') == expected['revision'],
            'Model-asset receipt belongs to another repository or revision')
    files = receipt.get('files')
    require(isinstance(files, dict), 'Model-asset receipt has no verified file inventory')
    required_metadata = {'config.json', 'model.safetensors.index.json', 'tokenizer_config.json'}
    require(required_metadata <= set(files), 'Official model metadata verification is incomplete')
    require('tokenizer.json' in files or 'tokenizer.model' in files, 'Official tokenizer verification is missing')
    for name, record in files.items():
        require(isinstance(name, str) and Path(name).name == name and name not in ('.', '..'),
                'Invalid model-asset filename')
        require(isinstance(record, dict), 'Invalid verified asset record')
        path = directory / name
        require(path.is_file(), 'Verified model asset is absent: ' + name)
        stat = path.stat()
        require(record.get('size') == stat.st_size and record.get('mtime_ns') == stat.st_mtime_ns,
                'Verified model asset size/mtime changed: ' + name)
        require(isinstance(record.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', record['sha256']) is not None,
                'Missing CPU SHA proof for model asset: ' + name)
        if not name.endswith('.safetensors'):
            require(sha_file(path) == record['sha256'], 'Model metadata SHA changed: ' + name)
    index = read_json(directory / 'model.safetensors.index.json')
    weight_map = index.get('weight_map')
    require(isinstance(weight_map, dict) and bool(weight_map), 'Official model index has no parameters')
    required_shards = set(weight_map.values())
    require(all(isinstance(name, str) and Path(name).name == name and name.endswith('.safetensors')
                for name in required_shards), 'Official index contains invalid shard paths')
    require(required_shards <= set(files), 'Official index shard is not CPU SHA verified')
    require(all((directory / name).is_file() for name in required_shards), 'Official checkpoint is incomplete')
    return dict(repo=expected['repo'], revision=expected['revision'], receipt_path=str(receipt_path),
                receipt_sha256=sha_file(receipt_path), required_weight_shards=sorted(required_shards),
                all_index_shards_present_and_stat_identity_unchanged=True,
                verification='Prior official CPU full SHA; GPU worker rechecks size/mtime and metadata SHA')


def collection_identity(job, spec, asset_verification=None):
    fields = ['dataset', 'model_key', 'model_path', 'revision', 'requests_path', 'mode', 'num_requests',
              'max_input_tokens', 'max_new_tokens', 'seed', 'chunk_steps', 'gpu_memory_gib', 'cpu_memory_gib']
    body = {key: job.get(key) for key in fields}
    body['requests_sha256'] = sha_file(job['requests_path'])
    body['native_sources'] = spec['source_sha256']
    body['official_asset_verification'] = asset_verification or verify_official_assets(job)
    body['implementation'] = {p.name: sha_file(p) for p in [Path(__file__), Path(__file__).with_name('adapters.py')]}
    body['software'] = {name: importlib.metadata.version(name) for name in ['torch', 'transformers', 'safetensors']}
    body['model_configs'] = {name: sha_file(Path(job['model_path']) / name)
                             for name in ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json']
                             if (Path(job['model_path']) / name).is_file()}
    return dict(sha256=digest(body), binding=body)


def checked_receipt(path, identity, row, collection_dir):
    if not path.exists():
        return None
    receipt = read_json(path)
    require(receipt.get('passed') is True, 'Resume receipt is not a successful request')
    require(receipt['identity'] == identity and receipt['id'] == row['id'], 'Resume identity changed')
    require(receipt['prompt_sha256'] == hashlib.sha256(row['prompt'].encode()).hexdigest(), 'Resume prompt changed')
    binding = identity.get('binding', {})
    for field in ['mode', 'dataset', 'model_key']:
        if field in binding:
            require(receipt.get(field) == binding[field], 'Resume request scope changed: ' + field)
    count = receipt.get('n_decode')
    require(type(count) is int and count >= 0, 'Resume decode count is invalid')
    require(len(receipt.get('input_token_ids', [])) == count and
            len(receipt.get('generated_token_ids', [])) == count + 1 and
            receipt['generated_token_ids'][:-1] == receipt['input_token_ids'],
            'Resume generated/decode Token alignment is invalid')
    cursor = 0
    for chunk in receipt['chunks']:
        p = collection_dir / chunk['path']
        require(not Path(chunk['path']).is_absolute() and p.resolve().is_relative_to(collection_dir.resolve())
                and not p.is_symlink(), 'Committed trace path escapes collection')
        require(type(chunk.get('count')) is int and chunk['count'] > 0 and chunk.get('start_step') == cursor,
                'Resume chunks are not a contiguous decode prefix')
        require(p.is_file() and sha_file(p) == chunk['sha256'], 'Committed trace chunk changed')
        cursor += chunk['count']
    require(cursor == count, 'Resume chunk lengths differ from decode count')
    return receipt


def collect_request(model, tokenizer, row, index, job, spec, modules, identity, *, smoke):
    collection_dir = Path(job['output_dir'])
    folder = collection_dir / 'requests' / request_folder(index, row['id'])
    receipt_path = folder / 'complete.json'
    existing = checked_receipt(receipt_path, identity, row, collection_dir)
    if existing is not None:
        return existing
    check_lease(job.get('lease_path'))
    ids = tokenize_request(tokenizer, row, job)
    baseline = generate_request(model, ids, job) if smoke else None
    attempt = folder / ('attempt_' + uuid.uuid4().hex)
    attempt.mkdir(parents=True, exist_ok=False)
    chunks = []
    def save_chunk(arrays):
        check_lease(job.get('lease_path'))
        size = sum(x.numel() * x.element_size() for x in arrays.values())
        disk_budget(job, size + (1 << 20))
        path = attempt / f'chunk_{len(chunks):04d}.safetensors'
        temp = path.with_suffix('.safetensors.tmp')
        save_file(arrays, str(temp))
        with temp.open('rb') as stream:
            os.fsync(stream.fileno())
        temp.replace(path)
        chunks.append(dict(path=str(path.relative_to(collection_dir)), start_step=int(arrays['decode_steps'][0]),
                           count=int(arrays['decode_steps'].numel()), sha256=sha_file(path)))
    observer = DecodeObserver(model, spec, modules, ids.shape[1], lease_path=job.get('lease_path'),
                              validate_residual=smoke, chunk_steps=job.get('chunk_steps', 16), chunk_callback=save_chunk)
    with observer:
        generated = generate_request(model, ids, job, observer=observer)
    if smoke:
        require(baseline == generated, 'Hooked and unhooked native greedy outputs differ')
    n_decode = len(observer.input_token_ids)
    require(sum(c['count'] for c in chunks) == n_decode, 'Saved chunk lengths differ from actual decode')
    receipt = dict(passed=True, id=row['id'], dataset=job['dataset'], model_key=job['model_key'],
                   n_decode=n_decode, prefill_token_ids=ids[0].tolist(), generated_token_ids=generated,
                   input_token_ids=observer.input_token_ids, chunks=chunks,
                   prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(), identity=identity,
                   mode='smoke' if smoke else 'collect', cache_checks_passed=True,
                   cache_class=observer.cache_kind, cache_audit=observer.cache_checks,
                   residual_checks=observer.residual_checks, residual_checks_performed=bool(smoke and n_decode),
                   residual_checks_passed=True if smoke and n_decode else None,
                   hook_generation_equal=True if smoke else None, branch_shape_checks=observer.branch_checks,
                   completed_at=now())
    atomic_json(receipt_path, receipt)
    print(json.dumps(dict(phase='request_committed', dataset=job['dataset'], model=job['model_key'],
                          mode=job['mode'], index=index, id=row['id'], n_decode=n_decode)), flush=True)
    return receipt


def load_native(job):
    asset_verification = verify_official_assets(job)
    require(torch.cuda.is_available(), 'Actual checkpoint collection requires the admitted CUDA device')
    require(torch.__version__ == '2.11.0+cu130' and importlib.metadata.version('transformers') == '5.14.1',
            'Pinned Torch/Transformers runtime required')
    require(torch.cuda.get_device_name(0) == 'NVIDIA L20', 'Unexpected GPU; review admission and record before running')
    check_lease(job.get('lease_path'))
    options = dict(dtype=torch.bfloat16, device_map='auto',
                   max_memory={0: f'{job.get("gpu_memory_gib", 34)}GiB', 'cpu': f'{job.get("cpu_memory_gib", 48)}GiB'},
                   attn_implementation='eager', experts_implementation='eager',
                   local_files_only=True, output_loading_info=True)
    if job['model_key'] == 'qwen35':
        from transformers import Qwen3_5MoeForConditionalGeneration
        cls = Qwen3_5MoeForConditionalGeneration
    elif job['model_key'] == 'deepseek':
        cls = AutoModelForCausalLM
    else:
        raise ValueError('Mixtral is not requested for model execution')
    model, loading = cls.from_pretrained(job['model_path'], **options)
    require(verify_official_assets(job) == asset_verification, 'Official model assets changed while loading')
    require(not loading.get('missing_keys'), 'Pretrained checkpoint has missing parameters')
    unexpected = [key for key in loading.get('unexpected_keys', []) if not (key.startswith('mtp.') or '.mtp.' in key)]
    require(not unexpected and not loading.get('mismatched_keys') and not loading.get('error_msgs'),
            'Pretrained checkpoint loading has unexpected or mismatched parameters')
    require(not getattr(model, 'is_quantized', False), 'Quantized model is forbidden')
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(job['model_path'], local_files_only=True)
    return model, tokenizer, loading, asset_verification


def run(job):
    require(bool(job.get('lease_path')), 'Actual checkpoint worker requires a live business lease path')
    check_lease(job['lease_path'])
    torch.set_num_threads(4)
    torch.manual_seed(job.get('seed', 42))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(job['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    Path(job['run_root']).mkdir(parents=True, exist_ok=True)
    disk_budget(job)
    requests = load_requests(job['requests_path'], job['num_requests'])
    require(len(requests) == job['num_requests'], 'Shared request file has fewer requested records')
    model, tokenizer, loading, asset_verification = load_native(job)
    spec, modules = decoder_spec(model, job['model_key'])
    identity = collection_identity(job, spec, asset_verification)
    existing = output / 'identity.json'
    if existing.exists():
        require(read_json(existing) == identity, 'Collection configuration/source identity changed')
    else:
        atomic_json(existing, identity)
    metadata = dict(**spec, dataset=job['dataset'], model_path=job['model_path'], revision=job['revision'],
                    dtype='bfloat16', actual_device_map={k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                    loading_info=json_native_info(loading), torch=torch.__version__, transformers=importlib.metadata.version('transformers'),
                    identity=identity, requests_sha256=sha_file(job['requests_path']),
                    official_asset_verification=asset_verification,
                    decode_policy='First native generate forward is prefill; only following single-input forwards retained',
                    shared_experts='Included only through the complete native MLP output',
                    excluded_modules=['vision', 'MTP'], eos_token_id=model.generation_config.eos_token_id)
    if (output / 'metadata.json').exists():
        require(read_json(output / 'metadata.json') == metadata, 'Model metadata changed on resume')
    else:
        atomic_json(output / 'metadata.json', metadata)
    receipts = []
    smoke = job['mode'] == 'smoke'
    for index, row in enumerate(requests[:8] if smoke else requests):
        receipts.append(collect_request(model, tokenizer, row, index, job, spec, modules, identity, smoke=smoke))
        if smoke and len(receipts) >= 2 and any(r['n_decode'] >= 4 for r in receipts):
            break
    if smoke:
        require(len(receipts) >= 2 and any(r['n_decode'] >= 4 for r in receipts), 'Insufficient actual decode coverage for checkpoint smoke')
    result = dict(passed=True, mode=job['mode'], dataset=job['dataset'], model_key=job['model_key'],
                  request_count=len(receipts), n_decode_total=sum(r['n_decode'] for r in receipts),
                  identity=identity, metadata_sha256=sha_file(output / 'metadata.json'),
                  requests_sha256=sha_file(job['requests_path']), completed_at=now(),
                  actual_official_checkpoint=True, actual_CUDA=True,
                  residual_checks_performed=bool(smoke), residual_checks_passed=True if smoke else None,
                  hook_generation_equal=True if smoke else None, cache_checks_passed=True)
    atomic_json(output / 'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = read_json(args.job)
    try:
        print(json.dumps(run(job)), flush=True)
    except BusinessBusy as error:
        atomic_json(Path(job['output_dir']) / 'interrupted.json', dict(reason=str(error), time=now(), retryable_business=True))
        raise SystemExit(75)
    except BaseException as error:
        atomic_json(Path(job['output_dir']) / f'failure_{time.time_ns()}.json',
                    dict(error=repr(error), traceback=traceback.format_exc(), time=now(), retryable_business=False))
        raise


if __name__ == '__main__':
    main()
