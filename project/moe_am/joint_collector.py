"""Versioned native decode a/m + actual routed Top-K capture.

Legacy traces are never modified. Reused vectors require native-dtype bitwise
equality during a new real greedy forward, rather than reconstructed gates.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .collector import DecodeObserver, generate_request, json_native_info, require, tokenize_request
from .common import BusinessBusy, atomic_json, check_lease, digest, load_requests, now, read_json, request_folder, sha_file
from .joint_adapters import decoder_spec
from .joint_spec import MODELS

SCHEMA = 'native-joint-am-routing-v1'


def bitwise_equal(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.detach().contiguous().view(torch.uint8).cpu(),
                            right.detach().contiguous().view(torch.uint8).cpu()))


def disk_budget(job, additional=0):
    root = Path(job.get('budget_root', '/opt/moe/data/results'))
    total = 0
    for path in root.rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    require(total + additional <= (12 << 30), 'Global old+new results budget of12GiB reached')
    require(shutil.disk_usage(root).free >= (20 << 30) + additional, 'Disk reserve reached')


def safe_chunk(root, name):
    root = Path(root).resolve()
    relative = Path(name)
    require(not relative.is_absolute() and relative.name not in ('.', '..'), 'Invalid relative chunk path')
    path = root / relative
    require(path.resolve().is_relative_to(root) and not path.is_symlink(), 'Chunk path escapes its source collection')
    return path


class JointDecodeObserver(DecodeObserver):
    """Observe the exact native Gate result and its actual experts argument."""
    def __init__(self, *args, routing_callback=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.routing_callback = routing_callback
        self.route_current = {}
        self.route_consumed = set()
        self.route_buffers = {}
        self.route_steps = []
        self.route_ids = []
        self.routing_memory_chunks = []
        self.route_checks = 0

    def __enter__(self):
        super().__enter__()
        for row in self.spec['layers']:
            if row['ffn_type'] != 'moe':
                continue
            layer = row['layer']
            mlp = self.modules[layer][2]
            self.handles.append(mlp.gate.register_forward_hook(self._router_output(row)))
            self.handles.append(mlp.experts.register_forward_pre_hook(self._experts_input(row), with_kwargs=True))
        return self

    def _root_pre(self, module, args, kwargs):
        super()._root_pre(module, args, kwargs)
        self.route_current = {}
        self.route_consumed = set()

    def _router_output(self, row):
        def hook(module, args, output):
            if self.phase != 'decode':
                return
            layer, k, experts = row['layer'], row['top_k'], row['num_experts']
            require(isinstance(output, tuple) and len(output) == 3, 'Native router output contract changed')
            logits, weights, indices = output
            require(tuple(logits.shape) == (1, experts), 'Native router logit shape differs')
            require(indices.dtype == torch.int64 and tuple(indices.shape) == (1, k), 'Native Top-K ID shape/dtype differs')
            require(weights.is_floating_point() and weights.shape == indices.shape, 'Native Top-K weight shape differs')
            require(bool(torch.isfinite(weights).all()) and bool((weights >= 0).all()), 'Nonfinite/negative native routing weights')
            require(bool(((indices >= 0) & (indices < experts)).all()) and indices.unique().numel() == k,
                    'Native Top-K contains duplicate/out-of-range IDs')
            require(layer not in self.route_current, 'Router executed twice in one decode state')
            self.route_current[layer] = (indices.detach().clone(), weights.detach().clone())
        return hook

    def _experts_input(self, row):
        def hook(module, args, kwargs):
            if self.phase != 'decode':
                return
            layer = row['layer']
            require(layer in self.route_current and layer not in self.route_consumed, 'Experts did not consume one native Gate result')
            indices = args[1] if len(args) > 1 else kwargs.get('top_k_index')
            weights = args[2] if len(args) > 2 else kwargs.get('top_k_weights')
            expected_ids, expected_weights = self.route_current[layer]
            require(isinstance(indices, torch.Tensor) and isinstance(weights, torch.Tensor)
                    and bitwise_equal(indices, expected_ids) and bitwise_equal(weights, expected_weights),
                    'Expert arguments differ from the actual native Gate result')
            self.route_consumed.add(layer)
            self.route_checks += 1
        return hook

    def _root_post(self, module, args, kwargs, output):
        if self.phase == 'decode':
            wanted = {r['layer'] for r in self.spec['layers'] if r['ffn_type'] == 'moe'}
            require(set(self.route_current) == self.route_consumed == wanted,
                    'Not exactly one consumed native route per valid MoE layer')
            for layer in sorted(wanted):
                indices, weights = self.route_current[layer]
                self.route_buffers.setdefault(f'expert_ids.{layer}', []).append(indices.reshape(-1).cpu())
                self.route_buffers.setdefault(f'expert_weights.{layer}', []).append(weights.reshape(-1).cpu())
            self.route_steps.append(len(self.input_token_ids) - 1)
            self.route_ids.append(self.input_token_ids[-1])
            self.route_current.clear()
            self.route_consumed.clear()
        super()._root_post(module, args, kwargs, output)

    def flush(self):
        if not self.buffer_steps:
            require(not self.route_steps, 'Routing buffer has no matching vector steps')
            return
        require(self.route_steps == self.buffer_steps and self.route_ids == self.buffer_ids,
                'Native route and vector step alignment differs')
        arrays = {key: torch.stack(values).contiguous() for key, values in self.route_buffers.items()}
        arrays['decode_steps'] = torch.tensor(self.route_steps, dtype=torch.int64)
        arrays['input_token_ids'] = torch.tensor(self.route_ids, dtype=torch.int64)
        arrays['logical_positions'] = arrays['decode_steps'] + self.prompt_length
        super().flush()
        if self.routing_callback is None:
            self.routing_memory_chunks.append(arrays)
        else:
            self.routing_callback(arrays)
        self.route_buffers.clear()
        self.route_steps.clear()
        self.route_ids.clear()


class ReferenceVectors:
    def __init__(self, directory, receipt, spec):
        self.directory, self.receipt, self.spec = Path(directory).resolve(), receipt, spec
        self.cached = None
        self.compared = 0
        self.keys = {f'a.{r["layer"]}' for r in spec['layers']} | {f'm.{r["layer"]}' for r in spec['layers'] if r['ffn_type'] == 'moe'}

    def _load(self, step):
        for chunk in self.receipt['chunks']:
            start, count = int(chunk['start_step']), int(chunk['count'])
            if start <= step < start + count:
                if self.cached is None or self.cached[0] != chunk['path']:
                    path = safe_chunk(self.directory, chunk['path'])
                    require(sha_file(path) == chunk['sha256'], 'Reused vector chunk SHA changed')
                    values = load_file(str(path), device='cpu')
                    require(set(values) == self.keys | {'decode_steps', 'input_token_ids'}, 'Reused branch registry differs')
                    self.cached = chunk['path'], chunk, values
                return self.cached[1:]
        raise RuntimeError('Replayed decode step is absent from the old vector trace')

    def compare(self, arrays):
        require(set(arrays) == self.keys | {'decode_steps', 'input_token_ids'}, 'Replayed branch registry differs')
        steps = arrays['decode_steps'].tolist()
        for i, step in enumerate(steps):
            chunk, old = self._load(step)
            row = step - int(chunk['start_step'])
            require(int(old['decode_steps'][row]) == step and int(old['input_token_ids'][row]) == int(arrays['input_token_ids'][i]),
                    'Replayed token/step differs from the old trace')
            for key in self.keys:
                require(bitwise_equal(arrays[key][i], old[key][row]), f'Replayed native vector is not bitwise identical: {key},step{step}')
            self.compared += 1


def verify_official_assets(job):
    key = job.get('model_key')
    require(key in ('deepseek', 'qwen3'), 'Unknown joint official model key')
    expected = MODELS[key]
    require(job.get('revision') == expected['revision'], 'Job revision differs from pinned official model')
    directory = Path(job['model_path'])
    receipt_path = directory / '.moe_am_verified.json'
    require(receipt_path.is_file(), 'Official CPU model-asset verification receipt is required')
    receipt = read_json(receipt_path)
    require(receipt.get('repo') == expected['repo'] and receipt.get('revision') == expected['revision'], 'Model assets belong to another repository or revision')
    files = receipt.get('files')
    require(isinstance(files, dict), 'Official verified file inventory missing')
    require({'config.json', 'tokenizer_config.json', 'model.safetensors.index.json'} <= set(files)
            and bool({'tokenizer.json', 'tokenizer.model'} & set(files)), 'Verified native metadata incomplete')
    for name, record in files.items():
        require(isinstance(name, str) and Path(name).name == name and name not in ('.', '..'), 'Invalid official filename')
        path = directory / name
        require(path.is_file() and not path.is_symlink(), 'Verified official file absent or symbolic')
        stat = path.stat()
        require(record.get('size') == stat.st_size and record.get('mtime_ns') == stat.st_mtime_ns, 'Official file size/mtime changed: ' + name)
        require(isinstance(record.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', record['sha256']) is not None, 'Official file SHA proof absent')
        if not name.endswith('.safetensors'):
            require(sha_file(path) == record['sha256'], 'Official metadata SHA changed')
    weight_map = read_json(directory / 'model.safetensors.index.json').get('weight_map')
    require(isinstance(weight_map, dict) and bool(weight_map), 'Official weight index empty')
    shards = set(weight_map.values())
    require(all(isinstance(n, str) and Path(n).name == n and n.endswith('.safetensors') for n in shards)
            and shards <= set(files), 'Every official index shard must have CPU SHA proof')
    return dict(repo=expected['repo'], revision=expected['revision'], receipt_path=str(receipt_path),
                receipt_sha256=sha_file(receipt_path), required_weight_shards=sorted(shards),
                all_index_shards_present_and_stat_identity_unchanged=True,
                verification='Prior official CPU full SHA; native loader checks size/mtime and metadata SHA')


def load_native(job):
    proof = verify_official_assets(job)
    require(torch.cuda.is_available(), 'Actual joint collection requires admitted CUDA')
    require(torch.__version__ == '2.11.0+cu130' and importlib.metadata.version('transformers') == '5.14.1', 'Pinned Torch/Transformers runtime required')
    require(torch.cuda.get_device_name(0) == 'NVIDIA L20', 'Unexpected GPU')
    check_lease(job.get('lease_path'))
    model, loading = AutoModelForCausalLM.from_pretrained(job['model_path'], dtype=torch.bfloat16,
        device_map='auto', max_memory={0: f'{job.get("gpu_memory_gib", 34)}GiB', 'cpu': f'{job.get("cpu_memory_gib", 48)}GiB'},
        attn_implementation='eager', experts_implementation='eager', local_files_only=True, output_loading_info=True)
    require(verify_official_assets(job) == proof, 'Official assets changed during native loading')
    unexpected = [k for k in loading.get('unexpected_keys', []) if not (k.startswith('mtp.') or '.mtp.' in k)]
    require(not loading.get('missing_keys') and not unexpected and not loading.get('mismatched_keys') and not loading.get('error_msgs'), 'Native weights did not load exactly')
    require(not getattr(model, 'is_quantized', False), 'Quantized checkpoint forbidden')
    model.eval()
    return model, AutoTokenizer.from_pretrained(job['model_path'], local_files_only=True), loading, proof


def collection_identity(job, spec, proof):
    fields = ('dataset', 'model_key', 'model_path', 'revision', 'requests_path', 'mode', 'num_requests',
              'max_input_tokens', 'max_new_tokens', 'seed', 'chunk_steps', 'gpu_memory_gib', 'cpu_memory_gib', 'budget_root', 'reuse_collection_dir')
    body = {key: job.get(key) for key in fields}
    body.update(schema=SCHEMA, requests_sha256=sha_file(job['requests_path']), native_sources=spec['source_sha256'], official_asset_verification=proof,
                implementation={p.name: sha_file(p) for p in [Path(__file__), Path(__file__).with_name('joint_adapters.py'), Path(__file__).with_name('joint_spec.py'), Path(__file__).with_name('collector.py'), Path(__file__).with_name('adapters.py')]},
                software={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'safetensors')})
    if job.get('reuse_collection_dir'):
        source = Path(job['reuse_collection_dir'])
        body['reused_collection_complete_sha256'] = sha_file(source / 'complete.json')
        body['reused_collection_metadata_sha256'] = sha_file(source / 'metadata.json')
        body['reused_analysis_input_manifest_sha256'] = sha_file(source.parent / 'analysis' / 'input_sha256.json')
    return dict(sha256=digest(body), binding=body)


def _verified_chunks(directory, chunks, count, label):
    cursor = 0
    for chunk in chunks:
        require(chunk.get('start_step') == cursor and type(chunk.get('count')) is int and chunk['count'] > 0, label + ' chunks not contiguous')
        path = safe_chunk(directory, chunk['path'])
        require(path.is_file() and sha_file(path) == chunk['sha256'], label + ' chunk changed')
        cursor += chunk['count']
    require(cursor == count, label + ' chunk lengths differ from decode count')


def checked_receipt(path, identity, row, collection):
    if not Path(path).exists():
        return None
    r = read_json(path)
    require(r.get('passed') is True and r.get('identity') == identity and r.get('id') == row['id'], 'Joint resume request identity changed')
    require(r.get('prompt_sha256') == hashlib.sha256(row['prompt'].encode()).hexdigest(), 'Joint resume prompt changed')
    count = r.get('n_decode')
    require(type(count) is int and count >= 0 and len(r.get('input_token_ids', [])) == count
            and len(r.get('generated_token_ids', [])) == count + 1 and r['generated_token_ids'][:-1] == r['input_token_ids'], 'Joint resume token alignment invalid')
    _verified_chunks(r['vector_source_dir'], r['chunks'], r.get('vector_source_n_decode', count), 'Vector')
    _verified_chunks(collection, r['routing_chunks'], count, 'Routing')
    for name in ('samples_index', 'pairs_index'):
        ref = r[name]
        p = safe_chunk(collection, ref['path'])
        require(sha_file(p) == ref['sha256'], 'Joint sample/pair index changed')
    return r


def _source_request(job, row, index, ids):
    if not job.get('reuse_collection_dir'):
        return None
    require(job['model_key'] == 'deepseek', 'Only unchanged DeepSeek parent vectors can be reused')
    source = Path(job['reuse_collection_dir']).resolve()
    completion = read_json(source / 'complete.json')
    require(completion.get('passed') is True and completion.get('mode') == 'collect'
            and completion.get('actual_official_checkpoint') is True and completion.get('actual_CUDA') is True,
            'Reused source is not a complete official native collection')
    require(completion['requests_sha256'] == sha_file(job['requests_path']) and completion['request_count'] == job['num_requests'], 'Reused source common inputs or panel size differ')
    require(completion['dataset'] == job['dataset'] and completion['model_key'] == job['model_key'], 'Reused source domain differs')
    require(completion.get('metadata_sha256') == sha_file(source / 'metadata.json'), 'Reused metadata differs from its collection commit')
    metadata = read_json(source / 'metadata.json')
    require(metadata.get('revision') == job['revision'], 'Reused checkpoint revision differs')
    path = source / 'requests' / request_folder(index, row['id']) / 'complete.json'
    analysis = source.parent / 'analysis'
    analysis_completion = read_json(analysis / 'complete.json')
    audit_path = analysis / 'input_sha256.json'
    require(analysis_completion.get('passed') is True and analysis_completion.get('actual_checkpoint_run') is True
            and analysis_completion.get('collection_complete_sha256') == sha_file(source / 'complete.json')
            and analysis_completion.get('output_sha256', {}).get('input_sha256.json') == sha_file(audit_path),
            'Reused source lacks its original audited analysis binding')
    require(read_json(audit_path).get(str(path.resolve())) == sha_file(path), 'Reused request receipt differs from audited original')
    r = read_json(path)
    require(r.get('passed') is True and r['id'] == row['id'] and r.get('identity') == completion.get('identity'), 'Reused request identity differs')
    require(r['prompt_sha256'] == hashlib.sha256(row['prompt'].encode()).hexdigest()
            and r['prefill_token_ids'] == ids[0].tolist(), 'Reused prompt bytes or actual tokenization differ')
    return r


def _chunk_ref(directory, chunks, step, key):
    for chunk in chunks:
        if chunk['start_step'] <= step < chunk['start_step'] + chunk['count']:
            return dict(file=str(safe_chunk(directory, chunk['path'])), sha256=chunk['sha256'],
                        key=key, row=step - chunk['start_step'])
    raise RuntimeError('Index step has no matching saved chunk')


def build_indices(folder, collection, receipt, spec, job):
    samples, pairs = folder / 'samples.jsonl.gz', folder / 'pairs.jsonl.gz'
    routed = {r['layer'] for r in spec['layers'] if r['ffn_type'] == 'moe'}
    with gzip.open(samples, 'wt') as sf, gzip.open(pairs, 'wt') as pf:
        for step, token in enumerate(receipt['input_token_ids']):
            check_lease(job.get('lease_path'))
            ids = {r['layer']: digest([receipt['identity']['sha256'], receipt['id'], step, r['layer']]) for r in spec['layers']}
            for row in spec['layers']:
                layer = row['layer']
                event = dict(schema=SCHEMA, sample_id=ids[layer], dataset=job['dataset'], model=job['model_key'],
                             model_revision=job.get('revision'), request_id=receipt['id'], decode_step=step,
                             input_token_id=token, prompt_length=receipt['prompt_length'], logical_position=receipt['prompt_length'] + step,
                             layer=layer, attention_type=row['attention_type'], ffn_type=row['ffn_type'],
                             a=_chunk_ref(receipt['vector_source_dir'], receipt['chunks'], step, f'a.{layer}'), m=None, routing=None)
                if layer in routed:
                    event['m'] = _chunk_ref(receipt['vector_source_dir'], receipt['chunks'], step, f'm.{layer}')
                    event['routing'] = _chunk_ref(collection, receipt['routing_chunks'], step, f'expert_ids.{layer}')
                    event['routing']['weights_key'] = f'expert_weights.{layer}'
                sf.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                if layer in routed and layer + 1 in routed:
                    pf.write(json.dumps(dict(dataset=job['dataset'], model=job['model_key'], request_id=receipt['id'],
                        decode_step=step, input_token_id=token, source_layer=layer, target_layer=layer + 1,
                        source_sample_id=ids[layer], target_sample_id=ids[layer + 1]), ensure_ascii=False) + '\n')
    return {name: dict(path=str(path.relative_to(collection)), sha256=sha_file(path)) for name, path in [('samples_index', samples), ('pairs_index', pairs)]}


def collect_request(model, tokenizer, row, index, job, spec, modules, identity, *, smoke):
    collection = Path(job['output_dir']).resolve()
    folder = collection / 'requests' / request_folder(index, row['id'])
    previous = checked_receipt(folder / 'complete.json', identity, row, collection)
    if previous is not None:
        return previous
    check_lease(job.get('lease_path'))
    ids = tokenize_request(tokenizer, row, job)
    source = _source_request(job, row, index, ids)
    reference = ReferenceVectors(job['reuse_collection_dir'], source, spec) if source is not None else None
    baseline = generate_request(model, ids, job) if smoke else None
    attempt = folder / ('attempt_' + uuid.uuid4().hex)
    attempt.mkdir(parents=True, exist_ok=False)
    chunks, routing_chunks = [], []
    def save(arrays, target, prefix):
        check_lease(job.get('lease_path'))
        disk_budget(job, sum(t.numel() * t.element_size() for t in arrays.values()) + (1 << 20))
        path = attempt / f'{prefix}_{len(target):04d}.safetensors'
        temporary = path.with_suffix('.safetensors.tmp')
        save_file(arrays, str(temporary))
        with temporary.open('rb') as f:
            os.fsync(f.fileno())
        temporary.replace(path)
        target.append(dict(path=str(path.relative_to(collection)), start_step=int(arrays['decode_steps'][0]),
                           count=int(arrays['decode_steps'].numel()), sha256=sha_file(path)))
    def vector_callback(arrays):
        if reference is not None:
            reference.compare(arrays)
        else:
            save(arrays, chunks, 'vectors')
    observer = JointDecodeObserver(model, spec, modules, ids.shape[1], lease_path=job.get('lease_path'),
        validate_residual=smoke, chunk_steps=job.get('chunk_steps', 16), chunk_callback=vector_callback,
        routing_callback=lambda arrays: save(arrays, routing_chunks, 'routing'))
    with observer:
        generated = generate_request(model, ids, job, observer=observer)
    if smoke:
        require(baseline == generated, 'Joint hooks changed the native greedy token sequence')
    count = len(observer.input_token_ids)
    if source is not None:
        wanted = source['generated_token_ids'][:len(generated)] if smoke else source['generated_token_ids']
        require(generated == wanted, 'Replayed generated sequence differs from the old native trace')
        require(reference.compared == count and (smoke or count == source['n_decode']), 'Not every replayed native vector matched')
        chunks = source['chunks']
    require(sum(c['count'] for c in routing_chunks) == count, 'Routing chunks lost actual decode steps')
    if source is None:
        require(sum(c['count'] for c in chunks) == count, 'Vector chunks lost actual decode steps')
    receipt = dict(passed=True, schema=SCHEMA, id=row['id'], dataset=job['dataset'], model_key=job['model_key'],
        identity=identity, mode='smoke' if smoke else 'collect', prompt_length=int(ids.shape[1]), n_decode=count,
        prefill_token_ids=ids[0].tolist(), input_token_ids=observer.input_token_ids, generated_token_ids=generated,
        prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(), chunks=chunks, routing_chunks=routing_chunks,
        vector_source_dir=str(Path(job['reuse_collection_dir']).resolve()) if source is not None else str(collection),
        vector_source_n_decode=source['n_decode'] if source is not None else count,
        vector_reuse_verified=source is not None, vector_reuse_verification='native_dtype_uint8_bitwise' if source is not None else None,
        vector_reuse_scope='generated_prefix' if source is not None and smoke else 'complete_request',
        reused_source_receipt_sha256=sha_file(Path(job['reuse_collection_dir']) / 'requests' / request_folder(index, row['id']) / 'complete.json') if source is not None else None,
        native_router_expert_arguments_equal=True, routing_checks=observer.route_checks,
        cache_checks_passed=True, cache_class=observer.cache_kind, cache_audit=observer.cache_checks,
        residual_checks=observer.residual_checks, residual_checks_performed=bool(smoke and count),
        residual_checks_passed=True if smoke and count else None, hook_generation_equal=True if smoke else None,
        branch_shape_checks=observer.branch_checks, completed_at=now())
    disk_budget(job, 1 << 20)
    receipt.update(build_indices(attempt, collection, receipt, spec, job))
    disk_budget(job)
    atomic_json(folder / 'complete.json', receipt)
    print(json.dumps(dict(phase='joint_request_committed', dataset=job['dataset'], model=job['model_key'],
        index=index, id=row['id'], n_decode=count, reused_vectors=source is not None)), flush=True)
    return receipt


def run(job):
    require(bool(job.get('lease_path')), 'Actual joint worker requires a live business lease path')
    check_lease(job['lease_path'])
    torch.set_num_threads(4)
    torch.manual_seed(job.get('seed', 42))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(job['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    Path(job['run_root']).mkdir(parents=True, exist_ok=True)
    disk_budget(job)
    requests = load_requests(job['requests_path'], job['num_requests'])
    require(len(requests) == job['num_requests'], 'Shared input panel is incomplete')
    model, tokenizer, loading, proof = load_native(job)
    spec, modules = decoder_spec(model, job['model_key'])
    identity = collection_identity(job, spec, proof)
    identity_path = output / 'identity.json'
    if identity_path.exists():
        require(read_json(identity_path) == identity, 'Joint scientific identity changed on resume')
    else:
        atomic_json(identity_path, identity)
    vector_collection = str(Path(job['reuse_collection_dir']).resolve()) if job.get('reuse_collection_dir') else str(output)
    metadata = dict(**spec, schema=SCHEMA, dataset=job['dataset'], model_path=job['model_path'], revision=job['revision'],
        dtype='bfloat16', actual_device_map={k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
        identity=identity, requests_sha256=sha_file(job['requests_path']), loading_info=json_native_info(loading),
        torch=torch.__version__, transformers=importlib.metadata.version('transformers'), official_asset_verification=proof,
        decode_policy='First native forward prefill excluded; subsequent S1 only; actual greedy generated tokens',
        shared_experts='Complete native MLP includes model-owned shared branches; shared branches are not selected columns',
        excluded_modules=['vision', 'MTP'], eos_token_id=model.generation_config.eos_token_id,
        vector_collection_dir=vector_collection, routing_schema=SCHEMA,
        index_semantics='Same request/decode input Token, adjacent physical MoE layers; expert IDs are layer-local')
    metadata_path = output / 'metadata.json'
    if metadata_path.exists():
        require(read_json(metadata_path) == metadata, 'Joint model metadata changed on resume')
    else:
        atomic_json(metadata_path, metadata)
    smoke = job['mode'] == 'smoke'
    receipts = []
    for index, row in enumerate(requests[:8] if smoke else requests):
        receipts.append(collect_request(model, tokenizer, row, index, job, spec, modules, identity, smoke=smoke))
        if smoke and len(receipts) >= 2 and any(r['n_decode'] >= 4 for r in receipts):
            break
    if smoke:
        require(len(receipts) >= 2 and any(r['n_decode'] >= 4 for r in receipts), 'Insufficient genuine decode coverage for joint smoke')
    result = dict(passed=True, schema=SCHEMA, mode=job['mode'], dataset=job['dataset'], model_key=job['model_key'],
        request_count=len(receipts), n_decode_total=sum(r['n_decode'] for r in receipts), identity=identity,
        metadata_sha256=sha_file(metadata_path), requests_sha256=sha_file(job['requests_path']),
        actual_official_checkpoint=True, actual_CUDA=True, cache_checks_passed=True,
        residual_checks_performed=smoke, residual_checks_passed=True if smoke else None,
        hook_generation_equal=True if smoke else None, native_router_expert_arguments_equal=True,
        vector_collection_dir=vector_collection, reused_vectors=bool(job.get('reuse_collection_dir')),
        vector_reuse_verification='all_native_dtype_uint8_bits' if job.get('reuse_collection_dir') else None,
        completed_at=now())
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
        atomic_json(Path(job['output_dir']) / 'interrupted.json', dict(reason=str(error), retryable_business=True, time=now()))
        raise SystemExit(75)
    except BaseException as error:
        atomic_json(Path(job['output_dir']) / 'failed.json', dict(error=repr(error), time=now()))
        raise


if __name__ == '__main__':
    main()
