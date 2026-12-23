"""Reconstruct first-layer queries from sealed WildChat token sequences.

The caller supplies an already admitted native model and owns resource limits.
Only layers 0 and 1 are executed: a hook at layer 1's post-attention norm
stops each forward after both native attention caches have been updated.
No model output, route choice, or generated token is used as an input.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

from .common import atomic_json, check_lease, digest, read_json, sha_file

SCHEMAS = ('wildchat_build', 'wildchat_validation', 'oneahead')
HIDDEN = 2048
EXPERTS = 64


def validate_coordinates(trace, metadata, source_schema):
    """Validate saved consumed tokens, not a newly generated continuation."""
    if source_schema not in SCHEMAS:
        raise ValueError('Explicit source physical-layer schema is required')
    prompt = metadata.get('input_ids')
    if not isinstance(prompt, list) or not prompt or any(type(x) is not int or x < 0 for x in prompt):
        raise ValueError('Missing original complete input IDs')
    def values(name):
        v = trace[name]
        return v.tolist() if hasattr(v, 'tolist') else list(v)
    steps, tokens, following, positions = (values(n) for n in
        ('decode_steps', 'input_token_ids', 'next_token_ids', 'absolute_positions'))
    n = len(tokens)
    if (n > 64 or any(type(x) is not int or x < 0 for x in tokens + following)
            or steps != list(range(n)) or len(following) != n
            or following[:-1] != tokens[1:]
            or positions != list(range(len(prompt), len(prompt) + n))):
        raise ValueError('Original decode token, step, or absolute position differs')
    if metadata.get('n_decode') != n or metadata.get('prompt_length') != len(prompt):
        raise ValueError('Metadata and trace lengths differ')
    generated = metadata.get('generated_token_ids')
    if n and generated is not None and list(generated) != tokens + [following[-1]]:
        raise ValueError('Stored generated IDs and consumed inputs differ')
    return prompt, tokens


class _StopAfterLayer1Attention(Exception):
    """Private control flow after native attention1 and residual addition."""


def _native_tensor(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, tuple) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise TypeError('Native branch output is not a tensor or tensor-first tuple')


def _bits_equal(a, b):
    import torch
    return (a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
            and torch.equal(a.detach().cpu().contiguous().view(torch.uint8),
                            b.detach().cpu().contiguous().view(torch.uint8)))


def _cache_length(cache, layer):
    try:
        return int(cache.get_seq_length(layer))
    except (AttributeError, TypeError) as error:
        raise RuntimeError('The native cache must expose physical layer lengths') from error


def replay_request(model, trace, metadata, gate, *, source_schema, lease=None,
                   cache_factory=None):
    """Run prompt then real single-token forwards, stopping before MoE1.

    Returns per-request CPU BF16 ``embedding``, ``attention_a0``, ``dense_m0``,
    ``residual_z0``, ``attention_a1``, ``residual_z1`` [D,2048], FP32
    ``keys_a1``, ``keys_e1`` [D,64], and U8 ``flags_1`` [D], with saved I64
    token/step coordinates. Callers should promptly discard raw per-request
    values that their phase does not need. Any failed exact check raises.
    """
    import numpy as np
    import torch
    from .adapters import hidden_input, input_device
    from .history_bitwidth_codec import row_states
    from .history_evaluation import _normalized_projected

    prompt, tokens = validate_coordinates(trace, metadata, source_schema)
    decoder = model.model
    if (len(decoder.layers) != 27 or model.config.hidden_size != HIDDEN
            or hasattr(decoder.layers[0].mlp, 'experts')
            or not hasattr(decoder.layers[1].mlp, 'gate')
            or getattr(model.config, '_attn_implementation', None) != 'eager'
            or model.training):
        raise ValueError('Unexpected native DeepSeek architecture/eval/eager settings')
    if trace['a'].shape != (len(tokens), 26, HIDDEN) or trace['a'].dtype != torch.bfloat16:
        raise ValueError('Source a axis must be physical layers 1..26, BF16')
    if source_schema.startswith('wildchat_'):
        if trace['keys_m'].shape != (len(tokens), 25, EXPERTS):
            raise ValueError('Source target2..26 keys unavailable')
    if source_schema == 'wildchat_validation' and 'dense_m0' not in trace:
        raise ValueError('Validation source must save dense m0')
    if source_schema == 'oneahead' and (trace['ffn'].shape != (len(tokens), 26, HIDDEN)
                                        or trace['ffn'].dtype != torch.bfloat16):
        raise ValueError('Oneahead ffn must be physical layers 0..25')
    if cache_factory is None:
        from transformers import DynamicCache
        cache_factory = lambda: DynamicCache(config=model.config)
    cache = cache_factory()
    if _cache_length(cache, 0) != 0 or _cache_length(cache, 1) != 0:
        raise ValueError('Every request needs a fresh empty native cache')
    layer0, layer1 = decoder.layers[0], decoder.layers[1]
    captured = {}
    decode_active = False
    handles = []

    def hook_output(name):
        def hook(_module, _args, output):
            if decode_active:
                if name in captured:
                    raise RuntimeError('Native branch ran twice: ' + name)
                value = _native_tensor(output).detach()
                if tuple(value.shape) != (1, 1, HIDDEN) or value.dtype != torch.bfloat16:
                    raise ValueError('Native decode branch shape/dtype differs: ' + name)
                captured[name] = value.reshape(HIDDEN).to('cpu', copy=True)
        return hook

    def hook_norm(name, stop=False):
        def hook(_module, args, kwargs):
            if decode_active:
                if name in captured:
                    raise RuntimeError('Native norm ran twice: ' + name)
                value = hidden_input(args, kwargs).detach()
                if tuple(value.shape) != (1, 1, HIDDEN) or value.dtype != torch.bfloat16:
                    raise ValueError('Native residual shape/dtype differs: ' + name)
                captured[name] = value.reshape(HIDDEN).to('cpu', copy=True)
            if stop:
                raise _StopAfterLayer1Attention()
        return hook

    names = ('embedding', 'attention_a0', 'dense_m0', 'residual_z0', 'attention_a1', 'residual_z1')
    values = {name: [] for name in names}
    try:
        handles.append(decoder.embed_tokens.register_forward_hook(hook_output('embedding')))
        handles.append(layer0.self_attn.register_forward_hook(hook_output('attention_a0')))
        handles.append(layer0.mlp.register_forward_hook(hook_output('dense_m0')))
        handles.append(layer0.post_attention_layernorm.register_forward_pre_hook(hook_norm('residual_z0'), with_kwargs=True))
        handles.append(layer1.self_attn.register_forward_hook(hook_output('attention_a1')))
        handles.append(layer1.post_attention_layernorm.register_forward_pre_hook(hook_norm('residual_z1', stop=True), with_kwargs=True))
        device = input_device(model)
        with torch.inference_mode():
            for forward, ids in enumerate([prompt] + [[x] for x in tokens]):
                check_lease(lease)
                expected_before = 0 if not forward else len(prompt) + forward - 1
                if any(_cache_length(cache, layer) != expected_before for layer in (0, 1)):
                    raise RuntimeError('Native cache did not reset or advance correctly')
                decode_active = forward > 0
                captured.clear()
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                mask = torch.ones((1, expected_before + len(ids)), dtype=torch.long, device=device)
                try:
                    decoder(input_ids=input_ids, attention_mask=mask, past_key_values=cache,
                            use_cache=True, return_dict=True)
                except _StopAfterLayer1Attention:
                    pass
                else:
                    raise RuntimeError('Native layer1 norm hook was not reached')
                expected_after = expected_before + len(ids)
                if any(_cache_length(cache, layer) != expected_after for layer in (0, 1)):
                    raise RuntimeError('Native attention caches differ from consumed length')
                if not decode_active:
                    continue
                if set(captured) != set(names):
                    raise RuntimeError('Incomplete first-two-layer capture')
                step = forward - 1
                e, a0, m0, z0, a1, z1 = (captured[n] for n in names)
                if not _bits_equal(e + a0, z0) or not _bits_equal((z0 + m0) + a1, z1):
                    raise RuntimeError('Native BF16 residual relation differs')
                if not _bits_equal(a1, trace['a'][step, 0]):
                    raise RuntimeError('Replayed layer1 attention differs from original')
                if source_schema == 'wildchat_validation':
                    if (not _bits_equal(m0, trace['dense_m0'][step]) or
                            not _bits_equal(z1, trace['router_residual'][step, 0])):
                        raise RuntimeError('Validation native dense m0/z1 differs')
                elif source_schema == 'oneahead':
                    if (not _bits_equal(m0, trace['ffn'][step, 0]) or
                            not _bits_equal(z1, trace['source_z1'][step])):
                        raise RuntimeError('Oneahead native dense m0/z1 differs')
                for name in names:
                    values[name].append(captured[name])
    finally:
        for handle in reversed(handles):
            handle.remove()
    n = len(tokens)
    out = {name: torch.stack(v) if v else torch.empty((0, HIDDEN), dtype=torch.bfloat16)
           for name, v in values.items()}
    ka, av, az = _normalized_projected(gate, 1, out['attention_a0'], EXPERTS)
    ke, ev, ez = _normalized_projected(gate, 1, out['embedding'], EXPERTS)
    va = torch.isfinite(out['attention_a1'].float()).all(dim=1).numpy()
    vm = torch.isfinite(out['dense_m0'].float()).all(dim=1).numpy()
    out.update(keys_a1=torch.from_numpy(ka), keys_e1=torch.from_numpy(ke),
               flags_1=torch.from_numpy(row_states(av, az, ev, ez, va, vm)),
               decode_steps=torch.tensor(list(range(n)), dtype=torch.int64),
               input_token_ids=torch.tensor(tokens, dtype=torch.int64))
    if source_schema.startswith('wildchat_'):
        km, _, _ = _normalized_projected(gate, 2, out['dense_m0'], EXPERTS)
        old = trace['keys_m'][:, 0].detach().cpu().numpy()
        if km.dtype != old.dtype or not np.array_equal(km.view(np.uint8), old.view(np.uint8)):
            raise RuntimeError('Original target2 dense m0 key differs bitwise')
    if source_schema != 'wildchat_build':
        # Use the same native [1,1,H] event shape and actual model Gate; do not
        # substitute the CPU prediction Gate or change the true route.
        norm = layer1.post_attention_layernorm
        execution_device = norm.weight.device
        if execution_device.type == 'meta':
            hook = getattr(norm, '_hf_hook', None)
            execution_device = getattr(hook, 'execution_device', None)
            if execution_device is None:
                raise RuntimeError('Offloaded layer1 norm lacks an execution device')
        with torch.inference_mode():
            for step in range(n):
                check_lease(lease)
                z = out['residual_z1'][step].reshape(1, 1, HIDDEN).to(execution_device)
                route = layer1.mlp.gate(norm(z))
                if not isinstance(route, tuple) or len(route) != 3:
                    raise RuntimeError('Native Gate output contract changed')
                logits, weights, indices = route
                if not _bits_equal(indices.reshape(-1), trace['expert_ids'][step, 0].reshape(-1)):
                    raise RuntimeError('Replayed native layer1 Top-6 differs')
                if 'router_logits' in trace and not _bits_equal(
                        logits.reshape(-1), trace['router_logits'][step, 0].reshape(-1)):
                    raise RuntimeError('Replayed native layer1 logits differ')
                if 'expert_weights' in trace and not _bits_equal(
                        weights.reshape(-1), trace['expert_weights'][step, 0].reshape(-1)):
                    raise RuntimeError('Replayed native layer1 weights differ')
    return out


def commit_request(root, request_id, identity, arrays, *, lease, budget, save_tensor):
    """Commit one per-request sidecar atomically; caller provides a real budget guard.

    ``arrays`` is phase-selected by the caller (keys or selected m0); do not
    pass all a0/m0 values for the construction pool. A receipt is published
    last and binds the exact request, numerical data and fixed-run identity.
    """
    if not isinstance(request_id, str) or not request_id or not isinstance(identity, dict):
        raise ValueError('Expected explicit request and fixed-run identity')
    if not callable(budget) or not callable(save_tensor):
        raise ValueError('Explicit budget guard and safetensors writer required')
    root = Path(root).resolve()
    if not root.is_relative_to(Path('/opt/moe/data/results/deepseek_coarse1000_layer1_v1').resolve()):
        raise ValueError('Sidecar path outside this study')
    check_lease(lease)
    stem = hashlib.sha256(request_id.encode()).hexdigest()[:24]
    destination, receipt = root / (stem + '.safetensors'), root / (stem + '.json')
    identity_hash = digest(identity)
    if receipt.exists():
        existing = read_json(receipt)
        if (existing.get('request_id') != request_id or existing.get('identity') != identity_hash
                or not destination.is_file() or destination.is_symlink()
                or sha_file(destination) != existing.get('sha256')):
            raise ValueError('Previously committed sidecar identity differs')
        return existing
    if destination.exists():
        raise FileExistsError('Unsealed sidecar requires inspection')
    size = sum(v.numel() * v.element_size() for v in arrays.values())
    budget(size + (64 << 10))
    root.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=root, prefix='.' + stem, suffix='.partial', delete=False)
    temporary = Path(handle.name)
    handle.close()
    try:
        save_tensor(arrays, str(temporary))
        with temporary.open('rb') as f:
            os.fsync(f.fileno())
        check_lease(lease)
        budget(64 << 10)
        os.link(temporary, destination)
        metadata = {'passed': True, 'request_id': request_id, 'identity': identity_hash,
                    'path': str(destination), 'sha256': sha_file(destination),
                    'bytes': destination.stat().st_size, 'fields': sorted(arrays)}
        atomic_json(receipt, metadata)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)
