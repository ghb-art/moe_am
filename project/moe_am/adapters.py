"""Native decoder branch locations; no replacement or modified forwards."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch

from .common import sha_file


def tensor_output(value):
    """Attention may return (output, weights); MoE and linear attention return Tensor."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, tuple) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise TypeError(f'Unsupported native branch output: {type(value).__name__}')


def hidden_input(args, kwargs):
    value = args[0] if args else kwargs.get('hidden_states')
    if not isinstance(value, torch.Tensor):
        raise TypeError('Native layer hidden_states not found')
    return value


def decoder_spec(model, model_key):
    if model_key == 'qwen35':
        if hasattr(model.model, 'language_model'):
            prefix, backbone = 'model.language_model', model.model.language_model
        else:
            prefix, backbone = 'model', model.model
        config = backbone.config
        kinds = list(config.layer_types)
    elif model_key == 'deepseek':
        prefix, backbone = 'model', model.model
        config = backbone.config
        kinds = ['full_attention_mla'] * len(backbone.layers)
    else:
        raise ValueError('This run supports only deepseek and qwen35')
    layers = []
    modules = {}
    for index, block in enumerate(backbone.layers):
        name = f'{prefix}.layers.{index}'
        attention_type = kinds[index]
        attention_name = 'linear_attn' if attention_type == 'linear_attention' else 'self_attn'
        attention = getattr(block, attention_name)
        # Inspect actual native branches, rather than an old configuration's
        # moe_layer_freq field (removed from modern DeepSeek implementations).
        routed = hasattr(block.mlp, 'experts')
        description = dict(layer=index, attention_type=attention_type,
                           ffn_type='moe' if routed else 'dense_ffn',
                           a_path=f'{name}.{attention_name}',
                           m_path=f'{name}.mlp' if routed else None,
                           block_path=name, a_class=type(attention).__name__,
                           ffn_class=type(block.mlp).__name__)
        layers.append(description)
        modules[index] = (block, attention, block.mlp, block.post_attention_layernorm)
    if len(layers) != config.num_hidden_layers:
        raise ValueError('Actual text decoder layer count differs from its configuration')
    sources = {}
    for value in [model, backbone, *[item for group in modules.values() for item in group]]:
        source = inspect.getsourcefile(type(value))
        if source and Path(source).is_file():
            sources[source] = sha_file(source)
    return dict(layers=layers, hidden_size=config.hidden_size, model_key=model_key,
                source_sha256=sources, text_backbone_path=prefix), modules


def reset_request_state(model):
    # Qwen's multimodal wrapper remembers position offsets; pure text requests
    # still require independent wrapper state. KV/recurrent caches are created
    # afresh by each native generate call, never converted to tuple caches.
    for obj in [model, getattr(model, 'model', None)]:
        if obj is not None and hasattr(obj, 'rope_deltas'):
            obj.rope_deltas = None


def input_device(model):
    device = model.get_input_embeddings().weight.device
    if device.type == 'meta':
        hook = getattr(model.get_input_embeddings(), '_hf_hook', None)
        execution = getattr(hook, 'execution_device', None)
        if execution is None:
            raise RuntimeError('Embedding is meta without an offload execution device')
        device = torch.device(execution)
    return device
