"""Native text-only DeepSeek/Qwen3 branch and router locations."""
from __future__ import annotations

import inspect
from pathlib import Path

from .common import sha_file


def decoder_spec(model, model_key):
    if model_key not in ('deepseek', 'qwen3'):
        raise ValueError('Joint capture supports only DeepSeek and Qwen3')
    backbone = model.model
    config = backbone.config
    layers, modules, sources = [], {}, {}
    for layer, block in enumerate(backbone.layers):
        name = f'model.layers.{layer}'
        mlp = block.mlp
        routed = hasattr(mlp, 'experts')
        row = dict(layer=layer,
                   attention_type='full_attention_mla' if model_key == 'deepseek' else 'full_attention',
                   ffn_type='moe' if routed else 'dense_ffn', block_path=name,
                   a_path=name + '.self_attn', m_path=name + '.mlp' if routed else None,
                   a_class=type(block.self_attn).__name__, ffn_class=type(mlp).__name__)
        if routed:
            if not hasattr(mlp, 'gate') or not hasattr(mlp.gate, 'top_k'):
                raise ValueError('Native routed MLP does not expose its actual Top-K router')
            row.update(gate_path=name + '.mlp.gate', gate_class=type(mlp.gate).__name__,
                       experts_path=name + '.mlp.experts', experts_class=type(mlp.experts).__name__,
                       num_experts=int(mlp.gate.num_experts), top_k=int(mlp.gate.top_k))
        layers.append(row)
        modules[layer] = (block, block.self_attn, mlp, block.post_attention_layernorm)
        for value in (block, block.self_attn, mlp, block.post_attention_layernorm,
                      *([mlp.gate, mlp.experts] if routed else [])):
            source = inspect.getsourcefile(type(value))
            if source and Path(source).is_file():
                sources[source] = sha_file(source)
    if len(layers) != config.num_hidden_layers:
        raise ValueError('Native decoder depth differs from configuration')
    for value in (model, backbone):
        source = inspect.getsourcefile(type(value))
        if source and Path(source).is_file():
            sources[source] = sha_file(source)
    return dict(layers=layers, hidden_size=config.hidden_size, model_key=model_key,
                source_sha256=sources, text_backbone_path='model'), modules
