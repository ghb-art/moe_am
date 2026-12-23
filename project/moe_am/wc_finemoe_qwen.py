"""Qwen text-only serving with the release's hybrid attention and decoder graphs."""

from accelerate import init_empty_weights
import torch
from transformers import Qwen3_5MoeForCausalLM
from paper80_v2.resident import _derive

from finemoe.models.attention_qwen import (
    GraphPositionBuffers, GraphedQwenDecoderLayer, GraphedQwenDeltaNet, GraphedQwenSdpaAttention,
)
from . import wc_finemoe_assets as assets


def load_checkpoint(root, guard):
    """Keep the same staged placement and verify the author's HF release before loading."""
    from .qwen36_grouped_runtime import load_model

    loader = _derive(load_model,
                     (("transformers.__version__ != '5.14.1'", "transformers.__version__ != '5.17.0'"),),
                     MODEL_SOURCE=assets.MODEL_SHA)
    return loader(root, guard)


def text_model(source):
    """Reuse the mmap-backed text tensors and LM head without copying the checkpoint."""
    text = source.model.language_model
    cfg = text.config
    if cfg.model_type != 'qwen3_5_moe_text' or cfg.hidden_act != 'silu':
        raise ValueError('Expected a Qwen3.5-MoE text backbone with SiLU experts')
    # Build only the HF wrapper, just as in finemoe/entrypoints/big_modeling.py.
    with init_empty_weights(include_buffers=True):
        model = Qwen3_5MoeForCausalLM._from_config(
            cfg, dtype=torch.bfloat16, attn_implementation='sdpa', experts_implementation='eager')
    if type(model.model) is not type(text) or set(model._modules) != {'model', 'lm_head'}:
        raise ValueError('The Qwen checkpoint is incompatible with the FineMoE text wrapper')
    model.model, model.lm_head = text, source.lm_head
    model.generation_config = source.generation_config
    model.set_attn_implementation('sdpa')
    return model.eval()


def attach_graph_layers(engine):
    layers = engine.model.model.layers
    for index, layer in enumerate(layers):
        if layer.block_type == 'linear_attention':
            layer.linear_attn = GraphedQwenDeltaNet(layer.linear_attn, engine)
        elif layer.block_type == 'full_attention' and layer.self_attn.config._attn_implementation == 'sdpa':
            layer.self_attn = GraphedQwenSdpaAttention(layer.self_attn, engine)
        else:
            raise ValueError('Unexpected Qwen hybrid attention configuration')
        layers[index] = GraphedQwenDecoderLayer(layer, engine)
    config = engine.model.config
    width = int(config.head_dim * config.rope_parameters.get('partial_rotary_factor', 1.0))
    engine.graph_positions = GraphPositionBuffers(engine.cache.storage, width)
    engine.contexts[engine.device].graph_positions = engine.graph_positions
