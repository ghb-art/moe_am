"""Explicit adapters for source-pinned native packed-expert implementations.

Importing this package does not import Torch, load weights or initialize CUDA.
Implemented capability does not imply a real-GPU validation receipt exists.
"""
from .packed_native import DeepseekV2Adapter, Qwen3MoeAdapter, MixtralAdapter


def default_adapters():
    return (('deepseek_v2', DeepseekV2Adapter()),
            ('qwen3_moe', Qwen3MoeAdapter()),
            ('mixtral', MixtralAdapter()))


def register_defaults(registry):
    for name, adapter in default_adapters():
        registry.register(name, adapter)
    return registry


def builtin_registry():
    from ..architecture_registry import AdapterRegistry
    return register_defaults(AdapterRegistry())


__all__ = ('DeepseekV2Adapter', 'Qwen3MoeAdapter', 'MixtralAdapter',
           'default_adapters', 'register_defaults', 'builtin_registry')
