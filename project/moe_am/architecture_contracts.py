"""Immutable, tensor-free contracts for explicitly supported MoE backends.

These describe an inspected implementation, not a promise of native numerical
equivalence. Validation receipts are separate from implemented capabilities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re


def _integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + ' must be an integer >= ' + str(minimum))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' must be a nonempty string')


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError(name + ' must be a lowercase SHA256')


@dataclass(frozen=True)
class ModelIdentity:
    model_type: str
    revision: str
    config_sha256: str
    implementation_class: str
    implementation_sha256: str

    def __post_init__(self):
        for name in ('model_type', 'revision', 'implementation_class'):
            _text(getattr(self, name), name)
        for name in ('config_sha256', 'implementation_sha256'):
            _sha(getattr(self, name), name)


@dataclass(frozen=True)
class TensorPart:
    role: str
    shape: tuple[int, ...]
    dtype: str
    layout: str = 'contiguous'

    def __post_init__(self):
        _text(self.role, 'tensor role')
        if not isinstance(self.shape, tuple) or not self.shape:
            raise ValueError('Tensor shape must be a nonempty immutable tuple')
        for dimension in self.shape:
            _integer(dimension, 'tensor dimension', minimum=1)
        if self.dtype not in ('bfloat16', 'float16', 'float32', 'float64'):
            raise ValueError('Unsupported original floating-point weight dtype')
        if self.layout != 'contiguous':
            raise ValueError('Only canonical contiguous expert slots are implemented')

    @property
    def payload_bytes(self):
        size = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'float64': 8}[self.dtype]
        return math.prod(self.shape) * size


@dataclass(frozen=True)
class ExpertLayout:
    parts: tuple[TensorPart, ...]
    execution_abi: str

    def __post_init__(self):
        if (not isinstance(self.parts, tuple) or not self.parts
                or any(not isinstance(part, TensorPart) for part in self.parts)
                or len({part.role for part in self.parts}) != len(self.parts)):
            raise ValueError('Expert layout requires ordered, uniquely named tensor parts')
        _text(self.execution_abi, 'execution ABI')

    @property
    def payload_bytes(self):
        return sum(part.payload_bytes for part in self.parts)

    @property
    def pool_key(self):
        data = json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Capabilities:
    lru: bool = False
    async_prefetch: bool = False
    local_prediction: bool = False
    gamma_only: bool = False
    validation_receipts: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ('lru', 'async_prefetch', 'local_prediction', 'gamma_only'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('Capability flags must be explicit booleans')
        for name in ('validation_receipts', 'limitations'):
            values = getattr(self, name)
            if not isinstance(values, tuple) or any(not isinstance(x, str) or not x for x in values):
                raise ValueError(name + ' must be an immutable tuple of nonempty strings')
        if self.gamma_only and not self.local_prediction:
            raise ValueError('gamma-only requires a supported prediction adapter')


@dataclass(frozen=True)
class LayerSpec:
    layer_id: int
    attention_kind: str
    ffn_kind: str
    block_path: str
    attention_path: str
    ffn_path: str
    num_experts: int = 0
    top_k: int = 0
    gate_path: str | None = None
    norm_path: str | None = None
    experts_path: str | None = None
    expert_layout: ExpertLayout | None = None
    max_live_experts: int = 0
    shared_path: str | None = None
    residual_topology: str = 'sequential_pre_norm'

    def __post_init__(self):
        _integer(self.layer_id, 'physical layer')
        for name in ('attention_kind', 'block_path', 'attention_path', 'ffn_path', 'residual_topology'):
            _text(getattr(self, name), name)
        if self.ffn_kind not in ('moe', 'dense', 'other'):
            raise ValueError('Unknown FFN kind')
        for name in ('num_experts', 'top_k', 'max_live_experts'):
            _integer(getattr(self, name), name)
        if self.ffn_kind == 'moe':
            if not 1 <= self.top_k <= self.max_live_experts <= self.num_experts:
                raise ValueError('MoE needs Top-K <= maximum protected demand <= expert count')
            if not isinstance(self.expert_layout, ExpertLayout):
                raise ValueError('Every MoE layer needs a validated expert layout')
            for name in ('gate_path', 'norm_path', 'experts_path'):
                _text(getattr(self, name), name)
        elif (self.num_experts or self.top_k or self.max_live_experts
              or self.expert_layout is not None or self.experts_path is not None
              or self.gate_path is not None):
            raise ValueError('Dense/other FFN must not expose routed experts')
        if self.shared_path is not None:
            _text(self.shared_path, 'shared path')
        if self.norm_path is not None:
            _text(self.norm_path, 'normalization path')


@dataclass(frozen=True)
class ArchitectureDescriptor:
    identity: ModelIdentity
    backbone_path: str
    embedding_path: str
    hidden_size: int
    layers: tuple[LayerSpec, ...]
    capabilities: Capabilities = Capabilities()

    def __post_init__(self):
        if not isinstance(self.identity, ModelIdentity) or not isinstance(self.capabilities, Capabilities):
            raise TypeError('Explicit model identity and capability contracts are required')
        _text(self.backbone_path, 'backbone path')
        _text(self.embedding_path, 'embedding path')
        _integer(self.hidden_size, 'hidden size', minimum=1)
        if (not isinstance(self.layers, tuple) or not self.layers
                or any(not isinstance(layer, LayerSpec) for layer in self.layers)
                or tuple(layer.layer_id for layer in self.layers) != tuple(range(len(self.layers)))):
            raise ValueError('Descriptor must contain every physical layer in original order')
        if not self.moe_layers:
            raise ValueError('Architecture contains no routed MoE layers')

    @property
    def moe_layers(self):
        return tuple(layer for layer in self.layers if layer.ffn_kind == 'moe')

    def layer(self, layer_id):
        _integer(layer_id, 'physical layer')
        if layer_id >= len(self.layers):
            raise KeyError(layer_id)
        return self.layers[layer_id]

    def layout_for(self, layer_id):
        layer = self.layer(layer_id)
        if layer.ffn_kind != 'moe':
            raise KeyError('Physical layer is not routed: ' + str(layer_id))
        return layer.expert_layout

    def validate_key(self, key):
        if (not isinstance(key, tuple) or len(key) != 2
                or any(type(value) is not int for value in key)):
            raise ValueError('Expert identity must be (physical layer, expert ID)')
        layer = self.layer(key[0])
        if layer.ffn_kind != 'moe' or not 0 <= key[1] < layer.num_experts:
            raise ValueError('Expert does not exist in this architecture')
        return key

    def as_dict(self):
        return asdict(self)
