"""Known native architectures sharing the audited packed expert compute ABI.

Each profile pins the actual Python implementation SHA, class names and paths.
The original Gate, shared expert, attention, norms and cache remain native.
This is an execution adapter, not a loader or authority to bypass GPU guards.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
import threading
import types
import weakref

from ..architecture_contracts import (ArchitectureDescriptor, Capabilities,
    ExpertLayout, LayerSpec, ModelIdentity, TensorPart)
from ..deepseek_segmented_cache_adapter import grouped_cached_experts_forward


@dataclass(frozen=True)
class NativeProfile:
    model_type: str
    prefix: str
    model_class: str
    block_class: str
    attention_class: str
    dense_class: str | None
    moe_class: str
    gate_class: str
    experts_class: str
    norm_class: str
    source_sha256: str
    expert_config_name: str
    attention_kind: str = 'full_attention'
    shared: bool = False

    def qualified(self, name):
        return 'transformers.models.' + self.prefix + '.modeling_' + self.prefix + '.' + name


DEEPSEEK = NativeProfile('deepseek_v2', 'deepseek_v2', 'DeepseekV2ForCausalLM',
    'DeepseekV2DecoderLayer', 'DeepseekV2Attention', 'DeepseekV2MLP',
    'DeepseekV2Moe', 'DeepseekV2TopkRouter', 'DeepseekV2Experts', 'DeepseekV2RMSNorm',
    '6d0689ec7fe1953718825f6911ae781b107606eb4da46e72d027f43738e3431f',
    'num_experts', 'full_attention_mla', True)
QWEN3 = NativeProfile('qwen3_moe', 'qwen3_moe', 'Qwen3MoeForCausalLM',
    'Qwen3MoeDecoderLayer', 'Qwen3MoeAttention', 'Qwen3MoeMLP',
    'Qwen3MoeSparseMoeBlock', 'Qwen3MoeTopKRouter', 'Qwen3MoeExperts', 'Qwen3MoeRMSNorm',
    'f07ab1b3a17e27612006a447812b83667af7ab3d527afe3ebbdf89dc5dac8a90', 'num_experts')
MIXTRAL = NativeProfile('mixtral', 'mixtral', 'MixtralForCausalLM',
    'MixtralDecoderLayer', 'MixtralAttention', None,
    'MixtralSparseMoeBlock', 'MixtralTopKRouter', 'MixtralExperts', 'MixtralRMSNorm',
    '0aa20998f1662e89ee0eba00b99369469c5209681aafb8f638bbd3d9a174ee8d', 'num_local_experts')


def _qualified(value):
    return type(value).__module__ + '.' + type(value).__qualname__


def _source_sha(value):
    path = inspect.getsourcefile(type(value))
    if path is None or not Path(path).is_file():
        raise ValueError('Native implementation source is unavailable')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_sha256(config):
    values = config.to_dict() if callable(getattr(config, 'to_dict', None)) else vars(config)
    # Runtime commit identity is carried separately; do not erase actual model
    # structural fields to make two configurations appear identical.
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError('Native ' + label + ' must be a positive integer')
    return value


def _native_type(value, profile, name):
    if _qualified(value) != profile.qualified(name) or _source_sha(value) != profile.source_sha256:
        raise ValueError('Unsupported native class or implementation source: ' + name)
    if 'forward' in vars(value) or getattr(value, '_hf_hook', None) is not None:
        raise ValueError('Native module already has an execution override: ' + name)


def _layout(experts, hidden_size, *, require_cpu=False):
    parts = []
    for role in ('gate_up_proj', 'down_proj'):
        value = getattr(experts, role, None)
        if (value is None or len(value.shape) != 3 or not value.is_contiguous()
                or value.device.type not in ('cpu', 'meta') or value.shape[0] != experts.num_experts
                or (require_cpu and value.device.type != 'cpu')):
            raise ValueError('Expert master must be original contiguous CPU weights (meta allowed for inspection only)')
        dtype = str(value.dtype).removeprefix('torch.')
        if dtype not in ('bfloat16', 'float16'):
            raise ValueError('Only original BF16/FP16 expert weights are supported')
        parts.append(TensorPart(role, tuple(value.shape[1:]), dtype))
    gate, down = parts
    if (gate.dtype != down.dtype or gate.shape[1] != hidden_size
            or down.shape[0] != hidden_size or gate.shape[0] != 2 * down.shape[1]):
        raise ValueError('Packed gate/up and down matrix geometry differs')
    activation = getattr(experts, 'act_fn', None)
    if not callable(activation):
        raise ValueError('Native expert activation must be callable')
    return ExpertLayout(tuple(parts), 'native-packed-gate-up-down-v1:' + _qualified(activation))


class PackedNativeAdapter:
    profile: NativeProfile

    def __init__(self, *, revision=None):
        self.revision = revision

    def identity(self, model, *, revision=None):
        config = model.config
        revision = revision or self.revision or getattr(config, '_commit_hash', None)
        if not isinstance(revision, str) or not revision:
            raise ValueError('An audited model revision must be supplied explicitly')
        return ModelIdentity(str(config.model_type), revision, config_sha256(config),
                             _qualified(model), _source_sha(model))

    def probe(self, model, identity):
        if not isinstance(identity, ModelIdentity):
            return False
        profile = self.profile
        if (identity.model_type != profile.model_type
                or identity.implementation_class != profile.qualified(profile.model_class)
                or identity.implementation_sha256 != profile.source_sha256):
            return False
        try:
            actual = self.identity(model, revision=identity.revision)
        except (AttributeError, TypeError, ValueError, OSError):
            return False
        committed = getattr(model.config, '_commit_hash', None)
        return actual == identity and (not committed or committed == identity.revision)

    def describe(self, model, *, identity=None):
        identity = identity or self.identity(model)
        if not self.probe(model, identity):
            raise ValueError('Model does not match this source-pinned architecture adapter')
        profile, config = self.profile, model.config
        if getattr(model, 'training', True):
            raise ValueError('Expert-cache integration requires eval mode')
        if getattr(config, '_experts_implementation', None) not in (None, 'eager'):
            raise ValueError('Only the original eager packed expert implementation is supported')
        backbone = model.model
        layers = tuple(backbone.layers)
        hidden = _positive(config.hidden_size, 'hidden size')
        embedding = model.get_submodule('model.embed_tokens')
        if (not hasattr(embedding, 'weight') or len(embedding.weight.shape) != 2
                or embedding.weight.shape[1] != hidden):
            raise ValueError('Text embedding geometry does not match the decoder')
        if len(layers) != _positive(config.num_hidden_layers, 'layer count'):
            raise ValueError('Native decoder depth and configuration differ')
        result = []
        for number, block in enumerate(layers):
            _native_type(block, profile, profile.block_class)
            _native_type(block.self_attn, profile, profile.attention_class)
            _native_type(block.input_layernorm, profile, profile.norm_class)
            _native_type(block.post_attention_layernorm, profile, profile.norm_class)
            path = 'model.layers.' + str(number)
            common = dict(layer_id=number, attention_kind=profile.attention_kind,
                block_path=path, attention_path=path+'.self_attn', ffn_path=path+'.mlp',
                norm_path=path+'.post_attention_layernorm')
            mlp = block.mlp
            if _qualified(mlp) == profile.qualified(profile.moe_class):
                _native_type(mlp, profile, profile.moe_class)
                _native_type(mlp.gate, profile, profile.gate_class)
                _native_type(mlp.experts, profile, profile.experts_class)
                experts = _positive(mlp.experts.num_experts, 'expert count')
                top_k = _positive(mlp.gate.top_k, 'Top-K')
                if (mlp.gate.num_experts != experts or experts != getattr(config, profile.expert_config_name)
                        or top_k != config.num_experts_per_tok or top_k > experts):
                    raise ValueError('Native router and expert geometry differ from configuration')
                if tuple(mlp.gate.weight.shape) != (experts, hidden):
                    raise ValueError('Native Gate weight shape differs from expert geometry')
                shared_path = None
                if profile.shared:
                    _native_type(mlp.shared_experts, profile, profile.dense_class)
                    shared_path = path+'.mlp.shared_experts'
                result.append(LayerSpec(ffn_kind='moe', num_experts=experts, top_k=top_k,
                    gate_path=path+'.mlp.gate', experts_path=path+'.mlp.experts',
                    expert_layout=_layout(mlp.experts, hidden), max_live_experts=experts,
                    shared_path=shared_path, **common))
            elif profile.dense_class is not None:
                _native_type(mlp, profile, profile.dense_class)
                result.append(LayerSpec(ffn_kind='dense', **common))
            else:
                raise ValueError('Unexpected non-MoE FFN in a fully routed architecture')
        capabilities = Capabilities(lru=True, limitations=(
            'native dispatch implemented; real-GPU equivalence is not yet validated',
            'requires original eager BF16/FP16 CPU routed weights and single-owner execution',
            'prefill protects the entire actual demand; minimum pool slots use all experts',
            'local prediction and gamma-only are disabled pending model-specific validation'))
        return ArchitectureDescriptor(identity, 'model', 'model.embed_tokens', hidden,
                                      tuple(result), capabilities)

    def expert_sources(self, model, key, *, descriptor=None):
        descriptor = descriptor or self.describe(model)
        descriptor.validate_key(key)
        if not self.probe(model, descriptor.identity):
            raise ValueError('Expert sources belong to a different model identity')
        layer, expert = key
        module = model.get_submodule(descriptor.layer(layer).experts_path)
        _native_type(module, self.profile, self.profile.experts_class)
        if _layout(module, descriptor.hidden_size, require_cpu=True) != descriptor.layout_for(layer):
            raise ValueError('Expert master layout changed after inspection')
        # Slices/detach share the original storage. No whole-layer or per-expert
        # weight conversion/copy is introduced; consumers must treat as readonly.
        return tuple(getattr(module, name)[expert].detach()
                     for name in ('gate_up_proj', 'down_proj'))

    def source_lookup(self, model, descriptor):
        """Validate once, then supply zero-copy CPU views without source hashing."""
        actual = self.describe(model, identity=descriptor.identity)
        if actual.layers != descriptor.layers or actual.hidden_size != descriptor.hidden_size:
            raise ValueError('Source layout changed after architecture inspection')
        return PackedExpertSources(model, descriptor)

    def install_dispatch(self, model, engine, descriptor):
        return NativeDispatchContext(self, model, engine, descriptor)


class DeepseekV2Adapter(PackedNativeAdapter):
    profile = DEEPSEEK


class Qwen3MoeAdapter(PackedNativeAdapter):
    profile = QWEN3


class MixtralAdapter(PackedNativeAdapter):
    profile = MIXTRAL


class PackedExpertSources:
    """Engine-owned immutable-source view; caller closes only after all copies.

    This retains the original master Parameters, never a second weight tensor.
    Callers must treat returned slices as read-only. No SHA, projection, pinning
    or conversion happens in the per-miss path.
    """
    def __init__(self, model, descriptor):
        self.model, self.descriptor = model, descriptor
        self.parts = {}
        self.closed = False
        for layer in descriptor.moe_layers:
            module = model.get_submodule(layer.experts_path)
            if _layout(module, descriptor.hidden_size, require_cpu=True) != layer.expert_layout:
                raise ValueError('Source lookup requires unchanged original CPU experts')
            self.parts[layer.layer_id] = (module, module.gate_up_proj, module.down_proj)

    def __call__(self, key):
        if self.closed:
            raise RuntimeError('Expert source lookup is closed')
        layer_id, expert = self.descriptor.validate_key(key)
        module, gate_up, down = self.parts[layer_id]
        current = self.model.get_submodule(self.descriptor.layer(layer_id).experts_path)
        if (current is not module or current.gate_up_proj is not gate_up
                or current.down_proj is not down):
            raise RuntimeError('Expert master registration changed after lookup construction')
        return gate_up[expert].detach(), down[expert].detach()

    def close(self):
        if self.closed:
            return
        self.parts.clear()
        self.model = self.descriptor = None
        self.closed = True


def _require_inference():
    import torch
    if not torch.is_inference_mode_enabled():
        raise RuntimeError('Cached expert dispatch requires inference_mode')


def _expert_forward(context_ref, layer, bound, hidden, ids, weights):
    context = context_ref()
    if context is None:
        raise RuntimeError('Expired expert dispatch context')
    context.check(layer, bound)
    _require_inference()
    cache = context.session.cache_for_layer(layer)
    return grouped_cached_experts_forward(bound, layer, hidden, ids, weights, cache)


class NativeDispatchContext:
    """Request-only method replacement; physical slots remain engine-owned."""
    def __init__(self, adapter, model, engine, descriptor):
        self.adapter, self.model, self.engine, self.descriptor = adapter, model, engine, descriptor
        self.owner = threading.get_ident()
        self.session = None
        self.patched = []
        self.entered = False

    def check(self, layer, module):
        if (threading.get_ident() != self.owner or not self.entered
                or self.engine.active_request is not self.session
                or self.engine.descriptor != self.descriptor
                or self.engine.bound_model is not self.model
                or getattr(self.model, '_expert_cache_poisoned', False)):
            raise RuntimeError('Expert dispatch escaped its owner or request generation')
        row = next((row for row in self.patched if row[0] == layer), None)
        if row is None:
            raise RuntimeError('Unknown routed layer')
        _, original, wrapper, mlp, gate, shared, invariants = row
        description = self.descriptor.layer(layer)
        block = self.model.get_submodule(description.block_path)
        if (module is not original or block.mlp is not mlp or mlp.experts is not module
                or mlp.gate is not gate or getattr(mlp, 'shared_experts', None) is not shared
                or vars(module).get('forward') is not wrapper
                or tuple(getattr(type(item), 'forward', None) for item in (mlp, gate, shared, module)) != invariants
                or any('forward' in vars(item) for item in (mlp, gate, shared) if item is not None)):
            raise RuntimeError('Native Gate/shared/expert dispatch integrity changed')

    def __enter__(self):
        if (self.entered or getattr(self.model, '_expert_cache_poisoned', False)
                or '_moe_cache_dispatch_context' in vars(self.model)):
            raise RuntimeError('Native expert dispatch context is already active or poisoned')
        # Equal shapes or even equal revision/config metadata do not authorize
        # reading another model instance's expert master tensors. Bindings are
        # established before requests by the engine assembly owner.
        if (self.engine.descriptor != self.descriptor
                or self.engine.bound_model is not self.model):
            raise RuntimeError('Expert-cache engine is not bound to this model and descriptor')
        actual = self.adapter.describe(self.model, identity=self.descriptor.identity)
        if (actual.layers != self.descriptor.layers or actual.hidden_size != self.descriptor.hidden_size):
            raise RuntimeError('Model structure changed after descriptor creation')
        self.session = self.engine.active_request
        if self.session is None:
            raise RuntimeError('Begin a request before installing expert dispatch')
        seen = set()
        try:
            for layer in self.descriptor.moe_layers:
                mlp = self.model.get_submodule(layer.ffn_path)
                module = self.model.get_submodule(layer.experts_path)
                if _layout(module, self.descriptor.hidden_size, require_cpu=True) != layer.expert_layout:
                    raise RuntimeError('Real execution requires unchanged CPU expert weights')
                if id(module) in seen or 'forward' in vars(module):
                    raise RuntimeError('Aliased or already patched expert modules are unsupported')
                seen.add(id(module))
                gate, shared = mlp.gate, getattr(mlp, 'shared_experts', None)
                invariants = tuple(getattr(type(item), 'forward', None) for item in (mlp, gate, shared, module))
                callback = partial(_expert_forward, weakref.ref(self), layer.layer_id)
                wrapper = types.MethodType(callback, module)
                module.forward = wrapper
                self.patched.append((layer.layer_id, module, wrapper, mlp, gate, shared, invariants))
            self.model._moe_cache_dispatch_context = self
            self.entered = True
            return self
        except BaseException:
            self._restore()
            raise

    def _restore(self):
        for _, module, wrapper, *_ in reversed(self.patched):
            if vars(module).get('forward') is wrapper:
                delattr(module, 'forward')
        if vars(self.model).get('_moe_cache_dispatch_context') is self:
            delattr(self.model, '_moe_cache_dispatch_context')
        self.patched.clear()
        self.entered = False

    def __exit__(self, exc_type, exc, traceback):
        integrity = None
        try:
            for layer, module, *_ in self.patched:
                self.check(layer, module)
        except BaseException as error:
            integrity = error
        failed = exc is not None or integrity is not None or self.session.cache.poisoned
        try:
            if failed:
                self.model._expert_cache_poisoned = True
                self.session.cache.poisoned = True
                self.session.cache.abort()
            else:
                self.session.cache.close()
        except BaseException:
            self.model._expert_cache_poisoned = True
            # Keep wrappers/context references alive while completion is unknown.
            raise
        self._restore()
        self.session = None
        if integrity is not None:
            raise integrity
        return False
