"""Experimental inline observer for the pinned DeepSeek V2 eager decoder.

Supported ONLY on the source-hash/revision/runtime verified by audit_model_v2.
The original module files and model classes are untouched: per-instance forward
methods are installed for the lifetime of the context and always restored.
No causal candidate, actor, queue, routing or source tensor policy is changed.
"""
from __future__ import annotations

import types

from .local_single_cpu_packet import CpuPacketCloneObserver
from .local_single_no_clone_v2 import audit_model_v2, check_dispatch_unchanged
from .five_core_prepare import REVISION
from .local_single_no_clone import _global_hooks, _hook_snapshot


def _decoder_forward(block, observer, layer, hidden_states, attention_mask=None,
                     position_ids=None, past_key_values=None, use_cache=False,
                     position_embeddings=None, **kwargs):
    # Exact operation sequence of the reviewed Transformers 5.14.1 implementation.
    residual = hidden_states
    hidden_states = block.input_layernorm(hidden_states)
    hidden_states, _ = block.self_attn(
        hidden_states=hidden_states, attention_mask=attention_mask,
        position_ids=position_ids, past_key_values=past_key_values,
        use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
    if layer >= 1:
        observer._branch('a', layer)(block.self_attn, (), hidden_states)
    hidden_states = residual + hidden_states
    residual = hidden_states
    if layer + 1 in observer.targets:
        observer._norm(layer)(block.post_attention_layernorm, (hidden_states,), {})
    hidden_states = block.post_attention_layernorm(hidden_states)
    hidden_states = block.mlp(hidden_states)
    if layer < 26:
        observer._branch('ffn', layer)(block.mlp, (), hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def _moe_forward(moe, observer, layer, hidden_states):
    # Preserve native gate input and record entry immediately before the call.
    residuals = hidden_states
    orig_shape = hidden_states.shape
    observer._gate_pre(layer)(moe.gate, (hidden_states,))
    _, topk_weights, topk_indices = moe.gate(hidden_states)
    observer._gate(layer)(moe.gate, (hidden_states,), (_, topk_weights, topk_indices))
    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    hidden_states = moe.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
    hidden_states = hidden_states + moe.shared_experts(residuals)
    return hidden_states


class InlinePacketObserver(CpuPacketCloneObserver):
    """Pinned eager decoder only; two model hooks, inline decoder observation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._patched = []
        self._proof = None
        self._expected_cache_length = 0
        self.cache_checks = 0
        self._allowed_hooks = None
        self._precision = None

    def _install(self, obj, fn):
        if 'forward' in vars(obj):
            raise RuntimeError('Instance forward override is unsupported')
        bound = types.MethodType(fn, obj)
        obj.forward = bound
        self._patched.append((obj, bound))

    def __enter__(self):
        if getattr(self.model, '_inline_observer_poisoned', False):
            raise RuntimeError('Model previously contaminated; do not reuse it')
        if not self.torch.is_inference_mode_enabled():
            raise RuntimeError('Inline observer requires inference mode')
        self.source_receipt, proof = audit_model_v2(
            self.model, self.spec, self.modules, revision=REVISION, torch=self.torch)
        # Methods patched below are checked separately at every model invocation.
        patched_objects = {id(self.modules[i][0]) for i in range(27)} | {
            id(self.modules[i][2]) for i in range(2, 27)}
        self._proof = dict(proof)
        self._proof['tracked'] = [row for row in proof['tracked'] if id(row[0]) not in patched_objects]
        try:
            for layer in range(27):
                block = self.modules[layer][0]
                def decoder(bound, *args, _layer=layer, **kwargs):
                    return _decoder_forward(bound, self, _layer, *args, **kwargs)
                self._install(block, decoder)
                if layer >= 2:
                    moe = self.modules[layer][2]
                    def moe_forward(bound, hidden_states, _layer=layer):
                        return _moe_forward(bound, self, _layer, hidden_states)
                    self._install(moe, moe_forward)
            self.handles.append(self.model.register_forward_pre_hook(self._pre, with_kwargs=True))
            self.handles.append(self.model.register_forward_hook(self._post, with_kwargs=True))
            self._precision = self._precision_snapshot()
            self.authorize_hooks(self.handles)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _precision_snapshot(self):
        matmul = self.torch.backends.cuda.matmul
        return (matmul.allow_tf32, matmul.allow_bf16_reduced_precision_reduction,
                self.torch.backends.cudnn.allow_tf32, self.torch.get_float32_matmul_precision())

    def authorize_hooks(self, handles):
        # Only explicitly owned audit handles can be added. No implicit trust of
        # all hooks present at first call; all model hooks must be accounted for.
        permitted = {h.id for h in handles}
        snapshot = _hook_snapshot(self.model)
        if {key[2] for key in snapshot} != permitted or _global_hooks(self.torch):
            raise RuntimeError('Unapproved model or global hooks')
        self._allowed_hooks = snapshot

    def _check_environment(self):
        try:
            if (_global_hooks(self.torch) or _hook_snapshot(self.model) != self._allowed_hooks
                    or not self.torch.is_inference_mode_enabled()
                    or any(obj.training for obj in self.model.modules())
                    or self._precision_snapshot() != self._precision):
                raise RuntimeError('Hooks, eval/inference mode or precision settings changed')
            check_dispatch_unchanged(self.model, self._proof)
            if any(vars(obj).get('forward') is not bound for obj, bound in self._patched):
                raise RuntimeError('Inline decoder method changed while observer is active')
        except BaseException:
            self.model._inline_observer_poisoned = True
            raise

    def _pre(self, module, args, kwargs):
        self._check_environment()
        ids = kwargs.get('input_ids', args[0] if args else None)
        result = super()._pre(module, args, kwargs)
        self._expected_cache_length += int(ids.shape[1])
        return result

    def _post(self, module, args, kwargs, output):
        self._check_environment()
        cache = getattr(output, 'past_key_values', None)
        if cache is None or not callable(getattr(cache, 'get_seq_length', None)):
            raise RuntimeError('Reviewed native cache is missing')
        if int(cache.get_seq_length()) != self._expected_cache_length:
            raise RuntimeError('Native decode cache length did not advance correctly')
        self.cache_checks += 1
        return super()._post(module, args, kwargs, output)

    def __exit__(self, *unused):
        try:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
        finally:
            contaminated = False
            for obj, bound in reversed(self._patched):
                if vars(obj).get('forward') is bound:
                    del obj.forward
                else:
                    contaminated = True
            self._patched.clear()
            self._proof = None
            self._allowed_hooks = None
            if contaminated:
                self.model._inline_observer_poisoned = True
                raise RuntimeError('Foreign forward override detected; model must not be reused')
