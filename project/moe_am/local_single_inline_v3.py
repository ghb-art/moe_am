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
        self._output_settings = None
        self._cache_identity = None
        self._callback_codes = None
        self._model_output_kwargs = None
        self._inline_impls = None

    def _install(self, obj, fn):
        if 'forward' in vars(obj):
            raise RuntimeError('Instance forward override is unsupported')
        bound = types.MethodType(fn, obj)
        native = getattr(type(obj), 'forward', None)
        native_code = getattr(native, '__code__', None)
        wrapper_code = fn.__code__
        obj.forward = bound
        self._patched.append((obj, bound, native, native_code, fn, wrapper_code))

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
            self._output_settings = self._output_snapshot()
            self._check_output_flags()
            self._inline_impls = (_decoder_forward, _decoder_forward.__code__, _moe_forward, _moe_forward.__code__)
            self.authorize_hooks(self.handles)
            return self
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def _precision_snapshot(self):
        matmul = self.torch.backends.cuda.matmul
        return (matmul.allow_tf32, matmul.allow_bf16_reduced_precision_reduction,
                self.torch.backends.cudnn.allow_tf32, self.torch.get_float32_matmul_precision())

    def _output_snapshot(self):
        return tuple((getattr(cfg, name, None) if cfg is not None else None)
                     for cfg in (self.model.config, getattr(self.model, 'generation_config', None))
                     for name in ('output_attentions','output_hidden_states','output_router_logits','output_scores','output_logits','return_dict_in_generate','use_cache','return_dict'))

    def _check_output_flags(self):
        for cfg in (self.model.config, getattr(self.model, 'generation_config', None)):
            if cfg is None: continue
            for name in ('output_attentions','output_hidden_states','output_router_logits','output_scores','output_logits'):
                if getattr(cfg, name, None) not in (None, False):
                    raise RuntimeError('Unsupported enabled output configuration: '+name)

    def _check_inline_impls(self):
        decoder, decoder_code, moe, moe_code = self._inline_impls
        if (_decoder_forward is not decoder or decoder.__code__ is not decoder_code
                or _moe_forward is not moe or moe.__code__ is not moe_code):
            raise RuntimeError('Inline implementation or its code changed')

    def authorize_hooks(self, handles, *, diagnostic_owner=None):
        # Only explicitly owned audit handles can be added. No implicit trust of
        # all hooks present at first call; all model hooks must be accounted for.
        permitted = {h.id for h in handles}
        if diagnostic_owner is not None:
            from .local_single_inline_v3_probe import NativeAuditProbe
            if type(diagnostic_owner) is not NativeAuditProbe or diagnostic_owner.model is not self.model:
                raise RuntimeError('Untrusted diagnostic observer')
            diagnostic_owner.validate_hook_bindings()
        for module in self.model.modules():
            for kind in ('_forward_pre_hooks','_forward_hooks','_backward_hooks','_backward_pre_hooks'):
                for key, callback in getattr(module,kind,{}).items():
                    if key not in permitted or not self._trusted_callback(callback, diagnostic_owner):
                        raise RuntimeError('Untrusted hook callback')
        snapshot = _hook_snapshot(self.model)
        if {key[2] for key in snapshot} != permitted or _global_hooks(self.torch):
            raise RuntimeError('Unapproved model or global hooks')
        self._allowed_hooks = snapshot
        self._callback_codes = self._hook_code_snapshot()

    def _hook_code_snapshot(self):
        result={}
        for module in self.model.modules():
            for kind in ('_forward_pre_hooks','_forward_hooks','_backward_hooks','_backward_pre_hooks'):
                for key, callback in getattr(module,kind,{}).items():
                    fn=getattr(callback,'__func__',callback)
                    result[(id(module),kind,key)] = (id(callback),id(getattr(fn,'__code__',None)))
        return result

    def _trusted_callback(self, callback, diagnostic_owner):
        if getattr(callback, '__self__', None) is self:
            return getattr(callback, '__func__', None) in (type(self)._pre, type(self)._post)
        if diagnostic_owner is None:
            return False
        if getattr(callback, '__self__', None) is diagnostic_owner:
            fn = getattr(callback, '__func__', None)
            return fn in (type(diagnostic_owner).pre, type(diagnostic_owner).post,
                          type(diagnostic_owner)._cache_hook)
        code = getattr(callback, '__code__', None)
        closure = getattr(callback, '__closure__', None) or ()
        if code is None or not any(cell.cell_contents is diagnostic_owner for cell in closure):
            return False
        from . import five_core_live, local_single_inline_v3_probe
        import types as builtin_types
        allowed_methods = (five_core_live.SerialMethodObserver.attention, five_core_live.SerialMethodObserver.moe,
                           five_core_live.SerialMethodObserver.norm_pre, five_core_live.SerialMethodObserver.norm_post,
                           five_core_live.SerialMethodObserver.gate, local_single_inline_v3_probe.NativeAuditProbe._norm_marker,
                           local_single_inline_v3_probe.NativeAuditProbe._gate_pre_marker,
                           local_single_inline_v3_probe.NativeAuditProbe._gate_post_marker)
        allowed_codes = {const for method in allowed_methods for const in method.__code__.co_consts
                         if isinstance(const,builtin_types.CodeType)}
        return code in allowed_codes

    def _check_environment(self):
        try:
            self._check_inline_impls()
            if (_global_hooks(self.torch) or _hook_snapshot(self.model) != self._allowed_hooks
                    or self._hook_code_snapshot() != self._callback_codes
                    or not self.torch.is_inference_mode_enabled()
                    or any(obj.training for obj in self.model.modules())
                    or self._precision_snapshot() != self._precision
                    or self._output_snapshot() != self._output_settings):
                raise RuntimeError('Hooks, eval/inference mode or precision settings changed')
            check_dispatch_unchanged(self.model, self._proof)
            if any(vars(obj).get('forward') is not bound or getattr(type(obj), 'forward', None) is not native
                   or getattr(native, '__code__', None) is not native_code
                   or bound.__func__ is not fn or fn.__code__ is not wrapper_code
                   for obj, bound, native, native_code, fn, wrapper_code in self._patched):
                raise RuntimeError('Inline decoder method changed while observer is active')
        except BaseException:
            self.model._inline_observer_poisoned = True
            raise

    def _validate_cache_input(self, kwargs):
        for name in ('output_attentions','output_hidden_states','output_router_logits','output_scores','output_logits'):
            if kwargs.get(name) not in (None,False):
                raise RuntimeError('Unsupported output or cache settings')
        if kwargs.get('use_cache') is False:
            raise RuntimeError('Unsupported output or cache settings')
        names=('output_attentions','output_hidden_states','output_router_logits','output_scores','output_logits','return_dict','use_cache')
        setting=tuple(kwargs.get(name) for name in names)
        if self.calls == 0:
            self._model_output_kwargs=setting
        elif setting != self._model_output_kwargs:
            raise RuntimeError('Model output settings changed during generation')
        incoming = kwargs.get('past_key_values')
        if self.calls == 0:
            if incoming is not None and (not callable(getattr(incoming, 'get_seq_length', None)) or int(incoming.get_seq_length()) != 0):
                raise RuntimeError('Prefill must begin with an empty native cache')
        elif incoming is None or id(incoming) != self._cache_identity:
            raise RuntimeError('Decode must retain the same request cache object')

    def _pre(self, module, args, kwargs):
        try:
            self._check_environment()
            self._validate_cache_input(kwargs)
            ids = kwargs.get('input_ids', args[0] if args else None)
            result = super()._pre(module, args, kwargs)
            self._expected_cache_length += int(ids.shape[1])
            return result
        except BaseException:
            self.model._inline_observer_poisoned = True
            raise

    def _post(self, module, args, kwargs, output):
        try:
            self._check_environment()
            cache = getattr(output, 'past_key_values', None)
            if cache is None or not callable(getattr(cache, 'get_seq_length', None)):
                raise RuntimeError('Reviewed native cache is missing')
            if self._cache_identity is None:
                self._cache_identity = id(cache)
            elif id(cache) != self._cache_identity:
                raise RuntimeError('Native cache object unexpectedly replaced')
            if int(cache.get_seq_length()) != self._expected_cache_length:
                raise RuntimeError('Native decode cache length did not advance correctly')
            self.cache_checks += 1
            return super()._post(module, args, kwargs, output)
        except BaseException:
            self.model._inline_observer_poisoned = True
            raise

    def __exit__(self, exc_type, exc, traceback):
        errors=[]
        for handle in self.handles:
            try:handle.remove()
            except BaseException as err:errors.append(err)
        self.handles.clear()
        if getattr(self, '_inline_impls', None) is not None:
            try:self._check_inline_impls()
            except BaseException as err:errors.append(err)
        for obj, bound, native, native_code, fn, wrapper_code in reversed(self._patched):
            try:
                if (getattr(type(obj), 'forward', None) is not native
                        or getattr(native, '__code__', None) is not native_code
                        or bound.__func__ is not fn or fn.__code__ is not wrapper_code):
                    errors.append(RuntimeError('Original class or inline wrapper changed'))
                if vars(obj).get('forward') is bound:
                    del obj.forward
                else:
                    errors.append(RuntimeError('Foreign instance forward override'))
            except BaseException as err:errors.append(err)
        self._patched.clear()
        self._proof = self._allowed_hooks = self._callback_codes = None
        if exc is not None or errors:
            self.model._inline_observer_poisoned = True
        if exc is not None:
            if errors and hasattr(exc, 'add_note'):
                exc.add_note('Inline cleanup detected contamination or errors; discard model: '
                             + '; '.join(type(e).__name__+': '+str(e) for e in errors))
            return False  # Includes BusinessBusy: preserve the exact original exception.
        if errors:
            raise RuntimeError('Observer cleanup failed or model contaminated; model must not be reused') from errors[0]
        return False
