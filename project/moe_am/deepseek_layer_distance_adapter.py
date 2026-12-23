"""Strict real-Gate/native-math adapter for layer-distance expert slots.

The controller authorizes exactly one explicit prefill followed by zero or
more explicit single-token decode forwards. Every real MoE attention and Gate
must be seen in physical order; E0 is set after the current attention output
and before its native Gate. The adapter uses only the real Gate selections and
weights, then delegates the arithmetic to the frozen eager implementation.
Import is inert and does not initialize a model, CUDA, or a service.
"""
from __future__ import annotations
from .expert_cache_layer_distance import LayerDistanceExpertSlotCache
from .expert_cache_runtime import ExpertSlotCache
from .deepseek_expert_cache_adapter import cached_experts_forward,record_compute_completion
from .deepseek_segmented_cache_adapter import grouped_cached_experts_forward


class LayerDistancePhaseHooks:
    """Require 1..N real attention/Gate pairs per explicitly marked forward."""
    def __init__(self,model,cache,*,observe):
        if not isinstance(cache,LayerDistanceExpertSlotCache) or not callable(observe):
            raise ValueError('A distance cache and live guard are required')
        self.model=model;self.cache=cache;self.observe=observe;self.handles=[]
        self.active=None;self.expected=1;self.awaiting=None;self.in_gate=False
        self.prefill_complete=False;self.decode_forwards=0;self.closed=False;self.installed=False

    def _fail(self,error):
        self.cache.poisoned=True
        raise error

    def _check(self):
        if self.closed or not self.installed:
            self._fail(RuntimeError('Distance phase hooks are not active'))
        try:
            self.observe();self.cache._check()
        except BaseException:
            self.cache.poisoned=True
            raise

    def begin_forward(self,kind):
        self._check()
        if (self.active is not None or kind not in ('prefill','decode')
                or (kind=='prefill' and self.prefill_complete)
                or (kind=='decode' and not self.prefill_complete)):
            self._fail(RuntimeError('Invalid prefill/decode transition'))
        self.active=kind;self.expected=1;self.awaiting=None;self.in_gate=False

    def end_forward(self):
        self._check()
        if (self.active is None or self.expected!=self.cache.layer_count+1
                or self.awaiting is not None or self.in_gate or self.cache._batch_keys is not None):
            self._fail(RuntimeError('Incomplete real attention/Gate sequence'))
        if self.active=='prefill':self.prefill_complete=True
        else:self.decode_forwards+=1
        self.active=None

    def _attention(self,layer,args,kwargs):
        self._check()
        if (self.active is None or self.in_gate or self.awaiting is not None
                or layer!=self.expected):
            self._fail(RuntimeError('Attention arrived outside physical layer sequence'))
        from .adapters import hidden_input
        try:
            hidden=hidden_input(args,kwargs)
            shape=getattr(hidden,'shape',())
            if len(shape)!=3 or shape[0]!=1 or shape[1]<1 or (self.active=='decode' and shape[1]!=1):
                raise ValueError('Expected batch-1 prefill or true single-token decode')
            self.cache.set_phase(layer,gate_known=False)
            self.awaiting=layer
        except BaseException:
            self.cache.poisoned=True
            raise

    def gate_begin(self,cache,layer):
        self._check()
        if (cache is not self.cache or self.active is None or self.in_gate
                or self.awaiting!=layer or self.expected!=layer
                or self.cache.phase_layer!=layer or self.cache.gate_known is not False):
            self._fail(RuntimeError('Real Gate did not follow current attention E0'))
        self.in_gate=True

    def gate_end(self,cache,layer):
        self._check()
        if (cache is not self.cache or not self.in_gate or self.awaiting!=layer
                or self.cache._batch_keys is not None or self.cache.gate_known is not True
                or self.cache.phase_layer!=layer):
            self._fail(RuntimeError('Incomplete real Gate batch'))
        self.in_gate=False;self.awaiting=None;self.expected=layer+1

    def __enter__(self):
        if self.closed or self.installed or self.handles:
            self.cache.poisoned=True;raise RuntimeError('Cannot reuse phase controller')
        try:
            layers=self.model.model.layers
            if len(layers)!=self.cache.layer_count+1:
                raise ValueError('Unexpected main text decoder layer count')
            self.observe();self.cache._check()
            for layer in range(1,self.cache.layer_count+1):
                attention=layers[layer].self_attn
                def hook(_module,args,kwargs,_output,_layer=layer):
                    self._attention(_layer,args,kwargs)
                self.handles.append(attention.register_forward_hook(hook,with_kwargs=True))
            self.installed=True
            return self
        except BaseException:
            self.cache.poisoned=True
            for handle in self.handles:handle.remove()
            self.handles.clear();self.closed=True
            raise

    def close(self):
        if self.closed:return
        incomplete=self.active is not None or self.awaiting is not None or self.in_gate
        self.closed=True;self.installed=False
        try:
            for handle in self.handles:handle.remove()
        except BaseException:
            self.cache.poisoned=True
            raise
        finally:
            self.handles.clear()
        if incomplete:
            self.cache.poisoned=True
            raise RuntimeError('Phase controller closed during incomplete forward')

    def __exit__(self,kind,error,traceback):
        if kind is not None:self.cache.poisoned=True
        try:self.close()
        except BaseException:
            if kind is None:raise
        return False


def layer_distance_cached_experts_forward(experts,layer,hidden_states,top_k_index,top_k_weights,
                                          cache,*,controller=None,completion_factory=record_compute_completion):
    """Execute actual Gate batch, keeping all native keys protected throughout."""
    if not isinstance(cache,ExpertSlotCache):raise TypeError('Expected expert-slot cache')
    if not isinstance(cache,LayerDistanceExpertSlotCache):
        if controller is not None:raise ValueError('Phase controller only applies to distance cache')
        return grouped_cached_experts_forward(experts,layer,hidden_states,top_k_index,top_k_weights,
                                              cache,completion_factory=completion_factory)
    if not isinstance(controller,LayerDistancePhaseHooks) or controller.cache is not cache:
        cache.poisoned=True
        raise ValueError('Distance cache requires its active causal phase controller')
    try:
        import torch
        if (type(layer) is not int or not 1<=layer<=cache.layer_count
                or type(getattr(experts,'num_experts',None)) is not int
                or not 1<=experts.num_experts<=64
                or not isinstance(hidden_states,torch.Tensor) or hidden_states.ndim!=2
                or not isinstance(top_k_index,torch.Tensor) or top_k_index.ndim!=2
                or not isinstance(top_k_weights,torch.Tensor) or top_k_weights.ndim!=2
                or top_k_index.dtype!=torch.int64 or top_k_index.shape!=top_k_weights.shape
                or top_k_index.shape[0]!=hidden_states.shape[0]
                or hidden_states.device!=top_k_index.device or hidden_states.device!=top_k_weights.device
                or not callable(completion_factory)):
            raise ValueError('Expected actual native Gate IDs, weights and hidden states')
        # This CPU read is after the native Gate and is retained in any timing.
        ids=top_k_index.detach().reshape(-1).to('cpu').tolist()
        if not ids or any(type(i) is not int or not 0<=i<experts.num_experts for i in ids):
            raise ValueError('Native Gate selected an invalid expert')
        keys=tuple((layer,i) for i in sorted(set(ids)))
        if len(keys)>len(cache._slots):raise ValueError('Real Gate batch exceeds cache capacity')
        controller.gate_begin(cache,layer)
        cache.begin_demand(keys)
        result=cached_experts_forward(experts,layer,hidden_states,top_k_index,top_k_weights,
                                      cache,completion_factory=completion_factory)
        cache.end_demand()
        controller.gate_end(cache,layer)
        return result
    except BaseException:
        cache.poisoned=True
        raise
