"""All-policy phase-instrumented, real-Gate cache adapter (v2).

The real Gate's pre-hook closes the E0 window before Gate computation. The
Gate post-hook retains exact output objects for the native expert wrapper.
The only supported predictor interface is PhaseAwarePrefetchProxy, which
rejects prefill and late/out-of-layer predictions. All policies get the same
hooks and actual Gate batch handling. No weights or native arithmetic change.
"""
from __future__ import annotations
import types
from .expert_cache_layer_distance import LayerDistanceExpertSlotCache
from .expert_cache_runtime import ExpertSlotCache
from .expert_cache_segmented192 import SegmentedExpertSlotCache
from .deepseek_expert_cache_adapter import cached_experts_forward,record_compute_completion
from .deepseek_segmented_cache_adapter import _GroupedDemandView,protected_prefetch_batch


class LayerDistancePhaseHooks:
    """Owner-thread causal phase protocol for baseline, SLRU, and distance."""
    def __init__(self,model,cache,*,observe,layer_count=26):
        if (not isinstance(cache,ExpertSlotCache) or not callable(observe)
                or type(layer_count) is not int or layer_count<2
                or isinstance(cache,LayerDistanceExpertSlotCache) and cache.layer_count!=layer_count):
            raise ValueError('Expected supported cache, physical depth and live guard')
        self.model=model;self.cache=cache;self.observe=observe;self.layer_count=layer_count
        self.handles=[];self.active=None;self.expected=1;self.awaiting=None
        self.window_open=False;self.gate_started=False;self.gate_result=None;self.in_gate=False
        self.sequence_length=None;self.prefill_counts=None;self.gate_counts=None
        self.prefill_complete=False;self.decode_forwards=0;self.closed=False;self.installed=False
        self.prefetch_used=False;self._prefetch_authorized=False
        self._original_prefetch=None;self._guarded_prefetch=None

    def _fail(self,error):
        self.cache.poisoned=True
        raise error

    def _check(self):
        if self.closed or not self.installed:
            self._fail(RuntimeError('Phase hooks are not active'))
        try:self.observe();self.cache._check()
        except BaseException:
            self.cache.poisoned=True
            raise
        if vars(self.cache).get('prefetch') is not self._guarded_prefetch:
            self._fail(RuntimeError('Cache prefetch guard binding changed'))

    def _counts(self):
        return tuple(self.cache.stats[name] for name in ('prefetch_started','prefetch_skipped'))

    def _assert_no_forbidden_change(self):
        if self.active=='prefill' and self.prefill_counts!=self._counts():
            self._fail(RuntimeError('Prefetch occurred during prefill'))
        if self.gate_started and self.gate_counts!=self._counts():
            self._fail(RuntimeError('Prefetch occurred after native Gate cutoff'))

    def begin_forward(self,kind):
        self._check()
        if (self.active is not None or kind not in ('prefill','decode')
                or (kind=='prefill' and self.prefill_complete)
                or (kind=='decode' and not self.prefill_complete)):
            self._fail(RuntimeError('Invalid prefill/decode transition'))
        self.active=kind;self.expected=1;self.awaiting=None;self.window_open=False
        self.gate_started=False;self.gate_result=None;self.in_gate=False;self.sequence_length=None
        self.prefetch_used=False;self._prefetch_authorized=False
        self.prefill_counts=self._counts() if kind=='prefill' else None;self.gate_counts=None

    def end_forward(self):
        self._check();self._assert_no_forbidden_change()
        if (self.active is None or self.expected!=self.layer_count+1 or self.awaiting is not None
                or self.window_open or self.gate_started or self.gate_result is not None or self.in_gate
                or getattr(self.cache,'_batch_keys',None) is not None):
            self._fail(RuntimeError('Incomplete real attention/Gate sequence'))
        if self.active=='prefill':self.prefill_complete=True
        else:self.decode_forwards+=1
        self.active=None

    def _attention(self,layer,args,kwargs):
        self._check();self._assert_no_forbidden_change()
        if (self.active is None or self.in_gate or self.awaiting is not None
                or self.gate_started or self.gate_result is not None or layer!=self.expected):
            self._fail(RuntimeError('Attention arrived outside physical layer sequence'))
        from .adapters import hidden_input
        try:
            hidden=hidden_input(args,kwargs);shape=getattr(hidden,'shape',())
            if len(shape)!=3 or shape[0]!=1 or shape[1]<1 or (self.active=='decode' and shape[1]!=1):
                raise ValueError('Expected batch-1 prefill or single-token decode')
            if self.sequence_length is not None and shape[1]!=self.sequence_length:
                raise ValueError('Sequence length changed within one forward')
            self.sequence_length=shape[1]
            if isinstance(self.cache,LayerDistanceExpertSlotCache):
                self.cache.set_phase(layer,gate_known=False)
            self.awaiting=layer;self.window_open=(self.active=='decode' and layer<self.layer_count)
            self.prefetch_used=False
        except BaseException:
            self.cache.poisoned=True;raise

    def _gate_pre(self,layer):
        self._check();self._assert_no_forbidden_change()
        if (self.active is None or self.in_gate or self.awaiting!=layer or self.expected!=layer
                or self.gate_started or self.gate_result is not None):
            self._fail(RuntimeError('Native Gate did not follow this layer attention'))
        # This happens before Gate computation, not when its result is delivered.
        self.window_open=False;self.gate_started=True;self.gate_counts=self._counts()

    def _gate_post(self,layer,output):
        self._check();self._assert_no_forbidden_change()
        if (self.active is None or not self.gate_started or self.in_gate
                or self.awaiting!=layer or self.gate_result is not None
                or not isinstance(output,tuple) or len(output)!=3):
            self._fail(RuntimeError('Unexpected native Gate output'))
        self.gate_result=(output[1],output[2])

    def allow_prefetch(self,key):
        self._check();self._assert_no_forbidden_change()
        if (not isinstance(key,tuple) or len(key)!=2 or any(type(x) is not int for x in key)
                or self.active!='decode' or not self.window_open or self.gate_started
                or self.prefetch_used or self.awaiting is None or self.awaiting>=self.layer_count
                or key[0]!=self.awaiting+1 or not 0<=key[1]<64):
            self._fail(RuntimeError('Predicted prefetch outside legal E0 window'))
        self.prefetch_used=True

    def gate_begin(self,cache,layer,weights,ids):
        self._check();self._assert_no_forbidden_change()
        if (cache is not self.cache or self.active is None or self.in_gate or not self.gate_started
                or self.awaiting!=layer or self.expected!=layer or self.gate_result is None
                or weights is not self.gate_result[0] or ids is not self.gate_result[1]):
            self._fail(RuntimeError('Expert call did not receive actual native Gate outputs'))
        if (isinstance(cache,LayerDistanceExpertSlotCache)
                and (cache.phase_layer!=layer or cache.gate_known is not False)):
            self._fail(RuntimeError('Distance E0 phase does not match native Gate'))
        self.in_gate=True

    def gate_end(self,cache,layer):
        self._check();self._assert_no_forbidden_change()
        if (cache is not self.cache or not self.in_gate or self.awaiting!=layer
                or getattr(cache,'_batch_keys',None) is not None
                or isinstance(cache,LayerDistanceExpertSlotCache)
                   and (cache.gate_known is not True or cache.phase_layer!=layer)):
            self._fail(RuntimeError('Incomplete native Gate batch'))
        self.in_gate=False;self.awaiting=None;self.expected=layer+1
        self.gate_started=False;self.gate_result=None;self.gate_counts=None

    def __enter__(self):
        if self.closed or self.installed or self.handles:
            self.cache.poisoned=True;raise RuntimeError('Cannot reuse phase controller')
        try:
            layers=self.model.model.layers
            if len(layers)!=self.layer_count+1:raise ValueError('Unexpected main text decoder depth')
            self.observe();self.cache._check()
            if ('prefetch' in vars(self.cache) or self.cache._by_key or any(self.cache.stats.values())
                    or any(slot.key is not None or slot.pins or slot.transfer is not None or slot.fences
                           for slot in self.cache._slots)
                    or any(x is not None for x in getattr(self.cache.transport,'pending',()))):
                raise ValueError('Expected fresh cache without an instance prefetch override')
            self._original_prefetch=self.cache.prefetch
            def guarded_prefetch(_cache,key,*,protected=()):
                self._check()
                if not self._prefetch_authorized:
                    self._fail(RuntimeError('Raw cache prefetch bypassed phase proxy'))
                return self._original_prefetch(key,protected=protected)
            self._guarded_prefetch=types.MethodType(guarded_prefetch,self.cache)
            self.cache.prefetch=self._guarded_prefetch
            for layer in range(1,self.layer_count+1):
                block=layers[layer]
                def attention(_module,args,kwargs,_output,_layer=layer):self._attention(_layer,args,kwargs)
                def gate_pre(_module,_args,_kwargs,_layer=layer):self._gate_pre(_layer)
                def gate_post(_module,_args,_kwargs,output,_layer=layer):self._gate_post(_layer,output)
                self.handles.append(block.self_attn.register_forward_hook(attention,with_kwargs=True))
                self.handles.append(block.mlp.gate.register_forward_pre_hook(gate_pre,with_kwargs=True))
                self.handles.append(block.mlp.gate.register_forward_hook(gate_post,with_kwargs=True))
            self.installed=True;return self
        except BaseException:
            self.cache.poisoned=True
            for handle in self.handles:handle.remove()
            if self._guarded_prefetch is not None and 'prefetch' in vars(self.cache):
                del self.cache.prefetch
            self.handles.clear();self.closed=True
            raise

    def close(self):
        if self.closed:return
        incomplete=(self.active is not None or self.awaiting is not None or self.in_gate or self.gate_started)
        self.closed=True;self.installed=False
        tampered=vars(self.cache).get('prefetch') is not self._guarded_prefetch
        try:
            for handle in self.handles:handle.remove()
            if 'prefetch' in vars(self.cache):del self.cache.prefetch
        except BaseException:
            self.cache.poisoned=True;raise
        finally:self.handles.clear()
        if tampered:
            self.cache.poisoned=True;raise RuntimeError('Cache prefetch guard binding changed')
        if incomplete:
            self.cache.poisoned=True;raise RuntimeError('Phase controller closed during incomplete forward')

    def __exit__(self,kind,error,traceback):
        if kind is not None:self.cache.poisoned=True
        try:self.close()
        except BaseException:
            if kind is None:raise
        return False


class PhaseAwarePrefetchProxy:
    """Only supported predictor-facing cache interface; never exposes prefill."""
    def __init__(self,cache,controller):
        if (not isinstance(controller,LayerDistancePhaseHooks) or controller.cache is not cache):
            raise ValueError('Expected matching cache and phase controller')
        self.cache=cache;self.controller=controller
    @property
    def _by_key(self):return self.cache._by_key
    def _check(self):self.controller._check()
    def prefetch(self,key,*,protected=()):
        if protected:self.controller._fail(ValueError('Singleton prediction expected'))
        self.controller.allow_prefetch(key)
        try:
            if self.controller._prefetch_authorized:
                self.controller._fail(RuntimeError('Nested prefetch authorization'))
            self.controller._prefetch_authorized=True
            result=protected_prefetch_batch(self.cache,(key,))
            if len(result)!=1 or result[0]['key']!=key:raise RuntimeError('Prefetch result differs')
            status=result[0]['status']
            if status not in ('present_or_inflight','started_not_proven_complete','skipped'):
                raise RuntimeError('Unknown prefetch result')
            return status=='started_not_proven_complete'
        except BaseException:
            self.cache.poisoned=True;raise
        finally:
            self.controller._prefetch_authorized=False


def layer_distance_cached_experts_forward(experts,layer,hidden_states,top_k_index,top_k_weights,
                                          cache,*,controller=None,completion_factory=record_compute_completion):
    """Use only actual native Gate outputs; identical sorted batch for all arms."""
    if not isinstance(cache,ExpertSlotCache):raise TypeError('Expected expert-slot cache')
    if not isinstance(controller,LayerDistancePhaseHooks) or controller.cache is not cache:
        cache.poisoned=True;raise ValueError('Every arm requires its active phase controller')
    try:
        import torch
        if (type(layer) is not int or not 1<=layer<=controller.layer_count
                or type(getattr(experts,'num_experts',None)) is not int or not 1<=experts.num_experts<=64
                or not isinstance(hidden_states,torch.Tensor) or hidden_states.ndim!=2
                or not isinstance(top_k_index,torch.Tensor) or top_k_index.ndim!=2
                or not isinstance(top_k_weights,torch.Tensor) or top_k_weights.ndim!=2
                or top_k_index.dtype!=torch.int64 or top_k_index.shape!=top_k_weights.shape
                or top_k_index.shape[0]!=hidden_states.shape[0]
                or hidden_states.shape[0]!=controller.sequence_length
                or hidden_states.device!=top_k_index.device or hidden_states.device!=top_k_weights.device
                or not callable(completion_factory)):
            raise ValueError('Expected actual native Gate IDs, weights and hidden states')
        if controller.active=='decode' and (hidden_states.shape[0]!=1 or tuple(top_k_index.shape)!=(1,6)):
            raise ValueError('Decode requires one token and native Top-6')
        # Read actual Gate IDs once; this D2H remains part of the measured path.
        ids=top_k_index.detach().reshape(-1).to('cpu').tolist()
        if not ids or any(type(i) is not int or not 0<=i<experts.num_experts for i in ids):
            raise ValueError('Native Gate selected an invalid expert')
        if controller.active=='decode' and len(set(ids))!=6:
            raise ValueError('Decode Top-6 IDs must be unique')
        keys=tuple((layer,i) for i in sorted(set(ids)))
        if len(keys)>len(cache._slots):raise ValueError('Actual Gate batch exceeds cache capacity')
        controller.gate_begin(cache,layer,top_k_weights,top_k_index)
        grouped=isinstance(cache,(SegmentedExpertSlotCache,LayerDistanceExpertSlotCache))
        view=cache if grouped else _GroupedDemandView(cache,keys)
        if grouped:cache.begin_demand(keys)
        result=cached_experts_forward(experts,layer,hidden_states,top_k_index,top_k_weights,
                                      view,completion_factory=completion_factory)
        if grouped:cache.end_demand()
        elif view.offset!=len(keys):raise RuntimeError('Native expert batch incomplete')
        controller.gate_end(cache,layer)
        return result
    except BaseException:
        cache.poisoned=True;raise
