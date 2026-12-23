"""Causal per-layer staging for local single-prediction online history.

All work for one request is required to execute from one owning thread on one
CUDA stream (or one CPU thread).  A completed layer writes its current-token
row early, but the candidate cutoff is not incremented until all layers have
been staged and the whole token has ended. An exception poisons the request;
partially staged rows are never published and must not be reused.
"""
from __future__ import annotations

import threading
import time

from .common import check_lease
from .local_single_adapter import DeviceHistory,DeviceRequest
from .local_single_fused_adapter import FusedHistory,FusedRequest
from .local_single_final_adapter import FinalHistory,FinalRequest


class IncrementalMixin:
    """Schedule stage writes on reveal; publish atomically in finish_token."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._staged=set()
        self._poisoned=False
        self._owner=None
        self.stage_events=[]

    def _require_owner(self):
        import torch
        device=self.bank.index.device
        stream=int(torch.cuda.current_stream(device).cuda_stream) if device.type=='cuda' else None
        owner=(threading.get_ident(),str(device),stream)
        if self._owner is None:self._owner=owner
        elif self._owner!=owner:raise RuntimeError('Incremental request cannot change thread or CUDA stream')

    def _run_checked(self,fn):
        if self._poisoned:raise RuntimeError('Incremental request is poisoned; staged rows cannot be published')
        try:
            self._require_owner()
            return fn()
        except BaseException:
            self._poisoned=True
            raise

    def begin_token(self,step):
        def begin():
            result=super(IncrementalMixin,self).begin_token(step)
            self._staged.clear()
            return result
        return self._run_checked(begin)

    def first(self,layer,z,**kwargs):
        def first():
            # Reject accidental future reveals rather than legitimizing a
            # reordered actor that has already observed the prediction value.
            if (('a',layer) in self.current or ('ffn',layer-1) in self.current):
                raise ValueError('Future branch revealed before its prediction')
            return super(IncrementalMixin,self).first(layer,z,**kwargs)
        return self._run_checked(first)

    def first_device(self,layer,z):
        """Optional device-only endpoint for an actor which handles CPU IDs."""
        def first():
            if (('a',layer) in self.current or ('ffn',layer-1) in self.current):
                raise ValueError('Future branch revealed before its prediction')
            return super(IncrementalMixin,self).first_device(layer,z)
        return self._run_checked(first)

    def reveal(self,branch,layer,value):
        def reveal():
            result=super(IncrementalMixin,self).reveal(branch,layer,value)
            canonical='ffn' if branch=='m' else branch
            target=layer if canonical=='a' else layer+1
            if target in self.bank.layers:self._stage_if_ready(target)
            return result
        return self._run_checked(reveal)

    def _stage_if_ready(self,layer):
        import torch
        if layer in self._staged:return
        inner=self.inner
        a_key,m_key=('a',layer),('ffn',layer-1)
        if a_key not in self.current or m_key not in self.current or layer not in inner._query_cache:
            return
        if (self.step is None or inner._active_step!=self.step or self.step!=inner.completed
                or not 0<=self.step<inner.capacity):
            raise ValueError('Staging token differs from the unpublished online slot')
        a,m=self.current[a_key],self.current[m_key]
        for x in (a,m):
            if x.shape!=(self.bank.index.hidden,) or x.dtype!=torch.bfloat16 or x.device!=self.bank.index.device:
                raise ValueError('True staged values must be native device BF16 vectors')
        q,valid,_=inner._query_cache[layer]
        if (q.shape!=(2,self.bank.index.expert_count) or q.dtype!=torch.float32
                or valid.shape!=(2,) or valid.dtype!=torch.bool):
            raise ValueError('Cached query keys have invalid shape or dtype')
        t=time.perf_counter_ns() if self.audit else None
        target=inner.online[layer];u=self.step
        # Same values and operations as commit_values. These writes are private
        # because every search masks u >= inner.completed.
        target.attention_key[u].copy_(q[0]);target.old_moe_key[u].copy_(q[1])
        target.attention_value[u].copy_(a);target.moe_value[u].copy_(m)
        target.attention_valid[u].copy_(valid[0]);target.old_moe_valid[u].copy_(valid[1])
        target.attention_value_valid[u].copy_(torch.isfinite(a).all())
        target.moe_value_valid[u].copy_(torch.isfinite(m).all())
        self._staged.add(layer)
        if self.audit:self.stage_events.append({'step':u,'target_layer':layer,
            'cpu_enqueue_ms':(time.perf_counter_ns()-t)/1e6,
            'before_publication_completed':inner.completed})

    def finish_token(self):
        def finish():
            check_lease(self.bank.lease_path)
            inner=self.inner
            if (self.step is None or self._staged!=set(self.bank.layers)
                    or inner._active_step!=self.step or inner.completed!=self.step
                    or set(inner._query_cache)!=set(self.bank.layers)):
                raise ValueError('Cannot publish an incomplete or unpredicted token')
            # All staged ops and later queries use the same stream. This host
            # cutoff is the single publication point; no GPU sync is needed.
            inner.completed+=1
            inner._active_step=None
            inner._query_cache.clear()
            self.step,self.current=None,{}
        return self._run_checked(finish)


class IncrementalDeviceRequest(IncrementalMixin,DeviceRequest):pass
class IncrementalFusedRequest(IncrementalMixin,FusedRequest):pass
class IncrementalFinalRequest(IncrementalMixin,FinalRequest):pass


class IncrementalHistory:
    """Borrow one shared index; choose the matching one-shot request backend."""
    def __init__(self,history):
        if isinstance(history,FinalHistory):request=IncrementalFinalRequest
        elif isinstance(history,FusedHistory):request=IncrementalFusedRequest
        elif isinstance(history,DeviceHistory):request=IncrementalDeviceRequest
        else:raise TypeError('Expected a verified Device/Fused/Final history')
        self.history,self.request_type=history,request

    def __getattr__(self,name):return getattr(self.history,name)

    def for_request(self,record,*,audit=False):return self.request_type(self.history,record,audit=audit)
