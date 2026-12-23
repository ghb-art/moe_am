"""Nonblocking native decoder hooks for the asynchronous history actor.

All CUDA source tensors are copied on their producer stream and published to a
single FIFO actor with an explicit completion event. No hook waits for a
prediction or synchronizes CUDA. State for prefill is never exposed.
"""
from __future__ import annotations

import time

from .common import check_lease
from .history_live_queue import LiveMessage


class LiveDecodeObserver:
    def __init__(self, model, spec, modules, actor, *, method, lease_path=None):
        import torch
        from .adapters import hidden_input, tensor_output
        self.torch=torch;self.model=model;self.spec=spec;self.modules=modules;self.actor=actor
        self._hidden_input=hidden_input;self._tensor_output=tensor_output
        if method not in ('baseline','time','space','full'):raise ValueError('Unknown live method')
        self.method=method;self.lease_path=lease_path;self.handles=[];self.calls=0;self.phase='not_started'
        self.step=-1;self.z={};self.boundaries={};self.maintenance_ns={};self.branch_count={}
        self.prefill_start_ns=None;self.decode_start_ns=None;self.prefill_gpu_start=None;self.prefill_gpu_end=None

    def _marker(self):
        event=self.torch.cuda.Event(enable_timing=True);event.record();return event

    def _copy(self, tensor):
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.device.index not in (None,0) or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size'])):
            raise RuntimeError('Asynchronous B requires one native BF16 CUDA branch vector')
        value=tensor.detach().clone();ready=self._marker()
        return value,ready,value.numel()*value.element_size()

    def _submit(self,kind,**kw):
        self.actor.submit(LiveMessage(kind,self.step,enqueue_ns=time.perf_counter_ns(),**kw))

    def _root_pre(self,module,args,kwargs):
        check_lease(self.lease_path)
        ids=kwargs.get('input_ids',args[0] if args else None)
        if not isinstance(ids,self.torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:
            raise RuntimeError('Live decode requires batch one input IDs')
        if self.calls==0:
            self.phase='prefill';self.prefill_start_ns=time.perf_counter_ns();self.prefill_gpu_start=self._marker()
        else:
            if ids.shape[1]!=1:raise RuntimeError('A live decode forward is not a single token')
            if self.calls==1:
                # Exactly once per request, the prefill/decode boundary is
                # synchronized for every method, including the pure control.
                self.torch.cuda.current_stream().synchronize()
                self.decode_start_ns=time.perf_counter_ns()
            self.phase='decode';self.step=self.calls-1;self.z={};self.branch_count[self.step]=0
            self._submit('begin')
        self.calls+=1

    def _root_post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_gpu_end=self._marker()
        elif self.phase=='decode':
            expected={'baseline':0,'time':52,'space':52,'full':53}[self.method]
            if self.branch_count[self.step]!=expected:
                raise RuntimeError('Incomplete live current-token branch history')
            start=time.perf_counter_ns();ready=self._marker();self._submit('finish',ready=ready)
            self.maintenance_ns[self.step]=self.maintenance_ns.get(self.step,0)+(time.perf_counter_ns()-start)
        return None

    def _attention(self,layer):
        def hook(module,args,output):
            if self.phase!='decode':return None
            if self.method=='baseline' or (layer==0 and self.method!='full'):return None
            start=time.perf_counter_ns();tensor,ready,nbytes=self._copy(self._tensor_output(output))
            self._submit('reveal',branch='a',layer=layer,tensor=tensor,ready=ready,snapshot_bytes=nbytes)
            self.branch_count[self.step]+=1
            self.maintenance_ns[self.step]=self.maintenance_ns.get(self.step,0)+(time.perf_counter_ns()-start)
            return None
        return hook

    def _norm(self,layer):
        def hook(module,args,kwargs):
            if self.phase!='decode' or not 1<=layer<=25:return None
            target=layer+1;start=time.perf_counter_ns();trigger=self._marker()
            tensor,ready,nbytes=self._copy(self._hidden_input(args,kwargs));self.z[target]=(tensor,ready,nbytes)
            self.boundaries[(self.step,target)]={'first_trigger':trigger}
            self._submit('predict',layer=target,stage='first',z=tensor,ready=ready,snapshot_bytes=nbytes)
            self.maintenance_ns[self.step]=self.maintenance_ns.get(self.step,0)+(time.perf_counter_ns()-start)
            return None
        return hook

    def _moe(self,layer):
        def hook(module,args,output):
            if self.phase!='decode':return None
            if layer==26 or (self.method=='baseline' and layer==0):return None
            start=time.perf_counter_ns();trigger=self._marker() if 1<=layer<=25 else None
            tensor,ready,nbytes=self._copy(self._tensor_output(output))
            if self.method!='baseline':
                self._submit('reveal',branch='ffn',layer=layer,tensor=tensor,ready=ready,snapshot_bytes=nbytes)
                self.branch_count[self.step]+=1
            if trigger is not None:
                target=layer+1
                if target not in self.z:raise RuntimeError('Correction trigger before first-stage state')
                self.boundaries[(self.step,target)]['moe_ready']=trigger
                z,_,zbytes=self.z[target]
                self._submit('predict',layer=target,stage='corrected',z=z,tensor=tensor,
                             ready=ready,snapshot_bytes=zbytes+nbytes)
            self.maintenance_ns[self.step]=self.maintenance_ns.get(self.step,0)+(time.perf_counter_ns()-start)
            return None
        return hook

    def _gate(self,layer):
        def hook(module,args,output):
            if self.phase=='decode' and 2<=layer<=26:
                key=(self.step,layer)
                if key not in self.boundaries:raise RuntimeError('Target router fired before prediction trigger')
                self.boundaries[key]['target_gate_ready']=self._marker()
            return None
        return hook

    def __enter__(self):
        self.handles.append(self.model.register_forward_pre_hook(self._root_pre,with_kwargs=True))
        self.handles.append(self.model.register_forward_hook(self._root_post,with_kwargs=True))
        for row in self.spec['layers']:
            layer=row['layer'];_,attention,mlp,norm=self.modules[layer]
            if self.method!='baseline' and (layer!=0 or self.method=='full'):
                self.handles.append(attention.register_forward_hook(self._attention(layer)))
            if layer<26 and (self.method!='baseline' or layer>0):
                self.handles.append(mlp.register_forward_hook(self._moe(layer)))
            if 1<=layer<=25:self.handles.append(norm.register_forward_pre_hook(self._norm(layer),with_kwargs=True))
            if 2<=layer<=26:self.handles.append(mlp.gate.register_forward_hook(self._gate(layer)))
        return self

    def __exit__(self,*unused):
        for handle in self.handles:handle.remove()
        self.handles.clear()


def cuda_actor_prepare(stream, msg):
    """Run in worker thread; never cause the native model stream to wait."""
    import torch
    torch.cuda.set_device(stream.device);torch.cuda.set_stream(stream)
    if msg.ready is not None:
        if msg.kind=='finish':
            # Only the worker waits: online history is published only when the
            # producer's entire token has actually completed on the device.
            msg.ready.synchronize()
        else:stream.wait_event(msg.ready)
    for tensor in (msg.tensor,msg.z):
        if isinstance(tensor,torch.Tensor) and tensor.device.type=='cuda':tensor.record_stream(stream)
