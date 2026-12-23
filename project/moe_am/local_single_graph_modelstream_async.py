"""Research-only model-stream Graph submission with bounded CPU ID delivery.

The producer submits prediction and a D2H copy on the *same* model stream.
Each event owns a different pinned slot for the entire request.  The model
thread receives a submission ticket, never a fabricated CPU-ready expert ID.
"""
from __future__ import annotations

import queue
import threading
import time

from .common import BusinessBusy
from .history_live_queue import QueueOverflow
from .local_single_graph import GraphPrediction, SingleLayerGraph


class ModelStreamAsyncDelivery:
    def __init__(self,torch_module,stream,*,consumer,max_steps=8,event_factory=None):
        if type(max_steps) is not int or not 1<=max_steps<=64:
            raise ValueError('Expected 1..64 bounded decode steps')
        if not callable(consumer):raise ValueError('Explicit CPU consumer callback required')
        self.consumer=consumer
        self.torch,self.stream,self.max_steps=torch_module,stream,max_steps
        self.owner=threading.get_ident();self.capacity=max_steps*25
        if self.torch.cuda.current_stream(device=stream.device)!=stream:
            raise ValueError('Producer must own the native model stream')
        self.slots=self.torch.empty((self.capacity,6),dtype=self.torch.int64,device='cpu',pin_memory=True)
        if not self.slots.is_pinned():raise RuntimeError('CPU ID slots are not pinned')
        self.event_factory=event_factory or (lambda:self.torch.cuda.Event(enable_timing=False))
        self.queue=queue.Queue(maxsize=self.capacity);self.lock=threading.Lock()
        self.closed=False;self.error=None;self.poisoned=False;self.submitted=0;self.completed=0
        self.request_id=None
        self.seen=set();self.results=[];self.peak_pending=0;self.pending=0;self.failed_events=0
        self.worker=threading.Thread(target=self._consume,name='model-stream-id-consumer',daemon=True)
        self.worker.start()

    def _owner(self):
        if threading.get_ident()!=self.owner or self.torch.cuda.current_stream(device=self.stream.device)!=self.stream:
            raise RuntimeError('ID submissions require the native model-stream owner')

    def submit(self,ids,metadata,*,snapshot=None):
        self._owner()
        step=metadata.get('step');layer=metadata.get('layer');request_id=metadata.get('request_id')
        if (type(step) is not int or not 0<=step<self.max_steps or type(layer) is not int or
                not 2<=layer<=26 or not isinstance(request_id,str) or not request_id or
                getattr(ids,'dtype',None)!=self.torch.int64 or tuple(getattr(ids,'shape',()))!=(6,) or
                getattr(ids,'device',None)!=self.stream.device):
            raise ValueError('Expected one legal native-stream Top6 submission')
        key=(step,layer);index=step*25+layer-2
        with self.lock:
            if self.error is not None:
                if isinstance(self.error,BusinessBusy):raise self.error
                raise RuntimeError('ID consumer failed') from self.error
            if self.closed or self.poisoned:raise RuntimeError('ID delivery is closed or poisoned')
            if self.request_id is not None and self.request_id!=request_id:
                raise ValueError('Pinned delivery cannot cross request boundaries')
            if key in self.seen:raise ValueError('Duplicate event cannot reuse a pinned slot')
            if self.submitted>=self.capacity:raise QueueOverflow('Pinned ID capacity exhausted')
            self.seen.add(key)
            self.request_id=request_id
            try:
                event=self.event_factory();enqueued=time.perf_counter_ns()
                with self.torch.cuda.stream(self.stream):
                    self.slots[index].copy_(ids,non_blocking=True)
                    event.record(self.stream)
                # The completion event and copy are both submitted before
                # the producer can replay this layer's static output.
                self.queue.put_nowait((index,event,dict(metadata),snapshot,enqueued))
                self.submitted+=1;self.pending+=1;self.peak_pending=max(self.peak_pending,self.pending)
            except BaseException as original:
                self.poisoned=True
                try:self.stream.synchronize()
                except BaseException as drain:
                    original.add_note('Model stream failed to drain after ID enqueue: '+repr(drain))
                    raise original from drain
                raise
        return {'submitted':True,'step':step,'layer':layer,'request_id':request_id}

    def _consume(self):
        while True:
            item=self.queue.get()
            if item is None:self.queue.task_done();return
            index,event,metadata,snapshot,enqueued=item
            started=time.perf_counter_ns()
            try:
                event.synchronize()
                ids=self.slots[index].tolist()
                if (len(ids)!=6 or len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids)):
                    raise ValueError('Delivered pinned IDs are invalid')
                # This callback is the explicitly specified final CPU consumer;
                # the recorded boundary includes its actual completion.
                self.consumer(dict(metadata),ids)
                ready=time.perf_counter_ns()
                row={**metadata,'ids':ids,'cpu_result_ready_ns':ready,'enqueued_ns':enqueued,
                     'worker_started_ns':started,'queue_wait_ns':started-enqueued,'snapshot':snapshot}
                with self.lock:self.results.append(row);self.completed+=1
            except BaseException as exc:
                with self.lock:
                    self.failed_events+=1;self.poisoned=True
                    if self.error is None:self.error=exc
            finally:
                with self.lock:self.pending-=1
                self.queue.task_done()

    def finish(self):
        self._owner();started=time.perf_counter_ns()
        with self.lock:
            if self.closed:raise RuntimeError('ID delivery has already closed')
            self.closed=True
        try:self.queue.put(None,timeout=30)
        except queue.Full as exc:
            self.poisoned=True;raise RuntimeError('ID delivery drain could not enqueue sentinel') from exc
        self.worker.join(timeout=30)
        if self.worker.is_alive():self.poisoned=True;raise RuntimeError('ID delivery consumer failed to drain')
        with self.lock:
            error=self.error;stats={'capacity':self.capacity,'pinned_slots':self.capacity,
                'pinned_payload_bytes':self.capacity*6*8,'submitted':self.submitted,'completed':self.completed,
                'failed_events':self.failed_events,'pending':self.pending,'peak_pending':self.peak_pending,
                'drain_wait_ns':time.perf_counter_ns()-started,'consumer_thread_alive':self.worker.is_alive()}
        if error is not None:
            if isinstance(error,BusinessBusy):raise error
            raise RuntimeError('ID consumer failed; request is invalid') from error
        if self.poisoned or self.pending or self.submitted!=self.completed:
            raise RuntimeError('ID delivery did not completely drain')
        return list(self.results),stats


class AsyncModelStreamGraph(SingleLayerGraph):
    def __init__(self,*args,delivery,diagnostic=False,**kwargs):
        super().__init__(*args,**kwargs);self.delivery=delivery;self.diagnostic=diagnostic

    def first(self,z,*,producer_ready):
        def run():
            if self.graph is None:raise ValueError('Graph has not been captured')
            self.schedule.predict()
            if (producer_ready is None or z.device!=self.index.device or z.dtype!=self.torch.bfloat16
                    or z.numel()!=2048):raise ValueError('E0 state requires readiness and one CUDA BF16 vector')
            self.stream.wait_event(producer_ready);z.record_stream(self.stream)
            with self.torch.cuda.stream(self.stream):
                self.a.copy_(self.current[('a',self.layer-1)])
                self.m.copy_(self.current[('ffn',self.layer-2)])
                self.z.copy_(z.detach().reshape(-1));self.graph.replay()
                snapshot=({k:self.out[k].clone() for k in ('state','area','index','reason','valid_candidates')}
                          if self.diagnostic else None)
                ticket=self.delivery.submit(self.out['ids'],{'request_id':self.owner_request[0],
                    'step':self.schedule.step,'layer':self.layer,'raw_candidates':self.allowed_count+
                    max(0,self.schedule.completed-1)},snapshot=snapshot)
            return GraphPrediction(ticket,self.out['state'],self.out['area'],self.out['index'],self.out['reason'],
                self.out['score'],self.allowed_count+max(0,self.schedule.completed-1),self.out['valid_candidates'],
                self.out['query_keys'],self.out['query_valid'],self.out['query_zero'])
        return self._checked(run)


def model_stream_observer_class(base,origin,prompt_tokens):
    """Tag native hook provenance while distinguishing submission from CPU ID."""
    from .local_single_graph_serial import origin_observer_class
    class SubmittedObserver(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.model_stream=self.torch.cuda.current_stream()
            self.deadline_markers={};self.cache_checks=0
        def pre(self,module,args,kwargs):
            if self.calls:
                cache=kwargs.get('past_key_values')
                if cache is None or not callable(getattr(cache,'get_seq_length',None)):
                    raise RuntimeError('Native decode cache is unavailable')
                if cache.get_seq_length()!=prompt_tokens+self.calls-1:
                    raise RuntimeError('Native decode cache length differs')
                self.cache_checks+=1
            return super().pre(module,args,kwargs)
        def _first(self,layer,z,source_norm=None):
            if layer in self.ready or source_norm is not None:
                raise RuntimeError('Duplicate or illegal first prediction trigger')
            marker=self.torch.cuda.Event(enable_timing=True);marker.record(self.model_stream)
            self._predicting+=1
            try:result=self.predictor.first(layer,z)
            finally:self._predicting-=1
            ticket=result.get('ids') if isinstance(result,dict) else None
            if (not isinstance(ticket,dict) or ticket.get('submitted') is not True or
                    ticket.get('step')!=self.step or ticket.get('layer')!=layer):
                raise RuntimeError('Expected a submitted ticket, not a CPU-ready ID')
            self.deadline_markers[(self.step,layer)]={'first_trigger':marker}
            # Inherited native-boundary bookkeeping means submitted, not ready.
            self.ready[layer]=1;self.prediction_count+=1
        def __enter__(self):
            try:
                # Register individually: a failed __enter__ otherwise skips
                # __exit__ and could leave a partially installed hook set.
                self.handles.append(self.model.register_forward_pre_hook(self.pre,with_kwargs=True))
                self.handles.append(self.model.register_forward_hook(self.post,with_kwargs=True))
                diagnostic=self.expected_trace is not None
                if self.method=='finemoe' or self.expected_embeddings is not None:
                    self.handles.append(self.model.model.embed_tokens.register_forward_hook(self.embedding))
                for layer,(_,attn,mlp,norm) in self.modules.items():
                    if diagnostic or self.method in ('local_first','local_dual'):
                        self.handles.append(attn.register_forward_hook(self.attention(layer)))
                        self.handles.append(mlp.register_forward_hook(self.moe(layer)))
                    elif 1<=layer<=25 and self.predictor is not None:
                        self.handles.append(mlp.register_forward_hook(self.moe(layer)))
                    if layer<1:continue
                    if diagnostic or self.predictor is not None:
                        self.handles.append(norm.register_forward_pre_hook(self.norm_pre(layer),with_kwargs=True))
                        if diagnostic or self.trigger=='E1':
                            self.handles.append(norm.register_forward_hook(self.norm_post(layer)))
                    if self.probability_capture is not None:
                        self.handles.append(mlp.gate.register_forward_pre_hook(self.gate_pre(layer)))
                    if diagnostic or self.probability_capture is not None or layer>=2 or self.method in ('finemoe','moe_infinity'):
                        self.handles.append(mlp.gate.register_forward_hook(self.gate(layer)))
                    if layer<2:continue
                    def gate_entry(module,args,layer=layer):
                        if not self._active():return
                        key=(self.step,layer)
                        if key not in self.deadline_markers or 'target_gate_entry' in self.deadline_markers[key]:
                            raise RuntimeError('Missing or repeated native Gate entry')
                        marker=self.torch.cuda.Event(enable_timing=True);marker.record(self.model_stream)
                        self.deadline_markers[key]['target_gate_entry']=marker
                    self.handles.append(mlp.gate.register_forward_pre_hook(gate_entry))
                return self
            except BaseException as original:
                errors=[]
                for handle in self.handles:
                    try:handle.remove()
                    except BaseException as exc:errors.append(exc)
                self.handles=[]
                if errors:
                    original.add_note('Partially installed observer hook cleanup failed: '+repr(errors))
                    raise original from errors[0]
                raise
        def __exit__(self,exc_type,exc,traceback):
            errors=[]
            for handle in self.handles:
                try:handle.remove()
                except BaseException as error:errors.append(error)
            self.handles=[]
            if errors:
                if exc is not None:
                    exc.add_note('Observer hook cleanup failed: '+repr(errors));raise exc from errors[0]
                raise RuntimeError('Observer hook cleanup failed') from errors[0]
            return False
    return origin_observer_class(SubmittedObserver,origin)
