"""Source0..24 two-hop delivery on the existing single CPU worker/FIFO."""
from contextlib import contextmanager
import time


class AheadSink:
    def __init__(self,inner,sink,request_id,*,audit_callback=None):
        self.inner,self.sink,self.request_id,self.audit_callback=inner,sink,request_id,audit_callback
    def begin_token(self,step):self.inner.begin_token(step);self.step=step
    def reveal(self,*args):return self.inner.reveal(*args)
    def advance(self,packet,z):
        value=self.inner.advance(packet,z)
        if value is None:return None
        self.sink(dict(request_id=self.request_id,decode_step=self.step,target_layer=value['target_layer'],
            source_layer=value['source_layer'],distance=2),value['ids'])
        value['cpu_result_ready_ns']=time.perf_counter_ns()
        if self.audit_callback is not None:self.audit_callback(self.step,value['target_layer'],'first',value)
        return value
    def finish_token(self):return self.inner.finish_token()


def run_packets(self):
    import torch
    with torch.inference_mode():
        while True:
            p=self.q.get()
            if p is None:
                if self.error is None and self._active_step is not None:self.error=RuntimeError('Incomplete source0 token')
                self.q.task_done();return
            start=time.perf_counter_ns()
            try:
                if self.error is not None:continue
                self.prepare(p)
                if p.kind=='begin':
                    if self._active_step is not None:raise RuntimeError('Overlapping token')
                    self.predictor.begin_token(p.step);self._active_step=p.step;self._next_target=1
                elif p.kind in ('first1','predict','finish'):
                    nominal=1 if p.kind=='first1' else 27 if p.kind=='finish' else p.layer
                    if p.step!=self._active_step or nominal!=self._next_target:raise RuntimeError('Out-of-order real source')
                    if nominal==1:self.predictor.reveal('e',0,p.m);self.predictor.reveal('a',0,p.a)
                    else:self.predictor.reveal('ffn',nominal-2,p.m);self.predictor.reveal('a',nominal-1,p.a)
                    with self.lock:self.retained_bytes+=p.branch_bytes
                    if nominal==27:
                        if len([k for k in self._seen if k[0]==p.step])!=25:raise RuntimeError('Missing forecast')
                        self.predictor.finish_token();self._active_step=self._next_target=None
                    else:
                        value=self.predictor.advance(nominal,p.z)
                        if value is not None:
                            target=value['target_layer'];key=p.step,target
                            if target!=nominal+1 or key in self._seen:raise RuntimeError('Duplicate/wrong forecast')
                            self._seen.add(key)
                            self.results.append(dict(step=p.step,layer=target,source_layer=nominal-1,distance=2,stage='first',
                                enqueued_ns=p.enqueue_ns,worker_started_ns=start,cpu_result_ready_ns=value['cpu_result_ready_ns'],
                                queue_wait_ns=start-p.enqueue_ns,ids=value['ids'],candidate=value['candidate'],
                                fallback_reason=value['fallback_reason'],intermediate_candidate=value['intermediate_candidate'],
                                intermediate_fallback_reason=value['intermediate_fallback_reason']))
                        self._next_target+=1
                else:raise ValueError('Unknown real packet')
                if p.kind not in ('first1','predict'):
                    self.maintenance.append(dict(step=p.step,kind=p.kind,branch=None,layer=p.layer,
                        worker_started_ns=start,completed_ns=time.perf_counter_ns(),queue_wait_ns=start-p.enqueue_ns))
            except BaseException as error:
                with self.lock:
                    if self.error is None:self.error=error
            finally:
                with self.lock:
                    self.pending_bytes-=p.snapshot_bytes+512;self.pending_count-=1
                    self.max_observed_bytes=max(self.max_observed_bytes,self.pending_bytes+self.retained_bytes)
                self.q.task_done()


@contextmanager
def installed(ctx):
    from . import cpu_background_actor as bg,gamma_async_trial as trial
    from .first_layer_prefetch_runtime import FirstArenaView
    from .cpu_incremental_live_audit import _EvaluatorPredictor
    from .twoahead_resident_core import ResidentHistory
    previous=bg.BackgroundActor,bg.PublishObserver,trial.CpuSinkRequest,ctx.cpu_history,ctx.arena
    base_actor,base_observer=previous[:2];first=ctx.first_inputs
    class Actor(base_actor):
        _run=run_packets
        def __init__(self,predictor,pool,*,lease_path):
            first.begin();super().__init__(_EvaluatorPredictor(predictor),pool,lease_path=lease_path)
            original=self.prepare;self.source_checks=0
            def prepare(p):
                if p.kind=='first1':self.cached_lease.check();first.prepare(p);self.cached_lease.check()
                else:original(p)
                record=getattr(ctx,'resident_audit_record',None)
                if record is not None and p.kind in ('first1','predict'):
                    import torch
                    want=(record['embeddings'][p.step]+record['a'][p.step,0] if p.kind=='first1'
                          else record['router_residual'][p.step,p.layer-2])
                    if not torch.equal(p.z.reshape(-1).view(torch.int16),want.reshape(-1).view(torch.int16)):
                        raise ValueError('Real source residual changed')
                    self.source_checks+=1
            self.prepare=prepare
        def finish(self):
            rows,stats=super().finish();stats['source_residual_checks']=self.source_checks
            stats['first_inputs']=dict(bytes=len(first.used)*12288,packets=len(first.used),
                submit_ns=first.submit_ns,wait_ns=first.wait_ns)
            first.finish();return rows,stats
    class Observer(base_observer):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.first_branches={}
        def capture(self,name):
            def hook(module,args,output):
                if self.phase=='decode':
                    if name in self.first_branches:raise RuntimeError('Duplicate source0 branch')
                    self.first_branches[name]=self._hold(self._tensor_output(output))[0]
            return hook
        def _norm(self,source):
            def hook(module,args,kwargs):
                if self.phase!='decode':return
                trigger=time.perf_counter_ns()
                if source==0:
                    if set(self.first_branches)!={'e','a0'}:raise RuntimeError('Missing source0 truth')
                    self.boundaries[self.step,2]=dict(first_trigger_cpu_ns=trigger,source_layer=0,distance=2)
                    z=self._hold(self._hidden_input(args,kwargs))[0]
                    self.actor.submit(first.publish(self.step,self.first_branches.pop('e'),self.first_branches.pop('a0'),z))
                else:
                    nominal=source+1
                    if nominal in self._seen_first:raise RuntimeError('Duplicate real source')
                    self._seen_first.add(nominal)
                    if nominal<26:self.boundaries[self.step,nominal+1]=dict(first_trigger_cpu_ns=trigger,source_layer=source,distance=2)
                    z,zb=self._hold(self._hidden_input(args,kwargs)) if nominal==2 else (None,0)
                    m,a,nb=self._take(nominal)
                    self._submit('predict',layer=nominal,m=m,a=a,z=z,snapshot_bytes=nb+zb,branch_bytes=nb)
            return hook
        def __enter__(self):
            result=super().__enter__()
            self.handles.extend([ctx.model.model.embed_tokens.register_forward_hook(self.capture('e')),
                ctx.modules[0][1].register_forward_hook(self.capture('a0')),
                ctx.modules[0][3].register_forward_pre_hook(self._norm(0),with_kwargs=True)])
            if getattr(self,'_expected_hooks',None) is not None:
                from .local_single_no_clone import _hook_snapshot
                self._expected_hooks=_hook_snapshot(self.model)
            return result
    ctx.cpu_history=ResidentHistory(previous[3],ctx.first_history);ctx.arena=FirstArenaView(previous[4])
    bg.BackgroundActor,bg.PublishObserver,trial.CpuSinkRequest=Actor,Observer,AheadSink
    try:yield
    finally:bg.BackgroundActor,bg.PublishObserver,trial.CpuSinkRequest,ctx.cpu_history,ctx.arena=previous
