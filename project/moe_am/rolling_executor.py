"""One-stream GPU rolling executor with request-bounded output storage.

This code is inert until explicitly constructed by a guarded worker. Its
correctness and device-memory peak require a real-model smoke before use.
"""
from dataclasses import dataclass
import threading
import weakref

from .rolling_slots import VersionSlots
from .rolling_state import value_identity


@dataclass(frozen=True)
class ValueRef:
    tensor: object
    token: int
    target: int
    slot: int
    generation: int
    component: int

    @property
    def prediction_identity(self):
        return (self.token,self.target,self.slot,self.generation,self.component)


@dataclass(frozen=True)
class Pair:
    signature: tuple
    attention: ValueRef
    moe: ValueRef
    area: int
    index: int
    reason: int
    valid_candidates: int


class RollingExecutor:
    """One GPU job at a time; CPU-ready completion never blocks model stream."""
    def __init__(self, graphs, stream, *, max_tokens=64):
        import torch
        if (set(graphs)!=set(range(2,27)) or getattr(stream.device,'type',None)!='cuda'
                or any(g.stream!=stream or g.graph is None for g in graphs.values())):
            raise ValueError('Captured rolling graphs must share one prediction stream')
        self.torch,self.graphs,self.stream=torch,graphs,stream
        self.geometry=VersionSlots(max_tokens=max_tokens)
        self.max_tokens=max_tokens;self.live={};self.inflight=None;self.owner=None
        with torch.cuda.stream(stream):
            self.buffers=torch.empty((max_tokens,25,2,3,2048),dtype=torch.bfloat16,device=stream.device)
        self.ids=torch.empty((max_tokens,25,2,10),dtype=torch.int64,device='cpu',pin_memory=True)
        self.gpu_storage_bytes=self.buffers.untyped_storage().nbytes()
        self.pinned_storage_bytes=self.ids.untyped_storage().nbytes()
        if not self.ids.is_pinned():raise RuntimeError('ID delivery buffer is not pinned')

    def bind_request(self,request_id,group):
        """Reuse buffers only after the prior worker and stream have drained."""
        if self.inflight is not None or self.live or not self.stream.query():
            raise RuntimeError('Cannot rebind live prediction buffers')
        self.geometry.assert_empty()
        # Graph buffers were created under inference mode.  The caller of this
        # method need not be in that context (and inference mode is thread-local).
        with self.torch.inference_mode():
            for graph in self.graphs.values():graph.reset_request(request_id,group)
        self.owner=None

    @staticmethod
    def _tensor(value):
        return value.tensor if isinstance(value,ValueRef) else value

    def _claim_thread(self):
        if self.owner is None:
            self.owner=threading.get_ident()
            self.torch.cuda.set_device(self.stream.device);self.torch.cuda.set_stream(self.stream)
        if threading.get_ident()!=self.owner:
            raise RuntimeError('Rolling executor must stay on one prediction worker')

    def _reclaim(self,key):
        for index in (0,1):
            refkey=(key,index); info=self.live.get(refkey)
            if info is not None and all(ref() is None for ref in info['refs']):
                self.geometry.release(key[0],key[1],index,info['generation'])
                del self.live[refkey]

    def launch(self,job):
        from .rolling_state_live import RebuildJob
        self._claim_thread();torch=self.torch
        if self.inflight is not None:raise RuntimeError('A prediction GPU job is still live')
        key=(job.token,job.target);self._reclaim(key)
        index=self.geometry.reserve(job.token,job.target,job.version)
        dest=self.buffers[job.token,job.target-2,index]
        row=self.ids[job.token,job.target-2,index]
        graph=self.graphs[job.target]
        z,qa,qm=(self._tensor(x).reshape(-1) for x in (job.z,job.query_a,job.query_m))
        true_a=None if job.true_a is None else self._tensor(job.true_a).reshape(-1)
        true_m=None if job.true_m is None else self._tensor(job.true_m).reshape(-1)
        if any(x.device!=self.stream.device or x.dtype!=torch.bfloat16 or x.numel()!=2048
               for x in (z,qa,qm) if x is not None):
            raise ValueError('Forecast requires native device BF16 branch vectors')
        with torch.cuda.stream(self.stream),torch.inference_mode():
            cached=job.cached_pair if isinstance(job.cached_pair,Pair) and job.cached_pair.reason!=5 else None
            if isinstance(job,RebuildJob) and cached is None:
                raise ValueError('A closed-Gate rebuild requires an existing valid pair')
            if cached is None:
                out=graph.match_pair(z=z,query_a=qa,query_m=qm,cutoff=job.cutoff,
                                     true_a=true_a,true_m=true_m)
                dest[0].copy_(out['state']);dest[1].copy_(out['ahat']);dest[2].copy_(out['mhat'])
                row[:6].copy_(out['ids'],non_blocking=True)
                for i,name in enumerate(('area','index','reason','valid_candidates'),6):
                    row[i].copy_(out[name],non_blocking=True)
            else:
                # The fixed history match is reused, but the residual is
                # recomposed from the current actual anchor and branch values.
                aa=self._tensor(true_a if true_a is not None else cached.attention)
                mm=self._tensor(true_m if true_m is not None else cached.moe)
                proposal=(z+mm)+aa
                valid=torch.isfinite(proposal).all()
                state=torch.where(valid,proposal,z)
                dest[0].copy_(state)
                dest[1].copy_(torch.where(valid,self._tensor(cached.attention),0))
                dest[2].copy_(torch.where(valid,self._tensor(cached.moe),0))
                if not isinstance(job,RebuildJob):
                    ids=graph.gate.native_details(job.target,state)[2].detach().reshape(-1)
                    row[:6].copy_(ids,non_blocking=True)
                good_area=torch.tensor(cached.area,device=z.device,dtype=torch.int64)
                good_index=torch.tensor(cached.index,device=z.device,dtype=torch.int64)
                invalid=torch.tensor(-1,device=z.device,dtype=torch.int64)
                row[6].copy_(torch.where(valid,good_area,invalid),non_blocking=True)
                row[7].copy_(torch.where(valid,good_index,invalid),non_blocking=True)
                row[9]=cached.valid_candidates
                reason=torch.where(valid,torch.tensor(cached.reason,device=z.device,dtype=torch.int64),
                                   torch.tensor(5 if cached.reason==0 else cached.reason,
                                                device=z.device,dtype=torch.int64))
                row[8].copy_(reason,non_blocking=True)
            complete=torch.cuda.Event(enable_timing=True);complete.record(self.stream)
        handle={'job':job,'slot':index,'dest':dest,'row':row,'done':complete}
        self.inflight=handle
        return handle

    def await_result(self,handle):
        from .rolling_state_live import RebuildJob
        self._claim_thread()
        if handle is not self.inflight:raise ValueError('Foreign prediction completion')
        handle['done'].synchronize();job=handle['job'];index=handle['slot']
        values=[int(x) for x in handle['row'].tolist()]
        ids=() if isinstance(job,RebuildJob) else tuple(values[:6])
        if ids and (len(set(ids))!=6 or any(x<0 or x>=64 for x in ids)):
            raise RuntimeError('Invalid delivered Top-6')
        refs=[ValueRef(handle['dest'][i],job.token,job.target,index,job.version,i) for i in range(3)]
        signature=(value_identity(job.z),
                   (value_identity(job.query_a),value_identity(job.query_m),job.cutoff),
                   value_identity(job.true_a),value_identity(job.true_m))
        pair=Pair(signature,refs[1],refs[2],values[6],values[7],values[8],values[9])
        self.live[((job.token,job.target),index)]={'generation':job.version,
                                                   'refs':[weakref.ref(ref) for ref in refs]}
        for dependency in ('gpu','d2h'):
            self.geometry.complete(job.token,job.target,index,job.version,dependency)
        self.inflight=None
        return {'state':refs[0],'attention':refs[1],'moe':refs[2],'pair':pair,'ids':ids}

    def acknowledge(self,job,result):
        """Called only after the actual CPU consumer has returned."""
        self._claim_thread();ref=result.get('state')
        if not isinstance(ref,ValueRef) or (ref.token,ref.target,ref.generation)!=(job.token,job.target,job.version):
            raise ValueError('Consumer acknowledged a foreign result')
        self.geometry.complete(job.token,job.target,ref.slot,job.version,'consumer')

    def commit(self,step,real,producer_done):
        self._claim_thread()
        if self.inflight is not None or not producer_done.query():
            raise RuntimeError('Online history requires a completed real token')
        # The prediction actor runs in its own Python thread, which does not
        # inherit the model thread's inference mode.
        with self.torch.inference_mode():
            for layer,graph in self.graphs.items():
                values=[self._tensor(real[k]).reshape(-1) for k in
                        (('a',layer-1),('m',layer-2),('a',layer),('m',layer-1))]
                # Keep sources alive until prediction-stream staging completes.
                for value in values:value.record_stream(self.stream)
                graph.stage_real(step,query_a=values[0],query_m=values[1],
                                 value_a=values[2],value_m=values[3])

    def close(self):
        self._claim_thread()
        if self.inflight is not None:raise RuntimeError('Prediction remains in flight')
        self.stream.synchronize()
        for key,_ in tuple(self.live):self._reclaim(key)
        self.geometry.assert_empty()
