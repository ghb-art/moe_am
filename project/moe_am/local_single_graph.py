"""Single-layer CUDA-graph research prototype with a fixed request arena.

The graph captures only one observational GPU prediction.  Model hooks,
consumer synchronization, event timing, history staging, and publication are
outside capture.  It is not installed in production and must only be used
under the existing GPU-first experiment guard.
"""
from __future__ import annotations
import time
from dataclasses import dataclass


def request_mapping(coordinates,groups,request_id,group,capacity):
    """Exactly match DeviceLocalIndexRequest's request/group mask and ranks."""
    coords=list(coordinates);groups=list(groups)
    if (len(coords)!=len(groups) or coords!=sorted(coords) or len(set(coords))!=len(coords)
            or not isinstance(request_id,str) or not request_id or not isinstance(group,str) or not group
            or type(capacity) is not int or capacity<1):
        raise ValueError('Invalid graph request mapping inputs')
    allowed=[rid!=request_id and g!=group for (rid,_),g in zip(coords,groups)]
    rank={coord:i for i,coord in enumerate(sorted(set(coords+[(request_id,u) for u in range(capacity)])))}
    return allowed,[rank[x] for x in coords],[rank[(request_id,u)] for u in range(capacity)]


class GraphSchedule:
    """Fail-closed single-layer E0 and token-publication state machine."""
    def __init__(self,layer,capacity=64):
        if type(layer) is not int or not 2<=layer<=26 or type(capacity) is not int or capacity<1:
            raise ValueError('Invalid graph target layer or online capacity')
        self.layer,self.capacity=layer,capacity
        self.request=None;self.step=None;self.completed=0;self.revealed=set()
        self.predicted=False;self.staged=False;self.poisoned=False
    def reset(self,request_id,group):
        if self.step is not None or self.poisoned:raise RuntimeError('Active or poisoned request cannot be reset')
        if not isinstance(request_id,str) or not request_id or not isinstance(group,str) or not group:
            raise ValueError('Request and group identity are required')
        self.request=(request_id,group);self.completed=0;self.revealed=set();self.predicted=False;self.staged=False
    def begin(self,step):
        if (self.poisoned or self.request is None or self.step is not None
                or type(step) is not int or step!=self.completed or not 0<=step<self.capacity):
            raise ValueError('Token boundary or causal cutoff differs')
        self.step=step;self.revealed=set();self.predicted=False;self.staged=False
    def reveal(self,branch,layer):
        branch='ffn' if branch=='m' else branch;key=(branch,layer)
        early={('a',self.layer-1),('ffn',self.layer-2)}
        late={('a',self.layer),('ffn',self.layer-1)}
        if (self.poisoned or self.step is None or key in self.revealed
                or key not in (early|late) or (key in late and not self.predicted)):
            raise ValueError('Branch reveal is duplicate, out of scope or future')
        self.revealed.add(key);return key
    def predict(self):
        if (self.poisoned or self.step is None or self.predicted
                or not {('a',self.layer-1),('ffn',self.layer-2)}<=self.revealed
                or {('a',self.layer),('ffn',self.layer-1)}&self.revealed):
            raise ValueError('E0 prediction not causally available')
        self.predicted=True
    def stage(self):
        if (self.poisoned or self.step is None or not self.predicted or self.staged
                or not {('a',self.layer),('ffn',self.layer-1)}<=self.revealed):
            raise ValueError('Private online row not ready')
        self.staged=True
    def publish(self,token_complete):
        if self.poisoned or self.step is None or not self.staged or token_complete is not True:
            raise ValueError('Cannot publish incomplete token')
        self.completed+=1;self.step=None;self.revealed=set();self.predicted=False;self.staged=False
    def poison(self):self.poisoned=True


@dataclass(frozen=True)
class GraphPrediction:
    """CPU IDs are owned; device tensors are views overwritten by next replay."""
    ids: list
    state: object
    area: object
    index: object
    reason: object
    score: object
    raw_candidates: int
    valid_candidates: object
    query_keys: object
    query_valid: object
    query_zero: object


class SingleLayerGraph:
    """One layer, fixed pointers and one serialized owning CUDA stream.

    `index` and `gate` must be the tested FinalHistory index and GateBank.
    `producer_done` passed to publish must be a genuine token completion CUDA
    event.  The prototype does not establish that provenance itself; callers
    must enforce it and real decode integration requires a separate audit.
    """
    def __init__(self,index,gate,layer,*,stream,setup_ready,capacity=64):
        import torch
        from .local_single_device import LayerRows
        if (layer not in index.layers or layer not in gate.layers or index.device.type!='cuda'
                or gate.device!=index.device or stream.device!=index.device or setup_ready is None or capacity!=64
                or index.expert_count!=64 or index.hidden!=2048 or index.top_k!=6):
            raise ValueError('Pinned CUDA layer/index/geometry differs')
        self.torch,self.index,self.gate,self.layer,self.stream=torch,index,gate,layer,stream
        self.schedule=GraphSchedule(layer,capacity);self.current={};self.graph=None;self.out=None
        self.poisoned=False;self.owner_request=None;self.capture_metrics=None
        n=len(index.coordinates);self.n=n
        # Gate weights and the immutable index may originate on another stream.
        # No arena operation/capture may race the explicitly supplied setup event.
        stream.wait_event(setup_ready)
        self.arena_before={'allocated':torch.cuda.memory_allocated(index.device),
                           'reserved':torch.cuda.memory_reserved(index.device),
                           'device_free':torch.cuda.mem_get_info(index.device)[0]}
        with torch.cuda.stream(stream):
            self.allowed=torch.zeros(n,dtype=torch.bool,device=index.device)
            self.offline_rank=torch.zeros(n,dtype=torch.int64,device=index.device)
            self.online_rank=torch.zeros(capacity,dtype=torch.int64,device=index.device)
            self.completed_d=torch.zeros(1,dtype=torch.int32,device=index.device)
            self.raw_d=torch.zeros(1,dtype=torch.int32,device=index.device)
            self.a=torch.zeros(2048,dtype=torch.bfloat16,device=index.device)
            self.m=torch.zeros_like(self.a);self.z=torch.zeros_like(self.a)
            mask=lambda:torch.zeros(capacity,dtype=torch.bool,device=index.device)
            self.online=LayerRows(torch.zeros((capacity,64),dtype=torch.float32,device=index.device),
                torch.zeros((capacity,64),dtype=torch.float32,device=index.device),
                torch.zeros((capacity,2048),dtype=torch.bfloat16,device=index.device),
                torch.zeros((capacity,2048),dtype=torch.bfloat16,device=index.device),mask(),mask(),mask(),mask())
        static=[self.allowed,self.offline_rank,self.online_rank,self.completed_d,self.raw_d,self.a,self.m,self.z]
        static.extend(vars(self.online).values())
        unique={(x.untyped_storage().data_ptr(),x.untyped_storage().nbytes()) for x in static}
        self.arena_storage_bytes=sum(size for _,size in unique)
        self.arena_after={'allocated':torch.cuda.memory_allocated(index.device),
                          'reserved':torch.cuda.memory_reserved(index.device),
                          'device_free':torch.cuda.mem_get_info(index.device)[0]}
        self.allowed_count=0
    def _checked(self,fn):
        if self.poisoned:raise RuntimeError('Graph request poisoned')
        try:return fn()
        except BaseException:
            self.poisoned=True;self.schedule.poison();raise
    def reset_request(self,request_id,group):
        torch=self.torch
        def run():
            self.schedule.reset(request_id,group)
            allowed,offline_rank,online_rank=request_mapping(self.index.coordinates,self.index.groups,
                                                              request_id,group,self.schedule.capacity)
            with torch.cuda.stream(self.stream):
                self.allowed.copy_(torch.tensor(allowed,dtype=torch.bool,device=self.index.device))
                self.offline_rank.copy_(torch.tensor(offline_rank,dtype=torch.int64,device=self.index.device))
                self.online_rank.copy_(torch.tensor(online_rank,dtype=torch.int64,device=self.index.device))
                for value in vars(self.online).values():value.zero_()
                self.completed_d.zero_();self.raw_d.fill_(sum(allowed))
            self.allowed_count=sum(allowed);self.owner_request=(request_id,group);self.current={}
        return self._checked(run)
    def _compute(self):
        import triton
        from . import local_single_fused as fused
        from .local_single_graph_kernels import kernels
        torch=self.torch;layer=self.layer;n=self.n;cap=self.schedule.capacity;e=self.index.expert_count
        off=self.index.layers[layer];on=self.online;norm,gate=self.gate.layers[layer]
        partial,final=kernels();be=triton.next_power_of_2(e)
        bn=triton.next_power_of_2(max(1,min(32,16384//be)));blocks=triton.cdiv(n+cap,bn)
        projection=fused.project_two(self.a,self.m,norm.weight,gate.weight,backend='triton')
        if projection.backend!='triton':raise RuntimeError('Graph scorer requires Triton')
        ps=torch.empty((blocks,),dtype=torch.float32,device=self.index.device)
        pr=torch.empty((blocks,),dtype=torch.int64,device=self.index.device)
        pi=torch.empty((blocks,),dtype=torch.int32,device=self.index.device)
        pc=torch.empty((blocks,),dtype=torch.int32,device=self.index.device)
        q=torch.empty_like(projection.scores)
        qv=torch.empty((2,),dtype=torch.bool,device=self.index.device);qz=torch.empty_like(qv)
        state=torch.empty_like(self.z);area=torch.empty((),dtype=torch.int64,device=self.index.device)
        index=torch.empty_like(area);score=torch.empty((),dtype=torch.float32,device=self.index.device)
        count=torch.empty_like(area);reason=torch.empty_like(area)
        partial[(blocks,)](off.attention_key,off.old_moe_key,off.attention_valid,off.old_moe_valid,
            off.attention_value_valid,off.moe_value_valid,self.allowed,self.offline_rank,
            on.attention_key,on.old_moe_key,on.attention_valid,on.old_moe_valid,
            on.attention_value_valid,on.moe_value_valid,self.online_rank,projection.scores,
            ps,pr,pi,pc,q,qv,qz,NO=n,NN=cap,COMPLETED_PTR=self.completed_d,E=e,BN=bn,BE=be,num_warps=4)
        final[(1,)](ps,pr,pi,pc,qv,qz,self.z,off.attention_value,off.moe_value,
            on.attention_value,on.moe_value,state,area,index,score,count,reason,
            BLOCKS=blocks,RED=triton.next_power_of_2(blocks),NO=n,H=2048,
            BH=triton.next_power_of_2(2048),RAW_PTR=self.raw_d,num_warps=4)
        ids=self.gate.native_details(layer,state)[2].detach().reshape(-1)
        return {'ids':ids,'state':state,'area':area,'index':index,'reason':reason,'score':score,
                'valid_candidates':count,'query_keys':q,'query_valid':qv,'query_zero':qz}
    def capture(self,*,warmups=3):
        torch=self.torch
        def run():
            if self.graph is not None or self.schedule.request is None or self.schedule.step is not None:
                raise ValueError('Capture requires initialized idle request and no graph')
            if type(warmups) is not int or warmups<1:raise ValueError('Warmup count must be positive')
            # Caller must ensure no other process-thread CUDA work during capture.
            self.stream.synchronize();torch.cuda.reset_peak_memory_stats(self.index.device)
            before={'allocated':torch.cuda.memory_allocated(self.index.device),'reserved':torch.cuda.memory_reserved(self.index.device),
                    'device_free':torch.cuda.mem_get_info(self.index.device)[0]}
            start=time.perf_counter_ns()
            with torch.cuda.stream(self.stream):
                for _ in range(warmups):temporary=self._compute()
            self.stream.synchronize();warmup_ms=(time.perf_counter_ns()-start)/1e6;del temporary
            graph=torch.cuda.CUDAGraph();start=time.perf_counter_ns()
            with torch.cuda.graph(graph,stream=self.stream):out=self._compute()
            self.stream.synchronize();capture_ms=(time.perf_counter_ns()-start)/1e6
            self.graph,self.out=graph,out
            after={'allocated':torch.cuda.memory_allocated(self.index.device),'reserved':torch.cuda.memory_reserved(self.index.device),
                   'device_free':torch.cuda.mem_get_info(self.index.device)[0],
                   'peak_allocated':torch.cuda.max_memory_allocated(self.index.device),
                   'peak_reserved':torch.cuda.max_memory_reserved(self.index.device)}
            self.capture_metrics={'before':before,'after':after,'warmups':warmups,'warmup_ms':warmup_ms,
                                  'capture_ms':capture_ms,'arena_before':self.arena_before,
                                  'arena_after':self.arena_after,'arena_unique_storage_bytes':self.arena_storage_bytes,
                                  'note':'Single-layer capture; memory includes graph pool/workspace and allocator effects, not an isolated graph-only measurement.'}
            return self.capture_metrics
        return self._checked(run)
    def begin_token(self,step):
        def run():
            self.schedule.begin(step);self.current={}
            with self.torch.cuda.stream(self.stream):
                self.completed_d.fill_(self.schedule.completed)
                self.raw_d.fill_(self.allowed_count+max(0,self.schedule.completed-1))
        return self._checked(run)
    def reveal(self,branch,layer,value,*,producer_ready):
        def run():
            key=self.schedule.reveal(branch,layer)
            if (producer_ready is None or value.device!=self.index.device or value.dtype!=self.torch.bfloat16
                    or value.numel()!=2048):
                raise ValueError('Actual branch requires readiness and one CUDA BF16 vector')
            # Reshape can itself copy non-contiguous inputs; it must execute
            # only on the consumer stream after the producer event dependency.
            self.stream.wait_event(producer_ready);value.record_stream(self.stream)
            with self.torch.cuda.stream(self.stream):
                self.current[key]=value.detach().reshape(-1)
        return self._checked(run)
    def first(self,z,*,producer_ready):
        def run():
            if self.graph is None:raise ValueError('Graph has not been captured')
            self.schedule.predict()
            if (producer_ready is None or z.device!=self.index.device or z.dtype!=self.torch.bfloat16
                    or z.numel()!=2048):
                raise ValueError('E0 state requires readiness and one CUDA BF16 vector')
            self.stream.wait_event(producer_ready);z.record_stream(self.stream)
            with self.torch.cuda.stream(self.stream):
                zv=z.detach().reshape(-1)
                self.a.copy_(self.current[('a',self.layer-1)])
                self.m.copy_(self.current[('ffn',self.layer-2)])
                self.z.copy_(zv);self.graph.replay()
                ids=self.out['ids'].cpu().tolist()
            if len(ids)!=6 or len(set(ids))!=6 or any(x<0 or x>=64 for x in ids):
                raise RuntimeError('Graph CPU-ready Top6 invalid')
            return GraphPrediction(ids,self.out['state'],self.out['area'],self.out['index'],self.out['reason'],
                self.out['score'],self.allowed_count+max(0,self.schedule.completed-1),self.out['valid_candidates'],
                self.out['query_keys'],self.out['query_valid'],self.out['query_zero'])
        return self._checked(run)
    def stage(self):
        def run():
            self.schedule.stage();u=self.schedule.step
            a=self.current[('a',self.layer)];m=self.current[('ffn',self.layer-1)]
            with self.torch.cuda.stream(self.stream):
                self.online.attention_key[u].copy_(self.out['query_keys'][0]);self.online.old_moe_key[u].copy_(self.out['query_keys'][1])
                self.online.attention_value[u].copy_(a);self.online.moe_value[u].copy_(m)
                self.online.attention_valid[u].copy_(self.out['query_valid'][0]);self.online.old_moe_valid[u].copy_(self.out['query_valid'][1])
                self.online.attention_value_valid[u].copy_(self.torch.isfinite(a).all())
                self.online.moe_value_valid[u].copy_(self.torch.isfinite(m).all())
        return self._checked(run)
    def publish(self,producer_done):
        def run():
            if producer_done is None:raise ValueError('A genuine token completion event is required')
            self.schedule.publish(True)
            # Stage writes precede this wait on the same stream.  Subsequent
            # predictions are enqueued after the token completion dependency.
            with self.torch.cuda.stream(self.stream):self.stream.wait_event(producer_done)
            self.current={}
        return self._checked(run)
    def close(self):
        """Drain before dropping any captured or revealed storage references."""
        self.poisoned=True;self.schedule.poison()
        self.stream.synchronize()
        self.current={}
    def abort(self):
        """Poison a failed request; keep references if stream drain fails."""
        self.poisoned=True;self.schedule.poison()
        self.stream.synchronize()
        self.current={}
