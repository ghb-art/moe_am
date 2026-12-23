"""Publish fixed GPU snapshots; perform D2H and CPU prediction on one worker."""
import threading
import time

from .local_single_packet import Packet, PacketActor
from .local_single_cpu_packet import CpuPacketCloneObserver


class InputSlots:
    """One request-exclusive backing store and packet/event slots across requests.

    Packet fields may change only before publish or after the worker has drained.
    No slot is recycled within a request, including when the worker falls behind.
    """
    def __init__(self, torch, stream, *, max_steps=64):
        self.torch,self.stream,self.max_steps=torch,stream,max_steps
        self.storage=torch.empty((max_steps,77,2048),dtype=torch.bfloat16,device='cpu',pin_memory=True)
        self.packets=[Packet('unused',-1) for _ in range(max_steps*27)]
        self.producer=[torch.cuda.Event() for _ in self.packets]
        self.copied=[torch.cuda.Event() for _ in self.packets]
        self.owner=threading.get_ident();self.generation=0;self.active=False

    def begin_request(self):
        if self.active or threading.get_ident()!=self.owner or not self.stream.query():
            raise RuntimeError('Input slots have an active request or copy')
        self.generation+=1;self.active=True;self.used=set();self.wait_ns=self.copy_submit_ns=0

    def publish(self,kind,step,**fields):
        if (not self.active or threading.get_ident()!=self.owner or type(step) is not int
                or not 0<=step<self.max_steps or kind not in ('begin','predict','finish')
                or (kind=='predict' and fields.get('layer') not in range(2,27))):
            raise ValueError('Invalid request input slot')
        offset=0 if kind=='begin' else 26 if kind=='finish' else fields['layer']-1
        if not 0<=offset<27:raise ValueError('Invalid packet position')
        index=step*27+offset
        if index in self.used:raise ValueError('Request packet slot was reused before drain')
        self.used.add(index);packet=self.packets[index]
        for key,value in {'kind':kind,'step':step,'layer':None,'m':None,'a':None,'z':None,
                          'snapshot_bytes':0,'branch_bytes':0,**fields,
                          'enqueue_ns':time.perf_counter_ns(),'ready':None}.items():
            object.__setattr__(packet,key,value)
        object.__setattr__(packet,'generation',self.generation)
        object.__setattr__(packet,'slot_index',index)
        if kind!='begin':
            self.producer[index].record(self.torch.cuda.current_stream())
            object.__setattr__(packet,'ready',self.producer[index])
        return packet

    def prepare(self,packet):
        if not self.active or packet.generation!=self.generation or self.packets[packet.slot_index] is not packet:
            raise RuntimeError('Stale input packet generation')
        if packet.kind=='begin':return
        torch=self.torch;index=packet.slot_index;target=packet.layer if packet.kind=='predict' else 27
        offset=3*(target-2) if packet.kind=='predict' else 75
        started=time.perf_counter_ns()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(packet.ready)
            for i,name in enumerate(('m','a','z') if packet.kind=='predict' else ('m','a')):
                source=getattr(packet,name);row=self.storage[packet.step,offset+i]
                if source.device.type!='cuda' or source.dtype!=torch.bfloat16 or source.numel()!=2048:
                    raise ValueError('Expected fixed native GPU BF16 input')
                row.copy_(source.reshape(-1),non_blocking=True)
            self.copied[index].record(self.stream)
        self.copy_submit_ns+=time.perf_counter_ns()-started
        started=time.perf_counter_ns();self.copied[index].synchronize()
        self.wait_ns+=time.perf_counter_ns()-started
        # Predictor reveal() makes its existing CPU truth copy; all source
        # snapshots remain in the fixed GPU arena until the request has drained.
        for i,name in enumerate(('m','a','z') if packet.kind=='predict' else ('m','a')):
            object.__setattr__(packet,name,self.storage[packet.step,offset+i])

    def end_request(self,actor):
        if (not self.active or not actor.closed or actor.worker.is_alive() or actor.error is not None
                or not self.stream.query()):raise RuntimeError('Input consumers have not drained')
        for index in self.used:
            packet=self.packets[index]
            for name in ('m','a','z','ready'):object.__setattr__(packet,name,None)
        self.active=False

    def stats(self):
        return {'pinned_bytes':self.storage.untyped_storage().nbytes(),'capacity':len(self.packets),
                'used':len(self.used),'generation':self.generation,
                'worker_d2h_submit_ns':self.copy_submit_ns,'worker_d2h_wait_ns':self.wait_ns}


class BackgroundActor(PacketActor):
    def __init__(self,predictor,pool,*,lease_path):
        from .local_single_cpu_actor import CachedLease
        self.pool=pool;self.cached_lease=CachedLease(lease_path)
        def prepare(packet):
            self.cached_lease.check();pool.prepare(packet)
            if packet.kind!='begin':self.cached_lease.check()
        super().__init__(predictor,prepare=prepare,max_pending_bytes=64<<20,max_messages=8192)

    def finish(self):
        rows,stats=super().finish();stats['inputs']=self.pool.stats();return rows,stats


class PublishObserver(CpuPacketCloneObserver):
    def __init__(self,*args,arena,pool,**kwargs):
        self.arena,self.pool=arena,pool
        super().__init__(*args,**kwargs)

    def _hold(self,tensor):return self.arena.snapshot(self.step,tensor)

    def _submit(self,kind,**fields):
        self.actor.submit(self.pool.publish(kind,self.step,**fields))

    def _norm(self,source):
        def hook(module,args,kwargs):
            if self.phase!='decode':return
            target=source+1
            if target in self._seen_first:raise RuntimeError('Duplicate one-layer trigger')
            self._seen_first.add(target)
            # The inherited native-Gate hooks require the prediction boundary
            # to exist. This is a CPU timestamp; GPU slack is not inferred from it.
            self.boundaries[(self.step,target)]={'first_trigger_cpu_ns':time.perf_counter_ns()}
            z,zb=self._hold(self._hidden_input(args,kwargs));m,a,nb=self._take(target)
            self._submit('predict',layer=target,m=m,a=a,z=z,snapshot_bytes=nb+zb,branch_bytes=nb)
        return hook

    def _post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_end_event=self._marker();return
        if self.phase!='decode':return
        if self._seen_first!=set(self.targets) or self._seen_gate!=set(self.targets):
            raise RuntimeError('Incomplete native decode')
        m,a,nb=self._take(27)
        self._submit('finish',m=m,a=a,snapshot_bytes=nb,branch_bytes=nb)
