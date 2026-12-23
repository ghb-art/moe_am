"""Causal early-D2H packet observer with a bounded pinned ring.

Model branch clones are enqueued to one transfer stream as soon as each native
branch completes.  The CPU only consumes m/a/z after the E0 packet arrives and
its transfer completion marker has completed.  Slots are never overwritten or
released before both GPU transfer and CPU consumption complete.
"""
from __future__ import annotations
import contextlib
import threading
import time
from .local_single_cpu_packet import CpuPacketActor,CpuPacketCloneObserver
from .local_single_cpu_pinned_packet import _host_pin_stats
from .local_single_packet import Packet
from .history_live_queue import QueueOverflow

HIDDEN=2048
CAPACITY=4*77


class SlotPool:
    def __init__(self,*,transfer_stream,observer_token,torch_module=None,capacity=CAPACITY,audit=False):
        if torch_module is None:
            import torch as torch_module
        if type(capacity) is not int or not 0 < capacity <= CAPACITY:
            raise ValueError('Pinned slot capacity exceeds fixed bound')
        if getattr(getattr(transfer_stream,'device',None),'type',None)!='cuda':
            raise ValueError('Early-D2H requires one CUDA transfer stream')
        if observer_token is None:raise ValueError('Early-D2H observer token is required')
        self.torch,self.capacity,self.audit,self.transfer_stream=torch_module,capacity,bool(audit),transfer_stream
        self.observer_token=observer_token
        self.pin_before=_host_pin_stats(torch_module)
        self.storage=torch_module.empty((capacity,HIDDEN),dtype=torch_module.bfloat16,
                                        device='cpu',pin_memory=True)
        if not self.storage.is_pinned() or self.storage.untyped_storage().nbytes()!=capacity*HIDDEN*2:
            raise RuntimeError('Pinned pool storage differs from requested bound')
        self.pin_after=_host_pin_stats(torch_module)
        self.lock=threading.Lock();self.free=list(range(capacity-1,-1,-1))
        self.slots={};self.markers={};self.root_events={};self.generations=[0]*capacity;self.max_live=0
        self.poisoned=False;self.retired=False;self.drain_ok=None;self.poison_reason=None
        self.poison_cause=None;self.outstanding_at_retire=None;self.sequence=0;self.producer_stream=None
        self.copies=0;self.group_events=0;self.enqueue_ns=0;self.wait_ns=0;self.wait_count=0;self.audit_checks=0

    def _reject_poisoned_locked(self):
        if self.poisoned or self.retired:
            error=RuntimeError('Early-D2H pool is poisoned or retired')
            if self.poison_cause is not None:raise error from self.poison_cause
            raise error

    def reserve(self,key,source):
        with self.lock:
            self._reject_poisoned_locked()
            if key in self.slots:raise ValueError('Duplicate early-D2H coordinate')
            if not self.free:raise QueueOverflow('Early-D2H pinned slot capacity exceeded')
            index=self.free.pop();self.generations[index]+=1
            row=self.storage[index]
            item={'index':index,'generation':self.generations[index],'key':key,'row':row,'source':source,
                  'producer_event':None,'scheduled':False,'sequence':None,'consumer_ready':False,'marker_id':None}
            self.slots[key]=item;self.max_live=max(self.max_live,len(self.slots))
            return item

    def schedule(self,key,source,*,producer_stream,transfer_stream,observer_token):
        try:
            if (observer_token is not self.observer_token or transfer_stream is not self.transfer_stream
                    or getattr(getattr(producer_stream,'device',None),'type',None)!='cuda'
                    or getattr(getattr(source,'device',None),'type',None)!='cuda'
                    or source.device!=transfer_stream.device or producer_stream.device!=transfer_stream.device
                    or source.dtype!=self.torch.bfloat16 or source.numel()!=HIDDEN):
                raise ValueError('Early-D2H producer/source/transfer device or dtype differs')
            with self.lock:
                if self.producer_stream is None:self.producer_stream=producer_stream
                elif producer_stream!=self.producer_stream:
                    raise ValueError('Early-D2H producer stream identity changed')
            t=time.perf_counter_ns();item=self.reserve(key,source)
            # Source readiness is explicitly recorded on the producer stream.
            ready=self.torch.cuda.Event(enable_timing=False);ready.record(producer_stream)
            item['producer_event']=ready
            with self.torch.cuda.stream(transfer_stream):
                transfer_stream.wait_event(ready)
                item['row'].copy_(source.detach().reshape(-1),non_blocking=True)
                source.record_stream(transfer_stream)
            with self.lock:
                self._reject_poisoned_locked()
                self.sequence+=1;item['sequence']=self.sequence;item['scheduled']=True
                self.copies+=1;self.enqueue_ns+=time.perf_counter_ns()-t
            return item['row']
        except BaseException as exc:
            self.poison(exc);raise

    def record_root(self,*,step,producer_stream,observer_token):
        try:
            if (observer_token is not self.observer_token or type(step) is not int or step<0
                    or getattr(getattr(producer_stream,'device',None),'type',None)!='cuda'
                    or producer_stream.device!=self.transfer_stream.device
                    or self.producer_stream is None or producer_stream!=self.producer_stream):
                raise ValueError('Early-D2H root producer provenance differs')
            event=self.torch.cuda.Event(enable_timing=False);event.record(producer_stream)
            with self.lock:
                self._reject_poisoned_locked()
                if any(item['step']==step for item in self.root_events.values()):
                    raise ValueError('Duplicate root completion event')
                self.root_events[id(event)]={'event':event,'step':step,'producer_stream':producer_stream,
                                              'observer_token':observer_token}
            return event
        except BaseException as exc:
            self.poison(exc);raise

    def marker(self,stream,*,step,target,kind,observer_token,after=None):
        try:
            if observer_token is not self.observer_token or stream is not self.transfer_stream or kind not in ('predict','finish'):
                raise ValueError('Early-D2H marker observer, stream or kind differs')
            if (kind=='predict' and (after is not None or not 2<=target<=26)) or (kind=='finish' and (after is None or target!=27)):
                raise ValueError('Early-D2H marker root boundary differs')
            keys=[(step,'ffn',target-2),(step,'a',target-1)]
            if kind=='predict':keys.append((step,'z',target))
            with self.lock:
                self._reject_poisoned_locked()
                if kind=='finish':
                    root=self.root_events.get(id(after))
                    if (root is None or root['event'] is not after or root['step']!=step
                            or root['observer_token'] is not observer_token
                            or root['producer_stream'].device!=stream.device):
                        raise ValueError('Early-D2H root event provenance differs')
                items=[self.slots.get(key) for key in keys]
                if (any(item is None or not item['scheduled'] or item['marker_id'] is not None for item in items)
                        or any(items[i]['sequence']>=items[i+1]['sequence'] for i in range(len(items)-1))):
                    raise ValueError('Early-D2H marker requires ordered scheduled sources')
                snapshot=tuple((item['key'],item['generation'],item['row']) for item in items)
            with self.torch.cuda.stream(stream):
                if after is not None:stream.wait_event(after)
                event=self.torch.cuda.Event(enable_timing=False);event.record(stream)
            with self.lock:
                self._reject_poisoned_locked()
                for item in items:item['marker_id']=id(event)
                if kind=='finish':del self.root_events[id(after)]
                self.markers[id(event)]={'event':event,'kind':kind,'step':step,'target':target,
                                         'snapshot':snapshot,'after':after,'stream':stream,'claimed':False}
                self.group_events+=1
            return event
        except BaseException as exc:
            self.poison(exc);raise

    def wait_marker(self,packet,target):
        with self.lock:
            self._reject_poisoned_locked()
            marker=self.markers.get(id(packet.ready))
            if (marker is None or marker['event'] is not packet.ready
                    or marker['kind']!=packet.kind or marker['step']!=packet.step or marker['target']!=target
                    or marker['stream'] is not self.transfer_stream or marker['claimed']
                    or (packet.kind=='finish') != (marker['after'] is not None)):
                raise ValueError('Early-D2H completion marker identity or provenance differs')
            actual=[packet.m,packet.a]+([packet.z] if packet.kind=='predict' else [])
            if len(actual)!=len(marker['snapshot']):raise ValueError('Early-D2H marker length differs')
            for tensor,(key,generation,row) in zip(actual,marker['snapshot']):
                item=self.slots.get(key)
                if (item is None or item['generation']!=generation or item['row'] is not row
                        or tensor is not row or not item['scheduled'] or item['marker_id']!=id(packet.ready)
                        or item['consumer_ready']):
                    raise ValueError('Early-D2H marker slot generation or owner differs')
            marker['claimed']=True
        try:
            started=time.perf_counter_ns();packet.ready.synchronize()
            elapsed=time.perf_counter_ns()-started
            with self.lock:
                self._reject_poisoned_locked()
                if self.markers.get(id(packet.ready)) is not marker:
                    raise RuntimeError('Early-D2H marker changed during synchronization')
                for key,generation,row in marker['snapshot']:
                    item=self.slots.get(key)
                    if (item is None or item['generation']!=generation or item['row'] is not row
                            or item['marker_id']!=id(packet.ready) or item['consumer_ready']):
                        raise ValueError('Early-D2H slot changed during synchronization')
                    item['consumer_ready']=True
                del self.markers[id(packet.ready)]
                self.wait_ns+=elapsed;self.wait_count+=1
        except BaseException as exc:
            self.poison(exc);raise

    def poison(self,error):
        with self.lock:
            self.poisoned=True
            if self.poison_reason is None:
                self.poison_reason=type(error).__name__;self.poison_cause=error

    def retire_after_sync(self,stream):
        self.poison(RuntimeError('Retired after failed request'))
        if stream is not self.transfer_stream:raise ValueError('Wrong stream for failed-request drain')
        with self.lock:self.outstanding_at_retire={'slots':len(self.slots),'markers':len(self.markers),'root_events':len(self.root_events)}
        try:stream.synchronize()
        except BaseException:
            self.drain_ok=False;raise
        with self.lock:
            self.drain_ok=True;self.retired=True;self.slots.clear();self.markers.clear();self.root_events.clear()
            # The request's raised exception/actor still owns its causal chain;
            # once GPU work has drained the retired pool need not retain it.
            self.poison_cause=None

    def assert_slot(self,key,tensor):
        with self.lock:
            self._reject_poisoned_locked()
            item=self.slots.get(key)
            if item is None or item['row'] is not tensor or not item['scheduled'] or not item['consumer_ready']:
                raise ValueError('Early-D2H slot coordinate, ownership or readiness differs')
            return item

    def release(self,key,tensor):
        with self.lock:
            self._reject_poisoned_locked()
            item=self.slots.get(key)
            if item is None or item['row'] is not tensor or not item['scheduled'] or not item['consumer_ready']:
                raise ValueError('Early-D2H slot duplicate release or identity differs')
            del self.slots[key];self.free.append(item['index'])

    def audit_tensor(self,key,tensor):
        item=self.assert_slot(key,tensor)
        expected=item['source'].detach().reshape(-1).to('cpu',copy=True)
        if not self.torch.equal(tensor.view(self.torch.int16),expected.view(self.torch.int16)):
            raise RuntimeError('Early-D2H source and pinned bits differ')
        self.audit_checks+=1

    def stats(self):
        with self.lock:
            return {'capacity':self.capacity,'storage_bytes':self.storage.untyped_storage().nbytes(),
                    'max_live_slots':self.max_live,'remaining_slots':len(self.slots),'copies':self.copies,
                    'group_completion_events':self.group_events,'enqueue_wall_ns':self.enqueue_ns,
                    'consumer_wait_wall_ns':self.wait_ns,'consumer_event_waits':self.wait_count,
                    'producer_ready_events':self.copies,'audit_enabled':self.audit,'audit_checks':self.audit_checks,
                    'remaining_markers':len(self.markers),'remaining_root_events':len(self.root_events),
                    'poisoned':self.poisoned,'retired':self.retired,
                    'failure_drain_ok':self.drain_ok,'failure_reason_type':self.poison_reason,
                    'outstanding_at_retire':self.outstanding_at_retire,
                    'pin_observation_before':self.pin_before,'pin_observation_after':self.pin_after,
                    'pin_observation_at_drain':_host_pin_stats(self.torch)}


class EarlyPredictor:
    def __init__(self,inner,pool):self.inner,self.pool,self.packet,self.next=inner,pool,None,0
    def __getattr__(self,name):return getattr(self.inner,name)
    def begin_token(self,step):
        if self.packet is not None:raise ValueError('Unconsumed early-D2H packet')
        return self.inner.begin_token(step)
    def prepare(self,packet):
        try:
            if self.packet is not None:raise ValueError('Previous early-D2H packet active')
            if packet.kind=='begin':return
            if packet.kind not in ('predict','finish') or packet.ready is None:
                raise ValueError('Missing early-D2H completion marker')
            target=packet.layer if packet.kind=='predict' else 27
            if (type(target) is not int or not 2<=target<=27 or packet.m is None or packet.a is None
                    or ((packet.kind=='predict') != (packet.z is not None))):
                raise ValueError('Invalid early-D2H packet fields')
            self.pool.wait_marker(packet,target)
            for key,tensor in (((packet.step,'ffn',target-2),packet.m),((packet.step,'a',target-1),packet.a)):
                self.pool.assert_slot(key,tensor)
                if self.pool.audit:self.pool.audit_tensor(key,tensor)
            if packet.kind=='predict':
                key=(packet.step,'z',target);self.pool.assert_slot(key,packet.z)
                if self.pool.audit:self.pool.audit_tensor(key,packet.z)
            self.packet=packet;self.next=0
        except BaseException as exc:
            self.pool.poison(exc);raise
    def reveal(self,branch,layer,value):
        p=self.packet;target=p.layer if p is not None and p.kind=='predict' else 27
        expected=(('ffn',target-2,'m'),('a',target-1,'a'))
        if p is None or self.next>=2 or (branch,layer)!=(expected[self.next][0],expected[self.next][1]) or value is not getattr(p,expected[self.next][2]):
            raise ValueError('Early-D2H reveal order or slot differs')
        result=self.inner.reveal(branch,layer,value)
        owner=self.inner
        while not hasattr(owner,'current') and hasattr(owner,'inner'):owner=owner.inner
        if owner.current[(branch,layer)].is_pinned():raise RuntimeError('CPU history unexpectedly retains pinned slot')
        self.pool.release((p.step,branch,layer),value);self.next+=1;return result
    def first(self,layer,z):
        p=self.packet
        if p is None or p.kind!='predict' or self.next!=2 or p.layer!=layer or p.z is not z:
            raise ValueError('Early-D2H prediction trigger differs')
        result=self.inner.first(layer,z);self.pool.release((p.step,'z',layer),z)
        self.packet=None;self.next=0;return result
    def finish_token(self):
        if self.packet is None or self.packet.kind!='finish' or self.next!=2:
            raise ValueError('Early-D2H Token cannot publish before its tail')
        result=self.inner.finish_token();self.packet=None;self.next=0;return result


class EarlyPacketActor(CpuPacketActor):
    def __init__(self,predictor,stream,*,lease_path,audit=False,capacity=CAPACITY,**kwargs):
        self.observer_token=object()
        self.pool=SlotPool(transfer_stream=stream,observer_token=self.observer_token,capacity=capacity,audit=audit)
        self.early_predictor=EarlyPredictor(predictor,self.pool)
        self.early_stream=stream
        super().__init__(self.early_predictor,stream,lease_path=lease_path,
                         prepare=self.early_predictor.prepare,**kwargs)
    def finish(self):
        try:
            rows,stats=super().finish();stats['early_d2h']=self.pool.stats()
            if (stats['early_d2h']['remaining_slots'] or stats['early_d2h']['remaining_markers'] or stats['early_d2h']['remaining_root_events']
                    or stats['early_d2h']['poisoned'] or self.early_predictor.packet is not None):
                raise RuntimeError('Early-D2H slot, marker or packet survived full drain')
            return rows,stats
        except BaseException as error:
            self.pool.poison(error)
            had_active_packet=self.early_predictor.packet is not None
            try:self.pool.retire_after_sync(self.early_stream)
            except BaseException as drain_error:
                self.last_failure={'drain_error_type':type(drain_error).__name__,
                    'had_active_packet':had_active_packet,'actor_packet_cleared':False,'pool':self.pool.stats()}
                raise error from drain_error
            self.early_predictor.packet=None;self.early_predictor.next=0
            self.last_failure={'drain_error_type':None,'had_active_packet':had_active_packet,
                               'actor_packet_cleared':True,'pool':self.pool.stats()}
            raise


class EarlyPacketObserver(CpuPacketCloneObserver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not isinstance(self.actor,EarlyPacketActor):raise ValueError('Early observer requires early actor')
        self.pool=self.actor.pool;self.transfer_stream=self.actor.early_stream;self.observer_token=self.actor.observer_token
    def _stage(self,kind,layer,tensor):
        clone,size=self._hold(tensor)
        key=(self.step,kind,layer)
        row=self.pool.schedule(key,clone,producer_stream=self.torch.cuda.current_stream(),
                               transfer_stream=self.transfer_stream,observer_token=self.observer_token)
        return row,size
    def _branch(self,branch,layer):
        def hook(module,args,output):
            if self.phase=='decode':
                key=(branch,layer)
                if key in self._branches:raise RuntimeError('Duplicate early branch')
                self._branches[key]=self._stage(branch,layer,self._tensor_output(output))
                if len(self._branches)>2:raise RuntimeError('Too many pending early branches')
            return None
        return hook
    def _norm(self,source):
        def hook(module,args,kwargs):
            if self.phase!='decode':return None
            target=source+1
            if target in self._seen_first:raise RuntimeError('Duplicate early E0 trigger')
            self._seen_first.add(target);trigger=self._marker()
            z,zb=self._stage('z',target,self._hidden_input(args,kwargs))
            m,a,branch_bytes=self._take(target)
            ready=self.pool.marker(self.transfer_stream,step=self.step,target=target,kind='predict',observer_token=self.observer_token)
            self.boundaries[(self.step,target)]={'first_trigger':trigger}
            self._submit('predict',layer=target,m=m,a=a,z=z,ready=ready,
                         snapshot_bytes=branch_bytes+zb,branch_bytes=branch_bytes)
            return None
        return hook
    def _post(self,module,args,kwargs,output):
        if self.phase=='prefill':self.prefill_end_event=self._marker();return None
        if self.phase!='decode':return None
        if self._seen_first!=set(self.targets) or self._seen_gate!=set(self.targets):
            raise RuntimeError('Incomplete native target boundaries')
        m,a,branch_bytes=self._take(27)
        token_done=self.pool.record_root(step=self.step,producer_stream=self.torch.cuda.current_stream(),observer_token=self.observer_token)
        ready=self.pool.marker(self.transfer_stream,step=self.step,target=27,kind='finish',after=token_done,observer_token=self.observer_token)
        self._submit('finish',m=m,a=a,ready=ready,snapshot_bytes=branch_bytes,branch_bytes=branch_bytes)
        return None


@contextlib.contextmanager
def early_d2h_transport(enabled,*,audit=False,capacity=CAPACITY,actor_sink=None):
    from . import local_single_async,local_single_cpu_actor
    observer,factory=local_single_async.SingleDecodeObserver,local_single_cpu_actor.make_cpu_actor
    def make(predictor,stream,*,lease_path,**kwargs):
        if not lease_path:raise ValueError('Guard lease required')
        actor=EarlyPacketActor(predictor,stream,lease_path=lease_path,audit=audit,capacity=capacity,**kwargs)
        if actor_sink is not None:actor_sink.append(actor)
        return actor
    if enabled:
        local_single_async.SingleDecodeObserver=EarlyPacketObserver
        local_single_cpu_actor.make_cpu_actor=make
    try:yield
    finally:
        local_single_async.SingleDecodeObserver=observer
        local_single_cpu_actor.make_cpu_actor=factory
