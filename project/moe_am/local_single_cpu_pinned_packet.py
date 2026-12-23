"""Causal CPU packet transport using a single three-vector pinned slot.

One actor owns the slot and reuses it only after one stream completion event.
The model's CPU predictor, history, native routing and result endpoint remain
unchanged.  This module is opt-in and never alters existing modules globally.
"""
from __future__ import annotations
import contextlib
from pathlib import Path
from .local_single_cpu_packet import CpuPacketActor
from .local_single_packet import prepare_packet

HIDDEN=2048


def _host_pin_stats(torch):
    values={}
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(('VmLck:','VmPin:','VmRSS:')):
                key,val,*_=line.split();values[key.rstrip(':')]=int(val)*1024
    except (OSError,ValueError):
        pass
    # This API is not present in every pinned runtime; report unavailable,
    # rather than replacing missing OS/driver observations with zero.
    try:
        fn=getattr(torch.cuda.memory,'host_memory_stats',None)
        stats=fn() if fn else None
        values['torch_host_allocator']={str(k):int(v) for k,v in stats.items()
            if isinstance(v,int) and ('bytes' in str(k) or 'allocation' in str(k))} if stats is not None else None
    except Exception as exc:
        values['torch_host_allocator']=None;values['torch_host_allocator_error']=type(exc).__name__
    return values


class PinnedPacketTransfer:
    """Synchronous CPU consumer, one async D2H group per legal E0 packet."""
    def __init__(self,stream,*,torch_module=None,preparer=prepare_packet,audit=False):
        if torch_module is None:
            import torch as torch_module
        self.torch,self.stream,self.preparer=torch_module,stream,preparer
        self.before=_host_pin_stats(torch_module)
        self.slots={name:torch_module.empty((HIDDEN,),dtype=torch_module.bfloat16,device='cpu',pin_memory=True)
                    for name in ('m','a','z')}
        if any(not value.is_pinned() or value.numel()!=HIDDEN for value in self.slots.values()):
            raise RuntimeError('Required bounded pinned CPU storage is unavailable')
        storage={(x.untyped_storage().data_ptr(),x.untyped_storage().nbytes()) for x in self.slots.values()}
        if len(storage)!=3 or sum(n for _,n in storage)!=3*HIDDEN*2:
            raise RuntimeError('Pinned slot storage differs from the fixed 12 KiB capacity')
        self.storage_bytes=sum(n for _,n in storage)
        self.done=torch_module.cuda.Event(enable_timing=False)
        self.after=_host_pin_stats(torch_module)
        self.active=None;self.stage=0;self.groups=0;self.copies=0;self.waits=0
        self.audit=bool(audit);self.audit_checks=0

    def prepare(self,packet):
        if self.active is not None:raise RuntimeError('Previous staging packet not consumed')
        self.preparer(self.stream,packet)
        if packet.kind=='begin':return
        if packet.kind not in ('predict','finish') or packet.m is None or packet.a is None:
            raise ValueError('Incomplete packet for pinned staging')
        if (packet.kind=='predict') != (packet.z is not None):
            raise ValueError('Pinned packet z does not match trigger')
        sources={'m':packet.m,'a':packet.a}
        if packet.z is not None:sources['z']=packet.z
        for name,source in sources.items():
            if (not isinstance(source,self.torch.Tensor) or source.device.type!='cuda'
                    or source.dtype!=self.torch.bfloat16 or source.numel()!=HIDDEN):
                raise ValueError('Pinned staging expects one native CUDA BF16 vector')
        for name,source in sources.items():
            self.slots[name].copy_(source.detach().reshape(-1),non_blocking=True)
            self.copies+=1
        self.done.record(self.stream)
        self.done.synchronize();self.waits+=1;self.groups+=1
        if self.audit:
            for name,source in sources.items():
                expected=source.detach().reshape(-1).to('cpu',copy=True)
                if not self.torch.equal(self.slots[name].view(self.torch.int16),expected.view(self.torch.int16)):
                    raise RuntimeError('Pinned D2H bits differ from source')
                self.audit_checks+=1
        self.active=packet;self.stage=0

    def consume(self,name,source):
        packet=self.active
        expected=('m','a','z') if packet is not None and packet.kind=='predict' else ('m','a')
        if (packet is None or self.stage>=len(expected) or expected[self.stage]!=name
                or getattr(packet,name) is not source):
            raise ValueError('Pinned staging consume order or source differs')
        self.stage+=1
        return self.slots[name]

    def require_complete(self):
        expected=3 if self.active is not None and self.active.kind=='predict' else 2
        if self.active is None or self.stage!=expected:
            raise ValueError('Pinned staging completed before all legal fields were consumed')

    def complete(self):
        self.require_complete()
        self.active=None;self.stage=0

    def stats(self):
        return {'pinned_storage_bytes':self.storage_bytes,'pinned_slots':len(self.slots),
                'pin_observation_before':self.before,'pin_observation_after':self.after,
                'pin_observation_at_drain':_host_pin_stats(self.torch),
                'd2h_packet_groups':self.groups,'nonblocking_copies':self.copies,
                'completion_event_waits':self.waits,'active_at_finish':self.active is not None,
                'audit_enabled':self.audit,'audit_bitwise_checks':self.audit_checks,
                'note':'Storage size and is_pinned are observed; process VmPin/VmLck and optional driver allocator counters may not expose all CUDA-locked pages.'}


class PinnedPredictor:
    """Convert only this actor's packet inputs; original predictor owns copies."""
    def __init__(self,inner,transfer):self.inner,self.transfer=inner,transfer
    def __getattr__(self,name):return getattr(self.inner,name)
    def begin_token(self,step):
        if self.transfer.active is not None:raise ValueError('Unfinished prior packet')
        return self.inner.begin_token(step)
    def reveal(self,branch,layer,value):
        name='m' if branch in ('m','ffn') else branch
        result=self.inner.reveal(branch,layer,self.transfer.consume(name,value))
        key=('ffn' if branch=='m' else branch,layer)
        owner=self.inner
        while not hasattr(owner,'current') and hasattr(owner,'inner'):
            owner=owner.inner
        owned=owner.current[key]
        if owned.is_pinned():
            raise RuntimeError('Original CPU history unexpectedly retained pinned storage')
        return result
    def first(self,layer,z):
        ready=self.transfer.consume('z',z)
        self.transfer.require_complete()
        result=self.inner.first(layer,ready)
        self.transfer.complete()
        return result
    def finish_token(self):
        self.transfer.require_complete()
        result=self.inner.finish_token()
        self.transfer.complete()
        return result


class PinnedCpuPacketActor(CpuPacketActor):
    def __init__(self,predictor,stream,*,lease_path,audit=False,**kwargs):
        self.transfer=PinnedPacketTransfer(stream,audit=audit)
        super().__init__(PinnedPredictor(predictor,self.transfer),stream,lease_path=lease_path,
                         prepare=self.transfer.prepare,**kwargs)
    def finish(self):
        rows,stats=super().finish()
        stats['pinned_d2h']=self.transfer.stats()
        if stats['pinned_d2h']['active_at_finish']:raise RuntimeError('Pinned packet left active after drain')
        return rows,stats


@contextlib.contextmanager
def pinned_packet_actor(enabled,*,audit=False):
    """Scope factory swap to one drained trial; preserve original factory."""
    from . import local_single_cpu_actor
    previous=local_single_cpu_actor.make_cpu_actor
    def factory(predictor,stream,*,lease_path,**kwargs):
        if not lease_path:raise ValueError('A guarded live lease is required')
        return PinnedCpuPacketActor(predictor,stream,lease_path=lease_path,audit=audit,**kwargs)
    if enabled:local_single_cpu_actor.make_cpu_actor=factory
    try:yield
    finally:local_single_cpu_actor.make_cpu_actor=previous
