"""CPU prediction with causal composite packets and original clone policy.

The fixed model's producer still clones each observed tensor. Only the FIFO
transport and GPU-ready event are combined per E0 target. Existing native gate
timing markers, CPU routing arithmetic and completed-token cutoff are retained.
"""
from __future__ import annotations

import functools

from .local_single_async import SingleDecodeObserver
from .local_single_cpu_actor import CachedLease
from .local_single_packet import PacketActor,PacketObserver,prepare_packet


class CpuPacketActor(PacketActor):
    """Same bounded FIFO and CPU-ready IDs as packet actor, cached live lease."""
    def __init__(self,predictor,stream,*,lease_path,max_pending_bytes=1 << 30,max_messages=32768,
                 prepare=None):
        self.cached_lease=CachedLease(lease_path)
        transfer_prepare=prepare or functools.partial(prepare_packet,stream)
        def checked(packet):
            self.cached_lease.check()
            transfer_prepare(packet)
            if packet.kind in ('predict','finish'):
                self.cached_lease.check()
        # PacketActor's check_lease(None) is a no-op; checked() performs the
        # exact CPU baseline's per-message cached lease and post-wait checks.
        super().__init__(predictor,prepare=checked,lease_path=None,
                         max_pending_bytes=max_pending_bytes,max_messages=max_messages)
        self._packet_stream=stream

    def finish(self):
        rows,stats=super().finish()
        stats['lease_cache']=dict(self.cached_lease.stats)
        stats['external_guard_required']=True
        stats['lease_check_policy']='cached lease checked per packet; prediction/finish rechecked after event wait'
        return rows,stats


class CpuPacketCloneObserver(SingleDecodeObserver):
    """Retain cloned snapshots and all timing markers, combine only transport."""
    _branch=PacketObserver._branch
    _norm=PacketObserver._norm
    _take=PacketObserver._take
    _post=PacketObserver._post
    _submit=PacketObserver._submit

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.targets!=tuple(range(2,27)):
            raise ValueError('CPU packet protocol requires all target layers 2 through 26')
        self._branches={}

    def _pre(self,module,args,kwargs):
        if self._branches:
            raise RuntimeError('Previous token has unsubmitted branch snapshots')
        return super()._pre(module,args,kwargs)

    def _hold(self,tensor):
        # Same type, dtype and shape contract and same producer-stream clone
        # as SingleDecodeObserver._copy. The marker is recorded once for the
        # complete packet at E0 instead of once per individual branch.
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size'])):
            raise RuntimeError('One native BF16 CUDA branch vector is required')
        value=tensor.detach().clone()
        return value,value.numel()*value.element_size()


def make_cpu_packet_actor(predictor,stream,*,lease_path,**kwargs):
    if not lease_path:raise ValueError('A guarded live lease is required')
    return CpuPacketActor(predictor,stream,lease_path=lease_path,**kwargs)
