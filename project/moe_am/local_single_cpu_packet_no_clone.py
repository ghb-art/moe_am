"""Audited DeepSeek no-clone observer for the existing CPU packet actor.

The inherited V2 source/dispatch/hook audit and producer record_stream rules
remain mandatory. CPU prediction, D2H, cached leases and packet timing are not
changed. No-clone is limited to the already-audited fixed eager decoder.
"""
from __future__ import annotations

import functools
from pathlib import Path
import types

from .local_single_cpu_actor import CachedLease
from .local_single_cpu_packet import CpuPacketActor
from .local_single_packet import PacketActor,PacketObserver,prepare_packet


def _checked_prepare_code():
    found=[x for x in CpuPacketActor.__init__.__code__.co_consts
           if isinstance(x,types.CodeType) and x.co_name=='checked']
    if len(found)!=1:raise RuntimeError('Reviewed CPU packet lease wrapper is missing')
    return found[0]


class CpuPacketNoCloneObserver(PacketObserver):
    """Reuse V2 no-clone model audit and strictly verify CPU packet actor."""
    def _actor_check(self):
        actor=self.actor;fn=getattr(actor,'prepare',None)
        if (type(actor) is not CpuPacketActor or getattr(actor,'_packet_stream',None) is not self.prediction_stream
                or getattr(getattr(actor,'submit',None),'__func__',None) is not PacketActor.submit
                or getattr(fn,'__code__',None) is not _checked_prepare_code()
                or actor.closed or actor.error is not None or not actor.worker.is_alive()
                or type(actor.limit) is not int or not 0<actor.limit<=1<<30
                or type(actor.max_messages) is not int or not 0<actor.max_messages<=32768
                or type(getattr(actor,'cached_lease',None)) is not CachedLease
                or getattr(getattr(actor.cached_lease,'check',None),'__func__',None) is not CachedLease.check
                or not self.lease_path or actor.cached_lease.path!=Path(self.lease_path)):
            raise RuntimeError('No-clone CPU observer requires the exact bounded guarded actor')
        names=fn.__code__.co_freevars;cells=fn.__closure__ or ()
        if len(names)!=len(cells):raise RuntimeError('CPU packet guard closure differs')
        closure={name:cell.cell_contents for name,cell in zip(names,cells)}
        prepare=closure.get('transfer_prepare')
        if (set(closure)!={'self','transfer_prepare'} or closure['self'] is not actor
                or not isinstance(prepare,functools.partial) or prepare.func is not prepare_packet
                or prepare.args!=(self.prediction_stream,) or prepare.keywords not in (None,{})):
            raise RuntimeError('CPU packet stream/lease closure differs from reviewed implementation')
