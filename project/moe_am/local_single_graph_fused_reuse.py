"""Serial fused Graph with one request-owned reusable E0 producer event.

Only the original blocking Graph.first CPU-ID boundary is supported. The
root-post completion marker stays separate. No actor, timing event or D2H
consumer event may use this object.
"""
from __future__ import annotations
import threading
from .local_single_graph import SingleLayerGraph
from .local_single_graph_serial import SerialGraphRequest,LAYERS
from .local_single_graph_fused_stage import SwitchFusedStageGraph


def validate_serial_graphs(graphs):
    if (set(graphs)!=set(LAYERS) or any(type(g) is not SwitchFusedStageGraph or
            type(g).first is not SingleLayerGraph.first or g.mode!='fused' for g in graphs.values())):
        raise ValueError('Reuse requires the audited fused Graph and blocking CPU-ID first')
    return True


class ReusableE0SerialGraphRequest(SerialGraphRequest):
    def __init__(self,graphs,coordinates,record,torch,stream,origin,*,audit_callback=None):
        validate_serial_graphs(graphs)
        super().__init__(graphs,coordinates,record,torch,stream,origin,audit_callback=audit_callback)
        try:
            self.owner_thread=threading.get_ident()
            if torch.cuda.current_stream(device=stream.device)!=stream:
                raise RuntimeError('Reuse must be created on the native model stream')
            self.e0_event=torch.cuda.Event(enable_timing=False)
            self.e0_records=0;self.root_records=0;self._event_inflight=False;self._expected_layer=None
        except BaseException:
            self.poison();raise

    def _marker(self):
        current=self.torch.cuda.current_stream(device=self.stream.device)
        if threading.get_ident()!=self.owner_thread or current!=self.stream:
            raise RuntimeError('Producer marker is not on its owner model thread/stream')
        scope=self.origin.current
        if scope is not None and scope[0]=='norm_pre':
            if (self._event_inflight or self._expected_layer is None or
                    scope!=('norm_pre',self._expected_layer-1)):
                raise RuntimeError('E0 marker cannot be rerecorded before CPU delivery')
            self.e0_event.record(self.stream);self._event_inflight=True;self.e0_records+=1
            return self.e0_event
        if scope!=('root_post',None) or self._event_inflight:
            raise RuntimeError('Only an independent root-post marker is allowed')
        result=super()._marker();self.root_records+=1
        return result

    def first(self,layer,z):
        if self._expected_layer is not None or self._event_inflight:
            self.poison();raise RuntimeError('Reusable E0 producer event is already in use')
        self._expected_layer=layer
        try:
            result=super().first(layer,z)
            ids=result.get('ids') if isinstance(result,dict) else None
            if (not self._event_inflight or not isinstance(ids,list) or len(ids)!=6 or
                    len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids)):
                raise RuntimeError('Original blocking CPU-ID delivery did not complete')
            self._event_inflight=False
            return result
        except BaseException:
            self.poison();raise
        finally:self._expected_layer=None
