"""Single-stream serial Graph bridge; independent from prior actor workers.

Only the original synchronous CPU-ID boundary is supported. Source and token
completion markers must originate inside the explicitly wrapped native hooks.
"""
from __future__ import annotations
import contextlib
from .local_single_packet import Packet
from .local_single_graph_benchmark import FastGraphRequest,AuditedFastGraphRequest

LAYERS=tuple(range(2,27))


class SerialOrigin:
    def __init__(self):self.current=None
    @contextlib.contextmanager
    def scope(self,kind,layer=None):
        if self.current is not None:raise RuntimeError('Nested or forged serial source hook')
        self.current=(kind,layer)
        try:yield
        finally:self.current=None
    def require(self,kind,layer=None):
        if self.current!=(kind,layer):raise ValueError('Prediction called outside its authentic native hook')


class SerialGraphRequest:
    def __init__(self,graphs,coordinates,record,torch,stream,origin,*,audit_callback=None):
        self.graphs,self.torch,self.stream,self.origin=graphs,torch,stream,origin
        self.request_id=str(record['id']);self.step=None;self.next_step=0;self.current={}
        self.poisoned=False
        self.bridge=(AuditedFastGraphRequest(graphs,coordinates,record,torch,audit_callback) if audit_callback
                     else FastGraphRequest(graphs,coordinates,record,torch))
    def poison(self):self.poisoned=True;self.bridge.poison()
    def _run(self,fn):
        if self.poisoned:raise RuntimeError('Serial Graph request poisoned')
        try:return fn()
        except BaseException:self.poison();raise
    def _marker(self):
        current=self.torch.cuda.current_stream(device=self.stream.device)
        if current!=self.stream:raise RuntimeError('Native producer left the single owning stream')
        event=self.torch.cuda.Event(enable_timing=False);event.record(self.stream);return event
    def begin_token(self,step):
        def op():
            self.origin.require('root_pre')
            if self.step is not None or step!=self.next_step:raise ValueError('Unexpected serial token start')
            packet=Packet('begin',step);self.bridge.set_packet(packet);self.bridge.begin_token(step)
            self.step=step;self.current={}
        return self._run(op)
    def reveal(self,branch,layer,value):
        def op():
            kind='ffn' if branch=='m' else branch
            if self.step is None or kind not in ('a','ffn') or type(layer) is not int:
                raise ValueError('Invalid real branch reveal')
            self.origin.require('attention' if kind=='a' else 'moe',layer)
            key=(kind,layer)
            if key in self.current:raise ValueError('Native branch repeated')
            self.current[key]=value
        return self._run(op)
    def first(self,layer,z):
        def op():
            self.origin.require('norm_pre',layer-1)
            if self.step is None or layer not in LAYERS:raise ValueError('Invalid E0 target')
            m=self.current[('ffn',layer-2)];a=self.current[('a',layer-1)]
            ready=self._marker();packet=Packet('predict',self.step,layer=layer,m=m,a=a,z=z,ready=ready)
            self.bridge.set_packet(packet);self.bridge.reveal('ffn',layer-2,m);self.bridge.reveal('a',layer-1,a)
            return self.bridge.first(layer,z)
        return self._run(op)
    def finish_token(self):
        def op():
            self.origin.require('root_post')
            required={('a',l) for l in range(1,27)}|{('ffn',l) for l in range(26)}
            if self.step is None or set(self.current)!=required:raise ValueError('Token branches incomplete')
            m=self.current[('ffn',25)];a=self.current[('a',26)];ready=self._marker()
            packet=Packet('finish',self.step,m=m,a=a,ready=ready)
            self.bridge.set_packet(packet);self.bridge.reveal('ffn',25,m);self.bridge.reveal('a',26,a)
            self.bridge.finish_token();self.step=None;self.next_step+=1;self.current={}
        return self._run(op)


def origin_observer_class(base,origin):
    """Preserve existing observer logic while tagging source-hook provenance."""
    class OriginObserver(base):
        def pre(self,*args,**kwargs):
            with origin.scope('root_pre'):return super().pre(*args,**kwargs)
        def post(self,*args,**kwargs):
            with origin.scope('root_post'):return super().post(*args,**kwargs)
        def _wrap(self,kind,layer,fn):
            def hook(*args,**kwargs):
                with origin.scope(kind,layer):return fn(*args,**kwargs)
            return hook
        def attention(self,layer):return self._wrap('attention',layer,super().attention(layer))
        def moe(self,layer):return self._wrap('moe',layer,super().moe(layer))
        def norm_pre(self,layer):return self._wrap('norm_pre',layer,super().norm_pre(layer))
    return OriginObserver


def bind_graphs_to_model_stream(graphs,capture_stream,model_stream):
    """Transfer ownership only after capture stream has fully drained."""
    if capture_stream.device!=model_stream.device:raise ValueError('Capture and model CUDA devices differ')
    if any(g.stream!=capture_stream or g.schedule.step is not None for g in graphs.values()):
        raise ValueError('Graph is not idle on its capture stream')
    capture_stream.synchronize();model_stream.wait_stream(capture_stream)
    for graph in graphs.values():graph.stream=model_stream
    return {'capture_drained':True,'same_device':True,'replay_stream_is_native_model_stream':True,
            'note':'Previous capture completed before ownership transfer; graph replay is not a separate actor stream.'}
