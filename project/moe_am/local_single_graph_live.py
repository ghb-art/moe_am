"""Research-only 25-layer graph replay bridge for one causal packet stream.

The actual producer event is supplied by a source-audited observer and guarded
packet actor. This bridge alone cannot authenticate event provenance: the live
worker must bind every packet to its owning observer and real root post hook.
"""
from __future__ import annotations
import contextlib
from .local_single_packet import Packet

LAYERS = tuple(range(2, 27))
REASONS = {0: None, 1: 'zero_query', 2: 'nonfinite_query', 3: 'no_history',
           4: 'no_valid_candidate', 5: 'nonfinite_composed_state'}


class GraphLiveRequest:
    """One request, one packet worker/stream; no partially published reuse."""
    def __init__(self, graphs, coordinates, request_id, group, *, audit_callback=None,execution_context=None):
        if set(graphs) != set(LAYERS) or not request_id or not group:
            raise ValueError('Exactly the 25 audited layer graphs and identities required')
        self.graphs, self.coordinates = graphs, list(coordinates)
        self.request_id, self.group, self.audit_callback = request_id, group, audit_callback
        self.execution_context=execution_context or contextlib.nullcontext
        self.packet = None; self.step = None; self.predicted = set(); self.staged = set()
        self.poisoned = False; self.next_step = 0
        try:
            with self.execution_context():
                for layer in LAYERS: graphs[layer].reset_request(request_id, group)
        except BaseException:
            self.poison()
            raise

    def _checked(self, function):
        if self.poisoned: raise RuntimeError('Graph request is poisoned')
        try:
            with self.execution_context():return function()
        except BaseException:
            self.poison()
            raise

    def poison(self):
        """Invalidate every layer, even after a partially submitted publish."""
        self.poisoned = True
        for graph in self.graphs.values():
            graph.poisoned = True
            graph.schedule.poison()

    def set_packet(self, packet):
        def run():
            if not isinstance(packet, Packet) or packet.kind not in ('begin', 'predict', 'finish'):
                raise ValueError('Invalid Graph packet')
            if type(packet.step) is not int or packet.step != self.next_step:
                raise ValueError('Packet request token mismatch')
            if packet.kind != 'begin' and packet.ready is None:
                raise ValueError('Packet producer completion event missing')
            self.packet = packet
        return self._checked(run)

    def begin_token(self, step):
        def run():
            if self.packet is None or self.packet.kind != 'begin' or self.step is not None or step != self.next_step:
                raise ValueError('Invalid request begin token')
            for layer in LAYERS: self.graphs[layer].begin_token(step)
            self.step = step; self.predicted.clear(); self.staged.clear()
        return self._checked(run)

    def reveal(self, branch, layer, value):
        def run():
            packet = self.packet
            canonical = 'ffn' if branch == 'm' else branch
            if (self.step is None or packet is None or packet.kind not in ('predict', 'finish')
                    or canonical not in ('a', 'ffn')
                    or value is not (packet.a if canonical == 'a' else packet.m)):
                raise ValueError('Branch must be the currently authenticated packet value')
            target = packet.layer if packet.kind == 'predict' else 27
            if layer != (target-1 if canonical == 'a' else target-2):
                raise ValueError('Branch physical layer differs from packet')
            # Current packet completes the previous target before predicting
            # this target; all downstream consumers stay on the owning stream.
            late = layer if canonical == 'a' else layer+1
            early = layer+1 if canonical == 'a' else layer+2
            if late in self.graphs:
                graph = self.graphs[late]
                graph.reveal(canonical, layer, value, producer_ready=packet.ready)
                if {('a', late), ('ffn', late-1)} <= graph.schedule.revealed:
                    if late in self.staged: raise ValueError('Duplicate staged graph layer')
                    graph.stage(); self.staged.add(late)
            if early in self.graphs:
                self.graphs[early].reveal(canonical, layer, value, producer_ready=packet.ready)
        return self._checked(run)

    def first(self, layer, z):
        def run():
            packet=self.packet
            if (self.step is None or packet is None or packet.kind!='predict' or packet.layer!=layer
                    or z is not packet.z or layer in self.predicted):
                raise ValueError('Prediction is not the legal packet trigger')
            result=self.graphs[layer].first(z,producer_ready=packet.ready)
            area,index,reason,count=(int(x.item()) for x in
                (result.area,result.index,result.reason,result.valid_candidates))
            if area==0:
                rid,step=self.coordinates[index];candidate={'request_id':rid,'decode_step':step}
            elif area==1:candidate={'request_id':self.request_id,'decode_step':index}
            elif area==-1:candidate=None
            else:raise ValueError('Unknown Graph history area')
            if reason not in REASONS:raise ValueError('Unknown Graph fallback reason')
            value={'ids':result.ids,'state':result.state,'candidate':candidate,
                   'fallback_reason':REASONS[reason], 'raw_candidates':result.raw_candidates,
                   'valid_candidates':count}
            self.predicted.add(layer)
            if self.audit_callback is not None:self.audit_callback(self.step,layer,'first',value)
            return value
        return self._checked(run)

    def finish_token(self):
        def run():
            packet=self.packet
            if (self.step is None or packet is None or packet.kind!='finish' or packet.ready is None
                    or self.predicted!=set(LAYERS) or self.staged!=set(LAYERS)):
                raise ValueError('Cannot publish incomplete token')
            # Finish packet is emitted only by the actual root post-hook and
            # authenticated by the worker's observer ledger before this call.
            for layer in LAYERS:self.graphs[layer].publish(packet.ready)
            self.step=None;self.next_step+=1;self.packet=None
        return self._checked(run)


class PacketLedger:
    """Bind each packet to one audited hook, producer stream and root token."""
    def __init__(self, request_id, producer_stream):
        import threading
        self.request_id=str(request_id);self.producer_stream=int(producer_stream)
        self.lock=threading.Lock();self.pending={};self.registered=0;self.claimed=0
        self.by_kind={'begin':0,'predict':0,'finish':0}
    def register(self,packet,*,hook,producer_stream):
        expected={'begin':'root_pre','predict':'source_norm','finish':'root_post'}
        if (not isinstance(packet,Packet) or packet.kind not in expected or expected[packet.kind]!=hook
                or int(producer_stream)!=self.producer_stream or type(packet.step) is not int
                or packet.step<0 or (packet.kind!='begin' and packet.ready is None)):
            raise ValueError('Unauthenticated packet hook or producer event')
        with self.lock:
            key=id(packet)
            if key in self.pending:raise ValueError('Duplicate packet identity')
            self.pending[key]=(packet,hook,self.request_id,self.producer_stream)
            self.registered+=1;self.by_kind[packet.kind]+=1
    def claim(self,packet):
        with self.lock:
            entry=self.pending.pop(id(packet),None)
            if entry is None or entry[0] is not packet:
                raise ValueError('Packet was not registered by the actual observer')
            self.claimed+=1
    def complete(self):
        with self.lock:
            if self.pending or self.registered!=self.claimed:
                raise ValueError('Observer packet ledger has unconsumed events')
            return {'request_id':self.request_id,'producer_stream':self.producer_stream,
                    'registered':self.registered,'claimed':self.claimed,'by_kind':dict(self.by_kind)}


def prepare_graph_packet(stream,ledger,predictor,packet):
    from .local_single_packet import prepare_packet
    ledger.claim(packet)
    # This waits on the actual observer-recorded packet event; finish waits
    # synchronously for the audited root-post event, as in PacketActor v1.
    prepare_packet(stream,packet)
    predictor.set_packet(packet)


def make_graph_actor(predictor,stream,ledger,**kwargs):
    import functools
    from .local_single_packet import PacketActor
    actor=PacketActor(predictor,prepare=functools.partial(prepare_graph_packet,stream,ledger,predictor),**kwargs)
    actor._packet_stream=stream;actor._graph_ledger=ledger
    return actor


def graph_observer_class():
    """Build observer lazily; preserve the frozen source-audited model hooks."""
    import functools
    import time
    from .local_single_packet import PacketActor,PacketObserver
    class GraphPacketObserver(PacketObserver):
        def __init__(self,*args,ledger,**kwargs):
            self.ledger=ledger;self._hook_context=None
            super().__init__(*args,**kwargs)
        def _actor_check(self):
            actor=self.actor;prepare=getattr(actor,'prepare',None)
            if getattr(actor,'error',None) is not None:
                from .common import BusinessBusy
                if isinstance(actor.error,BusinessBusy):raise actor.error
                raise RuntimeError('Graph packet actor failed') from actor.error
            if (type(actor) is not PacketActor or actor._graph_ledger is not self.ledger
                    or actor._packet_stream is not self.prediction_stream
                    or getattr(getattr(actor,'submit',None),'__func__',None) is not PacketActor.submit
                    or not isinstance(prepare,functools.partial) or prepare.func is not prepare_graph_packet
                    or prepare.args!=(self.prediction_stream,self.ledger,actor.predictor)
                    or prepare.keywords not in (None,{}) or actor.closed
                    or not actor.worker.is_alive() or not 0<actor.limit<=1<<30
                    or not 0<actor.max_messages<=32768):
                raise RuntimeError('Graph observer requires its authenticated bounded live actor')
        def _submit(self,kind,**kwargs):
            packet=Packet(kind,self.step,enqueue_ns=time.perf_counter_ns(),**kwargs)
            current=self.torch.cuda.current_stream(device=self.prediction_stream.device)
            self.ledger.register(packet,hook=self._hook_context,producer_stream=int(current.cuda_stream))
            self.actor.submit(packet)
        def _pre(self,module,args,kwargs):
            self._hook_context='root_pre'
            try:return super()._pre(module,args,kwargs)
            finally:self._hook_context=None
        def _norm(self,source):
            hook=super()._norm(source)
            def wrapped(module,args,kwargs):
                self._hook_context='source_norm'
                try:return hook(module,args,kwargs)
                finally:self._hook_context=None
            return wrapped
        def _post(self,module,args,kwargs,output):
            self._hook_context='root_post'
            try:return super()._post(module,args,kwargs,output)
            finally:self._hook_context=None
    return GraphPacketObserver
