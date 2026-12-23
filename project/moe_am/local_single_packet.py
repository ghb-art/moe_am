"""Experimental causal packet observer and bounded single prediction actor.

This independent candidate is not installed into any existing worker.  It is
limited to the source-audited no-clone DeepSeek path.  Prediction never mutates
the model, and each packet preserves the original E0 trigger and deadline.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import queue
import threading
import time

from .common import BusinessBusy, check_lease
from .history_live_queue import QueueOverflow
from .local_single_async import SingleDecodeObserver
from .local_single_no_clone import NoCloneObserver, _hook_snapshot
from .local_single_no_clone_v2 import NoCloneObserverV2, audit_model_v2, check_dispatch_unchanged


@dataclass(frozen=True)
class Packet:
    kind: str
    step: int
    layer: int | None = None
    a: object = None
    m: object = None
    z: object = None
    ready: object = None
    enqueue_ns: int = 0
    snapshot_bytes: int = 0
    branch_bytes: int = 0


def prepare_packet(stream, packet):
    """Keep one producer event and all three tensor lifetimes on worker stream."""
    import torch
    torch.cuda.set_device(stream.device)
    torch.cuda.set_stream(stream)
    if packet.ready is not None:
        if packet.kind == 'finish':
            packet.ready.synchronize()
        else:
            stream.wait_event(packet.ready)
    for tensor in (packet.m, packet.a, packet.z):
        if isinstance(tensor, torch.Tensor) and tensor.device.type == 'cuda':
            tensor.record_stream(stream)


class PacketActor:
    """FIFO with no speculative reveal and no dropped or unbounded work."""
    def __init__(self, predictor, *, prepare=None, lease_path=None,
                 max_pending_bytes=1 << 30, max_messages=32768):
        if (type(max_pending_bytes) is not int or not 0 < max_pending_bytes <= 1 << 30
                or type(max_messages) is not int or not 0 < max_messages <= 32768):
            raise ValueError('Positive bounded packet limits required')
        self.predictor, self.prepare, self.lease_path = predictor, prepare or (lambda _: None), lease_path
        self.limit, self.max_messages = max_pending_bytes, max_messages
        self.q, self.lock = queue.Queue(), threading.Lock()
        self.pending_bytes = self.pending_count = self.retained_bytes = 0
        self.max_observed_bytes = self.max_observed_messages = 0
        self.error, self.closed, self.results, self.maintenance = None, False, [], []
        self._seen, self._active_step, self._next_target = set(), None, None
        self.worker = threading.Thread(target=self._run, name='packet-local-predictor', daemon=True)
        self.worker.start()

    def submit(self, packet):
        if (not isinstance(packet, Packet) or type(packet.snapshot_bytes) is not int
                or type(packet.branch_bytes) is not int or packet.snapshot_bytes < 0
                or not 0 <= packet.branch_bytes <= packet.snapshot_bytes):
            raise ValueError('Invalid immutable packet or byte accounting')
        cost = packet.snapshot_bytes + 512
        with self.lock:
            if self.closed:
                raise RuntimeError('Prediction actor is closed')
            if self.error is not None:
                if isinstance(self.error, BusinessBusy):
                    raise self.error
                raise RuntimeError('Prediction worker failed') from self.error
            total = self.pending_bytes + self.retained_bytes + cost
            if total > self.limit or self.pending_count >= self.max_messages:
                self.error = QueueOverflow('Packet limit reached; invalidate the entire timing run')
                raise self.error
            self.pending_bytes += cost
            self.pending_count += 1
            self.max_observed_bytes = max(self.max_observed_bytes, total)
            self.max_observed_messages = max(self.max_observed_messages, self.pending_count)
            self.q.put_nowait(packet)

    def _run(self):
        while True:
            packet = self.q.get()
            if packet is None:
                with self.lock:
                    if self.error is None and self._active_step is not None:
                        self.error = RuntimeError('Cannot close with an incomplete token')
                self.q.task_done()
                return
            start = time.perf_counter_ns()
            try:
                if self.error is not None:
                    continue
                check_lease(self.lease_path)
                self.prepare(packet)
                if packet.kind == 'begin':
                    if self._active_step is not None:
                        raise ValueError('Previous token has not been committed')
                    self.predictor.begin_token(packet.step)
                    self._active_step = packet.step
                    self._next_target = 2
                elif packet.kind in ('predict', 'finish'):
                    if packet.step != self._active_step:
                        raise ValueError('Packet crossed a token boundary')
                    target = packet.layer if packet.kind == 'predict' else 27
                    if (type(target) is not int or not 2 <= target <= 27
                            or target != self._next_target or packet.a is None or packet.m is None
                            or (packet.kind == 'predict' and packet.z is None)
                            or (packet.kind == 'finish' and packet.z is not None)):
                        raise ValueError('Missing causal branch pair')
                    self.predictor.reveal('ffn', target-2, packet.m)
                    self.predictor.reveal('a', target-1, packet.a)
                    with self.lock:
                        self.retained_bytes += packet.branch_bytes
                    if packet.kind == 'finish':
                        self.predictor.finish_token()
                        self._active_step = None
                        self._next_target = None
                    else:
                        key = (packet.step, target)
                        if key in self._seen:
                            raise ValueError('Duplicate target prediction')
                        self._seen.add(key)
                        value = self.predictor.first(target, packet.z)
                        ready = time.perf_counter_ns()
                        ids = value['ids']
                        if not isinstance(ids, list) or not all(type(x) is int for x in ids):
                            raise ValueError('Prediction IDs must be CPU-readable Python integers')
                        self.results.append({'step':packet.step,'layer':target,'stage':'first',
                            'enqueued_ns':packet.enqueue_ns,'worker_started_ns':start,
                            'cpu_result_ready_ns':ready,'queue_wait_ns':start-packet.enqueue_ns,
                            'ids':ids,'candidate':value.get('candidate'),
                            'fallback_reason':value.get('fallback_reason')})
                        self._next_target += 1
                else:
                    raise ValueError('Unknown packet kind')
                if packet.kind != 'predict':
                    self.maintenance.append({'step':packet.step,'kind':packet.kind,'branch':None,
                        'layer':packet.layer,'worker_started_ns':start,
                        'completed_ns':time.perf_counter_ns(),'queue_wait_ns':start-packet.enqueue_ns})
            except BaseException as exc:
                with self.lock:
                    if self.error is None:
                        self.error = exc
            finally:
                with self.lock:
                    self.pending_bytes -= packet.snapshot_bytes + 512
                    self.pending_count -= 1
                    total = self.pending_bytes + self.retained_bytes
                    self.max_observed_bytes = max(self.max_observed_bytes, total)
                    if total > self.limit and self.error is None:
                        self.error = QueueOverflow('Retained history exceeds packet limit')
                self.q.task_done()

    def finish(self):
        started = time.perf_counter_ns()
        with self.lock:
            if not self.closed:
                self.closed = True
                self.q.put_nowait(None)
        self.worker.join()
        end = time.perf_counter_ns()
        if self.error is not None:
            if isinstance(self.error, BusinessBusy):
                raise self.error
            raise RuntimeError('Live asynchronous packet prediction failed') from self.error
        return self.results, {'drain_wait_ns':end-started,'finish_end_ns':end,
            'max_pending_and_retained_bytes':self.max_observed_bytes,
            'max_messages':self.max_observed_messages,'retained_snapshot_bytes':self.retained_bytes}


class PacketObserver(NoCloneObserverV2):
    """Collect branches locally, send each pair with its legal E0 query."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.targets != tuple(range(2,27)):
            raise ValueError('Packet protocol requires target layers 2 through 26')
        self._branches = {}

    def _actor_check(self):
        actor = self.actor
        prepare=getattr(actor,'prepare',None)
        if (type(actor) is not PacketActor or getattr(actor,'_packet_stream',None) is not self.prediction_stream
                or getattr(getattr(actor,'submit',None),'__func__',None) is not PacketActor.submit
                or not isinstance(prepare,functools.partial) or prepare.func is not prepare_packet
                or prepare.args!=(self.prediction_stream,) or prepare.keywords not in (None,{})
                or actor.closed or actor.error is not None or not actor.worker.is_alive()
                or type(actor.limit) is not int or not 0 < actor.limit <= 1 << 30
                or type(actor.max_messages) is not int or not 0 < actor.max_messages <= 32768):
            raise RuntimeError('Packet observer requires its bounded live stream actor')

    def __enter__(self):
        self.source_receipt, self._dispatch_proof = audit_model_v2(
            self.model,self.spec,self.modules,revision=self.revision,torch=self.torch)
        device = getattr(self.prediction_stream,'device',None)
        if device is None or device.type != 'cuda' or device.index not in (None,0):
            raise RuntimeError('Prediction stream must target reviewed CUDA device')
        self._actor_check()
        try:
            SingleDecodeObserver.__enter__(self)
            self._expected_hooks = _hook_snapshot(self.model)
            return self
        except BaseException:
            SingleDecodeObserver.__exit__(self,None,None,None)
            raise

    def _pre(self,module,args,kwargs):
        self._actor_check()
        check_dispatch_unchanged(self.model,self._dispatch_proof)
        if self._branches:
            raise RuntimeError('Prior token left an unpublished branch')
        return NoCloneObserver._pre(self,module,args,kwargs)

    def _submit(self,kind,**kwargs):
        self.actor.submit(Packet(kind,self.step,enqueue_ns=time.perf_counter_ns(),**kwargs))

    def _hold(self,tensor):
        if (not isinstance(tensor,self.torch.Tensor) or tensor.device.type!='cuda'
                or tensor.device.index not in (None,0) or tensor.dtype!=self.torch.bfloat16
                or tuple(tensor.shape)!=(1,1,self.spec['hidden_size']) or not tensor.is_contiguous()):
            raise RuntimeError('Expected one contiguous native BF16 CUDA branch vector')
        nbytes=tensor.numel()*tensor.element_size()
        if tensor.storage_offset()!=0 or tensor.untyped_storage().nbytes()!=nbytes:
            raise RuntimeError('Views of larger or offset storage are not reviewed for no-clone use')
        value=tensor.detach()
        value.record_stream(self.prediction_stream)
        if self.audit_snapshots:
            self.audit_pairs.append((self.step,value,value.clone()))
        return value,nbytes

    def _branch(self,branch,layer):
        def hook(module,args,output):
            if self.phase == 'decode':
                key=(branch,layer)
                if key in self._branches:
                    raise RuntimeError('Duplicate unpublished branch')
                self._branches[key]=self._hold(self._tensor_output(output))
                if len(self._branches)>2:
                    raise RuntimeError('More than one causal branch pair is pending')
            return None
        return hook

    def _take(self,target):
        mkey,akey=('ffn',target-2),('a',target-1)
        if set(self._branches)!={mkey,akey}:
            raise RuntimeError('Packet branch pair is incomplete or out of order')
        m,mb=self._branches.pop(mkey)
        a,ab=self._branches.pop(akey)
        return m,a,mb+ab

    def _norm(self,source):
        def hook(module,args,kwargs):
            if self.phase!='decode': return None
            target=source+1
            if target in self._seen_first:
                raise RuntimeError('Duplicate first prediction trigger')
            self._seen_first.add(target)
            trigger=self._marker()
            z,zb=self._hold(self._hidden_input(args,kwargs))
            m,a,branch_bytes=self._take(target)
            ready=self._marker()
            self.boundaries[(self.step,target)]={'first_trigger':trigger}
            self._submit('predict',layer=target,m=m,a=a,z=z,ready=ready,
                         snapshot_bytes=branch_bytes+zb,branch_bytes=branch_bytes)
            return None
        return hook

    def _post(self,module,args,kwargs,output):
        if self.phase=='prefill':
            self.prefill_end_event=self._marker()
            return None
        if self.phase!='decode': return None
        if self._seen_first!=set(self.targets) or self._seen_gate!=set(self.targets):
            raise RuntimeError('Incomplete or duplicate native target boundaries')
        m,a,branch_bytes=self._take(27)
        self._submit('finish',m=m,a=a,ready=self._marker(),
                     snapshot_bytes=branch_bytes,branch_bytes=branch_bytes)
        return None


def make_packet_actor(predictor,stream,**kwargs):
    actor=PacketActor(predictor,prepare=functools.partial(prepare_packet,stream),**kwargs)
    actor._packet_stream=stream
    return actor
