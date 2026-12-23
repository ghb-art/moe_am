"""Add dense0-pre prediction to the retained single CPU worker and LRU cache."""
from contextlib import contextmanager
import threading
import time


class FirstInputs:
    """64 request-exclusive e/a0/z0 slots; one packed asynchronous D2H."""
    def __init__(self, pool):
        from .local_single_packet import Packet
        self.pool = pool;torch = pool.torch
        self.storage = torch.empty((64, 3, 2048), dtype=torch.bfloat16, pin_memory=True)
        self.packets = [Packet('first1', t, layer=1) for t in range(64)]
        self.produced = [torch.cuda.Event() for _ in range(64)]
        self.copied = [torch.cuda.Event() for _ in range(64)]
        self.active = False

    def begin(self):
        if self.active:raise RuntimeError('First-layer inputs were not drained')
        self.used = set();self.active = True;self.submit_ns = self.wait_ns = self.smoke_checks = 0

    def publish(self, step, e, a, z):
        if not self.active or step in self.used or not 0 <= step < 64:
            raise RuntimeError('First-layer input slot reused or out of range')
        p = self.packets[step];self.used.add(step)
        for name, value in dict(m=e, a=a, z=z, ready=self.produced[step],
                                enqueue_ns=time.perf_counter_ns(), snapshot_bytes=3*4096,
                                branch_bytes=2*4096).items():object.__setattr__(p, name, value)
        object.__setattr__(p, 'generation', self.pool.generation)
        self.produced[step].record(self.pool.torch.cuda.current_stream())
        return p

    def prepare(self, p):
        torch = self.pool.torch
        if not self.active or p is not self.packets[p.step] or p.generation != self.pool.generation:
            raise RuntimeError('Stale first-layer input generation')
        sources = p.m, p.a, p.z
        if any(x.device.type != 'cuda' or x.dtype != torch.bfloat16 or x.numel() != 2048 for x in sources):
            raise ValueError('Invalid first-layer GPU vector')
        # These three snapshots are consecutive rows in the existing arena.
        if any(sources[i].data_ptr() != sources[0].data_ptr()+4096*i for i in range(3)):
            raise ValueError('First-layer snapshots must be contiguous e/a0/z0 rows')
        packed = sources[0].as_strided((3, 2048), (2048, 1))
        start = time.perf_counter_ns()
        with torch.cuda.stream(self.pool.stream):
            self.pool.stream.wait_event(p.ready)
            self.storage[p.step].copy_(packed, non_blocking=True)
            self.copied[p.step].record(self.pool.stream)
        self.submit_ns += time.perf_counter_ns()-start
        start = time.perf_counter_ns();self.copied[p.step].synchronize()
        self.wait_ns += time.perf_counter_ns()-start
        for i, name in enumerate(('m', 'a', 'z')):object.__setattr__(p, name, self.storage[p.step, i])

    def finish(self):
        for t in self.used:
            for n in ('m', 'a', 'z', 'ready'):object.__setattr__(self.packets[t], n, None)
        self.active = False


class ExtendedIdSink:
    def __init__(self, original):
        from array import array
        self.original = original;self.values = array('q', [0])*(64*6)
        self.seen = bytearray(64);self.first_count = 0
    def reset(self, rid):
        self.original.reset(rid);self.seen[:] = bytes(64);self.first_count = 0
    def __call__(self, metadata, ids):
        if metadata['target_layer'] != 1:return self.original(metadata, ids)
        step = metadata['decode_step']
        if (metadata['request_id'] != self.original.request_id or not 0 <= step < 64 or self.seen[step]
                or len(ids) != 6 or len(set(ids)) != 6
                or any(type(i) is not int or not 0 <= i < 64 for i in ids)):
            raise ValueError('Invalid first-layer CPU ID delivery')
        for i, value in enumerate(ids):self.values[step*6+i] = value
        self.seen[step] = 1;self.first_count += 1
    @property
    def count(self):return self.original.count+self.first_count
    def get(self, step, layer):
        if layer != 1:return self.original.get(step, layer)
        if not self.seen[step]:raise ValueError('First-layer ID is not ready')
        return list(self.values[step*6:step*6+6])
    def check_complete(self, steps, *, expected):
        if expected != steps*26 or self.first_count != steps or not all(self.seen[:steps]):
            raise ValueError('Missing first-layer prediction')
        self.original.check_complete(steps, expected=steps*25)


class FirstArenaView:
    """Reuse original77-row GPU storage; actual snapshots rise53→56 per Token."""
    def __init__(self, original):self.original = original
    def __getattr__(self, key):return getattr(self.original, key)
    def end_request(self, steps, *, actor, consumer_streams):
        a = self.original;a._owner()
        if (a.request_id is None or a.counts[:steps] != [56]*steps or any(a.counts[steps:])
                or not actor.closed or actor.worker.is_alive() or actor.error is not None
                or not all(s.query() for s in consumer_streams)):
            a.poisoned = True;raise RuntimeError('Extended snapshots not fully drained')
        a.request_id = a.counts = None


def run_packets(self):
    """Same FIFO mathematics as PacketActor, plus one first1 message per Token."""
    import torch
    with torch.inference_mode():
        while True:
            p = self.q.get()
            if p is None:
                if self.error is None and self._active_step is not None:self.error = RuntimeError('Incomplete token at close')
                self.q.task_done();return
            start = time.perf_counter_ns()
            try:
                if self.error is not None:continue
                self.prepare(p)
                if p.kind == 'begin':
                    if self._active_step is not None:raise ValueError('Previous token is incomplete')
                    self.predictor.begin_token(p.step);self._active_step = p.step;self._next_target = 1
                elif p.kind in ('first1', 'predict', 'finish'):
                    target = 1 if p.kind == 'first1' else 27 if p.kind == 'finish' else p.layer
                    if p.step != self._active_step or target != self._next_target:
                        raise ValueError('Missing or reordered prediction packet')
                    if p.kind == 'first1':
                        self.predictor.reveal('e', 0, p.m);self.predictor.reveal('a', 0, p.a)
                    else:
                        self.predictor.reveal('ffn', target-2, p.m);self.predictor.reveal('a', target-1, p.a)
                    with self.lock:self.retained_bytes += p.branch_bytes
                    if p.kind == 'finish':
                        self.predictor.finish_token();self._active_step = self._next_target = None
                    else:
                        if (p.step, target) in self._seen:raise ValueError('Duplicate target prediction')
                        self._seen.add((p.step, target))
                        value = self.predictor.first(target, p.z);ready = time.perf_counter_ns()
                        self.results.append(dict(step=p.step, layer=target, stage='first',
                            enqueued_ns=p.enqueue_ns, worker_started_ns=start, cpu_result_ready_ns=ready,
                            queue_wait_ns=start-p.enqueue_ns, ids=value['ids'], candidate=value.get('candidate'),
                            fallback_reason=value.get('fallback_reason')))
                        self._next_target += 1
                else:raise ValueError('Unknown extended packet')
                if p.kind not in ('predict', 'first1'):
                    self.maintenance.append(dict(step=p.step, kind=p.kind, branch=None, layer=p.layer,
                        worker_started_ns=start, completed_ns=time.perf_counter_ns(), queue_wait_ns=start-p.enqueue_ns))
            except BaseException as error:
                with self.lock:
                    if self.error is None:self.error = error
            finally:
                with self.lock:
                    self.pending_bytes -= p.snapshot_bytes+512;self.pending_count -= 1
                    self.max_observed_bytes = max(self.max_observed_bytes, self.pending_bytes+self.retained_bytes)
                self.q.task_done()


@contextmanager
def installed(ctx):
    """Install only inside the original one-layer execution scope."""
    from . import cpu_background_actor as background, cpu_background_runtime as runtime
    from .first_layer_prefetch_core import CombinedHistory
    previous = background.BackgroundActor, background.PublishObserver, runtime.BackgroundArbiter
    old_history, old_sink, old_arena = ctx.cpu_history, ctx.sink.inner, ctx.arena
    base_actor, base_observer, base_arbiter = previous
    first_inputs = ctx.first_inputs

    class Actor(base_actor):
        _run = run_packets
        def __init__(self, predictor, pool, *, lease_path):
            first_inputs.begin()
            super().__init__(predictor, pool, lease_path=lease_path)
            ordinary = self.prepare
            def prepare(p):
                if p.kind != 'first1':return ordinary(p)
                self.cached_lease.check();first_inputs.prepare(p);self.cached_lease.check()
                if getattr(ctx, 'first_audit_record', None) is not None:
                    from .five_core_evaluation import _tensor_sha
                    r = ctx.first_audit_record
                    expected = r['embeddings'][p.step]+r['a'][p.step, 0]
                    if (_tensor_sha(p.z) != _tensor_sha(expected)
                            or _tensor_sha(p.m) != _tensor_sha(r['embeddings'][p.step])
                            or _tensor_sha(p.a) != _tensor_sha(r['a'][p.step, 0])):
                        raise ValueError('Live dense0 e/a0/z0 differs')
                    first_inputs.smoke_checks += 3
            self.prepare = prepare
        def finish(self):
            rows, stats = super().finish()
            stats['first_layer_inputs'] = dict(pinned_bytes=first_inputs.storage.untyped_storage().nbytes(),
                packets=len(first_inputs.used), d2h_bytes=len(first_inputs.used)*3*4096,
                submit_ns=first_inputs.submit_ns, wait_ns=first_inputs.wait_ns, smoke_checks=first_inputs.smoke_checks)
            first_inputs.finish();return rows, stats

    class Observer(base_observer):
        def __init__(self, *args, target_layers, **kwargs):
            super().__init__(*args, target_layers=tuple(range(2, 27)), **kwargs)
            if tuple(target_layers) != tuple(range(1, 27)):raise ValueError('Expected all26 target layers')
            self.targets = tuple(target_layers);self.first_branches = {}
        def capture_first(self, name):
            def hook(module, args, output):
                if self.phase != 'decode':return
                if name in self.first_branches:raise ValueError('Duplicate first-layer branch')
                self.first_branches[name] = self._hold(self._tensor_output(output))[0]
            return hook
        def _norm(self, source):
            if source:return super()._norm(source)
            def hook(module, args, kwargs):
                if self.phase != 'decode':return
                if set(self.first_branches) != {'e', 'a0'}:raise ValueError('Missing real e/a0')
                self._seen_first.add(1)
                self.boundaries[self.step, 1] = dict(first_trigger_cpu_ns=time.perf_counter_ns())
                z = self._hold(self._hidden_input(args, kwargs))[0]
                self.actor.submit(first_inputs.publish(self.step, self.first_branches.pop('e'), self.first_branches.pop('a0'), z))
            return hook
        def __enter__(self):
            result = super().__enter__()
            self.handles.append(ctx.model.model.embed_tokens.register_forward_hook(self.capture_first('e')))
            self.handles.append(ctx.modules[0][1].register_forward_hook(self.capture_first('a0')))
            return result

    class Arbiter(base_arbiter):
        def __init__(self, *args, **kwargs):
            kwargs['targets'] = tuple(range(1, 27));super().__init__(*args, **kwargs)

    ctx.cpu_history = CombinedHistory(old_history, ctx.first_history)
    ctx.sink.inner = ExtendedIdSink(old_sink);ctx.arena = FirstArenaView(old_arena)
    background.BackgroundActor, background.PublishObserver, runtime.BackgroundArbiter = Actor, Observer, Arbiter
    try:yield
    finally:
        background.BackgroundActor, background.PublishObserver, runtime.BackgroundArbiter = previous
        ctx.cpu_history, ctx.sink.inner, ctx.arena = old_history, old_sink, old_arena
