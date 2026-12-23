"""Causal two/three/four-hop delivery over the existing one CPU FIFO.

The source0 input shim, 53 ordinary input vectors and incremental real
residual reconstruction remain unchanged. Each target2..26 is delivered once.
Source0's early target prefix is consumed lazily: one result reaches the CPU
sink before the next target is computed. No model/historical truth is added
to the predictor, and no new Tensor, stream, Event or queue is allocated here.
"""
from contextlib import contextmanager
import time

from .prefetch_multihop_core import targets_at_source


def _lead(value):
    if type(value) is not int or value not in (2, 3, 4):
        raise ValueError('Live multi-hop prediction requires maximum lead2/3/4')
    return value


class MultiHopSink:
    def __init__(self, inner, sink, request_id, *, audit_callback=None, max_lead=None):
        self.max_lead = _lead(self.max_lead if max_lead is None else max_lead)
        self.inner, self.sink, self.request_id = inner, sink, request_id
        self.audit_callback, self.step = audit_callback, None

    def begin_token(self, step):
        self.inner.begin_token(step)
        self.step = step

    def reveal(self, *args):
        return self.inner.reveal(*args)

    def advance(self, packet, z):
        source = packet-1
        expected = targets_at_source(source, self.max_lead)
        iterator = iter(self.inner.advance(packet, z))
        count, complete = 0, False
        try:
            for value in iterator:
                if (count >= len(expected) or value['target_layer'] != expected[count]
                        or value['source_layer'] != source
                        or value['distance'] != expected[count]-source
                        or value.get('max_lead', self.max_lead) != self.max_lead):
                    raise ValueError('Multi-hop result crossed its causal target boundary')
                ids = value['ids']
                if (not isinstance(ids, list) or len(ids) != 6 or len(set(ids)) != 6
                        or any(type(i) is not int or not 0 <= i < 64 for i in ids)):
                    raise ValueError('Multi-hop predictor must deliver six CPU-readable IDs')
                self.sink(dict(request_id=self.request_id, decode_step=self.step,
                    target_layer=value['target_layer'], source_layer=source,
                    distance=value['distance'], max_lead=self.max_lead), ids)
                value['cpu_result_ready_ns'] = time.perf_counter_ns()
                if self.audit_callback is not None:
                    self.audit_callback(self.step, value['target_layer'], 'first', value)
                count += 1
                yield value
            if count != len(expected):
                raise ValueError('Multi-hop source did not deliver its complete target prefix')
            complete = True
        finally:
            if not complete:
                close = getattr(iterator, 'close', None)
                if close is not None:
                    close()

    def finish_token(self):
        result = self.inner.finish_token()
        self.step = None
        return result


def run_packets(self):
    """Retained source0 packet order, with a lazy multi-result advance()."""
    import torch
    with torch.inference_mode():
        while True:
            packet = self.q.get()
            if packet is None:
                if self.error is None and self._active_step is not None:
                    self.error = RuntimeError('Incomplete source0 multi-hop token')
                self.q.task_done()
                return
            started = time.perf_counter_ns()
            try:
                if self.error is not None:
                    continue
                self.prepare(packet)
                if packet.kind == 'begin':
                    if self._active_step is not None:
                        raise RuntimeError('Overlapping multi-hop token')
                    self.predictor.begin_token(packet.step)
                    self._active_step, self._next_target = packet.step, 1
                elif packet.kind in ('first1', 'predict', 'finish'):
                    nominal = 1 if packet.kind == 'first1' else 27 if packet.kind == 'finish' else packet.layer
                    if packet.step != self._active_step or nominal != self._next_target:
                        raise RuntimeError('Out-of-order real multi-hop source')
                    if nominal == 1:
                        self.predictor.reveal('e', 0, packet.m)
                        self.predictor.reveal('a', 0, packet.a)
                    else:
                        self.predictor.reveal('ffn', nominal-2, packet.m)
                        self.predictor.reveal('a', nominal-1, packet.a)
                    with self.lock:
                        self.retained_bytes += packet.branch_bytes
                    if nominal == 27:
                        delivered = {layer for step, layer in self._seen if step == packet.step}
                        if delivered != set(range(2, 27)):
                            raise RuntimeError('Missing multi-hop forecast')
                        self.predictor.finish_token()
                        self._active_step = self._next_target = None
                    else:
                        for value in self.predictor.advance(nominal, packet.z):
                            target = value['target_layer']
                            key = packet.step, target
                            source = nominal-1
                            if (target not in targets_at_source(source, self.max_lead)
                                    or value['source_layer'] != source
                                    or value['distance'] != target-source or key in self._seen):
                                raise RuntimeError('Duplicate or wrong multi-hop forecast')
                            self._seen.add(key)
                            hops = value['hop_records']
                            self.results.append(dict(step=packet.step, layer=target,
                                source_layer=source, distance=target-source, max_lead=self.max_lead,
                                stage='first', enqueued_ns=packet.enqueue_ns,
                                worker_started_ns=started,
                                cpu_result_ready_ns=value['cpu_result_ready_ns'],
                                queue_wait_ns=started-packet.enqueue_ns,
                                ids=value['ids'], candidate=value['candidate'],
                                fallback_reason=value['fallback_reason'],
                                intermediate_candidate=value.get('intermediate_candidate'),
                                intermediate_fallback_reason=value.get('intermediate_fallback_reason'),
                                hop_records=hops,
                                hop_candidates=tuple(row['candidate'] for row in hops),
                                hop_fallbacks=tuple(row['fallback_reason'] for row in hops),
                                failed_hop=value.get('failed_hop')))
                        self._next_target += 1
                else:
                    raise ValueError('Unknown real multi-hop packet')
                if packet.kind not in ('first1', 'predict'):
                    self.maintenance.append(dict(step=packet.step, kind=packet.kind,
                        branch=None, layer=packet.layer, worker_started_ns=started,
                        completed_ns=time.perf_counter_ns(),
                        queue_wait_ns=started-packet.enqueue_ns))
            except BaseException as error:
                with self.lock:
                    if self.error is None:
                        self.error = error
            finally:
                with self.lock:
                    self.pending_bytes -= packet.snapshot_bytes+512
                    self.pending_count -= 1
                    self.max_observed_bytes = max(self.max_observed_bytes,
                        self.pending_bytes+self.retained_bytes)
                self.q.task_done()


class MultiHopObserver:
    """Mixin over the currently installed causal/fused observer."""
    def __init__(self, *args, **kwargs):
        self.max_lead = _lead(self.max_lead)
        super().__init__(*args, **kwargs)
        self.first_branches, self._source0_step = {}, None

    def capture(self, name):
        def hook(module, args, output):
            if self.phase == 'decode':
                if name in self.first_branches:
                    raise RuntimeError('Duplicate source0 branch')
                self.first_branches[name] = self._hold(self._tensor_output(output))[0]
        return hook

    def _norm(self, source):
        if type(source) is not int or not 0 <= source <= 25:
            raise ValueError('Expected real source0..25')
        def hook(module, args, kwargs):
            if self.phase != 'decode':
                return
            trigger = time.perf_counter_ns()
            if source == 0:
                if self._source0_step == self.step or set(self.first_branches) != {'e', 'a0'}:
                    raise RuntimeError('Missing or repeated source0 truth')
                self._source0_step = self.step
            else:
                nominal = source+1
                if nominal in self._seen_first:
                    raise RuntimeError('Duplicate real multi-hop source')
                self._seen_first.add(nominal)
            for target in targets_at_source(source, self.max_lead):
                key = self.step, target
                if key in self.boundaries:
                    raise RuntimeError('Duplicate multi-hop target boundary')
                self.boundaries[key] = dict(first_trigger_cpu_ns=trigger,
                    source_layer=source, distance=target-source, max_lead=self.max_lead)
            if source == 0:
                z = self._hold(self._hidden_input(args, kwargs))[0]
                self.actor.submit(self.first_inputs.publish(self.step,
                    self.first_branches.pop('e'), self.first_branches.pop('a0'), z))
            else:
                nominal = source+1
                z, zb = self._hold(self._hidden_input(args, kwargs)) if nominal == 2 else (None, 0)
                m, a, nb = self._take(nominal)
                self._submit('predict', layer=nominal, m=m, a=a, z=z,
                    snapshot_bytes=nb+zb, branch_bytes=nb)
        return hook

    def __enter__(self):
        result = super().__enter__()
        self.handles.extend([
            self._multihop_context.model.model.embed_tokens.register_forward_hook(self.capture('e')),
            self._multihop_context.modules[0][1].register_forward_hook(self.capture('a0')),
            self._multihop_context.modules[0][3].register_forward_pre_hook(self._norm(0), with_kwargs=True)])
        if getattr(self, '_expected_hooks', None) is not None:
            from .local_single_no_clone import _hook_snapshot
            self._expected_hooks = _hook_snapshot(self.model)
        return result


@contextmanager
def installed(ctx, max_lead):
    """Enter after source0_inputs/dedicated_input/direct_inputs scopes."""
    max_lead = _lead(max_lead)
    from . import cpu_background_actor as background, gamma_async_trial as trial
    from .first_layer_prefetch_runtime import FirstArenaView
    from .cpu_incremental_live_audit import _EvaluatorPredictor
    from .prefetch_multihop_core import MultiHopHistory
    previous = background.BackgroundActor, background.PublishObserver, trial.CpuSinkRequest, ctx.cpu_history, ctx.arena
    base_actor, base_observer = previous[:2]
    first = ctx.first_inputs
    if ctx.active or ctx.background_pool.active or first.active:
        raise RuntimeError('Install multi-hop prediction only between drained requests')

    class Actor(base_actor):
        _run = run_packets
        def __init__(self, predictor, pool, *, lease_path):
            self.max_lead = max_lead
            first.begin()
            super().__init__(_EvaluatorPredictor(predictor), pool, lease_path=lease_path)
            original = self.prepare
            self.source_checks = 0
            def prepare(packet):
                if packet.kind == 'first1':
                    self.cached_lease.check(); first.prepare(packet); self.cached_lease.check()
                else:
                    original(packet)
                # Only the evaluator owns this optional native-state truth.
                record = getattr(ctx, 'multihop_audit_record', None)
                if record is not None and packet.kind in ('first1', 'predict'):
                    import torch
                    expected = (record['embeddings'][packet.step]+record['a'][packet.step, 0]
                                if packet.kind == 'first1' else record['router_residual'][packet.step, packet.layer-2])
                    if not torch.equal(packet.z.reshape(-1).view(torch.int16), expected.reshape(-1).view(torch.int16)):
                        raise ValueError('Real multi-hop source residual changed')
                    self.source_checks += 1
            self.prepare = prepare
        def finish(self):
            rows, stats = super().finish()
            stats['source_residual_checks'] = self.source_checks
            stats['multihop_max_lead'] = self.max_lead
            stats['first_inputs'] = dict(bytes=len(first.used)*12288, packets=len(first.used),
                submit_ns=first.submit_ns, wait_ns=first.wait_ns)
            first.finish()
            return rows, stats

    class Observer(MultiHopObserver, base_observer):
        pass
    Observer.max_lead = max_lead
    Observer.first_inputs = first
    Observer._multihop_context = ctx
    class Sink(MultiHopSink):
        pass
    Sink.max_lead = max_lead
    ctx.cpu_history = MultiHopHistory(previous[3], ctx.first_history, max_lead=max_lead)
    ctx.arena = FirstArenaView(previous[4])
    background.BackgroundActor, background.PublishObserver, trial.CpuSinkRequest = Actor, Observer, Sink
    try:
        yield
    finally:
        background.BackgroundActor, background.PublishObserver, trial.CpuSinkRequest, ctx.cpu_history, ctx.arena = previous
