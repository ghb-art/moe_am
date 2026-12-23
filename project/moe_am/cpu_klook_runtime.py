"""One/two-layer CPU prefetch with explicit K and unchanged native Top6.

Install inside the existing native/stream/incremental execution scopes, before
model construction. The same CPU ID storage retains six columns; K only
controls how many predicted candidates are delivered. Real native routing,
expert demand, histories, GPU snapshots and pinned capacity are not changed.
"""
from contextlib import contextmanager
import time

from .common import BusinessBusy, check_lease
from .history_live_queue import QueueOverflow
from .cpu_incremental_actor import IncrementalActor
from .cpu_twoahead_actor import TwoAheadActor, delivered_targets
from .cpu_twoahead_live import TwoAheadSinkRequest
from .gamma_async_trial import CpuIdSink, LAYERS, MAX_STEPS


def checked_configuration(distance, k):
    if type(distance) is not int or distance not in (1, 2):
        raise ValueError('Expected one or two layers of lookahead')
    if type(k) is not int or k not in (5, 6):
        raise ValueError('Expected five or six prefetch candidates')


class KIdSink(CpuIdSink):
    """Keep the original physical six-ID row, expose only the selected K."""
    def __init__(self, k=6):
        checked_configuration(1, k)
        super().__init__()
        self.prefetch_k = k

    def __call__(self, metadata, ids):
        step, layer = metadata.get('decode_step'), metadata.get('target_layer')
        k = self.prefetch_k
        if (metadata.get('request_id') != self.request_id or type(step) is not int
                or not 0 <= step < MAX_STEPS or layer not in LAYERS
                or not isinstance(ids, (list, tuple)) or len(ids) != k
                or len(set(ids)) != k
                or any(type(v) is not int or not 0 <= v < 64 for v in ids)):
            raise ValueError('CPU sink received invalid configured-K prediction')
        index = step * len(LAYERS) + layer - LAYERS[0]
        if self.seen[index]:
            raise ValueError('CPU sink received a duplicate target')
        for i, expert in enumerate(ids): self.values[index*6+i] = expert
        self.seen[index] = 1
        self.count += 1

    def get(self, step, layer):
        index = step * len(LAYERS) + layer - LAYERS[0]
        if not self.seen[index]: raise ValueError('CPU sink result has not been delivered')
        return list(self.values[index*6:index*6+self.prefetch_k])


def submit_prediction(self, metadata, ids):
    """The original intake contract, using K only for predicted candidates."""
    step, target = metadata.get('decode_step'), metadata.get('target_layer')
    experts = tuple(sorted(ids)); k = self.prefetch_k
    if (metadata.get('request_id') != self.request_id or type(step) is not int
            or not 0 <= step < self.max_steps or target not in self.targets
            or len(experts) != k or len(set(experts)) != k
            or any(type(e) is not int or not 0 <= e < 64 for e in experts)):
        raise ValueError('Invalid configured-K CPU prediction result')
    key = step, target
    with self.condition:
        if self.closed or key in self.events:
            raise RuntimeError('Duplicate or closed prediction')
        if self.error is not None:
            raise RuntimeError('Prefetch worker failed') from self.error
        record = {'request_id': self.request_id, 'step': step, 'target': target,
            'predicted_ids': experts, 'cpu_ready_ns': time.perf_counter_ns(),
            'owner_ingest_ns': None,
            'deadline_passed': key in self.closed_gates or self.stopping,
            'actions': {}, 'states_at_owner_ingest': {}}
        self.events[key] = record
        if record['deadline_passed']:
            record['actions'] = {e: 'late_prediction' for e in experts}
        else:
            for expert in experts: self.pending[step, target, expert] = record
        self.condition.notify()


class TwoAheadIncrementalActor(TwoAheadActor, IncrementalActor):
    """Reuse incremental real-state preparation and the proven two-layer FIFO."""
    prefetch_k = 6

    def __init__(self, predictor, pool, *, lease_path):
        IncrementalActor.__init__(self, predictor, pool, lease_path=lease_path)

    def _run(self):
        import torch
        # Existing pinned CPU residual workspace may be inference-allocated.
        with torch.inference_mode():
            return self._run_packets()

    def _run_packets(self):
        next_delivery = None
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
                    self._active_step, self._next_target, next_delivery = packet.step, 2, 2
                elif packet.kind in ('predict', 'finish'):
                    if packet.step != self._active_step:
                        raise ValueError('Packet crossed a token boundary')
                    nominal = packet.layer if packet.kind == 'predict' else 27
                    if (type(nominal) is not int or not 2 <= nominal <= 27
                            or nominal != self._next_target or packet.a is None or packet.m is None
                            or (packet.kind == 'predict' and packet.z is None)
                            or (packet.kind == 'finish' and packet.z is not None)):
                        raise ValueError('Missing causal branch pair')
                    # These are always native values, including packet26. No
                    # intermediate estimate is revealed or committed as truth.
                    self.predictor.reveal('ffn', nominal-2, packet.m)
                    self.predictor.reveal('a', nominal-1, packet.a)
                    with self.lock:
                        self.retained_bytes += packet.branch_bytes
                    if packet.kind == 'finish':
                        if next_delivery != 27:
                            raise ValueError('Cannot commit with missing delivered targets')
                        self.predictor.finish_token()
                        self._active_step = self._next_target = next_delivery = None
                    else:
                        expected = delivered_targets(nominal)
                        emitted = 0
                        # advance is lazy: target2 can reach the CPU consumer
                        # before the second forecast of packet2 is evaluated.
                        for value in self.predictor.advance(nominal, packet.z):
                            target = value.get('target_layer')
                            if emitted >= len(expected) or target != expected[emitted] or target != next_delivery:
                                raise ValueError('Two-layer delivery target/order changed')
                            key = packet.step, target
                            if key in self._seen:
                                raise ValueError('Duplicate target prediction')
                            ids = value['ids']
                            if (not isinstance(ids, list) or len(ids) != self.prefetch_k or len(set(ids)) != self.prefetch_k
                                    or any(type(e) is not int or not 0 <= e < 64 for e in ids)):
                                raise ValueError('Prediction IDs must match the configured CPU prefetch K')
                            ready = value.get('cpu_result_ready_ns', time.perf_counter_ns())
                            if type(ready) is not int or ready < start:
                                raise ValueError('Invalid CPU result-ready boundary')
                            source = nominal-1
                            if value.get('source_layer', source) != source or value.get('distance', target-source) != target-source:
                                raise ValueError('Two-layer forecast source differs from legal packet')
                            self._seen.add(key)
                            row = {'step':packet.step, 'layer':target, 'stage':'first',
                                'source_layer':source, 'distance':target-source, 'input_packet_target':nominal,
                                'enqueued_ns':packet.enqueue_ns, 'worker_started_ns':start,
                                'cpu_result_ready_ns':ready, 'queue_wait_ns':start-packet.enqueue_ns,
                                'ids':ids, 'candidate':value.get('candidate'),
                                'fallback_reason':value.get('fallback_reason'),
                                'intermediate_candidate':value.get('intermediate_candidate'),
                                'intermediate_fallback_reason':value.get('intermediate_fallback_reason')}
                            self.results.append(row)
                            next_delivery += 1; emitted += 1
                            del value
                        if emitted != len(expected):
                            raise ValueError('Missing two-layer forecast delivery')
                        self._next_target += 1
                else:
                    raise ValueError('Unknown packet kind')
                if packet.kind != 'predict':
                    self.maintenance.append({'step':packet.step, 'kind':packet.kind, 'branch':None,
                        'layer':packet.layer, 'worker_started_ns':start,
                        'completed_ns':time.perf_counter_ns(), 'queue_wait_ns':start-packet.enqueue_ns})
            except BaseException as error:
                with self.lock:
                    if self.error is None:
                        self.error = error
            finally:
                with self.lock:
                    self.pending_bytes -= packet.snapshot_bytes+512
                    self.pending_count -= 1
                    total = self.pending_bytes+self.retained_bytes
                    self.max_observed_bytes = max(self.max_observed_bytes, total)
                    if total > self.limit and self.error is None:
                        self.error = QueueOverflow('Retained history exceeds packet limit')
                self.q.task_done()


class TwoAheadIncrementalNorm:
    """Earlier delivery boundaries, with only one real residual seed per Token."""
    def _norm(self, source):
        def hook(module, args, kwargs):
            if self.phase != 'decode': return None
            nominal = source+1
            if nominal in self._seen_first:
                raise RuntimeError('Duplicate two-layer incremental input trigger')
            self._seen_first.add(nominal)
            trigger = time.perf_counter_ns()
            for target in delivered_targets(nominal):
                key = self.step, target
                if key in self.boundaries:
                    raise RuntimeError('Duplicate actual two-layer target boundary')
                self.boundaries[key] = {'first_trigger_cpu_ns': trigger,
                    'source_layer': source, 'distance': target-source}
            z, zb = self._hold(self._hidden_input(args, kwargs)) if nominal == 2 else (None, 0)
            m, a, nb = self._take(nominal)
            self._submit('predict', layer=nominal, m=m, a=a, z=z,
                         snapshot_bytes=nb+zb, branch_bytes=nb)
        return hook


class _PrepareAuditProxy:
    """Hide only the obsolete prepare lookup; retain first/advance auditing."""
    audit_callback = None

    def __init__(self, predictor): self._predictor = predictor
    def __getattr__(self, name): return getattr(self._predictor, name)


def actor_type(distance, k):
    """CPU/GPU-independent actor factory with optional evaluator-owned proof.

    The evaluator callback sees only an already reconstructed source state;
    none of its expected truth is inserted into the predictor/history.
    """
    checked_configuration(distance, k)
    base = IncrementalActor if distance == 1 else TwoAheadIncrementalActor

    class Actor(base):
        prefetch_k = k

        def __init__(self, predictor, pool, *, lease_path, audit_real_residual=None):
            if audit_real_residual is not None and not callable(audit_real_residual):
                raise ValueError('Source residual audit must be callable')
            self._source_residual_audit = audit_real_residual
            delegated = (_PrepareAuditProxy(predictor)
                         if audit_real_residual is not None else predictor)
            super().__init__(delegated, pool, lease_path=lease_path)
            if audit_real_residual is not None:
                original = self.prepare

                def checked(packet):
                    original(packet)
                    if packet.kind == 'predict':
                        self._source_residual_audit(packet.step, packet.layer, packet.z)
                        self.residual_audit_events += 1

                # Producer cannot publish before construction has returned.
                self.prepare = checked

        def finish(self):
            try:
                return super().finish()
            finally:
                if not self.worker.is_alive(): self._source_residual_audit = None

    return Actor


@contextmanager
def installed(distance, k, *, native_module=None):
    """Compose after incremental input installation; restore all owned names.

    The evaluator-only source-z adapter may enter inside this scope during
    smoke. Both actor variants remain IncrementalActor subclasses, so its
    native residual proof stays separate from the predictor's true history.
    """
    checked_configuration(distance, k)
    from . import cpu_background_actor as background
    from . import cpu_background_runtime as runtime
    from . import cpu_prefetch_core as core
    from . import gamma_async_trial as trial
    from .cpu_klook_core import history_type
    before = (background.BackgroundActor, background.PublishObserver,
              runtime.BackgroundArbiter, core.CpuHistory,
              trial.CpuIdSink, trial.CpuSinkRequest)
    if not issubclass(before[0], IncrementalActor):
        raise RuntimeError('Install lookahead inside the incremental CPU input scope')
    class Sink(KIdSink):
        def __init__(self): super().__init__(k)
    class Arbiter(before[2]):
        prefetch_k = k
        submit = submit_prediction
    if distance == 2:
        Actor = actor_type(distance, k)
        class Observer(TwoAheadIncrementalNorm, before[1]):
            pass
        background.BackgroundActor, background.PublishObserver = Actor, Observer
        trial.CpuSinkRequest = TwoAheadSinkRequest
    runtime.BackgroundArbiter = Arbiter
    core.CpuHistory = history_type(distance, k, native_module=native_module)
    trial.CpuIdSink = Sink
    try:
        yield
    finally:
        (background.BackgroundActor, background.PublishObserver,
         runtime.BackgroundArbiter, core.CpuHistory,
         trial.CpuIdSink, trial.CpuSinkRequest) = before
