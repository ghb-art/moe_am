"""One-prediction-per-layer causal async adapter for local cross-layer MoE.

The native model never waits for a predicted result. A bounded FIFO actor owns
the predictor and receives immutable branch snapshots in producer order.  A
request is not complete for timing purposes until ``finish`` drains all work.
The target gate event marks GPU completion; CPU/GPU deadline comparison must
use the separately calibrated clock bounds in ``history_live_clock``.
"""
from __future__ import annotations

import queue
import threading
import time

from .common import BusinessBusy, check_lease
from .history_live_queue import LiveMessage, QueueOverflow
from .history_live_hooks import cuda_actor_prepare
from .history_live_clock import deadline_delta


class SinglePredictionActor:
    """Bounded FIFO owner of a ``SingleLocalRequest`` and its CPU-ready IDs."""

    def __init__(self, predictor, *, prepare=None, lease_path=None,
                 max_pending_bytes=1 << 30, max_messages=32768):
        if type(max_pending_bytes) is not int or max_pending_bytes < 1:
            raise ValueError('Positive snapshot limit required')
        if type(max_messages) is not int or max_messages < 1:
            raise ValueError('Positive message limit required')
        self.predictor, self.prepare, self.lease_path = predictor, prepare or (lambda _: None), lease_path
        self.limit, self.max_messages = max_pending_bytes, max_messages
        self.q, self.lock = queue.Queue(), threading.Lock()
        self.pending_bytes = self.pending_count = self.retained_bytes = 0
        self.max_observed_bytes = self.max_observed_messages = 0
        self.error, self.closed, self.results, self.maintenance = None, False, [], []
        self._seen = set()
        self._active_step = None
        self.worker = threading.Thread(target=self._run, name='single-local-predictor', daemon=True)
        self.worker.start()

    def submit(self, msg):
        if not isinstance(msg, LiveMessage):
            raise TypeError('Expected immutable live message')
        if type(msg.snapshot_bytes) is not int or msg.snapshot_bytes < 0:
            raise ValueError('Invalid snapshot size')
        cost = msg.snapshot_bytes + 512
        with self.lock:
            if self.closed:
                raise RuntimeError('Prediction actor is closed')
            if self.error is not None:
                if isinstance(self.error, BusinessBusy):
                    raise self.error
                raise RuntimeError('Prediction worker failed') from self.error
            total = self.pending_bytes + self.retained_bytes + cost
            if total > self.limit or self.pending_count >= self.max_messages:
                self.error = QueueOverflow('Live queue limit reached; invalidate the entire timing run')
                raise self.error
            self.pending_bytes += cost
            self.pending_count += 1
            self.max_observed_bytes = max(self.max_observed_bytes, total)
            self.max_observed_messages = max(self.max_observed_messages, self.pending_count)
            self.q.put_nowait(msg)

    def _run(self):
        while True:
            msg = self.q.get()
            if msg is None:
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
                self.prepare(msg)
                if msg.kind == 'begin':
                    if self._active_step is not None:
                        raise ValueError('Previous token has not been committed')
                    self.predictor.begin_token(msg.step)
                    self._active_step = msg.step
                elif msg.kind == 'reveal':
                    if msg.step != self._active_step:
                        raise ValueError('Reveal crossed a token boundary')
                    self.predictor.reveal(msg.branch, msg.layer, msg.tensor)
                    with self.lock:
                        self.retained_bytes += msg.snapshot_bytes
                elif msg.kind == 'finish':
                    if msg.step != self._active_step:
                        raise ValueError('Commit crossed a token boundary')
                    self.predictor.finish_token()
                    self._active_step = None
                elif msg.kind == 'predict':
                    if msg.step != self._active_step:
                        raise ValueError('Prediction crossed a token boundary')
                    if msg.stage != 'first':
                        raise ValueError('Only one first-stage prediction per target is allowed')
                    key = (msg.step, msg.layer)
                    if key in self._seen:
                        raise ValueError('Duplicate target prediction')
                    self._seen.add(key)
                    value = self.predictor.first(msg.layer, msg.z)
                    # first() has a CPU ID consumer. Capture ready time only
                    # after the six IDs have actually been delivered there.
                    ready = time.perf_counter_ns()
                    ids = value['ids']
                    if not isinstance(ids, list) or not all(type(x) is int for x in ids):
                        raise ValueError('Prediction IDs must be CPU-readable Python integers')
                    self.results.append({'step': msg.step, 'layer': msg.layer, 'stage': 'first',
                                         'enqueued_ns': msg.enqueue_ns, 'worker_started_ns': start,
                                         'cpu_result_ready_ns': ready, 'queue_wait_ns': start-msg.enqueue_ns,
                                         'ids': ids, 'candidate': value.get('candidate'),
                                         'fallback_reason': value.get('fallback_reason')})
                    del value
                else:
                    raise ValueError('Unknown live message kind')
                if msg.kind != 'predict':
                    self.maintenance.append({'step': msg.step, 'kind': msg.kind, 'branch': msg.branch,
                                             'layer': msg.layer, 'worker_started_ns': start,
                                             'completed_ns': time.perf_counter_ns(),
                                             'queue_wait_ns': start-msg.enqueue_ns})
            except BaseException as exc:
                with self.lock:
                    if self.error is None:
                        self.error = exc
            finally:
                with self.lock:
                    self.pending_bytes -= msg.snapshot_bytes + 512
                    self.pending_count -= 1
                    total = self.pending_bytes + self.retained_bytes
                    self.max_observed_bytes = max(self.max_observed_bytes, total)
                    if total > self.limit and self.error is None:
                        self.error = QueueOverflow('Retained online history exceeds the snapshot limit')
                self.q.task_done()

    def finish(self):
        """Drain all work and return the actual end-of-request waiting cost."""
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
            raise RuntimeError('Live asynchronous prediction failed') from self.error
        return self.results, {'drain_wait_ns': end-started,
                              'finish_end_ns': end,
                              'max_pending_and_retained_bytes': self.max_observed_bytes,
                              'max_messages': self.max_observed_messages,
                              'retained_snapshot_bytes': self.retained_bytes}


class SingleDecodeObserver:
    """Copy/submit actual branch outputs; never predict twice for a target."""

    def __init__(self, model, spec, modules, actor, *, target_layers, lease_path=None):
        import torch
        from .adapters import hidden_input, tensor_output

        self.torch, self.model, self.spec, self.modules = torch, model, spec, modules
        self.actor, self.lease_path = actor, lease_path
        self._hidden_input, self._tensor_output = hidden_input, tensor_output
        self.targets = tuple(sorted(target_layers))
        if not self.targets or min(self.targets) < 2 or len(set(self.targets)) != len(self.targets):
            raise ValueError('Invalid target layers')
        self.handles, self.calls, self.phase, self.step = [], 0, 'not_started', -1
        self.boundaries, self._seen_first, self._seen_gate = {}, set(), set()
        self.prefill_start_ns = self.first_ready_ns = None
        self.prefill_start_event = self.prefill_end_event = None

    def _marker(self):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _copy(self, tensor):
        if (not isinstance(tensor, self.torch.Tensor) or tensor.device.type != 'cuda'
                or tensor.dtype != self.torch.bfloat16
                or tuple(tensor.shape) != (1, 1, self.spec['hidden_size'])):
            raise RuntimeError('One native BF16 CUDA branch vector is required')
        value = tensor.detach().clone()
        ready = self._marker()
        return value, ready, value.numel()*value.element_size()

    def _submit(self, kind, **kw):
        self.actor.submit(LiveMessage(kind, self.step, enqueue_ns=time.perf_counter_ns(), **kw))

    def _pre(self, module, args, kwargs):
        check_lease(self.lease_path)
        ids = kwargs.get('input_ids', args[0] if args else None)
        if not isinstance(ids, self.torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError('Live decode requires batch one input IDs')
        if self.calls == 0:
            self.phase = 'prefill'
            self.prefill_start_ns = time.perf_counter_ns()
            self.prefill_start_event = self._marker()
        else:
            if ids.shape[1] != 1:
                raise RuntimeError('Only length-one decode is eligible')
            if self.calls == 1:
                # Same one-time prefill/decode boundary as the pure observer.
                self.torch.cuda.current_stream().synchronize()
                self.first_ready_ns = time.perf_counter_ns()
            self.phase, self.step = 'decode', self.calls-1
            self._seen_first, self._seen_gate = set(), set()
            self._submit('begin')
        self.calls += 1

    def _post(self, module, args, kwargs, output):
        if self.phase == 'prefill':
            self.prefill_end_event = self._marker()
            return None
        if self.phase != 'decode':
            return None
        if self._seen_first != set(self.targets) or self._seen_gate != set(self.targets):
            raise RuntimeError('Incomplete or duplicate native target boundaries')
        self._submit('finish', ready=self._marker())
        return None

    def _branch(self, branch, layer):
        def hook(module, args, output):
            if self.phase == 'decode':
                tensor, ready, nbytes = self._copy(self._tensor_output(output))
                self._submit('reveal', branch=branch, layer=layer, tensor=tensor,
                             ready=ready, snapshot_bytes=nbytes)
            return None
        return hook

    def _norm(self, source):
        def hook(module, args, kwargs):
            if self.phase != 'decode':
                return None
            target = source+1
            if target in self._seen_first:
                raise RuntimeError('Duplicate first prediction trigger')
            self._seen_first.add(target)
            trigger = self._marker()
            tensor, ready, nbytes = self._copy(self._hidden_input(args, kwargs))
            self.boundaries[(self.step, target)] = {'first_trigger': trigger}
            self._submit('predict', layer=target, stage='first', z=tensor,
                         ready=ready, snapshot_bytes=nbytes)
            return None
        return hook

    def _gate_pre(self, layer):
        def hook(module, args):
            if self.phase == 'decode':
                key = (self.step, layer)
                if key not in self.boundaries or 'target_gate_entry' in self.boundaries[key]:
                    raise RuntimeError('Native target gate entry boundary is invalid')
                self.boundaries[key]['target_gate_entry'] = self._marker()
            return None
        return hook

    def _gate(self, layer):
        def hook(module, args, output):
            if self.phase == 'decode':
                key = (self.step, layer)
                if (key not in self.boundaries or 'target_gate_entry' not in self.boundaries[key]
                        or layer in self._seen_gate):
                    raise RuntimeError('Native target gate boundary is invalid')
                self._seen_gate.add(layer)
                self.boundaries[key]['target_gate_ready'] = self._marker()
            return None
        return hook

    def __enter__(self):
        max_layer = max(self.targets)
        if any(layer not in self.modules for layer in range(max_layer+1)):
            raise ValueError('Missing physical decoder layer')
        self.handles = [self.model.register_forward_pre_hook(self._pre, with_kwargs=True),
                        self.model.register_forward_hook(self._post, with_kwargs=True)]
        # Match the reference's full-token commit contract. Sparse target sets
        # remain valid, but no non-existent decoder layer is silently skipped.
        for layer in range(max_layer+1):
            _, attention, mlp, norm = self.modules[layer]
            if layer >= 1:
                self.handles.append(attention.register_forward_hook(self._branch('a', layer)))
            if layer < max_layer:
                self.handles.append(mlp.register_forward_hook(self._branch('ffn', layer)))
            if layer+1 in self.targets:
                self.handles.append(norm.register_forward_pre_hook(self._norm(layer), with_kwargs=True))
            if layer in self.targets:
                self.handles.append(mlp.gate.register_forward_pre_hook(self._gate_pre(layer)))
                self.handles.append(mlp.gate.register_forward_hook(self._gate(layer)))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def make_cuda_actor(predictor, stream, **kwargs):
    """Use the existing explicit stream/event and tensor-lifetime handling."""
    return SinglePredictionActor(predictor, prepare=lambda msg: cuda_actor_prepare(stream, msg), **kwargs)


def classify_deadlines(results, boundaries, first_anchor, calibration, *, marker_name='target_gate_entry'):
    """Compare to gate entry by default; overlapping clock bounds are uncertain."""
    if marker_name not in ('target_gate_entry', 'target_gate_ready'):
        raise ValueError('Unknown target gate deadline marker')
    output = []
    for row in results:
        marker = boundaries[(row['step'], row['layer'])][marker_name]
        outcome = deadline_delta(first_anchor, marker, calibration, row['cpu_result_ready_ns'])
        output.append({**row, **outcome})
    return output
