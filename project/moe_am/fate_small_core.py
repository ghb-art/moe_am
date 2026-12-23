"""CPU-only source-Gate-input -> next-Gate predictor; no history or target Norm.

Mathematics adapted from Fate, FFFzy/Fate_open f7c0eebc (MIT).
The fixed BF16 model, native routing and expert format remain unchanged.
"""
import queue
import threading
import time
from .common import check_lease


class FateGate:
    def __init__(self, matrices, *, top_k=6):
        import torch
        self.matrices = dict(matrices)
        self.top_k = top_k
        for layer, weight in self.matrices.items():
            if (type(layer) is not int or not isinstance(weight, torch.Tensor)
                    or weight.device.type != 'cpu' or weight.dtype != torch.float32 or weight.ndim != 2
                    or weight.shape[0] < top_k or not bool(torch.isfinite(weight).all())):
                raise ValueError('Fate needs finite CPU FP32 target Gate matrices')

    def predict(self, target, normalized):
        import torch
        import torch.nn.functional as F
        weight = self.matrices[target]
        if (normalized.device.type != 'cpu' or normalized.dtype != torch.bfloat16
                or normalized.numel() != weight.shape[1] or not bool(torch.isfinite(normalized).all())):
            raise ValueError('Fate requires the finite, real, already-normalized CPU BF16 input')
        with torch.inference_mode():
            logits = F.linear(normalized.reshape(1, 1, -1).float(), weight)
            if not bool(torch.isfinite(logits).all()):raise ValueError('Nonfinite Fate logits')
            probabilities = logits.softmax(dim=-1, dtype=torch.float32)
            ids = torch.topk(probabilities, self.top_k, dim=-1, sorted=False).indices.reshape(-1).tolist()
        return dict(ids=ids, candidate=None, fallback_reason=None, state=normalized)


class FateRequest:
    def __init__(self, gate):
        self.gate = gate
        self.step = None
        self.last_step = -1
        self.next_target = None
        self.closed = False

    def begin_token(self, step):
        if self.closed or self.step is not None or step != self.last_step+1:
            raise ValueError('Invalid Fate token boundary')
        self.step, self.next_target = step, 2

    def first(self, target, normalized):
        if self.closed or self.step is None or target != self.next_target:
            raise ValueError('Fate target is missing, repeated or out of order')
        result = self.gate.predict(target, normalized)
        self.next_target += 1
        return result

    def finish_token(self):
        if self.step is None or self.next_target != 27:raise ValueError('Incomplete Fate token')
        self.last_step, self.step, self.next_target = self.step, None, None

    def end_request(self):
        if self.step is not None:raise ValueError('Cannot close an incomplete Fate request')
        self.closed = True


class FateActor:
    """One bounded CPU worker. No dropped tasks and no model-thread result wait."""
    def __init__(self, predictor, pool, *, lease_path=None, max_messages=8192):
        self.predictor, self.pool, self.lease_path = predictor, pool, lease_path
        from .local_single_cpu_actor import CachedLease
        self.lease = CachedLease(lease_path) if lease_path else None
        self.q = queue.Queue(maxsize=max_messages)
        self.closed = False
        self.error = None
        self.results = []
        self.maximum = 0
        self.worker = threading.Thread(target=self._run, name='fate-cpu-gate', daemon=True)
        self.worker.start()

    def submit(self, packet):
        if self.closed:raise RuntimeError('Fate actor is closed')
        if self.error is not None:raise RuntimeError('Fate worker failed') from self.error
        try:self.q.put_nowait(packet)
        except queue.Full as error:raise RuntimeError('Fate queue capacity exhausted; invalidate request') from error
        self.maximum = max(self.maximum, self.q.qsize())

    def _run(self):
        import torch
        with torch.inference_mode():
            while True:
                packet = self.q.get()
                if packet is None:
                    inner = getattr(self.predictor, 'inner', self.predictor)
                    if self.error is None and inner.step is not None:
                        self.error = ValueError('Cannot drain incomplete Fate Token')
                    self.q.task_done(); return
                start = time.perf_counter_ns()
                try:
                    if self.error is not None:continue
                    if self.lease is not None:self.lease.check()
                    if packet.kind == 'begin':self.predictor.begin_token(packet.step)
                    elif packet.kind == 'finish':self.predictor.finish_token()
                    elif packet.kind == 'predict':
                        normalized = self.pool.prepare(packet)
                        if self.lease is not None:self.lease.check()
                        result = self.predictor.first(packet.layer, normalized)
                        ready = time.perf_counter_ns()
                        self.results.append(dict(step=packet.step, layer=packet.layer, stage='first',
                            enqueued_ns=packet.enqueue_ns, worker_started_ns=start, cpu_result_ready_ns=ready,
                            queue_wait_ns=start-packet.enqueue_ns, ids=result['ids'], candidate=None,
                            fallback_reason=None))
                    else:raise ValueError('Unknown Fate packet')
                except BaseException as error:
                    if self.error is None:self.error = error
                finally:self.q.task_done()

    def finish(self):
        started = time.perf_counter_ns()
        if not self.closed:
            self.closed = True
            self.q.put(None)
        self.worker.join()
        if self.error is not None:raise RuntimeError('Fate worker failed') from self.error
        return self.results, dict(drain_wait_ns=time.perf_counter_ns()-started, max_messages=self.maximum,
                                  inputs=self.pool.stats(), residual_audit_events=0)
