"""Existing fixed-input FIFO with one/two/no deliveries per causal packet.

The input protocol stays nominal targets 2..26 plus a true-token finish.
The first packet emits target2 (one-layer boundary) then target3; packets
3..25 emit target+1; packet26 only maintains the real online query keys.
"""
import time

from .common import BusinessBusy, check_lease
from .cpu_background_actor import BackgroundActor
from .history_live_queue import QueueOverflow


def delivered_targets(packet_target):
    if type(packet_target) is not int or not 2 <= packet_target <= 26:
        raise ValueError('Expected a nominal source packet target in2..26')
    return (2, 3) if packet_target == 2 else (() if packet_target == 26 else (packet_target+1,))


class TwoAheadActor(BackgroundActor):
    """Same CPU worker, queues, input ownership and exception-drain policy."""
    def _run(self):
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
                            if (not isinstance(ids, list) or len(ids) != 6 or len(set(ids)) != 6
                                    or any(type(e) is not int or not 0 <= e < 64 for e in ids)):
                                raise ValueError('Prediction IDs must be unique CPU Top6 integers')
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
