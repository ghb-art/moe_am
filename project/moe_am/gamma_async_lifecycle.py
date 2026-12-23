"""Bounded, single-prediction transport for the gamma-only experiment.

This module does not load a model, launch an experiment, or patch old modules.
It adapts the existing authenticated Graph packet observer and early-D2H CPU
observer.  All model-produced snapshots use fixed request-owned storage; no
slot can be reused until the request has been fully drained.

Callers must keep the real model's modules separate, authenticate its hooks,
obey the platform guard and synchronize the appropriate consumer stream only
after text-ready when collecting request-complete timing.  CPU and GPU
clock conversion is intentionally left to the existing clock calibration.
"""
from __future__ import annotations

import threading
import time
import copy

from .history_live_queue import QueueOverflow
from .local_single_graph import GraphPrediction, GraphSchedule
from .local_single_graph_fused_stage import FusedStageGraph
from .local_single_graph_live import GraphLiveRequest, REASONS, graph_observer_class
from .local_single_cpu_early_d2h import EarlyPacketActor, EarlyPacketObserver, EarlyPredictor, SlotPool
from .local_single_cpu_packet import CpuPacketActor
from .local_single_cpu_pinned_packet import _host_pin_stats

HIDDEN = 2048
MAX_STEPS = 64
TARGETS = tuple(range(2, 27))
VECTORS_PER_STEP = 77  # a[1:27], ffn[0:26], z for targets 2..26
MAX_MESSAGES = 8192
MAX_SNAPSHOT_BYTES = 32 << 20
SNAPSHOT_BYTES = MAX_STEPS * VECTORS_PER_STEP * HIDDEN * 2
assert SNAPSHOT_BYTES <= MAX_SNAPSHOT_BYTES


class StableGpuArena:
    """One immutable BF16 slot per native hook, allocated once per worker.

    The arena is reused only between fully drained requests. Each request's
    ordinal is assigned by the authentic observer, in native hook order.
    """
    def __init__(self, stream, *, torch_module=None, max_steps=MAX_STEPS):
        if torch_module is None:
            import torch as torch_module
        if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
            raise ValueError('The snapshot arena supports 1..64 decode steps')
        if getattr(getattr(stream, 'device', None), 'type', None) != 'cuda':
            raise ValueError('The owning model stream must be CUDA')
        self.torch, self.stream, self.max_steps = torch_module, stream, max_steps
        self.owner = threading.get_ident()
        with torch_module.cuda.stream(stream):
            self.storage = torch_module.empty((max_steps, VECTORS_PER_STEP, HIDDEN),
                                              dtype=torch_module.bfloat16, device=stream.device)
        self.storage_bytes = self.storage.untyped_storage().nbytes()
        if self.storage_bytes != max_steps * VECTORS_PER_STEP * HIDDEN * 2 or self.storage_bytes > MAX_SNAPSHOT_BYTES:
            raise RuntimeError('Unexpected GPU snapshot allocation')
        self.request_id = None
        self.counts = None
        self.poisoned = False

    def _owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Snapshot arena must be owned by model thread')
        if self.torch.cuda.current_stream(device=self.stream.device) != self.stream:
            raise RuntimeError('Native input snapshots must be written on model stream')
        if self.poisoned:
            raise RuntimeError('Snapshot arena is poisoned')

    def begin_request(self, request_id):
        self._owner()
        if self.request_id is not None or not isinstance(request_id, str) or not request_id:
            raise ValueError('An idle arena and one request identity are required')
        self.request_id, self.counts = request_id, [0] * self.max_steps

    def snapshot(self, step, tensor):
        self._owner()
        if (self.request_id is None or type(step) is not int or not 0 <= step < self.max_steps
                or not isinstance(tensor, self.torch.Tensor) or tensor.device != self.stream.device
                or tensor.dtype != self.torch.bfloat16 or tuple(tensor.shape) != (1, 1, HIDDEN)
                or not tensor.is_contiguous()):
            self.poisoned = True
            raise ValueError('Expected one contiguous native CUDA BF16 vector')
        ordinal = self.counts[step]
        if ordinal >= VECTORS_PER_STEP:
            self.poisoned = True
            raise QueueOverflow('Request snapshot capacity exhausted; invalidate trial')
        self.counts[step] += 1
        slot = self.storage[step, ordinal].view(1, 1, HIDDEN)
        slot.copy_(tensor.detach(), non_blocking=True)
        return slot, HIDDEN * 2

    def end_request(self, steps, *, actor, consumer_streams):
        """Release only after the actual worker and all consumers have drained.

        The caller synchronizes its consumer streams at the measured tail-drain
        boundary before calling this nonblocking proof check. A failed query or
        a still-live worker poisons the arena; a fresh process is then required.
        """
        self._owner()
        if (self.request_id is None or type(steps) is not int or not 0 <= steps <= self.max_steps
                or actor is None or getattr(actor, 'closed', None) is not True
                or getattr(actor, 'error', None) is not None
                or not callable(getattr(getattr(actor, 'worker', None), 'is_alive', None))
                or actor.worker.is_alive() or not isinstance(consumer_streams, (tuple, list))
                or not consumer_streams
                or self.counts[:steps] != [VECTORS_PER_STEP] * steps
                or any(self.counts[steps:])):
            self.poisoned = True
            raise RuntimeError('Cannot release unconsumed/incomplete request snapshots')
        for stream in consumer_streams:
            if (getattr(stream, 'device', None) != self.stream.device
                    or not callable(getattr(stream, 'query', None)) or stream.query() is not True):
                self.poisoned = True
                raise RuntimeError('Consumer stream did not drain before snapshot release')
        self.request_id, self.counts = None, None


class PinnedGraphDelivery:
    """P-stream to pinned CPU sink; one never-reused slot per E0 event.

    The authenticated prediction worker synchronizes its copy-complete event;
    the model thread never waits. All transfers, event waits and callback work
    occur before the CPU-ID-ready timestamp, and are included in its latency.
    """
    def __init__(self, stream, request_id, *, torch_module=None, max_steps=MAX_STEPS, consumer):
        if torch_module is None:
            import torch as torch_module
        if (type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS
                or not isinstance(request_id, str) or not request_id or not callable(consumer)
                or getattr(getattr(stream, 'device', None), 'type', None) != 'cuda'):
            raise ValueError('Invalid prediction-stream delivery configuration')
        self.torch, self.stream, self.request_id = torch_module, stream, request_id
        self.max_steps, self.consumer = max_steps, consumer
        self.owner = threading.get_ident()
        self.mode = None
        self.slots = torch_module.empty((max_steps * len(TARGETS), 10), dtype=torch_module.int64,
                                        device='cpu', pin_memory=True)
        self.storage_bytes = self.slots.untyped_storage().nbytes()
        if (not self.slots.is_pinned() or self.storage_bytes != max_steps * len(TARGETS) * 10 * 8
                or self.storage_bytes > MAX_SNAPSHOT_BYTES):
            raise RuntimeError('Pinned ID and metadata slots differ from bound')
        self.seen, self.records = set(), {}
        self.poisoned = False

    def bind_request(self, request_id, stream, *, mode, previous_actor=None):
        """Rebind fixed slots between drained requests, never during a trial."""
        if (self.poisoned or threading.get_ident() != self.owner
                or mode not in ('serial', 'async') or not isinstance(request_id, str) or not request_id
                or stream.device != self.stream.device or not self.stream.query()
                or not stream.query()):
            raise RuntimeError('Cannot rebind live or poisoned pinned delivery')
        if self.seen:
            if (self.mode == 'async' and (previous_actor is None
                    or getattr(previous_actor, 'closed', None) is not True
                    or getattr(previous_actor, 'error', None) is not None
                    or previous_actor.worker.is_alive())):
                raise RuntimeError('Previous prediction worker has not drained')
            if (self.mode == 'serial' and (set(self.records) != self.seen
                    or any(not record['gpu_id_copy_done'].query() for record in self.records.values()))):
                raise RuntimeError('Previous serial ID copies have not drained')
            if self.mode not in ('serial', 'async'):
                raise RuntimeError('Previous delivery mode was never bound')
        self.stream, self.request_id, self.mode = stream, request_id, mode
        self.seen.clear(); self.records.clear()

    def deliver(self, step, layer, out, *, gpu_started):
        torch = self.torch
        key = (step, layer)
        if (self.poisoned or type(step) is not int or not 0 <= step < self.max_steps
                or layer not in TARGETS or key in self.seen
                or self.mode not in ('serial', 'async')
                or (threading.get_ident() == self.owner) != (self.mode == 'serial')
                or torch.cuda.current_stream(device=self.stream.device) != self.stream
                or gpu_started is None):
            self.poisoned = True
            raise ValueError('Duplicate/invalid P-stream prediction delivery')
        ids = out['ids']
        if ids.dtype != torch.int64 or tuple(ids.shape) != (6,) or ids.device != self.stream.device:
            self.poisoned = True
            raise ValueError('Expected six native Gate GPU expert IDs')
        index = step * len(TARGETS) + layer - TARGETS[0]
        row = self.slots[index]
        self.seen.add(key)
        submitted = time.perf_counter_ns()
        try:
            gpu_done = torch.cuda.Event(enable_timing=True)
            gpu_done.record(self.stream)
            row[:6].copy_(ids, non_blocking=True)
            for dst, name in enumerate(('area', 'index', 'reason', 'valid_candidates'), start=6):
                value = out[name]
                if value.dtype != torch.int64 or value.numel() != 1 or value.device != self.stream.device:
                    raise ValueError('Graph result metadata must be GPU int64 scalars')
                row[dst].copy_(value, non_blocking=True)
            done = torch.cuda.Event(enable_timing=True)
            done.record(self.stream)
            # This executes only on the prediction worker, never the model hook.
            done.synchronize()
            values = [int(x) for x in row.tolist()]
            result_ids = values[:6]
            if len(set(result_ids)) != 6 or any(not 0 <= x < 64 for x in result_ids):
                raise ValueError('Pinned CPU sink received invalid expert IDs')
            meta = {'request_id': self.request_id, 'decode_step': step, 'target_layer': layer}
            self.consumer(dict(meta), list(result_ids))
            ready = time.perf_counter_ns()
            record = {**meta, 'ids': result_ids, 'area': values[6], 'index': values[7],
                      'reason': values[8], 'valid_candidates': values[9],
                      'gpu_prediction_start': gpu_started, 'gpu_prediction_done': gpu_done,
                      'gpu_id_copy_done': done, 'cpu_copy_submit_ns': submitted,
                      'cpu_id_ready_ns': ready, 'd2h_bytes': 10 * 8}
            self.records[key] = record
            return record
        except BaseException:
            self.poisoned = True
            raise


class PinnedAsyncGraph(FusedStageGraph):
    """Existing fused-stage Graph replayed on one owning CUDA stream."""
    def __init__(self, *args, delivery, **kwargs):
        super().__init__(*args, **kwargs)
        if delivery.stream != self.stream:
            raise ValueError('Graph and CPU delivery must share the P stream')
        self.delivery = delivery

    def first(self, z, *, producer_ready):
        def run():
            if self.graph is None or self.owner_request is None:
                raise ValueError('A captured request graph is required')
            if self.owner_request[0] != self.delivery.request_id:
                raise ValueError('Pinned delivery belongs to another request')
            self.schedule.predict()
            if (producer_ready is None or z.device != self.index.device
                    or z.dtype != self.torch.bfloat16 or z.numel() != HIDDEN):
                raise ValueError('Prediction requires its own legal producer snapshot')
            self.stream.wait_event(producer_ready)
            z.record_stream(self.stream)
            with self.torch.cuda.stream(self.stream):
                started = self.torch.cuda.Event(enable_timing=True)
                started.record(self.stream)
                self.a.copy_(self.current[('a', self.layer-1)])
                self.m.copy_(self.current[('ffn', self.layer-2)])
                self.z.copy_(z.detach().reshape(-1))
                self.graph.replay()
                record = self.delivery.deliver(self.schedule.step, self.layer, self.out,
                                               gpu_started=started)
            return GraphPrediction(record['ids'], self.out['state'], self.out['area'],
                                   self.out['index'], self.out['reason'], self.out['score'],
                                   self.allowed_count + max(0, self.schedule.completed-1),
                                   self.out['valid_candidates'], self.out['query_keys'],
                                   self.out['query_valid'], self.out['query_zero'])
        return self._checked(run)


def fork_gamma_graph(base, gate, *, delivery):
    """Capture a second Graph over the same one-copy static/online tensors.

    Call only between requests on an idle, drained stream.  The returned graph
    has a separate schedule, captured graph and private allocator pool; its
    external static addresses and online history are references to the base.
    The caller must capture the returned object before any trial and must never
    run A and B concurrently.  Both wrappers must refer to the same parameters.
    """
    if (not isinstance(base, PinnedAsyncGraph) or base.poisoned or base.graph is None
            or base.schedule.step is not None or not base.stream.query()
            or delivery is not base.delivery or delivery.stream != base.stream
            or getattr(gate, 'variant', None) != 'gamma_only'
            or base.layer not in gate.layers or base.layer not in base.gate.layers):
        raise ValueError('Gamma graph fork requires an idle captured A graph')
    old_norm, old_gate = base.gate.layers[base.layer]
    new_norm, new_gate = gate.layers[base.layer]
    if old_norm is not new_norm or old_gate is not new_gate:
        raise ValueError('Gamma graph must share the exact original prediction parameters')
    variant = copy.copy(base)
    variant.gate = gate
    variant.schedule = GraphSchedule(base.layer, base.schedule.capacity)
    variant.current = {}
    variant.graph = None
    variant.out = None
    variant.poisoned = False
    variant.owner_request = None
    variant.capture_metrics = None
    # copy.copy preserves all static tensors and the one online LayerRows.
    if variant.online is not base.online or any(getattr(variant, k) is not getattr(base, k)
            for k in ('allowed', 'offline_rank', 'online_rank', 'completed_d', 'raw_d', 'a', 'm', 'z')):
        raise RuntimeError('Gamma graph did not retain the shared fixed buffers')
    return variant


def rebind_graphs(graphs, delivery, stream, *, request_id, mode, previous_actor=None):
    """Move idle A/B replays between model and prediction streams safely.

    No synchronization is hidden here. The caller must finish the prior trial,
    drain its actor and synchronize both streams within its measured tail first.
    One graph set may replay at a time; this function cannot prove external
    model consumers have drained, so the runner must also validate its own
    single-group lifecycle before invoking it.
    """
    if (not isinstance(graphs, (tuple, list)) or not graphs
            or any(not isinstance(g, PinnedAsyncGraph) or g.delivery is not delivery
                   or g.poisoned or g.schedule.step is not None or g.graph is None
                   or g.stream != delivery.stream for g in graphs)):
        raise ValueError('Only idle captured graphs sharing one delivery can be rebound')
    delivery.bind_request(request_id, stream, mode=mode, previous_actor=previous_actor)
    for graph in graphs:
        graph.stream = stream
    return {'graphs': len(graphs), 'request_id': request_id,
            'online_history_storage_reused': True, 'stream_rebound_after_query': True}


class PinnedGraphRequest(GraphLiveRequest):
    """Use pinned metadata from the same completed prediction, not .item()."""
    def first(self, layer, z):
        def run():
            packet = self.packet
            if (self.step is None or packet is None or packet.kind != 'predict'
                    or packet.layer != layer or z is not packet.z or layer in self.predicted):
                raise ValueError('Prediction is not its authenticated E0 packet')
            graph = self.graphs[layer]
            result = graph.first(z, producer_ready=packet.ready)
            delivery = graph.delivery.records[(self.step, layer)]
            area, index, reason = delivery['area'], delivery['index'], delivery['reason']
            if area == 0:
                if not 0 <= index < len(self.coordinates):
                    raise ValueError('Invalid offline history index')
                rid, step = self.coordinates[index]
                candidate = {'request_id': rid, 'decode_step': step}
            elif area == 1:
                if not 1 <= index < self.step:
                    raise ValueError('Online candidate is not an earlier complete token')
                candidate = {'request_id': self.request_id, 'decode_step': index}
            elif area == -1:
                candidate = None
            else:
                raise ValueError('Unknown selected history area')
            if reason not in REASONS:
                raise ValueError('Unknown fallback reason')
            value = {'ids': result.ids, 'state': result.state, 'candidate': candidate,
                     'fallback_reason': REASONS[reason], 'raw_candidates': result.raw_candidates,
                     'valid_candidates': delivery['valid_candidates']}
            self.predicted.add(layer)
            if self.audit_callback is not None:
                self.audit_callback(self.step, layer, 'first', value)
            return value
        return self._checked(run)


def stable_graph_observer_class():
    """Authenticated Graph observer with fixed producer snapshots."""
    base = graph_observer_class()
    class StableGraphObserver(base):
        def __init__(self, *args, arena, **kwargs):
            self.arena, self.cpu_e0_ns = arena, {}
            super().__init__(*args, **kwargs)
        def _hold(self, tensor):
            return self.arena.snapshot(self.step, tensor)
        def _norm(self, source):
            hook = super()._norm(source)
            def wrapped(module, args, kwargs):
                if self.phase == 'decode':
                    key = (self.step, source+1)
                    if key in self.cpu_e0_ns:
                        raise RuntimeError('Duplicate E0 timestamp')
                    self.cpu_e0_ns[key] = time.perf_counter_ns()
                return hook(module, args, kwargs)
            return wrapped
    return StableGraphObserver


class FullRequestPinnedPool(SlotPool):
    """Existing early-D2H protocol with 64-token no-reuse pinned slots."""
    def __init__(self, *, transfer_stream, observer_token, torch_module=None,
                 max_steps=MAX_STEPS, audit=False):
        if torch_module is None:
            import torch as torch_module
        if (type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS
                or getattr(getattr(transfer_stream, 'device', None), 'type', None) != 'cuda'
                or observer_token is None):
            raise ValueError('Invalid fixed-request pinned snapshot configuration')
        capacity = max_steps * VECTORS_PER_STEP
        self.torch, self.capacity, self.audit, self.transfer_stream = torch_module, capacity, bool(audit), transfer_stream
        self.observer_token = observer_token
        self.pin_before = _host_pin_stats(torch_module)
        self.storage = torch_module.empty((capacity, HIDDEN), dtype=torch_module.bfloat16,
                                          device='cpu', pin_memory=True)
        if (not self.storage.is_pinned() or self.storage.untyped_storage().nbytes() != capacity * HIDDEN * 2
                or self.storage.untyped_storage().nbytes() > MAX_SNAPSHOT_BYTES):
            raise RuntimeError('Pinned snapshot allocation exceeds contract')
        self.pin_after = _host_pin_stats(torch_module)
        self.lock = threading.Lock(); self.free = list(range(capacity-1, -1, -1))
        self.slots = {}; self.markers = {}; self.root_events = {}; self.generations = [0]*capacity; self.max_live = 0
        self.seen_keys = set()
        self.poisoned = False; self.retired = False; self.drain_ok = None; self.poison_reason = None
        self.outstanding_at_retire = None; self.sequence = 0; self.producer_stream = None
        self.copies = 0; self.group_events = 0; self.enqueue_ns = 0; self.wait_ns = 0; self.wait_count = 0; self.audit_checks = 0
        self.timing_markers = {}

    def reserve(self, key, source):
        with self.lock:
            if self.poisoned or self.retired:
                raise RuntimeError('Pinned input pool is poisoned or retired')
            if key in self.seen_keys:
                raise ValueError('A native input coordinate cannot be published twice')
            if not self.free:
                raise QueueOverflow('Fixed request pinned input capacity exceeded')
            index = self.free.pop()
            self.generations[index] += 1
            row = self.storage[index]
            item = {'index': index, 'generation': self.generations[index], 'key': key,
                    'row': row, 'source': source, 'producer_event': None,
                    'scheduled': False, 'sequence': None, 'consumer_ready': False,
                    'marker_id': None}
            self.seen_keys.add(key)
            self.slots[key] = item
            self.max_live = max(self.max_live, len(self.slots))
            return item

    def release(self, key, tensor):
        # Unlike the original ring, the slot index is not returned for reuse.
        with self.lock:
            item = self.slots.get(key)
            if (self.poisoned or self.retired or item is None or item['row'] is not tensor
                    or not item['scheduled'] or not item['consumer_ready']):
                raise ValueError('Pinned slot cannot be released before CPU consumption')
            del self.slots[key]

    def marker(self, stream, **kwargs):
        event = super().marker(stream, **kwargs)
        if kwargs.get('kind') == 'predict':
            key = (kwargs['step'], kwargs['target'])
            if key in self.timing_markers:
                self.poison(RuntimeError('Duplicate D2H timing marker'))
                raise ValueError('Duplicate D2H timing marker')
            with self.torch.cuda.stream(stream):
                timestamp = self.torch.cuda.Event(enable_timing=True)
                timestamp.record(stream)
            self.timing_markers[key] = timestamp
        return event

    def reset_after_drain(self, *, previous_actor):
        """Reuse the one pinned backing store only after request completion."""
        if (previous_actor is None or getattr(previous_actor, 'closed', None) is not True
                or getattr(previous_actor, 'error', None) is not None
                or not callable(getattr(getattr(previous_actor, 'worker', None), 'is_alive', None))
                or previous_actor.worker.is_alive() or not self.transfer_stream.query()):
            raise RuntimeError('CPU pinned inputs still have live consumers')
        with self.lock:
            if self.poisoned or self.retired or self.slots or self.markers or self.root_events:
                raise RuntimeError('CPU pinned pool is not fully drained')
            self.free = list(range(self.capacity-1, -1, -1))
            self.seen_keys.clear()
            self.timing_markers.clear()
            self.max_live = self.sequence = 0
            self.producer_stream = None
            self.copies = self.group_events = self.enqueue_ns = self.wait_ns = self.wait_count = self.audit_checks = 0


class FullRequestCpuActor(EarlyPacketActor):
    """Early-D2H CPU worker with request-owned slots and 8192 packet cap."""
    def __init__(self, predictor, stream, *, lease_path, audit=False, max_steps=MAX_STEPS, pool=None):
        if pool is None:
            self.observer_token = object()
            self.pool = FullRequestPinnedPool(transfer_stream=stream, observer_token=self.observer_token,
                                              max_steps=max_steps, audit=audit)
        else:
            if (not isinstance(pool, FullRequestPinnedPool) or pool.transfer_stream is not stream
                    or pool.poisoned or pool.retired or pool.slots or pool.seen_keys
                    or pool.markers or pool.root_events or pool.timing_markers
                    or pool.capacity != max_steps * VECTORS_PER_STEP or pool.audit != bool(audit)):
                raise ValueError('Reusable CPU pinned pool is not clean and compatible')
            self.pool, self.observer_token = pool, pool.observer_token
        self.early_predictor = EarlyPredictor(predictor, self.pool)
        self.early_stream = stream
        CpuPacketActor.__init__(self, self.early_predictor, stream, lease_path=lease_path,
                                prepare=self.early_predictor.prepare,
                                max_pending_bytes=64 << 20, max_messages=MAX_MESSAGES)


class FullRequestCpuObserver(EarlyPacketObserver):
    """CPU async observer using the same fixed native-input snapshot arena."""
    def __init__(self, *args, arena, **kwargs):
        self.arena, self.cpu_e0_ns = arena, {}
        super().__init__(*args, **kwargs)
    def _hold(self, tensor):
        return self.arena.snapshot(self.step, tensor)
    def _norm(self, source):
        hook = super()._norm(source)
        def wrapped(module, args, kwargs):
            if self.phase == 'decode':
                key = (self.step, source+1)
                if key in self.cpu_e0_ns:
                    raise RuntimeError('Duplicate E0 timestamp')
                self.cpu_e0_ns[key] = time.perf_counter_ns()
            return hook(module, args, kwargs)
        return wrapped
