"""One diagnostic CPU checkpoint: native IDs ready, before demand acquire.

Borrow existing completion tokens; never synchronize, take leases, touch LRU,
or allocate a CUDA event. The sequential nonblocking observations occupy a
recorded CPU interval, not a single precise GPU timestamp. Call ``finalize``
inside the installed scope after the real request has drained.
"""
from collections import Counter
from contextlib import contextmanager
import threading
import time

from .top4_readiness_probe import Top4ReadinessRecorder

CHECKPOINT = 'native_ids_ready_before_demand'


def _six(values):
    values = tuple(values)
    if len(values) != 6 or len(set(values)) != 6 or any(type(e) is not int or not 0 <= e < 64 for e in values):
        raise ValueError('Expected six unique CPU expert IDs')
    return values


class ReadinessRecorder(Top4ReadinessRecorder):
    def __init__(self, request_id, *, targets=tuple(range(2, 27))):
        super().__init__(request_id, targets=targets)
        self.native = []

    def checkpoint(self, step, layer, cache, *, actual_ids):
        if threading.get_ident() != self.owner or cache is not self.cache or layer not in self.targets or self.finished:
            raise RuntimeError('Invalid readiness checkpoint ownership')
        actual = _six(actual_ids); requested = time.perf_counter_ns()
        arbiter = cache.coordinator
        with arbiter.condition, cache._metadata_lock, self.lock:
            marker = CHECKPOINT, step, layer
            if marker in self.checkpoints:
                raise RuntimeError('Repeated readiness checkpoint')
            started = time.perf_counter_ns(); event = arbiter.events.get((step, layer))
            predicted = None if event is None else _six(event['predicted_ids'])
            items = self.copy_by_target.get((step, layer), ())
            copies = [self._copy_row(item, cache, CHECKPOINT, started) for item in items]
            self.copies.extend(copies)
            actions = {} if event is None else dict(event['actions'])
            rows = [self._prediction_row(cache, step, layer, rank,
                None if predicted is None else predicted[rank-1], CHECKPOINT, started,
                copies, actions) for rank in range(1, 7)]
            native = [self._prediction_row(cache, step, layer, rank, expert,
                CHECKPOINT, started, copies, actions) for rank, expert in enumerate(actual, 1)]
            self.predictions.extend(rows); self.native.extend(native)
            finished = time.perf_counter_ns()
            self.checkpoints[marker] = dict(request_id=self.request_id, checkpoint=CHECKPOINT,
                step=step, layer=layer, requested_ns=requested, started_ns=started, finished_ns=finished,
                lock_wait_ns=started-requested, snapshot_duration_ns=finished-started,
                prediction_present=predicted is not None,
                all_predicted_six_ready=all(row['status'] == 'cached_ready' for row in rows),
                all_native_six_ready=all(row['status'] == 'cached_ready' for row in native),
                actual_ids=list(actual), predicted_ids=None if predicted is None else list(predicted))

    def finalize(self, result):
        steps = result['decode_steps']
        if (threading.get_ident() != self.owner or result['request_id'] != self.request_id
                or type(steps) is not int or not 0 <= steps <= 64 or self.finished):
            raise RuntimeError('Invalid readiness request finish')
        expected = {(CHECKPOINT, step, layer) for step in range(steps) for layer in self.targets}
        if set(self.checkpoints) != expected:
            raise RuntimeError('Incomplete native demand checkpoints')
        # A racing physical enqueue is never queried later and backdated.
        observed = {row['physical_copy_id'] for row in self.copies}
        for item in self.copy_refs:
            if item['physical_copy_id'] in observed:
                continue
            check = self.checkpoints[CHECKPOINT, item['step'], item['layer']]
            after = type(item['submit_ns']) is int and item['submit_ns'] > check['finished_ns']
            row = {key:item[key] for key in ('step', 'layer', 'expert', 'generation', 'slot_index',
                                            'physical_copy_id', 'submit_ns', 'registered_ns')}
            row.update(request_id=self.request_id, checkpoint=CHECKPOINT,
                checkpoint_started_ns=check['started_ns'], observed_ns=None,
                status='incomplete' if after else 'unknown',
                reason='physical_submit_after_checkpoint' if after else 'copy_publication_raced_checkpoint',
                copy_complete=None, same_generation=None, slot_busy=None, pending_commit=None, query_error=None)
            self.copies.append(row)
        physical = {i:row for i,row in enumerate(result['transfers']) if row['kind'] == 'prefetch'}
        if (len(self.copy_refs) != len(physical) or len(self.copies) != len(physical)
                or {row['physical_copy_id'] for row in self.copies} != set(physical)):
            raise RuntimeError('Actual physical prefetch copy coverage differs')
        for row in self.copies:
            source = physical[row['physical_copy_id']]
            if any(row[key] != source[key] for key in ('step', 'layer', 'expert', 'submit_ns')):
                raise RuntimeError('Actual physical copy identity differs')
        output = dict(passed=True, request_id=self.request_id, steps=steps,
            checkpoints=list(self.checkpoints.values()), predictions=self.predictions, native=self.native,
            copies=self.copies, physical_prefetch_copies=len(physical),
            copy_status_counts=dict(Counter(row['status'] for row in self.copies)),
            actual_selection_used_for_copy_classification=False, synchronization_used=False,
            observation='Sequential CPU nonblocking queries after native ID delivery and batch protection, before first demand acquire',
            model_stream_gate_completion_timestamp_measured=False, diagnostic_only=True)
        self.finished = True; self._clear()
        return output

    def _clear(self):
        self.copy_refs.clear(); self.copy_by_target.clear(); self.copy_by_generation.clear()
        self.copy_identities.clear(); self.slot_lookup.clear(); self.cache = None


@contextmanager
def installed(ctx, request_id):
    """Install after cache/H2D/scheduler scopes; finalize before leaving."""
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .local_prefetch_13g_runtime import _step
    recorder = ReadinessRecorder(request_id)
    original_begin, original_submit = ConcurrentExpertSlotCache.begin_demand, DirectPinnedTransfer._submit

    def begin(cache, keys):
        keys = tuple(keys); result = original_begin(cache, keys)
        request = ctx.sink._bound()
        if request.request_id != request_id or request.cache is not cache:
            raise RuntimeError('Foreign native demand batch')
        recorder.bind(cache); step = _step(request.observer)
        layers = {key[0] for key in keys}
        if len(layers) != 1:
            raise RuntimeError('Native demand batch spans layers')
        layer = next(iter(layers))
        if step is not None and layer in recorder.targets:
            recorder.checkpoint(step, layer, cache, actual_ids=tuple(key[1] for key in keys))
        return result

    def submit(transport, values, key, kind):
        token = original_submit(transport, values, key, kind)
        if kind == 'prefetch':
            cache = recorder.cache
            if cache is None or transport is not cache.transport:
                raise RuntimeError('Unbound physical prefetch transport')
            recorder.register_copy(cache, values, tuple(key), token, len(transport.records)-1)
        return token

    ConcurrentExpertSlotCache.begin_demand, DirectPinnedTransfer._submit = begin, submit
    try:
        yield recorder
    finally:
        ConcurrentExpertSlotCache.begin_demand, DirectPinnedTransfer._submit = original_begin, original_submit
        recorder._clear()
