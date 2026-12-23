"""Read-only, diagnostic-only Top4 readiness at two CPU checkpoints.

``gate_pre_cpu_cutoff`` is the model's CPU Gate pre-hook deadline publication;
it does not mean that the GPU Gate has completed. ``native_ids_ready_before_demand``
is after the original runner has delivered native IDs to CPU and protected
the native batch, before its first demand acquire. Event.query() never waits.
The sequential observations have an explicit CPU interval, not an invented
single GPU timestamp. Installing this probe changes diagnostic overhead only;
it does not change admission, LRU, leases, completion flags or prefetch policy.
"""
from contextlib import contextmanager
from collections import Counter
import threading
import time


CHECKPOINTS = ('gate_pre_cpu_cutoff', 'native_ids_ready_before_demand')
STATUSES = ('cached_ready', 'transfer_inflight', 'queued_or_missing',
            'evicted_after_completed', 'unknown', 'nopred')


def _query(token):
    if token is None:
        return True, None
    try:
        return bool(token.query()), None
    except Exception as error:
        return None, type(error).__name__ + ': ' + str(error)


class Top4ReadinessRecorder:
    """Small JSON records plus borrowed references to already existing Events.

    Locks are always acquired in coordinator -> cache metadata -> recorder
    order. No readiness call takes a lease, touches an LRU clock, calls a
    transfer finalizer, or creates a CUDA Event/tensor.
    """
    def __init__(self, request_id, *, targets=tuple(range(2, 27))):
        self.request_id = request_id
        self.targets = tuple(targets)
        self.owner = threading.get_ident()
        self.lock = threading.RLock()
        self.cache = None
        self.slot_lookup = {}
        self.copy_refs = []
        self.copy_by_target = {}
        self.copy_by_generation = {}
        self.copy_identities = set()
        self.checkpoints = {}
        self.predictions = []
        self.copies = []
        self.finished = False

    def bind(self, cache):
        if threading.get_ident() != self.owner:
            raise RuntimeError('Only the model thread binds the request cache')
        if self.cache is None:
            self.cache = cache
            self.slot_lookup = {id(slot.value): (index, slot)
                                for index, slot in enumerate(cache._slots)}
        elif self.cache is not cache:
            raise RuntimeError('Readiness request cache changed')

    def register_copy(self, cache, values, key, token, record_index):
        """Called after actual H2D enqueue, before reservation commit."""
        if cache is not self.cache or self.finished:
            raise RuntimeError('Foreign or retired readiness copy')
        arbiter = cache.coordinator
        with arbiter.condition:
            intent = arbiter._admitted
            if intent is None or tuple(intent[1:]) != tuple(key):
                raise RuntimeError('Physical prefetch has no exact admitted intent')
            with cache._metadata_lock:
                pair = self.slot_lookup.get(id(values))
                ticket = cache._starting.get(tuple(key))
                if pair is None or ticket is None or ticket.slot is not pair[1]:
                    raise RuntimeError('Physical prefetch reservation identity differs')
                index, slot = pair
                generation = slot.generation + 1
                with self.lock:
                    identity = (intent[0], key[0], key[1], generation, index)
                    if identity in self.copy_identities:
                        raise RuntimeError('Duplicate actual prefetch copy identity')
                    item = dict(identity=identity, step=intent[0],
                        layer=key[0], expert=key[1], generation=generation,
                        slot_index=index, token=token, slot=slot,
                        physical_copy_id=record_index,
                        submit_ns=token.record.get('submit_ns'),
                        registered_ns=time.perf_counter_ns())
                    self.copy_refs.append(item)
                    self.copy_identities.add(identity)
                    self.copy_by_target.setdefault((intent[0], key[0]), []).append(item)
                    self.copy_by_generation[key[0], key[1], generation, index] = item

    @staticmethod
    def _location(cache, key, slot, generation):
        same = cache._by_key.get(key) is slot and slot.generation == generation
        busy = id(slot) in cache._busy_slots
        ticket = cache._starting.get(key)
        pending_commit = (ticket is not None and ticket.slot is slot
                          and slot.generation + 1 == generation)
        return same and not busy, same, busy, pending_commit

    def _copy_row(self, item, cache, checkpoint, started):
        key = item['layer'], item['expert']
        complete, error = _query(item['token'])
        available, same, busy, pending_commit = self._location(
            cache, key, item['slot'], item['generation'])
        if complete is None:
            category, reason = 'unknown', 'completion_query_failed'
        elif not complete:
            category, reason = 'incomplete', 'copy_event_not_complete'
        elif available:
            category, reason = 'ready', 'completed_and_same_valid_generation'
        elif pending_commit:
            category, reason = 'unknown', 'copy_submitted_reservation_not_committed'
        else:
            category, reason = 'lost', 'completed_generation_not_available'
        row = {name: item[name] for name in ('step', 'layer', 'expert',
            'generation', 'slot_index', 'physical_copy_id', 'submit_ns', 'registered_ns')}
        row.update(request_id=self.request_id, checkpoint=checkpoint,
            checkpoint_started_ns=started, observed_ns=time.perf_counter_ns(),
            status=category, reason=reason, copy_complete=complete,
            same_generation=same, slot_busy=busy, pending_commit=pending_commit,
            query_error=error)
        return row

    def _prediction_row(self, cache, step, layer, rank, expert, checkpoint,
                        started, copies, actions):
        row = dict(request_id=self.request_id, step=step, layer=layer, rank=rank,
            expert=expert, checkpoint=checkpoint, checkpoint_started_ns=started,
            slot_index=None, generation=None, physical_copy_id=None,
            copy_complete=None, query_error=None, action=None,
            copy_required_at_checkpoint=None)
        if expert is None:
            row.update(status='nopred', reason='prediction_not_published_at_checkpoint')
        else:
            key = layer, expert
            row['action'] = actions.get(expert)
            slot = cache._by_key.get(key)
            current = None
            if slot is not None:
                # This lookup uses metadata only; the fixed physical pool is small.
                row['slot_index'] = self.slot_lookup[id(slot.value)][0]
                row['generation'] = slot.generation
                current = self.copy_by_generation.get((layer, expert, slot.generation,
                                                       row['slot_index']))
                if current is not None:
                    row['physical_copy_id'] = current['physical_copy_id']
                if id(slot) not in cache._busy_slots and key not in cache._starting:
                    complete, error = _query(slot.transfer)
                    row.update(copy_complete=complete, query_error=error)
                    if complete is None:
                        row.update(status='unknown', reason='completion_query_failed')
                    elif complete:
                        row.update(status='cached_ready',
                            reason=('prefetch_copy_ready' if current else 'already_cached_ready'),
                            copy_required_at_checkpoint=False)
                    else:
                        row.update(status='transfer_inflight', reason='current_copy_event_not_complete',
                            copy_required_at_checkpoint=False)
            if 'status' not in row:
                relevant = [item for item in copies if item['expert'] == expert]
                lost = next((item for item in reversed(relevant) if item['status'] == 'lost'), None)
                unknown = next((item for item in reversed(relevant) if item['status'] == 'unknown'), None)
                unfinished = next((item for item in reversed(relevant)
                                   if item['status'] == 'incomplete'), None)
                if unfinished:
                    row.update(status='transfer_inflight', reason='actual_prefetch_copy_not_complete',
                        physical_copy_id=unfinished['physical_copy_id'], copy_complete=False)
                elif unknown:
                    row.update(status='unknown', reason=unknown['reason'],
                        physical_copy_id=unknown['physical_copy_id'],
                        query_error=unknown['query_error'])
                elif lost:
                    row.update(status='evicted_after_completed', reason=lost['reason'],
                        physical_copy_id=lost['physical_copy_id'], copy_complete=True,
                        copy_required_at_checkpoint=True)
                else:
                    row.update(status='queued_or_missing', reason=(
                        'reservation_not_yet_published' if key in cache._starting else 'no_valid_cached_copy'),
                        copy_required_at_checkpoint=True)
        row['observed_ns'] = time.perf_counter_ns()
        return row

    def checkpoint(self, name, step, layer, cache, *, actual_ids=None):
        if (threading.get_ident() != self.owner or cache is not self.cache
                or name not in CHECKPOINTS or layer not in self.targets or self.finished):
            raise RuntimeError('Invalid readiness checkpoint ownership or identity')
        arbiter = cache.coordinator
        with arbiter.condition:
            with cache._metadata_lock:
                with self.lock:
                    marker = name, step, layer
                    if marker in self.checkpoints:
                        raise RuntimeError('Repeated readiness checkpoint')
                    started = time.perf_counter_ns()
                    event = arbiter.events.get((step, layer))
                    ranked = None if event is None else tuple(event.get('ranked_prediction_ids', ()))
                    if ranked is not None and (len(ranked) != 6 or len(set(ranked)) != 6
                                               or event.get('prefetch_top_k') != 4):
                        raise RuntimeError('Probe requires the unchanged ranked Top4 policy')
                    items = self.copy_by_target.get((step, layer), ())
                    copies = [self._copy_row(item, cache, name, started) for item in items]
                    self.copies.extend(copies)
                    actions = {} if event is None else dict(event['actions'])
                    rows = [self._prediction_row(cache, step, layer, rank,
                        None if ranked is None else ranked[rank-1], name, started,
                        copies, actions) for rank in range(1, 5)]
                    self.predictions.extend(rows)
                    finished = time.perf_counter_ns()
                    self.checkpoints[marker] = dict(request_id=self.request_id,
                        checkpoint=name, step=step, layer=layer, started_ns=started,
                        finished_ns=finished, snapshot_duration_ns=finished-started,
                        prediction_present=ranked is not None,
                        all_four_ready=all(row['status'] == 'cached_ready' for row in rows),
                        actual_ids=None if actual_ids is None else list(actual_ids))

    def finish_request(self, request_id, steps):
        if (request_id != self.request_id or type(steps) is not int or not 0 <= steps <= 64
                or threading.get_ident() != self.owner or self.finished):
            raise RuntimeError('Invalid readiness finish')
        expected = {(name, step, layer) for name in CHECKPOINTS
                    for step in range(steps) for layer in self.targets}
        if set(self.checkpoints) != expected:
            raise RuntimeError('Incomplete readiness checkpoint coverage')
        with self.lock:
            # A previously admitted physical copy can be published after a
            # checkpoint. Never retroactively query it and call it ready.
            observed = {(row['checkpoint'], row['physical_copy_id']) for row in self.copies}
            for item in self.copy_refs:
                for name in CHECKPOINTS:
                    if (name, item['physical_copy_id']) in observed:
                        continue
                    check = self.checkpoints[name, item['step'], item['layer']]
                    definitely_after = (type(item['submit_ns']) is int
                                        and item['submit_ns'] > check['finished_ns'])
                    row = {field: item[field] for field in ('step', 'layer', 'expert',
                        'generation', 'slot_index', 'physical_copy_id', 'submit_ns', 'registered_ns')}
                    row.update(request_id=self.request_id, checkpoint=name,
                        checkpoint_started_ns=check['started_ns'], observed_ns=None,
                        status='incomplete' if definitely_after else 'unknown',
                        reason='physical_submit_after_checkpoint' if definitely_after else 'copy_publication_raced_checkpoint',
                        copy_complete=None, same_generation=None, slot_busy=None,
                        pending_commit=None, query_error=None)
                    self.copies.append(row)
            result = dict(request_id=request_id, steps=steps,
                checkpoints=list(self.checkpoints.values()), predictions=self.predictions,
                copies=self.copies, actual_prefetch_copies=len(self.copy_refs),
                coverage={name: dict(checkpoints=sum(c['checkpoint'] == name
                    for c in self.checkpoints.values()), prediction_status_counts=dict(Counter(
                    row['status'] for row in self.predictions if row['checkpoint'] == name)),
                    copy_status_counts=dict(Counter(row['status'] for row in self.copies
                    if row['checkpoint'] == name))) for name in CHECKPOINTS},
                actual_selection_used_for_classification=False, synchronization_used=False,
                checkpoint_semantics={
                    CHECKPOINTS[0]: 'CPU Gate pre-hook deadline, not GPU Gate completion',
                    CHECKPOINTS[1]: 'Native Top6 CPU IDs available; native batch protected; before first demand acquire'},
                diagnostic_only=True)
            self.finished = True
            self.copy_refs.clear()
            self.copy_by_target.clear()
            self.copy_by_generation.clear()
            self.copy_identities.clear()
            self.slot_lookup.clear()
            self.cache = None
            return result


@contextmanager
def installed(ctx, request_id):
    """Install last, after native H2D/policy scopes, before one request starts."""
    from . import cpu_background_runtime as runtime
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .local_prefetch_13g_pinned import DirectPinnedTransfer
    from .local_prefetch_13g_runtime import _step
    recorder = Top4ReadinessRecorder(request_id)
    arbiter_class = runtime.BackgroundArbiter
    inherited = 'close_early' not in vars(arbiter_class)
    original_close = arbiter_class.close_early
    original_begin = ConcurrentExpertSlotCache.begin_demand
    original_submit = DirectPinnedTransfer._submit

    def close(arbiter, step, layer):
        result = original_close(arbiter, step, layer)
        if arbiter.request_id != request_id:
            raise RuntimeError('Foreign Gate in readiness request')
        recorder.bind(arbiter.cache)
        recorder.checkpoint(CHECKPOINTS[0], step, layer, arbiter.cache)
        return result

    def begin(cache, keys):
        keys = tuple(keys)
        result = original_begin(cache, keys)
        request = ctx.sink._bound()
        if request.request_id != request_id or request.cache is not cache:
            raise RuntimeError('Foreign native batch in readiness request')
        recorder.bind(cache)
        step = _step(request.observer)
        layers = {key[0] for key in keys}
        if len(layers) != 1:
            raise RuntimeError('Native batch spans multiple layers')
        layer = next(iter(layers))
        if step is not None and layer in recorder.targets:
            if len(keys) != 6 or len(set(keys)) != 6:
                raise RuntimeError('Expected native unique Top6 IDs before demand')
            recorder.checkpoint(CHECKPOINTS[1], step, layer, cache,
                                actual_ids=tuple(key[1] for key in keys))
        return result

    def submit(transport, values, key, kind):
        token = original_submit(transport, values, key, kind)
        if kind == 'prefetch':
            cache = recorder.cache
            if cache is None or transport is not cache.transport:
                raise RuntimeError('Unbound physical readiness prefetch')
            recorder.register_copy(cache, values, tuple(key), token, len(transport.records)-1)
        return token

    arbiter_class.close_early = close
    ConcurrentExpertSlotCache.begin_demand = begin
    DirectPinnedTransfer._submit = submit
    try:
        yield recorder
    finally:
        if inherited:
            delattr(arbiter_class, 'close_early')
        else:
            arbiter_class.close_early = original_close
        ConcurrentExpertSlotCache.begin_demand = original_begin
        DirectPinnedTransfer._submit = original_submit
        recorder.copy_refs.clear()
        recorder.copy_by_target.clear()
        recorder.copy_by_generation.clear()
        recorder.copy_identities.clear()
        recorder.slot_lookup.clear()
        recorder.cache = None
