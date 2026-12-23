"""Yield a single speculative H2D stream at 4 MiB boundaries in the 6544 arm."""
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import ctypes
from threading import Condition
import time
from unittest.mock import patch

from .expert_cache_runtime import TorchTransferToken
from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken

CHUNK_BYTES = 4 << 20
EXPERT_BYTES = 17_301_504
TENSOR_SIZES = (11_534_336, 5_767_168)


@lru_cache(maxsize=1)
def pinned_copy_api():
    # Use the exact libcudart already loaded by the native whole-expert copier.
    # ctypes releases the GIL for the submission like the native binding.
    from .cpu_native_d2h import loaded_cudart_path
    lib = ctypes.CDLL(loaded_cudart_path())
    lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                    ctypes.c_int, ctypes.c_void_p]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    return lib


def segments(start, end):
    """Views in the two original BF16 tensors for one contiguous logical byte range."""
    if not 0 <= start < end <= EXPERT_BYTES or start % 2 or end % 2:
        raise ValueError('Invalid aligned expert byte range')
    base = 0
    for index, size in enumerate(TENSOR_SIZES):
        lo, hi = max(start, base), min(end, base + size)
        if hi > lo:
            yield index, (lo - base) // 2, (hi - lo) // 2
        base += size


def placement(cache, key, gate_open):
    """Called with the cache metadata lock; real demand may promote a partial copy."""
    if key in cache._active_demand:
        return 'promote'
    if not gate_open or cache._demand_waiters or not cache._batch_ready_locked():
        return 'pause'
    return 'prefetch'


class Partial:
    """At most one per request is incomplete. The cache owns the actual slot and lease."""
    def __init__(self, state, transport, key, sources, targets, origin, record):
        self.state, self.transport, self.key = state, transport, key
        self.sources, self.targets = sources, targets
        self.source_ptrs = tuple(t.data_ptr() for t in sources)
        self.target_ptrs = tuple(t.data_ptr() for t in targets)
        self.origin, self.record, self.offset = origin, record, 0
        self.last = self.token = None
        self.start = state.event(timing=True)
        self.end = state.event(timing=True)

    def write(self, mode, step):
        """Caller holds actual submission lock. A promoted tail is legitimate demand."""
        begin = self.offset
        end = min(begin + CHUNK_BYTES, EXPERT_BYTES) if mode == 'prefetch' else EXPERT_BYTES
        stream = self.transport.stream
        callback = self.state.piece_callback
        if not begin:
            self.start.record(stream)
        first = self.start if begin == 0 else None
        if callback and first is None:
            first = self.state.event(timing=True)
            first.record(stream)
        for i, offset, count in segments(begin, end):
            self.state.copy(stream, self.target_ptrs[i] + 2 * offset,
                            self.source_ptrs[i] + 2 * offset, 2 * count)
        done = self.end if end == EXPERT_BYTES else self.state.event(timing=bool(callback))
        done.record(stream)
        self.offset, self.last = end, done
        if mode == 'prefetch':
            self.record['speculative_bytes'] += end - begin
            self.record['speculative_pieces'] += 1
        elif mode == 'promote':
            self.record['promoted_bytes'] += end - begin
        else:
            # Retire an already-started transfer (e.g. eviction/teardown) through
            # normal bounded speculative slices, never an unbounded speculative tail.
            raise ValueError('Unexpected copy reason')
        if callback:
            callback('demand' if mode == 'promote' else 'prefetch',
                     self.key, step, first, done, end - begin)
        if end == EXPERT_BYTES:
            self.state.active = None
            self.source_ptrs = self.target_ptrs = self.sources = self.targets = None
            # Consumer and scheduler now see the original, fully recorded CUDA
            # token. No request, cache or partial-state back-reference survives.
            if self.token is not None:
                del self.token.query, self.token.synchronize
                self.token = None

    def query(self):
        return self.offset == EXPERT_BYTES and self.end.query()

    def synchronize(self):
        # An ordinary model acquire is promoted before its stream wait. Victim
        # retirement/close callers can also reach here; never query/wait on an
        # unrecorded final event or permit a partial slot to escape.
        token = self.token
        if token is None:
            self.end.synchronize()
            return
        self.state.drain(self)
        type(token).synchronize(token)


def divmod_layer(index):
    step, zero_layer = divmod(index, 26)
    return step, zero_layer + 1


class ChunkState:
    def __init__(self, ctx, piece_callback):
        self.ctx, self.piece_callback = ctx, piece_callback
        self.active = self.gate = self.native = None
        self.gates_seen = self.native_batches = 0
        self.changed = Condition()

    @staticmethod
    def copy(stream, dst, src, size):
        lib = pinned_copy_api()
        status = lib.cudaMemcpyAsync(dst, src, size, 1, stream.cuda_stream)
        if status:
            raise RuntimeError(f'cudaMemcpyAsync speculative slice failed ({status}): {lib.cudaGetErrorString(status)!r}')

    def event(self, timing):
        return self.ctx.torch.cuda.Event(enable_timing=timing)

    def notify(self):
        with self.changed:
            self.changed.notify_all()

    def open_for_demand(self, keys):
        # The active true batch is already published by begin_demand. A same-key
        # partial prefetch becomes demand without waiting for the preceding
        # slice to finish on CPU; the single stream orders the byte ranges.
        gate = self.gate
        if gate is None:
            return
        if any(key[0] != gate[1] for key in keys):
            raise RuntimeError('Gate/demand layer mismatch during chunked transfer')
        self.native = gate
        self.native_batches += 1
        item = self.active
        if item is not None and item.key in keys:
            self.promote(item, gate[0])
        self.gate = None
        self.notify()

    def promote(self, item, step):
        cache = self.ctx.sink.arbiter.cache
        with cache._submission_lock:
            if self.active is item:
                with self.ctx.torch.cuda.stream(item.transport.stream):
                    item.write('promote', step)
        self.notify()

    def progress(self, item, *, retire=False):
        cache = self.ctx.sink.arbiter.cache
        # Only the issuing background thread waits for its previous chunk.
        # Native demand uses the same lock for enqueue and can pass during
        # both this wait and the Gate-to-native-IDs interval.
        fence = item.last
        if fence is not None:
            fence.synchronize()
        while self.active is item:
            with cache._submission_lock:
                if self.active is not item or item.last is not fence:
                    # A concurrent retirement or promotion advanced the cursor;
                    # the outer loop must synchronize that newer fence first.
                    return
                with cache._metadata_lock:
                    action = placement(cache, item.key, self.gate is None)
                if retire and action == 'pause':
                    # Exceptional victim or final request retirement is required
                    # to make progress. Finish outstanding bytes in bounded pieces.
                    action = 'prefetch'
                if action != 'pause':
                    coord = self.gate or self.native
                    step = coord[0] if action == 'promote' and coord is not None else item.origin[0]
                    with self.ctx.torch.cuda.stream(item.transport.stream):
                        item.write(action, step)
                    return
                item.record['gate_or_demand_paused'] = True
            with self.changed:
                self.changed.wait(.0005)

    def drain(self, item):
        while self.active is item:
            self.progress(item, retire=True)

    def create(self, transport, slot, key):
        if self.active is not None:
            raise RuntimeError('Two partially prefetched experts on a single stream')
        arbiter = self.ctx.sink.arbiter
        origin = arbiter._admitted
        if origin is None or tuple(origin[1:]) != key or transport.closed:
            raise RuntimeError('Missing speculative origin or open transport')
        sources, targets = tuple(transport.lookup(key)), tuple(slot)
        if len(sources) != 2 or len(targets) != 2:
            raise ValueError('Missing expert tensors')
        for a, b, size in zip(sources, targets, TENSOR_SIZES):
            if (a.device.type != 'cpu' or not a.is_pinned() or b.device != transport.stream.device
                    or a.dtype != self.ctx.torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape
                    or not a.is_contiguous() or not b.is_contiguous() or a.nbytes != size
                    or a.is_conj() or b.is_conj() or a.is_neg() or b.is_neg()):
                raise ValueError('Unexpected original pinned BF16 expert or physical slot')
        record = dict(transport.metadata(), layer=key[0], expert=key[1], kind='prefetch',
                      submit_ns=time.perf_counter_ns(), gpu_stream_ms=None,
                      completion_event_count=2,
                      speculative_bytes=0, promoted_bytes=0, speculative_pieces=0,
                      gate_or_demand_paused=False)
        if record['phase'] != 'decode':
            raise RuntimeError('Speculation outside decode')
        p0, p1 = [t.data_ptr() for t in targets]
        if p0 < p1 + TENSOR_SIZES[1] and p1 < p0 + TENSOR_SIZES[0]:
            raise RuntimeError('Overlapping physical destination tensors')
        item = Partial(self, transport, key, sources, targets, origin, record)
        self.active = item
        with self.ctx.torch.cuda.stream(transport.stream):
            item.write('prefetch', origin[0])
        token = TimedTransferToken(TorchTransferToken(item.end, (sources, targets)),
                                   item.start, item.end, record)
        item.token = token
        token.query, token.synchronize = item.query, item.synchronize
        transport.records.append((record, token))
        return token

    @staticmethod
    def decode_counts(records):
        spec = demand = promoted = promotions = pieces = paused = experts = 0
        for row in records:
            if row['phase'] != 'decode':
                continue
            experts += 1
            if row['kind'] == 'demand':
                demand += EXPERT_BYTES
                continue
            b = row.get('speculative_bytes', EXPERT_BYTES)
            tail = row.get('promoted_bytes', 0)
            if row['kind'] != 'prefetch' or b + tail != EXPERT_BYTES or b <= 0:
                raise ValueError('Incomplete or duplicate bytes for one logical expert')
            spec += b
            demand += tail
            promoted += tail
            promotions += tail > 0
            pieces += row.get('speculative_pieces', 1)
            paused += bool(row.get('gate_or_demand_paused'))
        if demand + spec != experts * EXPERT_BYTES:
            raise RuntimeError('Conservation of transferred expert bytes failed')
        return dict(decode_speculative_bytes=spec, decode_demand_bytes=demand,
                    decode_prefetch_pieces=pieces, decode_promoted_experts=promotions,
                    decode_promoted_bytes=promoted, decode_paused_experts=paused)


@contextmanager
def installed(ctx, piece_callback=None, *, chunked=True):
    """Enter inside real 6544 scheduler/transport scopes, before starting a request."""
    from . import cpu_background_runtime as runtime
    from .cpu_background_cache import ConcurrentExpertSlotCache as Cache
    from .shared_during_copy import DeferDemandWaits
    state = ChunkState(ctx, piece_callback)
    if not chunked and piece_callback is None:
        yield state
        return
    original_submit = DirectPinnedTransfer._submit
    def submit(transport, slot, key, kind):
        if chunked and kind == 'prefetch':
            return state.create(transport, slot, key)
        token = original_submit(transport, slot, key, kind)
        if piece_callback is not None and token.record['phase'] == 'decode':
            step = ctx.sink.arbiter._admitted[0] if kind == 'prefetch' else token.record['step']
            piece_callback(kind, key, step, token.start, token.end, EXPERT_BYTES)
        return token

    with ExitStack() as scope:
        scope.enter_context(patch.object(DirectPinnedTransfer, '_submit', submit))
        if chunked:
            before = Cache.begin_demand
            def begin(cache, keys):
                result = before(cache, keys)
                state.open_for_demand(keys)
                return result
            before_gate = runtime.BackgroundArbiter.close_early
            def gate(arbiter, step, layer):
                result = before_gate(arbiter, step, layer)
                if state.gate is not None:
                    raise RuntimeError('Next Gate before previous native demand publication')
                if (step, layer) != divmod_layer(state.gates_seen):
                    raise RuntimeError('Missing or repeated physical Gate for chunk priority')
                state.gates_seen += 1
                state.gate = (step, layer)
                return result
            before_prefetch = Cache.prefetch
            def prefetch(cache, key, *, protected=()):
                started = before_prefetch(cache, key, protected=protected)
                if started:
                    item = state.active
                    while item is not None and state.active is item:
                        state.progress(item)
                return started
            before_admit = DirectPinnedTransfer.try_start
            def try_start(transport, slot, key):
                if state.gate is not None:
                    return None
                return before_admit(transport, slot, key)
            before_wait = DeferDemandWaits._retain_or_finish_transfer
            def handoff(cache, token):
                item = state.active
                if item is not None and item.token is token:
                    if state.native is None or item.key not in cache._active_demand:
                        raise RuntimeError('Partial expert handoff without its routed demand')
                    state.promote(item, state.native[0])
                return before_wait(cache, token)
            scope.enter_context(patch.object(Cache, 'begin_demand', begin))
            scope.enter_context(patch.object(runtime.BackgroundArbiter, 'close_early', gate))
            scope.enter_context(patch.object(Cache, 'prefetch', prefetch))
            scope.enter_context(patch.object(DirectPinnedTransfer, 'try_start', try_start))
            scope.enter_context(patch.object(DeferDemandWaits, '_retain_or_finish_transfer', handoff))
        try:
            yield state
            if (state.active is not None or state.gate is not None
                    or state.gates_seen != state.native_batches or state.gates_seen % 26):
                raise RuntimeError('Incomplete chunked request or Gate phase')
        finally:
            # On exception, frozen request.abort already joins/drains and discards
            # the worker. Retain source owners until any partially issued DMA ends.
            if state.active is not None:
                state.active.transport.stream.synchronize()
