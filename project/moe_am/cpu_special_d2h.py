"""One fixed-buffer D2H copy per causal branch packet.

The authentic hook order already places m/a/z in consecutive rows of the
existing GPU snapshot arena. This adapter only creates a view of those rows;
it neither packs them nor allocates another GPU/pinned buffer. Unsupported
layouts use the captured original prepare implementation, counted explicitly.

Import and context installation do not import Torch or initialize CUDA.
"""
from contextlib import contextmanager
import time

HIDDEN = 2048
_COUNTERS = ('d2h_packets', 'd2h_copy_calls', 'd2h_merged_packets',
             'd2h_fallback_packets', 'd2h_logical_vectors')


def contiguous_span(sources):
    """Return a zero-copy [2/3,2048] view, or an explicit layout reason.

    Device/dtype/native-vector validation belongs to prepare. Keeping this
    helper device-agnostic permits actual CPU-storage alias tests without CUDA.
    Pointer adjacency alone is insufficient: the first storage must own the
    whole range so as_strided cannot expose unrelated allocations.
    """
    if len(sources) not in (2, 3):
        return None, 'vector_count'
    first = sources[0]
    if any(not source.is_contiguous() for source in sources):
        return None, 'noncontiguous_vector'
    if any(source.is_conj() or source.is_neg() for source in sources):
        return None, 'logical_view'
    storage = first.untyped_storage()
    pointer, nbytes = storage.data_ptr(), storage.nbytes()
    offset, width = first.storage_offset(), first.element_size()
    if offset < 0 or (offset + len(sources)*HIDDEN)*width > nbytes:
        return None, 'storage_bounds'
    for index, source in enumerate(sources):
        owner = source.untyped_storage()
        if source.device != first.device or source.dtype != first.dtype or source.element_size() != width:
            return None, 'vector_type'
        if owner.data_ptr() != pointer or owner.nbytes() != nbytes:
            return None, 'separate_storage'
        if (source.storage_offset() != offset + index*HIDDEN
                or source.data_ptr() != first.data_ptr() + index*HIDDEN*width):
            return None, 'nonconsecutive_rows'
    return first.as_strided((len(sources), HIDDEN), (HIDDEN, 1), storage_offset=offset), None


def _counters(pool):
    if getattr(pool, '_special_d2h_generation', None) != pool.generation:
        pool._special_d2h_generation = pool.generation
        pool._special_d2h_counters = {name:0 for name in _COUNTERS}
        pool._special_d2h_reasons = {}
    return pool._special_d2h_counters


def prepare(pool, packet, *, fallback=None):
    """Wait on the same producer event and publish CPU views only when ready."""
    if (not pool.active or packet.generation != pool.generation
            or type(packet.slot_index) is not int or not 0 <= packet.slot_index < len(pool.packets)
            or pool.packets[packet.slot_index] is not packet):
        raise RuntimeError('Stale input packet generation')
    if type(packet.step) is not int or not 0 <= packet.step < pool.max_steps:
        raise ValueError('Invalid decode position')
    counters = _counters(pool)
    if packet.kind == 'begin':
        if packet.slot_index != packet.step*27:
            raise ValueError('Begin packet does not own its physical slot')
        return
    if packet.kind not in ('predict', 'finish'):
        raise ValueError('Invalid D2H packet kind')
    target = packet.layer if packet.kind == 'predict' else 27
    if (type(target) is not int or target not in range(2, 28)
            or (packet.kind == 'predict' and target == 27) or packet.ready is None):
        raise ValueError('D2H packet does not own its target slot/event')
    expected = packet.step*27 + (26 if packet.kind == 'finish' else target-1)
    if packet.slot_index != expected:
        raise ValueError('D2H packet does not own its target slot/event')
    started = time.perf_counter_ns()
    names = ('m', 'a', 'z') if packet.kind == 'predict' else ('m', 'a')
    sources = tuple(getattr(packet, name) for name in names)
    torch = pool.torch
    for source in sources:
        if (not isinstance(source, torch.Tensor) or source.device.type != 'cuda'
                or source.device != pool.stream.device or source.dtype != torch.bfloat16
                or source.numel() != HIDDEN):
            raise ValueError('Expected native same-device CUDA BF16 input vectors')
    span, reason = contiguous_span(sources)
    counters['d2h_packets'] += 1
    counters['d2h_logical_vectors'] += len(sources)
    if span is None:
        if fallback is None:
            raise RuntimeError('Original prepare is required for unsupported D2H layouts')
        counters['d2h_fallback_packets'] += 1
        pool._special_d2h_reasons[reason] = pool._special_d2h_reasons.get(reason, 0) + 1
        pool.copy_submit_ns += time.perf_counter_ns() - started
        fallback(pool, packet)
        counters['d2h_copy_calls'] += len(sources)
        return
    offset = 75 if packet.kind == 'finish' else 3*(target-2)
    destination = pool.storage[packet.step, offset:offset+len(sources)]
    with torch.cuda.stream(pool.stream):
        pool.stream.wait_event(packet.ready)
        destination.copy_(span, non_blocking=True)
        pool.copied[packet.slot_index].record(pool.stream)
    counters['d2h_copy_calls'] += 1
    counters['d2h_merged_packets'] += 1
    pool.copy_submit_ns += time.perf_counter_ns() - started
    waited = time.perf_counter_ns()
    pool.copied[packet.slot_index].synchronize()
    pool.wait_ns += time.perf_counter_ns() - waited
    for index, name in enumerate(names):
        object.__setattr__(packet, name, destination[index])


@contextmanager
def installed():
    from .cpu_background_actor import InputSlots
    original_prepare, original_stats = InputSlots.prepare, InputSlots.stats

    def replacement(pool, packet):
        return prepare(pool, packet, fallback=original_prepare)

    def stats(pool):
        result = original_stats(pool)
        result.update(_counters(pool))
        result['d2h_fallback_reasons'] = dict(pool._special_d2h_reasons)
        return result

    InputSlots.prepare, InputSlots.stats = replacement, stats
    try:
        yield
    finally:
        InputSlots.prepare, InputSlots.stats = original_prepare, original_stats
