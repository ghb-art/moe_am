"""ProMoE per-layer cache and single-copy worker, ported from cpp_worker."""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from threading import Condition, Thread


def slot_counts(total, layers):
    """Match CacheMngr::init_gpu_mem_buffer, including bi_traverse for the remainder."""
    if layers <= 0 or total < layers:
        raise ValueError('ProMoE requires a cache in each routed layer')
    size, extra = divmod(total, layers)
    order = list(range(min(2, layers)))
    queue = deque([list(range(2, layers))])
    while queue:
        group = queue.popleft()
        if not group:
            continue
        if len(group) == 1 and queue:
            # bi_traverse restarts on the concatenation of the remaining subtrees.
            group += [item for sub in queue for item in sub]
            queue.clear()
        mid = len(group) // 2
        order.append(group[mid])
        if mid:
            queue.append(group[:mid])
        if mid + 1 < len(group):
            queue.append(group[mid+1:])
    result = [size] * layers
    for layer in order[:extra]:
        result[layer] += 1
    return result


@dataclass
class Slot:
    index: int
    ready: int = 0       # contiguous prefix of gate, up, down
    claimed: bool = False
    fence: object = None


class FetchScheduler:
    """One in-flight DMA job. Gate arrival can preempt between speculative projections."""

    def __init__(self, counts, copy):
        self.counts, self.copy = counts, copy
        self.cv = Condition()
        self.current = self.error = None
        self.closed = False
        self.precise = deque()
        self.speculative = {}
        self.worker = Thread(target=self._worker, name='promoe-h2d')
        self.reset()

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join()
        self._check()

    def _check(self):
        if self.error is not None:
            raise RuntimeError('ProMoE copy failed') from self.error

    def reset(self):
        # Called only after all CPU jobs and CUDA streams have drained.
        with self.cv:
            self._check()
            if self.precise or self.speculative or self.current:
                raise RuntimeError('Cannot reset a live ProMoE cache')
            self.stats = Counter()
            self.lru = [OrderedDict() for _ in self.counts]
            self.free = []
            start = 0
            for count in self.counts:
                self.free.append(list(range(start, start + count)))
                start += count

    def begin_request(self):
        """The full-eval loop keeps the layer LRUs alive across generate calls."""
        with self.cv:
            self._check()
            if self.precise or self.speculative or self.current:
                raise RuntimeError('Previous ProMoE request has not drained')
            self.stats = Counter(resident_at_start=sum(len(table) for table in self.lru))

    def finish(self, *, complete_prefetch=False):
        with self.cv:
            self._check()
            if self.precise:
                raise RuntimeError('Outstanding exact transfers at request end')
            # Finish terminal prefetches for stream evaluation. A caller that
            # explicitly discards the cache can cancel unstarted work instead.
            if not complete_prefetch:
                self.speculative.clear()
            self.cv.wait_for(lambda: (self.current is None and not self.speculative) or self.error)
            self._check()
            if any(s.claimed for table in self.lru for s in table.values()):
                raise RuntimeError('Expert was never consumed')
            return dict(self.stats)

    def predict(self, layer, ids):
        with self.cv:
            self._check()
            if layer in self.speculative or (self.current and self.current[0] == layer):
                raise RuntimeError('Overlapping prediction for one layer')
            table = self.lru[layer]
            for expert in ids:
                if expert in table:
                    table.move_to_end(expert)  # promote_hit_in_prefetch
            self.speculative[layer] = deque((e, True) for e in ids)
            self.cv.notify_all()

    def demand(self, layer, ids, stage=None):
        """Reorder stably, upgrade the active copy and cancel this layer's queued guesses."""
        with self.cv:
            self._check()
            table = self.lru[layer]
            self.speculative.pop(layer, None)
            ready, current, partial, missing = [], [], [], []
            for expert in ids:
                slot = table.get(expert)
                if slot is None:
                    missing.append(expert)
                    continue
                if slot.claimed:
                    raise RuntimeError('Duplicate live expert')
                slot.claimed = True
                if slot.ready == 3:
                    ready.append(expert)
                elif self.current and self.current[:2] == (layer, expert):
                    current.append(expert)
                else:
                    partial.append(expert)
            for expert in ready:
                table.move_to_end(expert)
            for expert in current + partial + missing:
                if self.current == (layer, expert, 3):
                    table.move_to_end(expert)
                else:
                    self.precise.append((layer, expert))
            ordered = ready + current + partial + missing
            self.stats['demand_experts'] += len(ids)
            self.stats['ready_at_gate'] += len(ready)
            self.stats['active_at_gate'] += len(current)
            self.stats['partial_at_gate'] += len(partial)
            self.stats['missing_at_gate'] += len(missing)
            self.stats['reordered_layers'] += int(ordered != ids)
            if stage is not None:
                # cache_hit includes a partial copy promoted to precise work.
                self.stats[stage + '_hits'] += len(ids) - len(missing)
                self.stats[stage + '_misses'] += len(missing)
            self.cv.notify_all()
            return ordered

    def acquire(self, layer, expert, stage=None):
        with self.cv:
            table = self.lru[layer]
            if stage is not None:
                # wait_expert samples readiness at execution, after reordering.
                ready = expert in table and table[expert].ready == 3
                self.stats[stage + ('_ready' if ready else '_unready')] += 1
            self.cv.wait_for(lambda: self.error or (expert in table and table[expert].ready == 3))
            self._check()
            slot = table[expert]
            if not slot.claimed:
                raise RuntimeError('Expert was not scheduled for execution')
            return slot.index

    def release(self, layer, expert, fence):
        with self.cv:
            slot = self.lru[layer][expert]
            if not slot.claimed or slot.ready != 3:
                raise RuntimeError('Invalid expert release')
            slot.fence, slot.claimed = fence, False
            self.cv.notify_all()

    def _next(self):
        """Run under the condition lock. A full prefill can be wider than the layer cache."""
        while self.precise or self.speculative:
            exact = bool(self.precise)
            if exact:
                layer, expert = self.precise[0]
                first_chunk = True
            else:
                layer = min(self.speculative)
                expert, first_chunk = self.speculative[layer][0]
            table, free = self.lru[layer], self.free[layer]
            slot = table.get(expert)
            if slot is None:
                if free:
                    slot = Slot(free.pop())
                else:
                    victim = next(iter(table.values()))
                    if victim.claimed:  # kLaunching, wait for one_expert_done
                        return None
                    table.popitem(last=False)
                    slot = Slot(victim.index, fence=victim.fence)
                    self.stats['evictions'] += 1
                table[expert] = slot
            elif first_chunk:
                table.move_to_end(expert)

            if exact:
                self.precise.popleft()
                slot.claimed = True
            elif slot.ready >= 2:
                # The last projection or an already-complete cache hit.
                self.speculative[layer].popleft()
                if not self.speculative[layer]:
                    del self.speculative[layer]
            else:
                self.speculative[layer][0] = (expert, False)
            if slot.ready == 3:
                # A terminal cache hit can empty the queue without any DMA.
                if not self.speculative and not self.precise:
                    self.cv.notify_all()
                continue
            stop = 3 if exact else slot.ready + 1
            self.current = (layer, expert, stop)
            self.stats['demand_projections' if exact else 'prefetch_projections'] += stop - slot.ready
            return layer, expert, slot, stop
        return None

    def _worker(self):
        try:
            while True:
                with self.cv:
                    while not self.closed:
                        job = self._next()
                        if job is not None:
                            break
                        self.cv.wait()
                    else:
                        return
                layer, expert, slot, stop = job
                self.copy(layer, expert, slot.index, slot.ready, stop, slot.fence)
                with self.cv:
                    slot.ready, slot.fence = stop, None
                    self.current = None
                    self.cv.notify_all()
        except BaseException as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
