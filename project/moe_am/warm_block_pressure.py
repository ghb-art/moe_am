"""Choose groups using only the preceding completed Token's demand pressure."""

from contextlib import contextmanager
from unittest.mock import patch

from .shared_during_copy import SharedDuringCopies
from .warm_block_handoff import ANCHORS


class Pressure:
    def __init__(self):
        self.copies = [[0] * len(ANCHORS) for _ in range(64)]
        self.last = (-1, 26)
        self.used_prefetch_generations = {}
        self.demand_copies = self.prefetch_first_used = 0

    def enabled(self, step, target):
        if step == 0:
            return True
        if self.last < (step - 1, 26):
            raise ValueError('Prediction tried to read an incomplete previous Token')
        return self.copies[step - 1][(target - 2) // 4] >= 1

    def record(self, step, layer, demand_copies, previously_prefetched):
        previous_step, previous_layer = self.last
        expected = (previous_step + 1, 1) if previous_layer == 26 else (previous_step, previous_layer + 1)
        if (step, layer) != expected or not 0 <= step < 64 or not 0 <= demand_copies <= 6:
            raise ValueError('Pressure requires the complete native demand sequence')
        self.last = step, layer
        if layer == 1:
            return
        used = 0
        for key, generation in previously_prefetched:
            if self.used_prefetch_generations.get(key) != generation:
                self.used_prefetch_generations[key] = generation
                used += 1
        self.copies[step][(layer - 2) // 4] += demand_copies + used
        self.demand_copies += demand_copies
        self.prefetch_first_used += used

    def verify(self, result):
        steps = result['decode_steps']
        if self.last != (steps - 1, 26):
            raise ValueError('Missing real expert demand for pressure')
        actual = sum(event['kind'] == 'demand' and event['phase'] == 'decode' and event['layer'] >= 2
                     for event in result['transfers'])
        if actual != self.demand_copies:
            raise ValueError('Pressure copy count differs from the physical transfer records')


@contextmanager
def installed():
    pressure = Pressure()
    original = SharedDuringCopies._decode

    def observed(compute, runner, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs):
        if compute.calls <= 1 or layer not in compute.pending:
            return original(compute, runner, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        cache = view.cache
        misses = cache.stats['demand_misses']
        value = original(compute, runner, experts, layer, hidden, ids, weights, view, cpu_ids, **kwargs)
        # The actual batch is still protected until grouped_forward returns.
        # Origin publication can trail slot installation by one worker lock.
        # The most recent installed generation bridges that interval.
        origins = cache.coordinator.origins
        admitted = cache.last_prefetch_submission
        prefetched = []
        for expert in cpu_ids:
            key = layer, expert
            pair = key, cache._by_key[key].generation
            if pair in origins or (admitted is not None and pair == admitted[:2]):
                prefetched.append(pair)
        pressure.record(compute.calls - 2, layer, cache.stats['demand_misses'] - misses, prefetched)
        return value

    with patch.object(SharedDuringCopies, '_decode', observed):
        yield pressure
