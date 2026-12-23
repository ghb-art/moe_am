from __future__ import annotations

import heapq
import copy
import random
import unittest

import numpy as np

from .exact_blocked import original_row_gains_with_shared_queries, refresh_heap_best
from moe_am.coarse1000_layer1_select import CoverageEngine, select
from moe_am.wildchat_bank import CATEGORIES


def population(*, layers=4, rows=32, width=64, seed=17):
    rng = np.random.default_rng(seed)
    keys = {}
    for branch in ('a', 'm'):
        x = rng.normal(size=(layers, rows, width)).astype(np.float32)
        x = (x / np.linalg.norm(x.astype(np.float64), axis=-1, keepdims=True)).astype(np.float32)
        # Include exact duplicate keys and put them in distinct documents.
        x[:, 9] = x[:, 1]
        keys[branch] = x
    coords = [(f'request-{i:04d}', 1) for i in range(rows)]
    categories = [CATEGORIES[i % 8] for i in range(rows)]
    groups = [f'group-{i // 2:04d}' for i in range(rows)]
    return keys, coords, categories, groups


def engine_for(pop, *, qblock=7, cblock=8):
    keys, coords, categories, groups = pop
    return CoverageEngine(keys, coords, categories, groups,
                          layers=tuple(range(1, len(keys['a']) + 1)),
                          query_block=qblock, candidate_block=cblock)


class ExactBlockedTests(unittest.TestCase):
    def test_per_row_bitwise_after_multiple_updates_and_short_tiles(self):
        for seed in (2, 17, 96):
            pop = population(seed=seed)
            engine = engine_for(pop)
            for candidate in (0, 5, 13):
                engine.apply(candidate)
                rows = [31, 9, 1, 8, 4, 1, 16, 0, 3]
                expected = np.array([engine.gains([i])[0] for i in rows])
                actual = original_row_gains_with_shared_queries(engine, rows)
                np.testing.assert_array_equal(actual.view(np.uint64),
                                              expected.view(np.uint64))
            self.assertEqual(len(original_row_gains_with_shared_queries(engine, [])), 0)
            with self.assertRaises(ValueError):
                original_row_gains_with_shared_queries(engine, [engine.n])

    def test_near_cancellation_and_fp32_subnormal_keys(self):
        pop = population(layers=4, rows=32)
        keys, _, _, _ = pop
        tiny = np.nextafter(np.float32(0), np.float32(1))
        for branch_index, branch in enumerate(('a', 'm')):
            x = keys[branch]
            x.fill(0)
            for row in range(x.shape[1]):
                x[:, row, 0] = -1 if (row + branch_index) % 2 else 1
                x[:, row, 1] = tiny if row % 3 else -tiny
                x[:, row, 2] = np.float32(2**-22) if row % 4 else -np.float32(2**-22)
        engine = engine_for(pop, qblock=13, cblock=9)
        engine.apply(0)
        engine.apply(2)
        candidates = list(range(32))
        expected = np.asarray([engine.gains([row])[0] for row in candidates])
        actual = original_row_gains_with_shared_queries(engine, candidates)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_heap_ties_and_bound_violation(self):
        heap = [(-.8, 2, 0), (-.9, 3, 0), (-.7, 0, 0), (-.8, 1, 0)]
        heapq.heapify(heap)
        gains = {0: .6, 1: .7, 2: .7, 3: .65}
        pair = refresh_heap_best(heap, 1, lambda rows: [gains[x] for x in rows], 2)
        self.assertEqual(pair, (.7, 1))
        bad = [(-.5, 1, 0)]
        with self.assertRaises(ArithmeticError):
            refresh_heap_best(bad, 1, lambda rows: [.6], 2)
        self.assertEqual(bad, [(-.5, 1, 0)])

    def test_eager_heap_refresh_matches_old_lazy_on_tied_populations(self):
        # Integer-valued facility-location gains make the reference exact,
        # exercise extensive ties and same-group exclusions, and isolate heap
        # behavior independently of NumPy arithmetic.
        for seed in range(50):
            randomizer = random.Random(seed)
            n, classes = 32, 8
            values = [[0 if i // 2 == j // 2 else randomizer.randrange(0, 9)
                       for j in range(n)] for i in range(n)]
            best = [0] * n
            heaps_old, heaps_new = {}, {}
            for category in range(classes):
                entries = [(-sum(values[q][row] for q in range(n)), row, 0)
                           for row in range(category, n, classes)]
                heapq.heapify(entries)
                heaps_old[category] = entries
                heaps_new[category] = list(entries)

            def gain(row):
                return sum(max(0, values[q][row] - best[q]) for q in range(n))

            def old_best(heap, iteration):
                while heap:
                    upper, row, version = heapq.heappop(heap)
                    if version == iteration:
                        heapq.heappush(heap, (upper, row, version))
                        return -upper, row
                    current = gain(row)
                    if current > -upper: raise ArithmeticError('invalid bound')
                    heapq.heappush(heap, (-current, row, iteration))
                return None

            for iteration in range(24):
                allowed = [iteration % classes] if iteration < 16 else range(classes)
                candidates_old, candidates_new = [], []
                for category in allowed:
                    before = old_best(heaps_old[category], iteration)
                    after = refresh_heap_best(heaps_new[category], iteration,
                        lambda rows: [gain(row) for row in rows], 5)
                    self.assertEqual(before, after, (seed, iteration, category))
                    if before is not None:
                        candidates_old.append((before[0], before[1], category))
                        candidates_new.append((after[0], after[1], category))
                self.assertEqual(candidates_old, candidates_new)
                if not candidates_old: break
                _, row, category = max(candidates_old, key=lambda x: (x[0], -x[1]))
                self.assertEqual(heapq.heappop(heaps_old[category])[1], row)
                self.assertEqual(heapq.heappop(heaps_new[category])[1], row)
                best = [max(best[q], values[q][row]) for q in range(n)]

    def test_full_synthetic_selection_matches_original(self):
        pop = population(layers=26, rows=32)
        keys, coords, categories, groups = pop
        layers = tuple(range(1, 27))
        expected = select(keys, coords, categories, groups,
                          value_valid=np.ones(len(coords), bool), binding='synthetic',
                          layers=layers, capacity=12, quota=1,
                          query_block=7, candidate_block=8, method='lazy')
        engine = engine_for(pop)
        values = np.empty(engine.n, np.float64)
        for start in range(0, engine.n, engine.cblock):
            rows = np.arange(start, min(start + engine.cblock, engine.n))
            values[rows] = engine.gains(rows)
        heaps = {category: [] for category in sorted(CATEGORIES)}
        for i, gain in enumerate(values):
            heaps[categories[i]].append((-float(gain), i, 0))
        for heap in heaps.values():
            heapq.heapify(heap)
        chosen, steps = [], []
        classes = sorted(CATEGORIES)
        for iteration in range(12):
            allowed = [classes[iteration % 8]] if iteration < 8 else classes
            pairs = []
            for category in allowed:
                pair = refresh_heap_best(heaps[category], iteration,
                    lambda rows: original_row_gains_with_shared_queries(engine, rows), 8)
                if pair is not None:
                    pairs.append((pair[0], pair[1], category))
            gain, row, category = max(pairs, key=lambda x: (x[0], -x[1]))
            if iteration >= 8 and gain <= 0:
                break
            self.assertEqual(heapq.heappop(heaps[category])[1], row)
            engine.apply(row)
            chosen.append(row)
            steps.append((gain, row, category))
        self.assertEqual(chosen, expected['selected_indices'])
        self.assertEqual(steps, [(x['gain'], x['source_row'], x['category'])
                                 for x in expected['steps']])

    def test_resume_from_original_checkpoint(self):
        pop = population(layers=26, rows=32, seed=31)
        keys, coords, categories, groups = pop
        checkpoints = []
        config = dict(value_valid=np.ones(len(coords), bool), binding='synthetic-resume',
                      layers=tuple(range(1, 27)), capacity=24, quota=1,
                      query_block=7, candidate_block=8, method='lazy')
        expected = select(keys, coords, categories, groups,
                          checkpoint=lambda x: checkpoints.append(copy.deepcopy(x)), **config)
        saved = next(x for x in checkpoints if len(x.get('chosen', ())) == 16)
        original_resumed = select(keys, coords, categories, groups,
                                  resume_state=copy.deepcopy(saved), **config)
        self.assertEqual(original_resumed['steps'], expected['steps'])

        engine = engine_for(pop)
        for row in saved['chosen']:
            engine.apply(row)
        heaps = {name: [tuple(item) for item in entries]
                 for name, entries in saved['heaps'].items()}
        for heap in heaps.values(): heapq.heapify(heap)
        chosen = list(saved['chosen'])
        new_steps = []
        while len(chosen) < 24:
            iteration = len(chosen)
            candidates = []
            for category in sorted(CATEGORIES):
                pair = refresh_heap_best(heaps[category], iteration,
                    lambda rows: original_row_gains_with_shared_queries(engine, rows), 8)
                if pair is not None: candidates.append((pair[0], pair[1], category))
            if not candidates: break
            gain, row, category = max(candidates, key=lambda x: (x[0], -x[1]))
            if gain <= 0: break
            self.assertEqual(heapq.heappop(heaps[category])[1], row)
            engine.apply(row)
            chosen.append(row)
            new_steps.append((gain, row, category))
        self.assertEqual(chosen, expected['selected_indices'])
        self.assertEqual(new_steps, [(x['gain'], x['source_row'], x['category'])
                                     for x in expected['steps'][16:]])


if __name__ == '__main__':
    unittest.main()
