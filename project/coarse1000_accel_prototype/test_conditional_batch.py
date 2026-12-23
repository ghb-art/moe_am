from __future__ import annotations

import heapq
import math
import random
import unittest

import numpy as np

from .bounds import conditional_weight_sum_bound
from .conditional_batch import conditional_refresh_best, import_old_heap
from .test_exact_blocked import population, engine_for
from moe_am.coarse1000_layer1_select import select
from moe_am.wildchat_bank import CATEGORIES


class ConditionalBatchTests(unittest.TestCase):
    def test_bound_geometry_and_scale(self):
        value = conditional_weight_sum_bound(layers=26, rows=50_076,
                                             width=64, query_block=256)
        self.assertGreater(value, 0)
        self.assertLess(value, 1e-7)
        for kwargs in ({'layers':0, 'rows':1, 'width':64, 'query_block':1},
                       {'layers':1, 'rows':100_001, 'width':64, 'query_block':2}):
            with self.assertRaises(ValueError): conditional_weight_sum_bound(**kwargs)

    def test_initial_tie_and_invalid_bound(self):
        heap = import_old_heap([(-.8, 2, 0), (-.8, 1, 0)])
        self.assertEqual(conditional_refresh_best(heap, 0, batch_gain=lambda _: [],
                         exact_gain=lambda _: 0, error_bound=0), (.8, 1))
        broken = import_old_heap([(-.8, 1, 0)])
        def impossible(_): return .9
        with self.assertRaises(ArithmeticError):
            conditional_refresh_best(broken, 1, batch_gain=lambda _: [.1],
                                     exact_gain=impossible, error_bound=0)
        self.assertEqual(broken[0][1], 1)

    def test_batch_uncertainty_ties_match_exact(self):
        for seed in range(50):
            rng = random.Random(seed)
            scores = [rng.randrange(10) / 8 for _ in range(40)]
            error = .001
            heap = import_old_heap([(-(score + 2), row, 0)
                                    for row, score in enumerate(scores)])
            def approximate(rows):
                return [max(0, scores[row] + rng.uniform(-error, error)) for row in rows]
            answer = conditional_refresh_best(heap, 1, batch_gain=approximate,
                        exact_gain=scores.__getitem__, error_bound=error, batch_size=7)
            want = max((score, -row) for row, score in enumerate(scores))
            self.assertEqual((answer[0], -answer[1]), want)

    def test_synthetic_full_selection_matches_old(self):
        pop = population(layers=26, rows=32, seed=47)
        keys, coords, categories, groups = pop
        config = dict(value_valid=np.ones(len(coords), bool), binding='synthetic-conditional',
                      layers=tuple(range(1, 27)), capacity=12, quota=1,
                      query_block=7, candidate_block=8, method='lazy')
        expected = select(keys, coords, categories, groups, **config)
        engine = engine_for(pop)
        gains = np.empty(engine.n, np.float64)
        for start in range(0, engine.n, engine.cblock):
            ids = np.arange(start, min(start + engine.cblock, engine.n))
            gains[ids] = engine.gains(ids)
        old = {cat: [] for cat in sorted(CATEGORIES)}
        for row, gain in enumerate(gains): old[categories[row]].append((-float(gain), row, 0))
        heaps = {cat: import_old_heap(entries) for cat, entries in old.items()}
        bound = conditional_weight_sum_bound(layers=engine.l, rows=engine.n,
                                             width=engine.e, query_block=engine.qblock)
        chosen, steps = [], []
        for iteration in range(12):
            allowed = [sorted(CATEGORIES)[iteration % 8]] if iteration < 8 else sorted(CATEGORIES)
            possible = []
            for category in allowed:
                result = conditional_refresh_best(heaps[category], iteration,
                    batch_gain=engine.gains, exact_gain=lambda row: float(engine.gains([row])[0]),
                    error_bound=bound, batch_size=8)
                if result is not None: possible.append((result[0], result[1], category))
            gain, row, category = max(possible, key=lambda x: (x[0], -x[1]))
            if iteration >= 8 and gain <= 0: break
            self.assertEqual(heapq.heappop(heaps[category])[1], row)
            engine.apply(row); chosen.append(row); steps.append((gain, row, category))
        self.assertEqual(chosen, expected['selected_indices'])
        self.assertEqual(steps, [(s['gain'], s['source_row'], s['category'])
                                 for s in expected['steps']])


if __name__ == '__main__':
    unittest.main()
