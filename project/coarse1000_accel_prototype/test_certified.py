from __future__ import annotations

import math
import importlib.util
import random
import unittest

from .certified import certified_best, initial_batch_best, upper_from_approximation
from .bounds import conditional_gain_difference_bound


class CertifiedBestTests(unittest.TestCase):
    def test_first_step_uses_batch_even_when_single_path_disagrees(self):
        # Batch and single paths can disagree at a floating-point boundary.
        batched = [(1, 0.5000000000000001), (2, 0.5)]
        single = {1: 0.4999999999999999, 2: 0.5}
        self.assertEqual(initial_batch_best(batched), (0.5000000000000001, 1))
        self.assertEqual(certified_best([(1, 1.0), (2, 1.0)], single.__getitem__)[:2],
                         (0.5, 2))

    def test_first_batch_tie_and_invalid_gain(self):
        self.assertEqual(initial_batch_best([(3, 0.4), (1, 0.4)]), (0.4, 1))
        self.assertIsNone(initial_batch_best([]))
        for values in ([(1, -0.1)], [(1, math.inf)], [(1, 0.1), (1, 0.2)]):
            with self.assertRaises(ValueError):
                initial_batch_best(values)

    def test_equal_scores_choose_lowest_row_even_if_upper_order_differs(self):
        actual = {3: 0.5, 1: 0.5, 4: 0.49}
        got = certified_best([(3, 0.9), (1, 0.5), (4, 0.49)], actual.__getitem__)
        self.assertEqual(got[:2], (0.5, 1))

    def test_upper_bound_equality_higher_row_is_safely_skipped(self):
        got = certified_best([(0, 0.8), (1, 0.7), (2, 0.7)], {0: 0.7}.__getitem__)
        self.assertEqual(got, (0.7, 0, 1))

    def test_unbounded_candidate_and_input_validation(self):
        self.assertEqual(certified_best([(2, math.inf)], lambda _: 0.3), (0.3, 2, 1))
        self.assertIsNone(certified_best([], lambda _: 0))
        for bounds in ([(1, math.nan)], [(1, -math.inf)], [(1, 1.), (1, 2.)]):
            with self.assertRaises(ValueError):
                certified_best(bounds, lambda _: 0)
        with self.assertRaises(ArithmeticError):
            certified_best([(1, 0.)], lambda _: 1.)

    def test_deterministic_synthetic_guaranteed_bounds(self):
        rng = random.Random(17)
        for count in range(1, 35):
            for _ in range(50):
                # Dyadic scores keep the synthetic bound exact. Include ties.
                actual = [rng.randrange(-20, 21) / 16 for _ in range(count)]
                delta = [rng.randrange(0, 6) / 16 for _ in range(count)]
                bounds = [(i, actual[i] + delta[i]) for i in range(count)]
                rng.shuffle(bounds)
                gain, row, evaluations = certified_best(bounds, actual.__getitem__)
                expected = max((value, -i) for i, value in enumerate(actual))
                self.assertEqual((gain, -row), expected)
                self.assertGreaterEqual(evaluations, 1)
                self.assertLessEqual(evaluations, count)

    def test_approximate_addition_rounds_up(self):
        upper = upper_from_approximation(1.0, 0.0)
        self.assertGreater(upper, 1.0)
        with self.assertRaises(ValueError):
            upper_from_approximation(0., -1.)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy not installed in host Python')
    def test_batch_dot_with_exact_dyadic_synthetic_data(self):
        import numpy as np

        rng = np.random.default_rng(17)
        for _ in range(20):
            # Small dyadic inputs and dimensions keep every possible multiply
            # and intermediate sum exactly representable as binary64. This is
            # a deliberately restricted synthetic case, not a real-data bound.
            query = rng.integers(-4, 5, size=(12, 8)).astype(np.float64) / 16
            candidate = rng.integers(-4, 5, size=(10, 8)).astype(np.float64) / 16
            # Make sure row tie handling is exercised.
            candidate[6] = candidate[1]
            batch = np.einsum('ie,je->ij', query, candidate, optimize=False)
            batch_scores = batch.sum(axis=0)

            def exact(row):
                single = np.einsum('ie,je->ij', query, candidate[row:row+1], optimize=False)
                return float(single[:, 0].sum())

            bounds = [(i, upper_from_approximation(score, 0.0))
                      for i, score in enumerate(batch_scores)]
            gain, row, _ = certified_best(bounds, exact)
            expected = max((exact(i), -i) for i in range(len(candidate)))
            self.assertEqual((gain, -row), expected)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy not installed in host Python')
    def test_synthetic_actual_coverage_engine_after_updates(self):
        """Exercise the real gain path without loading experiment trajectories.

        This is a numerical regression on small synthetic inputs, not a proof
        of the conditional error bound or a performance measurement.
        """
        import numpy as np
        from moe_am.coarse1000_layer1_select import CoverageEngine
        from moe_am.wildchat_bank import CATEGORIES

        rng = np.random.default_rng(17)
        layers, rows, width = 26, 32, 64
        keys = {}
        for branch in ('a', 'm'):
            values = rng.standard_normal((layers, rows, width)).astype(np.float32)
            norms = np.linalg.norm(values.astype(np.float64), axis=-1, keepdims=True)
            keys[branch] = (values / norms).astype(np.float32)
        coords = [(f'r{i:02d}', 1) for i in range(rows)]
        categories = [CATEGORIES[i % len(CATEGORIES)] for i in range(rows)]
        groups = [f'g{i // 2:02d}' for i in range(rows)]
        engine = CoverageEngine(keys, coords, categories, groups,
                                layers=tuple(range(1, layers + 1)),
                                query_block=7, candidate_block=8)
        for chosen in (0, 5, 9):
            engine.apply(chosen)
            candidates = np.arange(rows)
            batch = engine.gains(candidates)
            single = np.asarray([engine.gains([int(row)])[0] for row in candidates])
            bound = conditional_gain_difference_bound(
                layers=layers, rows=rows, width=width,
                max_weight=float(engine.weights.max()), max_best=float(engine.best.max()))
            self.assertTrue(np.all(np.abs(batch - single) <= bound))
            upper = [(int(i), upper_from_approximation(float(batch[i]), bound))
                     for i in candidates]
            actual = certified_best(upper, lambda row: float(engine.gains([row])[0]))
            expected = max((float(single[i]), -int(i)) for i in candidates)
            self.assertEqual((actual[0], -actual[1]), expected)

    def test_conditional_envelope_on_synthetic_forward_reverse_reductions(self):
        rng = random.Random(27)
        for _ in range(80):
            layers, rows, width = 2, 7, 12
            a = [[[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)] for _ in range(layers)]
            m = [[[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)] for _ in range(layers)]
            weights = [[rng.randrange(0, 5) / 256 for _ in range(rows)] for _ in range(layers)]
            best = [[rng.random() for _ in range(rows)] for _ in range(layers)]
            def gain(candidate, reverse):
                result = 0.0
                for layer in range(layers):
                    for row in range(rows):
                        indices = range(width-1, -1, -1) if reverse else range(width)
                        sa = sum(a[layer][row][i] * a[layer][candidate][i] for i in indices)
                        indices = range(width-1, -1, -1) if reverse else range(width)
                        sm = sum(m[layer][row][i] * m[layer][candidate][i] for i in indices)
                        result += max(0.0, (0.5 * (sa + sm) + 1.0) * 0.5 - best[layer][row]) * weights[layer][row]
                return result
            bound = conditional_gain_difference_bound(layers=layers, rows=rows, width=width,
                                                       max_weight=4/256, max_best=1.0)
            bounds = [(i, upper_from_approximation(gain(i, True), bound)) for i in range(rows)]
            actual = [gain(i, False) for i in range(rows)]
            selected = certified_best(bounds, actual.__getitem__)
            self.assertEqual((selected[0], -selected[1]),
                             max((value, -i) for i, value in enumerate(actual)))
            self.assertTrue(all(abs(gain(i, True) - actual[i]) <= bound for i in range(rows)))

    def test_conditional_envelope_rejects_unchecked_ranges(self):
        for kwargs in ({'layers': 0, 'rows': 1, 'width': 64, 'max_weight': 1, 'max_best': 1},
                       {'layers': 1, 'rows': 1, 'width': 64, 'max_weight': 2, 'max_best': 1},
                       {'layers': 1, 'rows': 1, 'width': 64, 'max_weight': 1, 'max_best': math.inf}):
            with self.assertRaises(ValueError):
                conditional_gain_difference_bound(**kwargs)


if __name__ == "__main__":
    unittest.main()
