"""CPU-only C++ integration checks with actual upstream scheduling and libtorch."""
from importlib.util import find_spec
from random import Random
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from moe_am import aligned_promoe_native as native, aligned_promoe_native_source as src
from moe_am.aligned_promoe_runtime_cache import slot_counts
from moe_am.aligned_promoe_train import SPECS, layer_mapping


class Binding(TestCase):
    def test_source_mismatch_fails_closed(self):
        self.assertEqual(len(src.source_hashes()), 8)
        with patch.dict(src.HASHES, {'cache.cpp': '0'*64}):
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                native.runtime_identity('deepseek')


@skipUnless(find_spec('torch'), 'needs libtorch in CPU test image')
class Native(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = native.library()

    def test_cpp_layout_and_calibration_targets(self):
        for family, (n, *_) in SPECS.items():
            self.assertEqual(native.training_mapping(self.lib, family), layer_mapping(n, family))
            for i in range(n):
                self.assertEqual(native.counts(self.lib, n, 10*n+i), slot_counts(10*n+i, n))

    def test_preempt_inflight_and_cancel_unsent(self):
        started, resume = Event(), Event()
        writes = []

        def copy(layer, expert, slot, start, stop, fence):
            writes.append((expert, start, stop))
            if expert == 1 and start == 0:
                started.set()
                if not resume.wait(5):
                    raise TimeoutError()

        with native.Scheduler(self.lib, [3], 8, copy) as cache:
            cache.demand(0, [0])
            cache.acquire(0, 0)
            cache.release(0, 0, None)
            cache.predict(0, [1, 2])
            self.assertTrue(started.wait(5))
            order = cache.demand(0, [3, 1, 0])
            resume.set()
            self.assertEqual(order, [0, 1, 3])
            for e in order:
                cache.acquire(0, e)
                cache.release(0, e, None)
            stats = cache.finish()
            self.assertEqual(stats['active_at_gate'], 1)
            self.assertEqual(stats['precise_hits'], 2)
            self.assertEqual(stats['precise_misses'], 2)
            self.assertEqual(writes, [(0, 0, 3), (1, 0, 1), (1, 1, 3), (3, 0, 3)])

    def test_per_layer_lru_promotion_persists_across_requests(self):
        with native.Scheduler(self.lib, [2, 2], 8, lambda *_: None) as cache:
            for l in range(2):
                for e in cache.demand(l, [0, 1]):
                    cache.acquire(l, e)
                    cache.release(l, e, None)
            cache.predict(0, [2, 0])
            self.assertEqual(cache.finish()['evictions'], 1)
            cache.begin_request()
            for l, ids in enumerate(([2, 0], [0, 1])):
                self.assertEqual(cache.demand(l, ids), ids)
                for e in ids:
                    cache.acquire(l, e)
                    cache.release(l, e, None)
            again = cache.finish()
            self.assertEqual(again['resident_at_start'], 4)
            self.assertEqual(again['ready_at_gate'], 4)
            self.assertEqual(again['precise_misses'], 0)

    def test_overlapping_predictions_and_wide_prefill_do_not_overwrite_live_views(self):
        rng = Random(2026)
        for width, capacity, k in ((64, 16, 6), (256, 60, 8)):
            storage, fences = {}, {}

            def copy(layer, expert, slot, start, stop, fence):
                if start == 0:
                    self.assertEqual(fence, fences.pop(slot, None))
                else:
                    self.assertEqual(storage[slot], (layer, expert, start))
                storage[slot] = layer, expert, stop

            with native.Scheduler(self.lib, [capacity]*4, width, copy) as cache:
                for repeat in range(3):
                    cache.begin_request()
                    for step in range(8):
                        for l in range(4):
                            if step and l < 3:
                                cache.predict(l+1, rng.sample(range(width), k))
                            active = rng.sample(range(width), width if step == 0 else k)
                            for e in cache.demand(l, active):
                                slot = cache.acquire(l, e)
                                self.assertEqual(storage[slot], (l, e, 3))
                                fences[slot] = (repeat, step, l, e)
                                cache.release(l, e, fences[slot])
                    stats = cache.finish()
                    self.assertEqual(stats['demand_experts'], 4*(width + 7*k))
                    self.assertEqual(stats['resident_at_start'], 4*capacity if repeat else 0)

    def test_copy_error_wakes_waiter(self):
        def fail(*_):
            raise OSError('copy error')

        with self.assertRaisesRegex(RuntimeError, 'copy failed'):
            with native.Scheduler(self.lib, [1], 8, fail) as cache:
                cache.demand(0, [5])
                cache.acquire(0, 5)
