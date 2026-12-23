"""CPU checks for ranked batches using the actual concurrent H2D admission code."""
import threading
import time
import unittest
from unittest.mock import patch

from moe_am import cpu_background_runtime, prefetch_full_policy, wildchat_ready_schedule
from moe_am.cpu_background_cache import ConcurrentExpertSlotCache
from moe_am.cpu_special_scheduler import SubmittedBatchAdmission
from paper80_optimization import live
from paper80_optimization.test_live import forecast
from . import batch


class Fence:
    def __init__(self, done=True):
        self.event = threading.Event()
        if done:
            self.event.set()

    def query(self):
        return self.event.is_set()

    def synchronize(self):
        if not self.event.wait(3):
            raise TimeoutError('Unreleased test transfer')


class Transport:
    def __init__(self):
        self.copies = []
        self.slow = False

    def start(self, slot, key):
        token = Fence()
        self.copies.append((key, 'demand', token))
        return token

    def try_start(self, slot, key):
        token = Fence(not self.slow)
        self.copies.append((key, 'prefetch', token))
        return token


class Cache(SubmittedBatchAdmission, ConcurrentExpertSlotCache):
    resident_depth = 1

    @staticmethod
    def layer_capacity(layer):
        return 64 if layer == 1 else 33

    def verify_resident(self):
        return True


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(live.installed())
        self.enterContext(batch.installed())
        self.enterContext(prefetch_full_policy.installed())
        self.enterContext(wildchat_ready_schedule.installed(gate_budget=False))
        self.transport = Transport()
        self.cache = Cache([{} for _ in range(12)], slot_bytes=1, cache_budget_bytes=12,
                           transport=self.transport)
        self.arbiter = cpu_background_runtime.BackgroundArbiter('r', self.cache, targets=(1, 2, 3, 4))
        self.cache.coordinator = self.arbiter
        self.addCleanup(self.arbiter.stop_background)
        self.addCleanup(self.release_transfers)

    def release_transfers(self):
        self.transport.slow = False
        for _, _, token in self.transport.copies:
            token.event.set()

    def until(self, predicate):
        end = time.monotonic() + 2
        while not predicate():
            if self.arbiter.error:
                raise self.arbiter.error
            if time.monotonic() > end:
                self.fail('Timed out waiting for the copy worker')
            time.sleep(.001)

    def submit(self, layer):
        self.arbiter.submit(*forecast(layer))

    def demand(self, key):
        lease = self.cache.acquire(key)
        self.cache.release(lease, Fence())

    def test_score_priority_hits_and_generation_dedup(self):
        self.demand((2, 5))
        self.submit(1)
        with self.arbiter.condition:
            self.submit(3)
            self.submit(2)
        self.until(lambda: not self.arbiter.pending)
        first, second, third = self.arbiter.finish(expected_predictions=3)
        self.assertTrue(first['prefetch_resident_bypass'])
        self.assertEqual(second['actions'][5], 'merged_ready')
        self.assertEqual(second['new_prefetch_copies_started'], 5)
        self.assertEqual(third['new_prefetch_copies_started'], 6)
        starts = [key for key, kind, _ in self.transport.copies if kind == 'prefetch']
        self.assertEqual(starts, [(2, e) for e in (4, 2, 11, 32, 1)]
                         + [(3, e) for e in (4, 5, 2, 11, 32, 1)])
        self.assertEqual(len(self.arbiter.origins), len(starts))

    def test_demand_fills_between_snapshot_and_admission(self):
        before = threading.Event()
        after = threading.Event()
        original = self.cache.prefetch

        def prefetch(key, *, protected):
            self.assertEqual(set(protected), {(2, e) for e in forecast(2)[1]})
            if key == (2, 4):
                before.set()
                self.assertTrue(after.wait(2))
            return original(key, protected=protected)

        with patch.object(self.cache, 'prefetch', prefetch):
            self.submit(2)
            try:
                self.assertTrue(before.wait(2))
                self.demand((2, 4))
            finally:
                after.set()
            self.until(lambda: not self.arbiter.pending)
        row, = self.arbiter.finish(expected_predictions=1)
        self.assertEqual(row['states_at_owner_ingest'][4], 'missing')
        self.assertEqual(row['actions'][4], 'merged_ready')
        self.assertEqual([(k, kind) for k, kind, _ in self.transport.copies if k == (2, 4)],
                         [((2, 4), 'demand')])

    def test_two_inflight_cutoff_and_late_forecast(self):
        self.transport.slow = True
        self.submit(2)
        self.until(lambda: len(self.transport.copies) == 2)
        self.arbiter.close_early(0, 2)
        self.arbiter.close_gate(0, 2)
        self.arbiter.close_early(0, 3)
        self.arbiter.close_gate(0, 3)
        self.submit(3)
        self.release_transfers()
        self.until(lambda: not self.arbiter.pending)
        active, late = self.arbiter.finish(expected_predictions=2)
        self.assertEqual(active['new_prefetch_copies_started'], 2)
        self.assertEqual(list(active['actions'].values()).count('deadline_before_start'), 4)
        self.assertEqual(late['actions'], dict.fromkeys(late['schedule_ids'], 'late_prediction'))
        self.assertEqual(self.arbiter.max_prefetch_inflight, 2)

    def test_demand_precedence_and_starting_merge(self):
        self.cache.begin_demand(((2, 63),))
        with self.cache._metadata_lock:
            self.cache._starting[(3, 5)] = object()
        self.submit(3)
        row = self.arbiter.events[0, 3]
        self.until(lambda: row.get(wildchat_ready_schedule.COUNTERS[1], 0) > 0)
        self.assertEqual(self.transport.copies, [])
        self.assertEqual(row['actions'][5], 'merged_inflight')
        with self.cache._metadata_lock:
            del self.cache._starting[(3, 5)]
        self.cache.end_demand()
        self.until(lambda: not self.arbiter.pending)
        self.assertEqual(row['new_prefetch_copies_started'], 5)
        self.assertTrue(all(key != (3, 5) for key, _, _ in self.transport.copies))
