"""Verify refill, expiry and genuine demand with an unfinished prefetch."""
import unittest
from contextlib import ExitStack

from moe_am import cpu_background_runtime, prefetch_full_policy, prefetch_two_copy, wildchat_ready_schedule
from paper80_optimization import live
from paper80_optimization.test_live import forecast
from paper80_v2 import batch, test_batch
from . import policy


class SingleInflightTests(unittest.TestCase):
    until = test_batch.BatchTests.until

    def test_expiry_releases_queued_candidates_but_keeps_submitted_copy(self):
        observed = []
        with ExitStack() as stack:
            stack.enter_context(policy.installed(observed))
            stack.enter_context(live.installed())
            stack.enter_context(batch.installed())
            stack.enter_context(prefetch_full_policy.installed())
            stack.enter_context(wildchat_ready_schedule.installed(gate_budget=False))
            self.assertEqual(prefetch_two_copy.CAPACITY, 1)
            transport = test_batch.Transport()
            transport.slow = True
            cache = test_batch.Cache([{} for _ in range(12)], slot_bytes=1,
                                     cache_budget_bytes=12, transport=transport)
            self.arbiter = arbiter = cpu_background_runtime.BackgroundArbiter(
                'r', cache, targets=(1, 2, 3))
            cache.coordinator = arbiter
            try:
                arbiter.submit(*forecast(2))
                row = arbiter.events[0, 2]
                waits = wildchat_ready_schedule.COUNTERS[0]
                self.until(lambda: row.get(waits, 0) > 0)
                self.assertEqual(len(transport.copies), 1)
                transport.copies[0][2].event.set()
                self.until(lambda: row.get(waits, 0) > 1)
                self.assertEqual(len(transport.copies), 2)

                arbiter.close_early(0, 2)
                arbiter.close_gate(0, 2)
                lease = cache.acquire((2, 63))
                cache.release(lease, test_batch.Fence())
                self.assertFalse(transport.copies[1][2].query())
                self.assertEqual([kind for _, kind, _ in transport.copies],
                                 ['prefetch', 'prefetch', 'demand'])
                transport.copies[1][2].event.set()
                self.until(lambda: not arbiter.pending)
                row, = arbiter.finish(expected_predictions=1)
                self.assertEqual(row['new_prefetch_copies_started'], 2)
                self.assertEqual(list(row['actions'].values()).count('deadline_before_start'), 4)
            finally:
                for _, _, token in transport.copies:
                    token.event.set()
                arbiter.stop_background(raise_error=False)
        self.assertEqual(observed, [1])
        self.assertEqual(prefetch_two_copy.CAPACITY, 2)
