import threading
import unittest

from moe_am import cpu_background_runtime as runtime
from paper80_optimization import live as opt
from moe_am import prefetch_full_policy as full
from moe_am import wildchat_ready_cpu as producer
from moe_am import wildchat_ready_schedule as sched
from moe_am.cpu_special_scheduler import SubmittedBatchAdmission


class Cache:
    resident_depth = 1
    _batch_ready_locked = SubmittedBatchAdmission._batch_ready_locked

    def __init__(self):
        self.verified = 0
        self.copies = []
        self.retired = threading.Event()

    def layer_capacity(self, layer):
        return 64 if layer == 1 else 33

    def verify_resident(self):
        self.verified += 1
        return True

    def resident(self, key):
        if key[0] == 1:
            raise AssertionError('Resident layer should not query slots')
        return 'ready' if key[1] == 2 else 'missing'

    def prefetch(self, key, *, protected):
        if key[0] == 1:
            raise AssertionError('Resident layer should not submit H2D')
        cache = self

        class Done:
            def query(self):
                if len(cache.copies) == 5:
                    cache.retired.set()
                return True

            @property
            def record(self):
                raise AssertionError('Unbudgeted transfers must not sample a budget estimate')

        self.copies.append(key)
        self.last_prefetch_submission = (key, 1, Done())
        return True


def forecast(layer):
    ids = [4, 2, 11, 5, 1, 32]
    scores = [0.4, 0.3, 0.2, 0.4, 0.1, 0.2]
    return dict(request_id='r', decode_step=0, target_layer=layer,
                prediction_scores=scores, schedule_ids=producer.scheduling_order(ids, scores)), ids


class SchedulerTests(unittest.TestCase):
    def test_authentic_forecasts_skip_only_resident_layer(self):
        cache = Cache()
        original = (producer.scheduling_order, sched.installed, runtime.BackgroundArbiter)
        with opt.installed(), full.installed(), sched.installed(gate_budget=False):
            from moe_am.paper1600_live import _require_common_scheduler
            _require_common_scheduler()
            arbiter = runtime.BackgroundArbiter('r', cache, targets=(1, 2, 3))
            try:
                resident, ids = forecast(1)
                arbiter.submit(resident, ids)
                self.assertFalse(arbiter.pending)
                self.assertEqual(arbiter.events[0, 1]['predicted_ids'], tuple(ids))
                self.assertTrue(arbiter.events[0, 1]['prefetch_resident_bypass'])
                with self.assertRaises(RuntimeError):
                    arbiter.submit(resident, ids)
                arbiter.close_early(0, 3)
                arbiter.close_gate(0, 3)
                arbiter.submit(*forecast(3))
                self.assertEqual(set(arbiter.events[0, 3]['actions'].values()), {'late_prediction'})
                arbiter.submit(*forecast(2))
                self.assertTrue(cache.retired.wait(2), arbiter.error)
                rows = arbiter.finish(expected_predictions=3)
            finally:
                arbiter.stop_background()
        self.assertEqual(cache.copies, [(2, x) for x in (4, 5, 11, 32, 1)])
        self.assertEqual(cache.verified, 1)
        self.assertEqual(len(rows), 3)
        self.assertEqual(original, (producer.scheduling_order, sched.installed, runtime.BackgroundArbiter))

    def test_untrusted_wrong_order_is_rejected(self):
        data, ids = forecast(1)
        data['schedule_ids'] = list(reversed(data['schedule_ids']))
        with self.assertRaises(ValueError):
            opt._order(data, ids)

    def test_changed_scores_require_original_validation(self):
        with opt.installed():
            data, ids = forecast(2)
            data["prediction_scores"][0] = 0.0
            with self.assertRaises(ValueError):
                opt._order(data, ids)

    def test_nonresident_layout_is_rejected_before_start(self):
        cache = Cache()
        cache.resident_depth = 0
        with opt.installed(), full.installed(), sched.installed(gate_budget=False):
            with self.assertRaises(RuntimeError):
                runtime.BackgroundArbiter('r', cache, targets=(1,2))


if __name__ == '__main__':
    unittest.main()
