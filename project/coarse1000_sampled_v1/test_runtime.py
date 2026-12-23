import unittest
from collections import namedtuple
from unittest.mock import patch

from . import runtime
from moe_am import coarse_1000_layer1 as study


class RuntimeTests(unittest.TestCase):
    def test_gpu_limit_and_invalid_observation(self):
        sample = dict(total_bytes=48 << 30, used_bytes=4 << 30,
                      free_bytes=44 << 30, uuid='GPU-test')
        runtime.enforce_gpu_sample(sample)
        with self.assertRaises(RuntimeError):
            runtime.enforce_gpu_sample({**sample, 'used_bytes': (4 << 30)+1})
        for update in ({'used_bytes': True}, {'used_bytes': -1}, {'uuid': 'unknown'}, {'total_bytes': 0}):
            with self.assertRaises(ValueError): runtime.enforce_gpu_sample({**sample, **update})

    def check_budget(self, *, old, new, total, free, additional=0):
        def sizes(path):
            if path == study.ROOT: return old
            if path == study.EX: return 0
            if path == runtime.ROOT: return new
            if path == runtime.EXECUTION: return 0
            if path == study.ROOT.parent: return total
            if path == study.EX.parent: return 0
            raise AssertionError(path)
        usage = namedtuple('Usage', 'total used free')(free, 0, free)
        with patch.object(study, '_snapshot_shared_bytes', return_value=0), \
             patch('moe_am.gamma_gc_budget_guard_v1.tree_bytes', side_effect=sizes), \
             patch.object(runtime.shutil, 'disk_usage', return_value=usage):
            return runtime.budget(additional)

    def test_combined_56m_and_global_36g_and_disk_floor(self):
        self.check_budget(old=40 << 20, new=15 << 20, total=30 << 30, free=21 << 30)
        with self.assertRaisesRegex(RuntimeError, '56 MiB'):
            self.check_budget(old=40 << 20, new=17 << 20, total=30 << 30, free=21 << 30)
        with self.assertRaisesRegex(RuntimeError, '36 GiB'):
            self.check_budget(old=1, new=1, total=36 << 30, free=21 << 30, additional=1)
        with self.assertRaisesRegex(RuntimeError, '20 GiB'):
            self.check_budget(old=1, new=1, total=1, free=20 << 30, additional=1)
        with self.assertRaises(ValueError): runtime.budget(-1)

    def test_guard_context_restores_existing_defaults(self):
        from moe_am import cpu_fast_pipeline as shared
        before = shared.ROOT, shared.EXECUTION, shared.space
        with self.assertRaisesRegex(RuntimeError, 'sentinel'):
            with runtime.guarded() as guard:
                self.assertEqual(shared.ROOT, runtime.ROOT)
                self.assertEqual(shared.EXECUTION, runtime.EXECUTION)
                self.assertIs(shared.space, runtime.budget)
                self.assertEqual(guard.OUTPUT, runtime.ROOT)
                raise RuntimeError('sentinel')
        self.assertEqual((shared.ROOT, shared.EXECUTION, shared.space), before)


if __name__ == '__main__':
    unittest.main()
