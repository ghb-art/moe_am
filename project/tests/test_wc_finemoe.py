"""CPU checks for the WildChat-only FineMoE archive and evaluation split."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from moe_am import wc_data, wc_finemoe as wc, wc_finemoe_policy as policy
from moe_am.common import atomic_json, digest


class WildChatFineMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = wc_data.load('history')
        cls.pool = wc_data.load('d3')
        cls.test = wc_data.load('d2')

    def context(self, directory, *, preparing=False):
        return SimpleNamespace(history=self.history, rows=self.pool if preparing else self.test,
                               family='deepseek', model_path=Path('/models'), budget_bytes=13_000_000_000,
                               max_new_tokens=65, guard=Mock(), emit=Mock(), options=dict(map_dir=directory))

    def plan(self, family='deepseek', used=3_000_000_000, nvml=3_100_000_000):
        return policy.cache_plan(wc.fine.LAYOUTS[family], cuda_total=48_000_000_000,
                                 cuda_free=48_000_000_000 - used, nvml_used=nvml,
                                 allocator_reserved=2_500_000_000)

    def test_budget_includes_other_processes_and_dense_placement(self):
        for family, layout in wc.fine.LAYOUTS.items():
            for used, nvml in ((3_000_000_000, 4_000_000_000), (4_000_000_000, 3_000_000_000)):
                plan = self.plan(family, used, nvml)
                available = layout.budget - max(used, nvml)
                self.assertEqual(plan['effective_free'], available)
                self.assertEqual(plan['expert_slots'], (int(.8 * available) - 2 * 1024**3) // layout.expert_bytes)
                policy.verify_plan(family, plan)
                with self.assertRaisesRegex(ValueError, 'slot count'):
                    policy.verify_plan(family, dict(plan, expert_slots=layout.slots))
            with self.assertRaisesRegex(ValueError, 'Insufficient memory'):
                self.plan(family, nvml=layout.budget - 1_000_000_000)
            with self.assertRaisesRegex(ValueError, 'Insufficient memory'):
                policy.cache_plan(layout, cuda_total=layout.budget, cuda_free=1 << 30,
                                  nvml_used=0, allocator_reserved=0)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            policy.verify_plan('qwen', None)

    def test_frozen_split(self):
        ctx = self.context('unused', preparing=True)
        wc.check_split(ctx, preparing=True)
        ctx.rows = self.test
        with self.assertRaisesRegex(ValueError, '1600'):
            wc.check_split(ctx, preparing=True)
        wc.check_split(ctx, preparing=False)
        ctx.history = [dict(self.history[0], document_group=self.test[0]['document_group']), *self.history[1:]]
        with self.assertRaisesRegex(ValueError, 'document_group'):
            wc.check_split(ctx, preparing=False)

    def test_frozen_model_identity(self):
        deep = wc.identity('deepseek')
        qwen = wc.identity('qwen')
        for record in (deep, qwen):
            family = record['family']
            self.assertEqual(record['format_version'], 3)
            self.assertEqual(record['native_sha256'], record['kernel_assets']['native_sha256'])
            self.assertIn('finemoe_80717e96/qwen:', wc.environment(family)['PYTHONPATH'])
            self.assertEqual(record['kernel_assets']['wheels']['transformers']['version'], '5.17.0')
            if family == 'qwen':
                self.assertEqual(record['kernel_assets']['wheels']['fla-core']['version'], '0.5.2')
            else:
                self.assertEqual(record['kernel_assets']['mscale_all_dim'], .707)
                self.assertEqual(record['kernel_assets']['routing_coefficient'], 'float32')
            self.assertNotIn('expert_slots', record)
            self.assertEqual(record['trace_capacity'], 64)
            self.assertEqual(record['device_memory_ratio'], .8)
            self.assertEqual(record['reserve_bytes'], 2 << 30)
            self.assertEqual(record['history_dataset'], 'wildchat')
            self.assertEqual(record['history_sha256'], digest(self.history))
            self.assertEqual(record['dataset_manifest_sha256'], wc_data.MANIFEST)
            self.assertEqual(record['map_observations'], 1984)
            self.assertEqual(record['map_size'], 1000)
            self.assertEqual(record['prefetch_distance'], 6)
        self.assertNotEqual(deep['history_input_sha256'], qwen['history_input_sha256'])
        self.assertEqual((deep['layers'], deep['experts']), (26, 64))
        self.assertEqual((qwen['layers'], qwen['experts']), (40, 256))

    def test_foreign_archive_rejected_before_reading_arrays(self):
        with TemporaryDirectory(dir='/dev/shm') as temp:
            path = Path(temp)
            (path/'maps.npz').touch()
            wanted = wc.identity('deepseek')
            for wrong in (dict(wanted, format_version=1), dict(wanted, format_version=2),
                          dict(wanted, kernel_assets={}), dict(wanted, attention='HF eager'),
                          dict(wanted, history_dataset='other'), dict(wanted, history_sha256='stale'),
                          dict(wanted, history_input_sha256='stale'), wc.identity('qwen')):
                atomic_json(path/'manifest.json', wrong)
                with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    wc.verify_maps('deepseek', path)

    def test_prefix_collision_rejected(self):
        h = [[i] * 16 for i in range(64)]
        record = dict(history_input_sha256=digest(h), map_observations=1984)
        with patch.object(wc.fine, 'inputs', return_value=(h, [h[0] + [99]])):
            with self.assertRaisesRegex(ValueError, 'prefixes'):
                wc._inputs(None, None, None, record)

    def test_prepare_collects_only_history(self):
        with TemporaryDirectory(dir='/dev/shm') as tmp:
            ctx = self.context(tmp, preparing=True)
            runtime = Mock()
            owner = MagicMock()
            owner.engine.cache_plan = self.plan()
            owner.engine.expert_tracer.trace = {j: SimpleNamespace(iters=range(31)) for j in range(64)}
            runtime.build.return_value = owner, Mock(), 100
            expected = wc.identity(ctx.family)
            with (patch.object(wc, '_settings', return_value=(None, Path(tmp), expected)),
                  patch.object(wc.fine, 'bind_author'), patch.object(wc, '_inputs', return_value=([[42]], [[99]])),
                  patch.dict(sys.modules, {'moe_am.aligned_finemoe_runtime': runtime}),
                  patch.object(wc, 'publish_archive', return_value=expected) as publish):
                self.assertEqual(wc.prepare(ctx), expected)
                self.assertEqual(publish.call_args.args[-1]['build_cache'], self.plan())
                owner.engine.expert_tracer.trace.pop(0)
                with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                    wc.prepare(ctx)
                publish.assert_called_once()
            self.assertEqual(runtime.build.call_args.kwargs['phase'], 'online')
            runtime.collect.assert_called_with(owner, [[42]], ctx.guard)
            runtime.generate.assert_not_called()
            ctx.emit.assert_not_called()

    def test_eval_only_imports_and_forwards_timings(self):
        ctx = self.context('/frozen')
        ctx.rows = self.test[:1]
        runtime = Mock()
        owner = MagicMock()
        owner.engine.cache_plan = self.plan()
        owner.engine.cache.capacity = owner.engine.cache_plan['expert_slots']
        owner.engine.cache.stats = SimpleNamespace(hits=17, misses=3)
        runtime.build.return_value = owner, Mock(), 100
        runtime.load_maps.return_value = dict(map_sha256='frozen', map_size=1000, dropped_updates=0)
        runtime.generate.return_value = dict(decode_steps=1, ttft_ns=11, token_span_ns=43)
        expected = dict(wc.identity(ctx.family), build_cache=self.plan(nvml=4_000_000_000))
        with (patch.object(wc, '_settings', return_value=(wc.fine.LAYOUTS['deepseek'], Path('/frozen'), expected)),
              patch.object(wc.fine, 'bind_author'), patch.object(wc, '_inputs', return_value=([[42]], [[99]])),
              patch.dict(sys.modules, {'moe_am.aligned_finemoe_runtime': runtime}),
              patch.object(wc, 'verify_archive', return_value=expected)):
            result = wc.run(ctx)
        runtime.collect.assert_not_called()
        self.assertEqual(runtime.build.call_args.kwargs['phase'], 'offline')
        runtime.load_maps.assert_called_once_with(owner, Path('/frozen'), expected)
        runtime.generate.assert_called_once_with(owner, [99], 65, ctx.guard)
        ctx.emit.assert_called_once_with(ctx.rows[0], runtime.generate.return_value)
        self.assertEqual(result['map_manifest_sha256'], digest(expected))
        self.assertEqual(result['expert_slots'], self.plan()['expert_slots'])
        self.assertNotEqual(result['eval_cache'], result['build_cache'])
        self.assertEqual(result['expert_hit_rate'], .85)


if __name__ == '__main__':
    unittest.main()
