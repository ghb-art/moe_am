"""CPU tests for offline FineMoE. No model weights or CUDA context required."""

from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import aligned_finemoe as fine
from moe_am.common import digest


def context():
    return SimpleNamespace(family='deepseek', budget_bytes=13_000_000_000, max_new_tokens=3,
                           history=[dict(id='history', prompt='an independent calibration prompt')],
                           rows=[dict(id='test', prompt='eval prompt', input_ids=[11, 12, 13, 14])],
                           options={}, guard=Mock(), emit=Mock())


class Contracts(unittest.TestCase):
    def test_release(self):
        self.assertEqual(fine.verify_source(fine.UPSTREAM).name, '_cache.cpython-312-x86_64-linux-gnu.so')
        with patch.object(fine, 'SOURCE_HASH', 'different'):
            with self.assertRaisesRegex(ValueError, 'pinned commit'):
                fine.verify_source(fine.UPSTREAM)

    def test_memory(self):
        for layout in fine.LAYOUTS.values():
            self.assertEqual(sum(layout.chunks), layout.experts)
            self.assertLess(layout.slots * layout.expert_bytes, layout.allocator)
            pinned = layout.layers * sum(1 << (c * layout.expert_bytes - 1).bit_length() for c in layout.chunks)
            self.assertLess(pinned, 61 << 30)

    def test_split(self):
        ctx = context()
        self.assertEqual(fine.check_split(ctx), 16)
        for key, value in [('id', 'test'), ('prompt', '  EVAL   prompt\n')]:
            ctx = context()
            ctx.history[0][key] = value
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                fine.check_split(ctx)
        for value in (0, -1, True, 513):
            ctx = context()
            ctx.options['history_max_tokens'] = value
            with self.assertRaisesRegex(ValueError, 'history_max_tokens'):
                fine.check_split(ctx)

    def test_inputs(self):
        ctx = context()
        tokenizer = Mock()
        tokenizer.encode.return_value = [31, 32]
        self.assertEqual(fine.inputs(ctx, tokenizer, 16, 100), ([[31, 32]], [[11, 12, 13, 14]]))
        tokenizer.encode.assert_called_once_with(ctx.history[0]['prompt'], add_special_tokens=True,
                                                 truncation=True, max_length=16)
        ctx.family = 'qwen'
        tokenizer.encode.side_effect = [[31], [99] * 65]
        self.assertEqual(fine.inputs(ctx, tokenizer, 16, 100)[1], [[99] * 65])
        tokenizer.encode.assert_called_with('eval prompt', add_special_tokens=True, truncation=False)
        tokenizer.encode.side_effect = [[31], [99] * 100]
        with self.assertRaisesRegex(ValueError, 'exceed'):
            fine.inputs(ctx, tokenizer, 16, 100)
        tokenizer.encode.side_effect = [[31], [31]]
        with self.assertRaisesRegex(ValueError, 'identical'):
            fine.inputs(ctx, tokenizer, 16, 100)

    def test_run_sequence_and_cleanup(self):
        ctx = context()
        module = Mock()
        owner = Mock()
        owner.__enter__ = Mock(return_value=owner)
        owner.__exit__ = Mock(return_value=False)
        owner.engine.cache.stats = SimpleNamespace(hits=3, misses=7)
        module.build.return_value = owner, Mock(encode=Mock(return_value=[99])), 100
        module.load_maps.return_value = dict(map_sha256='h')
        module.generate.return_value = dict(decode_steps=2)
        manifest = dict(map_sha256='h')
        with (patch.object(fine, 'bind_author'), patch.dict(sys.modules, {'moe_am.aligned_finemoe_runtime': module}),
              patch.object(fine, '_settings', return_value=(fine.LAYOUTS['deepseek'], 16, Path('maps'))),
              patch.object(fine, 'verify_maps', return_value=manifest),
              patch('moe_am.aligned_finemoe_maps.check_tokens')):
            setup = fine.run(ctx)
        self.assertEqual(setup['prefetch_distance'], 6)
        self.assertEqual(setup['cache_hits'], 3)
        owner.warmup.assert_called_once()
        owner.__exit__.assert_called_once()
        module.collect.assert_not_called()
        module.load_maps.assert_called_once_with(owner, Path('maps'), manifest)
        module.generate.assert_called_once_with(owner, [11, 12, 13, 14], 3, ctx.guard)
        ctx.emit.assert_called_once_with(ctx.rows[0], dict(decode_steps=2))

    def test_no_implicit_collection(self):
        ctx = context()
        with patch.object(fine, 'bind_author') as bind:
            with self.assertRaisesRegex(ValueError, 'map_dir'):
                fine.run(ctx)
            with TemporaryDirectory(dir='/dev/shm') as tmp:
                ctx.options['map_dir'] = tmp
                with patch('moe_am.aligned_finemoe_maps.validate_inputs'):
                    with self.assertRaisesRegex(ValueError, 'complete FineMoE'):
                        fine.run(ctx)
                    with patch.object(fine, 'verify_maps', return_value={}):
                        ctx.options['map_manifest_sha256'] = 'wrong'
                        with self.assertRaisesRegex(ValueError, 'manifest changed'):
                            fine.run(ctx)
            bind.assert_not_called()

    def test_prepare_only_history(self):
        ctx, module = context(), Mock()
        owner = Mock()
        owner.__enter__ = Mock(return_value=owner)
        owner.__exit__ = Mock(return_value=False)
        module.build.return_value = owner, Mock(encode=Mock(return_value=[99])), 100
        with (TemporaryDirectory(dir='/dev/shm') as tmp, patch.object(fine, 'bind_author') as bind,
              patch.dict(sys.modules, {'moe_am.aligned_finemoe_runtime': module}),
              patch('moe_am.aligned_finemoe_maps.validate_inputs'),
              patch('moe_am.aligned_finemoe_maps.check_tokens'),
              patch('moe_am.aligned_finemoe_maps.publish', return_value={'ok': True})):
            ctx.options['map_dir'] = tmp
            self.assertEqual(fine.prepare(ctx), {'ok': True})
            module.collect.assert_called_once_with(owner, [[99]], ctx.guard)
            ctx.emit.assert_not_called()
            (Path(tmp) / 'manifest.json').touch()
            with patch.object(fine, 'verify_maps', return_value={'verified': True}):
                self.assertEqual(fine.prepare(ctx), {'verified': True})
            bind.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers')
                     and importlib.util.find_spec('triton') and sys.version_info[:2] == (3, 12),
                     'Use the pinned CPU-only worker image for the real author modules')
class AuthorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fine.bind_author()
        from moe_am import aligned_finemoe_runtime as runtime
        cls.r = runtime
        cls.torch = runtime.torch
        cls.torch.set_num_threads(1)

    def tearDown(self):
        self.assertFalse(self.torch.cuda.is_initialized())

    def test_real_sparse_blocks_and_gates(self):
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe, DeepseekV2Config
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock, Qwen3_5MoeTextConfig

        torch = self.torch
        torch.manual_seed(12)
        cases = [
            (self.r.DeepSeekBlock, DeepseekV2Moe(DeepseekV2Config(hidden_size=16, n_routed_experts=8, num_attention_heads=4, num_key_value_heads=4,
                 num_experts_per_tok=3, n_shared_experts=2, moe_intermediate_size=4, topk_method='greedy',
                 routed_scaling_factor=1.4))),
            (self.r.OffloadedQwenMoeBlock, Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeTextConfig(
                 hidden_size=16, num_experts=8, num_experts_per_tok=3, shared_expert_intermediate_size=4,
                 moe_intermediate_size=4))),
        ]
        for block_type, original in cases:
            original = original.bfloat16().eval()
            with torch.no_grad():
                for p in original.parameters():
                    p.normal_(0, 0.2)
                hidden = torch.randn(1, 16, dtype=torch.bfloat16)
                engine = Mock(_output_router_logits=False, _observe_prediction=False)
                block = block_type(original, 1, engine)
                logits, probs, weights, ids = block._route_eager(hidden)
                true_logits, true_weights, true_ids = original.gate(hidden)
                self.assertTrue(torch.equal(logits, true_logits))
                self.assertTrue(torch.equal(ids, true_ids))
                self.assertTrue(torch.equal(weights, true_weights.bfloat16()))
                self.assertEqual(weights.dtype, torch.bfloat16)
                engine.gpu_predictor.record.assert_called_once()
                self.assertTrue(torch.equal(probs, true_logits.float().softmax(-1)))
                engine.gpu_predictor.read_route.return_value = (ids[0].tolist(), [2, 3])
                engine.cache.compute_routed.return_value = (hidden.clone(), hidden)
                block._graph_shared = hidden
                self.assertTrue(torch.equal(block(hidden[None]), (hidden + hidden)[None]))
                engine.gpu_predictor.consume.assert_called_once_with(1, [2, 3])
                engine.advance.assert_called_once_with(1)
                order = engine.cache.compute_routed.call_args.args[0]
                self.assertEqual([key[1] for _, key in order], sorted(ids.flatten().tolist()))
                # Use each model's own BF16 expert tensors for the multi-token path.
                def expert(key, x, _next):
                    import torch.nn.functional as F
                    idx = key[1]
                    gate, up = F.linear(x, original.experts.gate_up_proj[idx]).chunk(2, dim=-1)
                    return F.linear(F.silu(gate) * up, original.experts.down_proj[idx])

                engine.cache.compute.side_effect = expert
                prompt = torch.randn(1, 5, 16, dtype=torch.bfloat16)
                self.assertTrue(torch.equal(block(prompt), original(prompt)))

    def test_pinned_layout_without_gpu_allocation(self):
        torch = self.torch
        gate = torch.arange(6 * 8, dtype=torch.bfloat16).view(6, 4, 2)
        down = torch.full((6, 2, 2), -1, dtype=torch.bfloat16)
        layout = replace(fine.LAYOUTS['qwen'], experts=6, chunks=(3, 2, 1), expert_bytes=24)
        allocate = torch.empty
        with patch.object(torch, 'empty', side_effect=lambda *args, **kw: allocate(*args, dtype=kw['dtype'])):
            packed = list(self.r.pack_layer(SimpleNamespace(gate_up_proj=gate, down_proj=down), layout, Mock()))
        for i, (first, last) in enumerate(packed):
            self.assertTrue(torch.equal(first, gate[i]))
            self.assertTrue(torch.equal(last, down[i]))
            self.assertEqual(first.data_ptr() + first.nbytes, last.data_ptr())

    def test_cold_checkpoint_slice_boundaries(self):
        torch = self.torch
        # A 36 MiB gate projection crosses the 32 MiB copy boundary.
        gate = torch.arange(9, dtype=torch.bfloat16).view(9, 1, 1).expand(9, 2048, 1024).contiguous()
        down = torch.full((9, 2048, 512), -1, dtype=torch.bfloat16)
        layout = replace(fine.LAYOUTS['qwen'], experts=9, chunks=(9,))
        guard, allocate = Mock(), torch.empty
        with patch.object(torch, 'empty', side_effect=lambda *args, **kw: allocate(*args, dtype=kw['dtype'])):
            rows = list(self.r.pack_layer(SimpleNamespace(gate_up_proj=gate, down_proj=down), layout, guard))
        self.assertGreaterEqual(guard.call_count, 4)
        for i, (first, last) in enumerate(rows):
            self.assertTrue(torch.equal(first, gate[i]))
            self.assertTrue(torch.equal(last, down[i]))
            self.assertEqual(first.data_ptr() + first.nbytes, last.data_ptr())

    def test_real_gpu_predictor_host_planning(self):
        r, torch = self.r, self.torch
        store = r.ExpertMapStore(1000, 8, 8, 2, 6)
        store.enable_snapshots()
        store.add(torch.ones(1, 2), torch.full((1, 8, 8), 0.125))
        gpu = object.__new__(r.CudaMapPredictor)
        gpu.rows = [store.snapshot_updates(-1)[2][0][1]]
        gpu.distance, gpu.top_k, gpu.layers = 6, 3, 8
        cache = Mock()
        gpu.engine = SimpleNamespace(cache=cache, caches={'one': cache})
        bits = struct.unpack('i', struct.pack('f', 0.25))[0]
        gpu.consume(0, [0, bits, 0, bits])
        gpu.consume(1, [0, bits])
        self.assertEqual([call.args[0] for call in cache.plan.call_args_list], list(range(1, 8)))
        self.assertEqual(cache.plan.call_args.args[2], list(range(6)))
        gpu.advance(1)
        cache.advance.assert_called_once_with(1)

    def test_online_collection_and_freeze(self):
        r, torch = self.r, self.torch
        store = r.ExpertMapStore(1000, 8, 8, 2, 6)
        options = r.FineMoEConfig(eval_mode='online', collect_maps=True, prefetch_distance=6)
        owner = Mock()
        engine = owner.engine
        engine.options = options
        engine.expert_map_store = store
        engine.cache.stats = SimpleNamespace(hits=0, misses=0)
        engine.predictor.dropped_updates = 0
        engine.predictor._external_scheduler = True
        engine.gpu_predictor.active = True
        engine._gpu_iteration = True
        engine.gpu_predictor.refresh.side_effect = lambda: engine.gpu_predictor.configure_mock(
            version=store._version, size=store.data_size)
        def collect_history(_owner, ids, maximum, guard, *, history):
            self.assertTrue(history)
            n = len(ids) + maximum - 1
            store.add(torch.ones(n, 2), torch.full((n, 8, 8), 0.125))
        with patch.object(r, 'generate', side_effect=collect_history):
            frozen = r.collect(owner, [[10, 11], [12, 13]], Mock())
        self.assertEqual(frozen['map_size'], 34)
        self.assertFalse(engine.options.collect_maps)
        engine.cache.clear.assert_called_once()
        r.verify_offline(engine, frozen, 1)
        engine.gpu_predictor.active = False
        with self.assertRaisesRegex(RuntimeError, 'bypassed'):
            r.verify_offline(engine, frozen, 1)
        store.add(torch.ones(1, 2), torch.full((1, 8, 8), 0.125))
        with self.assertRaisesRegex(RuntimeError, 'Offline map'):
            r.verify_offline(engine, frozen, 0)

    def test_official_archive_roundtrip(self):
        from moe_am import aligned_finemoe_maps as maps
        from moe_am import wc_finemoe as wc, wc_finemoe_policy as policy

        r, torch = self.r, self.torch
        with TemporaryDirectory(dir='/dev/shm') as tmp:
            ctx = context()
            ctx.options['map_dir'] = tmp
            store = r.ExpertMapStore(1000, 26, 64, 2048, 6)
            store.add(torch.ones(1000, 2048), torch.full((1000, 26, 64), 1 / 64))
            predictor = SimpleNamespace(dropped_updates=0)
            engine = SimpleNamespace(expert_map_store=store, predictor=predictor)
            frozen = r.snapshot(engine)
            manifest = maps.publish(ctx, store, frozen)
            self.assertEqual(fine.verify_maps('deepseek', tmp), manifest)
            with self.assertRaisesRegex(ValueError, 'identity'):
                fine.verify_maps('qwen', tmp)
            engine.expert_map_store = r.ExpertMapStore(1000, 26, 64, 2048, 6)
            engine.gpu_predictor = None
            engine.options = r.FineMoEConfig(eval_mode='online', collect_maps=True)
            owner = SimpleNamespace(engine=engine)
            self.assertEqual(r.load_maps(owner, Path(tmp), manifest), frozen)
            self.assertEqual(owner.options.eval_mode, 'offline')
            self.assertFalse(owner.options.collect_maps)
            with self.assertRaisesRegex(RuntimeError, 'fresh'):
                r.load_maps(owner, Path(tmp), manifest)
            with (Path(tmp) / 'maps.npz').open('ab') as stream:
                stream.write(b'x')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                fine.verify_maps('deepseek', tmp)

        with TemporaryDirectory(dir='/dev/shm') as tmp:
            ctx.options['map_dir'] = tmp
            plan = policy.cache_plan(fine.LAYOUTS['deepseek'], cuda_free=21_000_000_000,
                                     cuda_total=24_000_000_000, nvml_used=3_050_000_000,
                                     allocator_reserved=2_500_000_000)
            expected = dict(wc.identity('deepseek'), build_cache=plan)
            manifest = wc.publish_archive(ctx, store, frozen, expected)
            self.assertEqual(wc.verify_maps('deepseek', tmp), manifest)
            from moe_am.common import atomic_json
            manifest['build_cache']['expert_slots'] += 1
            atomic_json(Path(tmp) / 'manifest.json', manifest)
            with self.assertRaisesRegex(ValueError, 'slot count'):
                wc.verify_maps('deepseek', tmp)

    def test_generate_clock_and_stop(self):
        torch = self.torch
        owner = Mock()
        owner.engine.device = torch.device('cpu')
        owner.engine._iteration = -1
        owner.engine.cache.stats = SimpleNamespace(hits=21, misses=14)
        owner.model = torch.nn.Identity()
        owner.model.generation_config = SimpleNamespace(bos_token_id=0, eos_token_id=[2, 3], pad_token_id=1)
        from moe_am import token_endpoint_timing, wc_timing

        def generate(ids, **_kw):
            owner.engine.cache.stats.hits += 6
            owner.engine.cache.stats.misses += 2
            owner.model(ids)
            token_endpoint_timing.native_token(17)
            owner.model(ids)
            token_endpoint_timing.native_token(2)
            owner.engine._iteration += 2
            return torch.tensor([[5, 6, 17, 2]])
        owner.generate.side_effect = generate
        with (patch.object(token_endpoint_timing, 'perf_counter_ns', side_effect=[0, 2_000_000, 5_000_000]),
              patch.object(wc_timing, 'perf_counter_ns', return_value=6_000_000)):
            result = self.r.generate(owner, [5, 6], 3, Mock())
        self.assertEqual((result['ttft_ms'], result['tpot_ms'], result['e2e_ms']), (2., 3., 5.))
        self.assertEqual((result['drain_ms'], result['request_ms']), (1., 6.))
        self.assertEqual(result['model_input_sha256'], digest([5, 6]))
        self.assertEqual(result['stop_reason'], 'eos')
        self.assertEqual((result['expert_hits'], result['expert_misses'], result['expert_hit_rate']), (6, 2, .75))
        owner.engine.cache.synchronize.assert_called_once()
        self.assertFalse(owner.model._forward_pre_hooks)

    def test_author_history_generation(self):
        torch = self.torch
        owner = Mock(history_pad_id=3)
        owner.engine.device = torch.device('cpu')
        owner.engine._iteration = -1
        owner.model = torch.nn.Identity()
        owner.model.generation_config = SimpleNamespace(bos_token_id=0, eos_token_id=[2, 3], pad_token_id=1)

        def generate(ids, **kw):
            self.assertTrue(torch.equal(kw.pop('attention_mask'), torch.ones_like(ids)))
            self.assertEqual(kw, dict(max_new_tokens=16, min_new_tokens=16, do_sample=False, pad_token_id=3))
            for _ in range(16):
                owner.model(ids)
            owner.engine._iteration += 16
            return torch.tensor([[5, 6] + [17] * 16])

        owner.generate.side_effect = generate
        result = self.r.generate(owner, [5, 6], 16, Mock(), history=True)
        self.assertEqual(result['decode_steps'], 15)
        self.assertNotIn('ttft_ms', result)


if __name__ == '__main__':
    unittest.main()
