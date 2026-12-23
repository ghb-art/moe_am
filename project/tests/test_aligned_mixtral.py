"""CPU-only checks of the mixed HQQ port and both native generation paths."""

from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import aligned_mixtral as worker
from moe_am.common import digest


class Policy(unittest.TestCase):
    def test_demo_and_allocator_limited_width(self):
        for family, size, width in [('deepseek', 3260940, 32), ('qwen', 1185804, 128)]:
            spec = worker.LAYOUTS[family]
            self.assertEqual(worker.slots(spec, 3_000_000_000, size), width)
            unit = ((size + 511) // 512) * 512
            fixed = spec.allocator_limit - worker.WORKSPACE - (3 * (spec.layers - spec.offset) + 4) * unit
            self.assertEqual(worker.slots(spec, fixed, size), 3)
            self.assertEqual(worker.slots(spec, fixed + 1, size), 2)
            with self.assertRaises(ValueError):
                worker.slots(spec, spec.allocator_limit - worker.WORKSPACE, size)

    def test_launcher(self):
        worker.verify_source()
        self.assertEqual(worker.mounts(), [])
        self.assertTrue(worker.environment('qwen')['TRITON_CACHE_DIR'].startswith('/tmp/'))

    def test_vendor_hash_mismatch(self):
        with patch('moe_am.aligned_mixtral_source.sha_file', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                worker.verify_source()


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'requires the pinned CPU container')
class MixedQuantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from moe_am import aligned_mixtral_hqq, aligned_mixtral_runtime
        torch.set_num_threads(1)
        cls.torch, cls.hqq, cls.runtime = torch, aligned_mixtral_hqq, aligned_mixtral_runtime

    def test_axis_zero_hqq_against_pinned_37502bea(self):
        # Digests produced independently with the FP16 proximal solver from
        # 37502bea, its BitPack.unpack, then ce545188's adjacent-row repack.
        torch, h = self.torch, self.hqq
        expected = {
            h.EXPERT: '49fc767f195100c93c362b79a53df6bafdb2ff0fa492eddb3bac82b68880552c',
            h.ATTENTION: '3f1019919681c684c11db7cb991dcec0de3f42a366fabb04fb08b85e02b0ce22',
        }
        w = ((torch.arange(128 * 256) * 17 % 257 - 128) / 1024).view(128, 256).bfloat16()
        for cfg, reference in expected.items():
            raw = torch.empty(h.packed_bytes(w.shape, cfg), dtype=torch.uint8)
            layer = h.PackedLinear(w.shape, cfg, raw)
            layer.quantize(w)
            self.assertEqual(sha256(raw.numpy().tobytes()).hexdigest(), reference)
            self.assertTrue(torch.isfinite(layer.dequantize()).all())
        with self.assertRaises(ValueError):
            h.layout((32, 2048), h.ATTENTION)

    def test_storage_order_and_sizes(self):
        torch, h = self.torch, self.hqq
        for width, size in [(1408, 3260940), (512, 1185804)]:
            expert = h.PackedExpert(2048, width, 'cpu')
            self.assertEqual(len(expert.storage), size)
            offset = expert.storage.data_ptr()
            for projection in (expert.w1, expert.w2, expert.w3):
                for field in projection.buffers():
                    self.assertEqual(field.data_ptr(), offset)
                    offset += field.nbytes
            self.assertEqual(offset - expert.storage.data_ptr(), size)
        codes = torch.arange(4, dtype=torch.uint8).reshape(4, 1)
        for bits, packed in ((2, [27]), (4, [1, 35])):
            result = h.pack_rows(codes, bits)
            self.assertEqual(result.flatten().tolist(), packed)
            self.assertTrue(torch.equal(h.unpack_rows(result, bits), codes))

    def test_triton_interpreter_transpose_and_tail(self):
        torch, h = self.torch, self.hqq
        # Run the original Triton launchers on CPU with their published tile.
        from triton.runtime.interpreter import InterpretedFunction
        from moe_am.aligned_mixtral_kernel import matmul
        from vendor.mixtral_offloading.upstream.src import triton_kernels as upstream

        class CPUKernel:
            def __init__(self, autotuner):
                config, = autotuner.configs
                self.params = config.kwargs
                self.impl = InterpretedFunction(autotuner.fn.fn, version=None, do_not_specialize=None,
                                                do_not_specialize_on_alignment=None)

            def __getitem__(self, grid):
                return lambda *args: self.impl[grid](*args, **self.params)

        def allocate(shape, device, dtype):
            self.assertEqual(device, 'cuda')
            return torch.empty(shape, dtype=dtype)

        torch.manual_seed(133)
        # tl.cdiv and tl.zeros are themselves JIT functions in this Triton.
        # Interpret both helpers when converting the outer kernel in isolation.
        with (patch.object(upstream.tl, 'cdiv', lambda x, y: (x + y - 1) // y),
              patch.object(upstream.tl, 'zeros', lambda shape, dtype: upstream.tl.full(shape, 0., dtype)),
              patch.object(upstream, 'torch', SimpleNamespace(empty=allocate, float16=torch.float16)),
              patch.object(upstream, 'matmul2_kernel_transpose', CPUKernel(upstream.matmul2_kernel_transpose)),
              patch.object(upstream, 'matmul4_kernel_transpose', CPUKernel(upstream.matmul4_kernel_transpose))):
            for cfg in (h.ATTENTION, h.EXPERT):
                shape = (128, 256)
                raw = torch.empty(h.packed_bytes(shape, cfg), dtype=torch.uint8)
                layer = h.PackedLinear(shape, cfg, raw)
                layer.quantize(torch.randn(shape) * .05)
                x = torch.randn(1, 17, shape[1]).half()
                actual = matmul(x, layer.W_q, *layer.metadata(), cfg.bits)
                torch.testing.assert_close(actual, layer(x), atol=.002, rtol=.001)

    def test_unsorted_immediate_reduction(self):
        torch, runtime = self.torch, self.runtime
        cache = Mock()
        # In FP16, (-2048 + 1) + 2048 and (1 + 2048) - 2048 differ.
        # BF16 reduction loses the 1 in both orders.
        values = {0: 1., 1: 2048., 2: -2048.}
        def expert(x, i):
            self.assertEqual(x.dtype, torch.float16)
            return torch.full_like(x, values[i])
        def dispatch(*uids, unordered):
            self.assertEqual(uids, ((7, 0), (7, 1), (7, 2)))
            self.assertTrue(unordered)
            for idx in (2, 0, 1):
                yield (7, idx), lambda x: expert(x, idx)
        cache.load_experts = dispatch
        layer = runtime.RoutedExperts(7, 3, cache)
        scores = torch.ones(1, 3)
        result = layer(torch.ones(1, 8, dtype=torch.bfloat16), torch.tensor([[1, 2, 0]]), scores)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertEqual(result.tolist(), [[1.] * 8])

    def test_dispatch_matches_upstream_given_the_same_native_routes(self):
        from moe_am.aligned_mixtral_source import _select

        torch, runtime = self.torch, self.runtime
        scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional)
        _select(scope, 'src/custom_layers.py', ('SparseMoeWrapper',))

        def load(*uids, unordered):
            self.assertTrue(unordered)
            for key in reversed(uids):
                yield key, lambda x, i=key[1]: x * ((i % 11 - 5) / 16.)

        cache = SimpleNamespace(load_experts=load)
        torch.manual_seed(323)
        for n, k in ((64, 6), (256, 8)):
            cfg = SimpleNamespace(hidden_size=16, intermediate_size=32, num_local_experts=n,
                                  num_experts_per_tok=k)
            native = runtime.RoutedExperts(5, n, cache)
            for length in (1, 17):
                x = torch.randn(length, cfg.hidden_size).bfloat16()
                logits = torch.randn(length, n).half()
                reference = scope['SparseMoeWrapper'](cfg, 5, lambda _: logits, cache)
                expected, _ = reference(x[None].half())
                scores, ids = logits.float().softmax(-1).topk(k, dim=-1)
                scores /= scores.sum(dim=-1, keepdim=True)
                actual = native(x, ids, scores)
                self.assertTrue(torch.equal(expected[0].to(x.dtype), actual))

    def test_nonfinite_metadata_and_generation_refused(self):
        torch, h, runtime = self.torch, self.hqq, self.runtime
        shape = (128, 256)
        raw = torch.empty(h.packed_bytes(shape, h.EXPERT), dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            h.PackedLinear(shape, h.EXPERT, raw).quantize(torch.full(shape, float('nan')))
        model = torch.nn.Identity()
        for value in (float('inf'), float('-inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                with runtime.finite_generation(model):
                    model(SimpleNamespace(logits=torch.tensor([[[1., value, 0.]]])))
                    model(SimpleNamespace(logits=torch.ones(1, 1, 3)))
            self.assertFalse(model._forward_hooks)

    def test_packed_storage_matches_original_wrapper(self):
        from vendor.mixtral_offloading.upstream.src.expert_wrapper import MixtralExpertWrapper

        torch, h = self.torch, self.hqq
        packed = h.PackedExpert(256, 64, 'cpu')
        packed.quantize(torch.randn(128, 256)*.01, torch.randn(256, 64)*.01)
        reference = SimpleNamespace()
        for key in ('w1', 'w2', 'w3'):
            layer = getattr(packed, key)
            meta = dict(scale_q=layer.scale_q, zero_q=layer.zero_q,
                        meta_scale=dict(scale=layer.meta_scale_scale, zero=layer.meta_scale_zero),
                        meta_zero=dict(scale=layer.meta_zero_scale, zero=layer.meta_zero_zero))
            setattr(reference, key, SimpleNamespace(W_q=layer.W_q, meta=meta, bias=None))
        original = MixtralExpertWrapper(reference, torch.device('cpu'))
        self.assertTrue(torch.equal(torch.as_tensor(original.storage, dtype=torch.uint8),
                                    torch.as_tensor(packed.storage, dtype=torch.uint8)))

    def test_cache_swaps_preserve_packed_payload_and_hit_order(self):
        torch, h, runtime = self.torch, self.hqq, self.runtime
        def make():
            return h.PackedExpert(256, 64, 'cpu')

        with patch.object(torch.UntypedStorage, 'pin_memory', lambda self, *args: self):
            cache = runtime.ExpertCache(make, main_size=2, offload_size=3, buffer_size=4)
        stage = make()
        for i in range(5):
            stage.storage.fill_(i)
            cache.add_expert((7, i), stage, eviction_group=7, offload=i < 3)
        uids = [(7, i) for i in range(5)]
        for expected in ([3, 4, 0, 1, 2], [1, 2, 0, 3, 4]):
            order = []
            for (_, i), module in cache.load_experts(*uids, unordered=True):
                order.append(i)
                self.assertEqual(module.w1.W_q[0, 0].item(), i)
                self.assertEqual(module.w3.zero_q[0, -1].item(), i)
            self.assertEqual(order, expected)
        self.assertEqual(runtime.counters(cache)['swaps'], 6)

    def tiny(self, family):
        import transformers as hf
        common = dict(hidden_size=256, num_hidden_layers=2, num_experts_per_tok=2,
                      moe_intermediate_size=64, vocab_size=64, num_attention_heads=4,
                      num_key_value_heads=2, bos_token_id=1, pad_token_id=0, eos_token_id=None)
        if family == 'deepseek':
            common['num_key_value_heads'] = 4
            cfg = hf.DeepseekV2Config(n_routed_experts=4, n_shared_experts=1, first_k_dense_replace=1,
                                      intermediate_size=256, kv_lora_rank=64, q_lora_rank=None,
                                      qk_rope_head_dim=64, qk_nope_head_dim=64, v_head_dim=64, **common)
            model = hf.DeepseekV2ForCausalLM(cfg)
        else:
            cfg = hf.Qwen3_5MoeTextConfig(num_experts=4, shared_expert_intermediate_size=64,
                  layer_types=['linear_attention', 'full_attention'], linear_key_head_dim=32,
                  linear_value_head_dim=32, linear_num_key_heads=4, linear_num_value_heads=4,
                  head_dim=64, rope_parameters=dict(rope_type='default', rope_theta=10000.,
                  mrope_section=[1, 1, 2], partial_rotary_factor=.5), **common)
            multimodal = hf.Qwen3_5MoeConfig(text_config=cfg,
                vision_config=dict(depth=1, hidden_size=64, intermediate_size=128,
                                   num_heads=4, out_hidden_size=256, num_position_embeddings=16))
            model = hf.Qwen3_5MoeForConditionalGeneration(multimodal)
        return model.eval().bfloat16()

    def check_worker(self, family, maximum):
        torch, runtime = self.torch, self.runtime
        torch.manual_seed(31)
        model = self.tiny(family)
        text = model.model if family == 'deepseek' else model.model.language_model
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 6, 2, 5]
        rows = [dict(id=i, prompt='tiny', input_ids=[1, 3, 10]) for i in (13, 5)]
        spec = replace(worker.LAYOUTS[family], layers=2, experts=4, hidden=256,
                       intermediate=64, top_k=2, device='cpu')
        results = []
        ctx = SimpleNamespace(family=family, budget_bytes=spec.budget, max_new_tokens=maximum,
                              rows=rows, guard=Mock(), emit=lambda row, output: results.append((row['id'], output)))
        with (patch.dict(worker.LAYOUTS, {family: spec}),
              patch.object(runtime, 'load', return_value=(model, text, tokenizer, {})),
              patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'memory_reserved', return_value=0),
              patch.object(torch.UntypedStorage, 'pin_memory', lambda self, *args: self)):
            metadata = worker.run(ctx)
        json.dumps((metadata, results), allow_nan=False)
        self.assertEqual([row for row, _ in results], [13, 5])
        if family == 'qwen':
            tokenizer.encode.assert_called_with('tiny', add_special_tokens=True, truncation=False)
            self.assertEqual(sum(metadata['attention_int4_projections'].values()), 7)
        else:
            tokenizer.encode.assert_not_called()
            self.assertEqual(sum(metadata['attention_int4_projections'].values()), 8)
        self.assertEqual(metadata['exchange_pairs'], 4)
        self.assertEqual(metadata['vendor_sha256'], worker.HASHES)
        self.assertTrue(metadata['expert_reduction'].startswith('FP16'))
        self.assertEqual(metadata['resident_slots'], metadata['cpu_slots'])
        self.assertGreater(metadata['swaps'], 0)
        self.assertEqual(metadata['swaps'], sum(r['mixtral_counters']['cache_misses'] for _, r in results))
        for _, r in results:
            ids = rows[0]['input_ids'] if family == 'deepseek' else tokenizer.encode.return_value
            self.assertEqual(r['model_input_sha256'], digest(ids))
            self.assertEqual(len(r['generated_ids']), maximum)
            self.assertEqual(r['decode_steps'], maximum - 1)
            self.assertEqual(r['stop_reason'], 'max_new_tokens')
            self.assertEqual(r['decode_ms'] is None, maximum == 1)
            self.assertAlmostEqual(r['prefill_ms'] + (r['decode_ms'] or 0.), r['e2e_ms'])
            self.assertAlmostEqual(r['e2e_ms'] + r['drain_ms'], r['request_ms'])
            self.assertEqual(r['ttft_ns'] + r['token_span_ns'], r['e2e_ns'])
            counts = r['mixtral_counters']
            self.assertEqual(counts['h2d_bytes'], counts['d2h_bytes'])
            self.assertEqual(counts['h2d_bytes'], counts['swaps'] * metadata['expert_bytes'])

    def test_deepseek_generation(self):
        self.check_worker('deepseek', 3)

    def test_qwen_generation(self):
        self.check_worker('qwen', 3)

    def test_no_decode(self):
        self.check_worker('deepseek', 1)
