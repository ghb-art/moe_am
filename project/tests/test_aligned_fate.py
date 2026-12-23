"""No GPU or checkpoint required. Both adapters exercise real CPU causal generation."""

from collections import Counter
from contextlib import nullcontext
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import aligned_fate as worker
from moe_am import aligned_fate_engine as engine
from moe_am import aligned_fate_vendor as vendor
from moe_am.common import digest


class Policy(unittest.TestCase):
    def test_sources_and_native_gate_integration(self):
        for name in vendor.FILES:
            self.assertTrue(vendor.source(name))
        for family in ('qwen', 'deepseek'):
            self.assertIn(' = self.gate(hidden_states)', vendor.route_source(family))

    def test_layout_floors_remainder_and_counts_qwen_bf16_once(self):
        self.assertEqual(engine.widths(7, 8, 40), [8]*4 + [2]*3)
        self.assertEqual(engine.widths(7, 8, 32, True), [8]*4 + [2]*3)
        self.assertEqual(engine.widths(7, 8, 10), [8, 2, 0, 0, 0, 0, 0])
        self.assertEqual(engine.widths(7, 8, 90), [8]*7)
        with self.assertRaises(ValueError):
            engine.widths(7, 8, -1, True)

    def test_prefill_load_budget_and_tie_order(self):
        ids = [4, 9, 4, 9, 4, 1, 4, 9, 2, 2]
        for name, family, flat, order, low in (
            (vendor.DEEPSEEK, 'deepseek', ids, [4, 9, 2, 1], [1, 2]),
            (vendor.QWEN, 'qwen', [3, 0, 4, 1], [3, 0, 4, 1], [1]),
        ):
            pred, result, target = Mock(), Mock(), Mock()
            pred.config = worker.settings(family, worker.GEOMETRY[family][0])
            result.view.return_value.tolist.return_value = flat
            pred.next_gate_cpu.return_value = (result, None)
            pred.predict.return_value = result
            hidden = Mock(shape=(1, 2, 64))
            self.assertEqual(vendor.prefetch(name)(pred, hidden, target), order)
            target.mlp.load_weights.assert_called_once_with(order, int2_experts=low)

    def test_offload_slots_apply_to_target_widths(self):
        for family, layers, experts, available, deep in (
            ('qwen', 40, 256, 6_080, 147), ('deepseek', 26, 64, 896, 29),
        ):
            first_bf16 = family == 'qwen'
            result = engine.widths(layers, experts, available, first_bf16)
            self.assertEqual(result, [experts]*4 + [deep]*(layers-4))
            for slots in (0, 1, 3*experts-1, 4*experts-1, 4*experts, layers*experts):
                widths = vendor.offload_slots(family, layers, experts, slots)
                self.assertEqual(widths, sorted(widths, reverse=True))
                self.assertLessEqual(sum(widths), slots)
                self.assertEqual(sum(widths), slots - max(0, slots-4*experts) % (layers-4))

    def test_warmup_is_bound_and_disjoint(self):
        from moe_am import wc_data

        probe, other = wc_data.load('calibration')[:2]
        options = dict(probe_id=probe['id'], warmup_requests=3, warmup_preserves_arc=True)
        ctx = SimpleNamespace(options=options, rows=[other], family='deepseek')
        tokenizer = Mock()
        tokenizer.encode.return_value = probe['input_ids']
        with patch.object(worker, 'PROMPT', probe['prompt']):
            self.assertEqual(worker.probe_input(ctx, tokenizer), (probe['id'], probe['input_ids']))
            ctx.rows = [dict(other, document_group=probe['document_group'])]
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                worker.probe_input(ctx, tokenizer)
            options['probe_id'] = other['id']
            with self.assertRaisesRegex(ValueError, 'reserved'):
                worker.probe_input(ctx, tokenizer)

    def test_transfer_probe_excludes_roundtrip_and_warmup(self):
        scope = dict(cpu_to_gpu=Mock(return_value=(1, 2, 3)), gpu_to_cpu=Mock(return_value=(1, 2, 3)),
                     load_from_cpu=Mock(), time=Mock())
        scope['time'].perf_counter.side_effect = [0, .001, 1, 1.002, 2, 2.003, 3, 3.004, 4, 4.005]
        vendor.transfer_probe(scope)
        samples = []
        mean = scope['measure_transfer'](SimpleNamespace(device='cpu'), 1, 2, 3, samples)
        self.assertEqual([round(x, 4) for x in samples], [1., 2., 3., 4., 5.])
        self.assertAlmostEqual(mean, 3.)
        self.assertEqual(scope['cpu_to_gpu'].call_count, 3)
        self.assertEqual(scope['gpu_to_cpu'].call_count, 8)
        self.assertEqual(scope['load_from_cpu'].call_count, 15)

    def test_calibration_uses_mean_and_has_no_percentile_cap(self):
        self.assertEqual(worker.calibration([8, 8, 8, 8, 18], [1.]*5, 16)['prefetch_k'], 10)
        self.assertEqual(worker.calibration([24.]*5, [1.]*5, 16)['prefetch_k'], 16)
        self.assertEqual(worker.calibration([.2]*5, [1.]*5, 16)['prefetch_k'], 0)
        with self.assertRaises(ValueError):
            worker.calibration([9.]*5, [0.]*5, 16)

    def test_cross_stream_ownership(self):
        class Base:
            quan_bit = 4
            prefetch_stream = Mock()

            def load_weights(self, **kwargs):
                self.gate, self.up, self.down = (
                    {'W_q': Mock(), 'scale_zero': Mock()} for _ in range(3))

            def dequan_experts(self):
                pass

        torch = Mock()
        expert = engine.ordered_expert(Base, torch, Counter())()
        expert.load_weights()
        ready = expert.ready
        expert.dequan_experts()
        current = torch.cuda.current_stream()
        current.wait_event.assert_called_once_with(ready)
        for part in (expert.gate, expert.up, expert.down):
            for tensor in part.values():
                tensor.record_stream.assert_called_once_with(current)
        self.assertIsNone(expert.ready)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'requires the pinned CPU container')
class NativeAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.torch = torch

    def test_released_gate_width_order_and_real_miss_bits(self):
        torch = self.torch
        for family, missing_bits in (('deepseek', 2), ('qwen', 4)):
            author = vendor.load(family)
            cfg = SimpleNamespace(family=family, num_experts=8, num_experts_per_tok=2,
                                  prefetch_k=5, int2_rate=.5)
            gate = torch.nn.Linear(8, 8, bias=False)
            gate.weight.data.copy_(torch.eye(8))
            mlp = SimpleNamespace(gate=gate, shared_experts=None, shared_expert=None, shared_expert_gate=None)
            experts = [Mock() for _ in range(8)]
            obj = engine.Layer(torch, cfg, 5, mlp, experts, author, Counter())
            obj.populate(0)
            scores = torch.arange(8.).view(1, 1, 8)
            obj.forecast(scores)
            expected = scores.softmax(-1).topk(5, sorted=(family == 'qwen')).indices.flatten().tolist()
            self.assertEqual(obj.prediction, expected)
            for i in expected:
                self.assertEqual(experts[i].load_weights.call_args.kwargs['nbit'], 4)
            obj.load_weights(0)
            self.assertEqual(experts[0].load_weights.call_args.kwargs.get('nbit', 4), missing_bits)

    def tiny(self, family):
        import transformers as hf
        common = dict(hidden_size=64, num_hidden_layers=7, num_experts_per_tok=2,
                      moe_intermediate_size=32, vocab_size=64, num_attention_heads=4,
                      num_key_value_heads=2, bos_token_id=1, pad_token_id=0, eos_token_id=None)
        if family == 'deepseek':
            cfg = hf.DeepseekV2Config(n_routed_experts=8, n_shared_experts=1, first_k_dense_replace=1,
                                     intermediate_size=64, kv_lora_rank=16, q_lora_rank=16,
                                     qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16, **common)
            model = hf.DeepseekV2ForCausalLM(cfg)
        else:
            cfg = hf.Qwen3_5MoeTextConfig(num_experts=8, shared_expert_intermediate_size=32,
                 linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
                 linear_num_value_heads=2, head_dim=16, rope_parameters=dict(rope_type='default',
                     rope_theta=10000., mrope_section=[1, 1, 2], partial_rotary_factor=.5), **common)
            multimodal = hf.Qwen3_5MoeConfig(text_config=cfg,
                vision_config=dict(depth=1, hidden_size=64, intermediate_size=128,
                                   num_heads=4, out_hidden_size=64, num_position_embeddings=16))
            model = hf.Qwen3_5MoeForConditionalGeneration(multimodal)
        return model.eval().bfloat16()

    def check_worker(self, family):
        torch = self.torch
        torch.manual_seed(3)
        model = self.tiny(family)
        text = model.model if family == 'deepseek' else model.model.language_model
        ids = [1, 6, 2, 5]
        tokenizer = Mock(return_value=SimpleNamespace(input_ids=torch.tensor([ids])))
        tokenizer.encode.return_value = ids
        budget = worker.GEOMETRY[family][0]
        settings = worker.settings(family, budget)
        settings.device = 'cpu'
        settings.num_hidden_layers = 7
        settings.num_experts, settings.num_experts_per_tok = 8, 2
        results = []
        rows = [dict(id=i, prompt='tiny', input_ids=ids) for i in range(2)]
        ctx = SimpleNamespace(family=family, budget_bytes=budget, max_new_tokens=3, rows=rows,
                              guard=lambda: None, emit=lambda row, output: results.append((row['id'], output)))
        updates = []
        arc = vendor.load(family).ARC_Cache

        class Recorder(arc):
            def update_list(self, ids):
                updates.append(ids)
                return super().update_list(ids)

        author = vendor.load(family)
        author.ARC_Cache = Recorder
        with (patch.object(worker, 'settings', return_value=settings),
              patch.object(worker, 'load_model', return_value=(model, text, tokenizer)),
              patch.object(vendor, 'load', return_value=author),
              patch.object(torch.Tensor, 'pin_memory', lambda tensor: tensor),
              patch.object(torch.cuda, 'synchronize'),
              patch.object(torch.cuda, 'Stream', return_value=None),
              patch.object(torch.cuda, 'stream', lambda _: nullcontext()),
              patch.object(torch.cuda, 'memory_reserved', return_value=0),
              patch.object(engine, 'widths', return_value=[8]*4 + [3]*(3-settings.offset))):
            meta = worker.run(ctx)
        json.dumps((meta, results), allow_nan=False)
        self.assertEqual([row for row, _ in results], [0, 1])
        self.assertTrue(any(len(ids) > len(set(ids)) for ids in updates))
        for _, result in results:
            self.assertEqual(result['model_input_sha256'], digest(ids))
            self.assertEqual(result['decode_steps'], 2)
            self.assertAlmostEqual(result['prefill_ms'] + result['decode_ms'], result['e2e_ms'])
            self.assertAlmostEqual(result['e2e_ms'] + result['drain_ms'], result['request_ms'])
            self.assertEqual(result['ttft_ns'] + result['token_span_ns'], result['e2e_ns'])
            self.assertGreater(result['fate_counters']['forecast_calls'], 0)
            self.assertGreater(result['fate_counters']['copies_int4'], 0)
        self.assertEqual(len(meta['calibration']['layer_samples_ms']), 5)
        self.assertEqual(len(meta['calibration']['transfer_samples_ms']), 5)
        self.assertEqual(meta['warmup']['requests'], 3)
        self.assertEqual(meta['warmup']['generated_tokens'], [3]*3)
        self.assertTrue(meta['warmup']['preserves_arc'])
        self.assertTrue(meta['warmup']['excluded_from_metrics'])
        self.assertEqual(meta['warmup']['counters']['forecast_calls'],
                         results[0][1]['fate_counters']['forecast_calls'] * 3)

    def test_deepseek_native_worker(self):
        self.check_worker('deepseek')

    def test_qwen_native_worker(self):
        self.check_worker('qwen')
