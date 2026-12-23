"""WildChat token-delivery timing checks. No GPU or checkpoint is required."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

from moe_am import wc_timing
from moe_am import token_endpoint_timing as endpoint


class Timing(unittest.TestCase):
    def test_endpoints_and_final_drain_are_distinct(self):
        observed = wc_timing.timing(100, 2_000_100, 11_000_100, 13_000_100, 4)
        self.assertEqual(observed, dict(ttft_ns=2_000_000, token_span_ns=9_000_000, e2e_ns=11_000_000,
                                      ttft_ms=2., tpot_ms=3., e2e_ms=11., drain_ms=2., request_ms=13.,
                                      prefill_ms=2., decode_ms=9.))

    def test_prefill_only(self):
        stats = wc_timing.timing(1, 10, 10, 13, 1)
        self.assertEqual(stats['ttft_ms'], stats['e2e_ms'])
        self.assertIsNone(stats['tpot_ms'])
        self.assertIsNone(stats['decode_ms'])
        self.assertEqual(stats['token_span_ns'], 0)

    def test_invalid_order_or_output_count(self):
        for args in ((0, 0, 2, 3, 2), (1, 2, 3, 2, 2), (1, 3, 2, 4, 2), (1, 2, 2, 2, 2),
                     (1, 2, 3, 4, 1), (1, 2, 2, 4, 0), (1, 2, None, 4, 2), (1, 2, 2, 4, True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                wc_timing.timing(*args)


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'requires the fixed CPU worker image')
class HFClock(unittest.TestCase):
    def test_observed_tokens_are_checked_and_sampler_restored(self):
        from transformers.generation.utils import GenerationMixin

        original = GenerationMixin._sample
        with (patch.object(endpoint, 'perf_counter_ns', side_effect=[10, 31, 71]),
              patch.object(wc_timing, 'perf_counter_ns', return_value=75)):
            with wc_timing.hf_request() as request:
                self.assertIsNot(original, GenerationMixin._sample)
                endpoint.native_token(30)
                endpoint.native_token(3)
        self.assertIs(original, GenerationMixin._sample)
        self.assertEqual(request.finish([30, 9, 3]), wc_timing.timing(10, 31, 71, 75, 3))
        with self.assertRaises(ValueError):
            request.finish([30, 9, 2])
        with self.assertRaises(ValueError):
            request.finish([31, 9, 3])

    def test_empty_or_interrupted_request_is_never_reused(self):
        from transformers.generation.utils import GenerationMixin

        original = GenerationMixin._sample
        with self.assertRaisesRegex(RuntimeError, 'aborted'):
            with wc_timing.hf_request():
                endpoint.native_token(1)
                raise RuntimeError('aborted')
        with wc_timing.hf_request() as request:
            pass
        with self.assertRaises(ValueError):
            request.finish([1])
        self.assertIs(original, GenerationMixin._sample)

    def test_real_greedy_generation_keeps_only_endpoints(self):
        import torch
        from transformers import DeepseekV2Config, DeepseekV2ForCausalLM

        torch.set_num_threads(1)
        cfg = DeepseekV2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                               num_key_value_heads=2, n_routed_experts=4, num_experts_per_tok=2,
                               first_k_dense_replace=1, intermediate_size=32, vocab_size=64,
                               q_lora_rank=None, kv_lora_rank=8, qk_rope_head_dim=8,
                               qk_nope_head_dim=8, v_head_dim=16, eos_token_id=None, pad_token_id=0)
        model = DeepseekV2ForCausalLM(cfg).eval()
        ids = torch.tensor([[1, 3, 4]])
        for count in (1, 4):
            kwargs = dict(max_new_tokens=count, do_sample=False, disable_compile=True)
            reference = model.generate(input_ids=ids, **kwargs)[0, 3:].tolist()
            points = [10, 30] if count == 1 else [10, 30, 90]
            with (patch.object(endpoint, 'perf_counter_ns', side_effect=points) as stamps,
                  patch.object(wc_timing, 'perf_counter_ns', return_value=105)):
                with wc_timing.hf_request() as request:
                    output = model.generate(input_ids=ids, **kwargs)[0, 3:].tolist()
            self.assertEqual(reference, output)
            self.assertEqual(len(output), count)
            self.assertEqual(stamps.call_count, len(points))
            self.assertEqual(request.finish(output), wc_timing.timing(10, 30, points[-1], 105, count))
        self.assertFalse(torch.cuda.is_initialized())
