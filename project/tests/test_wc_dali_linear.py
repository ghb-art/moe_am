"""CPU checks for DALI's Q8_0 to Marlin Qwen conversion."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and Path('/dali/llama-shared/libllama.so').exists(),
                     'Run in the pinned CPU image with the DALI mount')
class QwenLinear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from moe_am import wc_dali_native as native
        from moe_am import wc_dali_linear as linear
        from moe_am.wc_dali_quant import Codec

        torch.set_num_threads(1)
        with patch.object(sys, 'path', [str(native.build.ROOT), *sys.path]), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)):
            cls.native = native.native_modules()
        cls.linear, cls.codec = linear, Codec()

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_projection_chunk_equivalence(self):
        from safetensors import safe_open
        from moe_am.qwen36_spec import MODEL_PATH

        key = 'model.language_model.layers.3.self_attn.q_proj.weight'
        index_path = MODEL_PATH / 'model.safetensors.index.json'
        if not index_path.is_file():
            self.skipTest('Mount the frozen Qwen checkpoint for this test')
        filename = json.loads(index_path.read_text())['weight_map'][key]
        with safe_open(str(MODEL_PATH / filename), framework='pt', device='cpu') as handle:
            weight = handle.get_tensor(key)
        self.assertEqual(weight.shape, (8192, 2048))
        guard = Mock()
        layer = self.linear.MarlinLinear(weight, self.codec, self.native, guard)
        self.assertGreaterEqual(guard.call_count, 6)
        # Quantize the same checkpoint projection in one pass with the author's code.
        raw = self.codec.encode(weight, 'q8_0')
        reference = self.codec.decode(raw, 'q8_0').view_as(weight).to(weight)
        full = self.native.marlin.marlin_quantize(reference.T.contiguous(), 8, 64, act_order=False)
        self.assertTrue(torch.equal(layer.weight, full[0]))
        self.assertTrue(torch.equal(layer.marlin_s, full[1]))
        self.assertEqual(layer.marlin_s.dtype, torch.bfloat16)
        self.assertTrue(layer.weight.is_contiguous() and layer.marlin_s.is_contiguous())
        self.assertEqual(layer.weight.nbytes + layer.marlin_s.nbytes, weight.numel() * 33 // 32)
        self.assertEqual(set(layer.state_dict()), {'weight', 'marlin_s'})

    def test_hybrid_qwen_scope_and_hf_forward(self):
        from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

        text = dict(vocab_size=256, hidden_size=128, head_dim=64, num_attention_heads=2, num_key_value_heads=1,
                    layer_types=(['linear_attention'] * 3 + ['full_attention']) * 10, num_hidden_layers=40,
                    num_experts=4, num_experts_per_tok=2, shared_expert_intermediate_size=16, moe_intermediate_size=16,
                    linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                    tie_word_embeddings=False, rope_parameters=dict(partial_rotary_factor=1., rope_type='default',
                                                                   mrope_section=[11, 11, 10], rope_theta=10000.))
        cfg = Qwen3_5MoeConfig(text_config=text, vision_config=dict(depth=1, hidden_size=32, num_heads=2,
                                intermediate_size=32, out_hidden_size=128), tie_word_embeddings=False)
        model = Qwen3_5MoeForConditionalGeneration._from_config(
            cfg, dtype=torch.bfloat16, attn_implementation='eager', experts_implementation='eager').eval()
        layers = model.model.language_model.layers
        untouched = [layer.linear_attn.in_proj_qkv for layer in layers if layer.block_type == 'linear_attention']
        gates = [layer.mlp.gate for layer in layers]
        embedding = model.get_input_embeddings()
        calls = []

        def gemm(x, weight, scales, idx, permutation, scratch, bits, m, n, k, full):
            # Check the native extension ABI without requesting a CUDA context.
            self.assertTrue(x.is_contiguous())
            self.assertEqual((x.shape, x.dtype), ((m, k), torch.bfloat16))
            self.assertEqual((weight.shape, scales.shape), ((k // 16, n * 4), (k // 64, n)))
            self.assertEqual((idx.numel(), permutation.numel(), bits, full), (0, 0, 8, True))
            self.assertEqual(scratch.numel(), n // 64 * 16)
            calls.append((m, n, k))
            return x.new_zeros((m, n))

        native = SimpleNamespace(marlin=self.native.marlin, ops=SimpleNamespace(gptq_marlin_gemm=gemm))
        report = self.linear.pack_qwen(model, self.codec, native, Mock())
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual((report['linears'], report['attention_projections'], report['lm_head']), (41, 40, 1))
        self.assertEqual((report['bits'], report['group_size'], report['native_deltanet_layers']), (8, 64, 30))
        self.assertEqual(untouched, [layer.linear_attn.in_proj_qkv for layer in layers
                                    if layer.block_type == 'linear_attention'])
        self.assertEqual(gates, [layer.mlp.gate for layer in layers])
        self.assertIs(model.get_input_embeddings(), embedding)
        self.assertEqual(sum(isinstance(m, self.linear.MarlinLinear) for m in model.modules()), 41)
        with torch.inference_mode():
            ids = torch.tensor([[3, 4, 5]])
            result = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=2, min_new_tokens=2, pad_token_id=1, eos_token_id=2)
            self.assertEqual(result.shape, (1, 5))
            self.assertEqual(len(calls), 82)
            self.assertIn((3, 256, 128), calls)
            self.assertIn((1, 256, 128), calls)
            self.assertEqual(model.lm_head(torch.zeros(2, 3, 128)).dtype, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, 'unpacked'):
            self.linear.pack_qwen(model, self.codec, native, Mock())

    def test_unsupported_weights_fail_before_packing(self):
        for source in (torch.zeros(128, 128), torch.zeros(63, 128, dtype=torch.bfloat16),
                       torch.zeros(64, 64, dtype=torch.bfloat16),
                       torch.nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)):
            with self.assertRaises(ValueError):
                self.linear.MarlinLinear(source, self.codec, self.native, Mock())


if __name__ == '__main__':
    unittest.main()
