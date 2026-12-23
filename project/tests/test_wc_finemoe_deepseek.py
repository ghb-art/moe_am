"""Check real DeepSeek router precision and the compiled dispatcher with host buffers."""

import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from moe_am import aligned_finemoe as fine


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers')
                     and importlib.util.find_spec('triton') and sys.version_info[:2] == (3, 12),
                     'Run in the CPU-only worker image')
class DeepSeekFineMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fine.bind_author()

    @unittest.skipUnless(importlib.util.find_spec('fla'), 'Requires the FineMoE 5.17 overlay')
    def test_yarn_and_timing(self):
        import torch
        from transformers import AutoModelForCausalLM, DeepseekV2Config, GenerationConfig
        from moe_am.wc_finemoe_deepseek import verify_attention
        from moe_am.wc_finemoe_hf import hf_request, verify_runtime

        verify_runtime('deepseek')
        cfg = DeepseekV2Config(
            vocab_size=128, hidden_size=64, num_attention_heads=2, num_key_value_heads=2,
            num_hidden_layers=2, n_routed_experts=8, num_experts_per_tok=6, n_shared_experts=2,
            first_k_dense_replace=1, moe_intermediate_size=32, intermediate_size=32,
            q_lora_rank=None, kv_lora_rank=32, qk_nope_head_dim=128, qk_rope_head_dim=64,
            v_head_dim=128, topk_method='greedy', routed_scaling_factor=1., max_position_embeddings=163840,
            rope_parameters=dict(rope_type='yarn', factor=40., beta_fast=32., beta_slow=1.,
                                 mscale=.707, mscale_all_dim=.707, original_max_position_embeddings=4096,
                                 rope_theta=10000.))
        with torch.inference_mode():
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                    experts_implementation='eager').eval()
            verify_attention(model)
            self.assertAlmostEqual(model.model.layers[1].self_attn.scaling, .1147213867929261, places=12)
            x = torch.randint(3, 128, (1, 16))
            config = GenerationConfig(max_new_tokens=4, min_new_tokens=4, do_sample=False,
                                      disable_compile=True, use_cache=True, bos_token_id=0,
                                      eos_token_id=2, pad_token_id=1)
            options = dict(attention_mask=torch.ones_like(x), generation_config=config)
            expected = model.generate(x, **options)
            with hf_request() as req:
                observed = model.generate(x, **options)
            self.assertTrue(torch.equal(expected, observed))
            self.assertGreater(req.finish(observed[0, 16:].tolist())['token_span_ns'], 0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_native_gate_precision(self):
        import torch
        from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Config, DeepseekV2Moe
        from moe_am.aligned_finemoe_runtime import DeepSeekBlock

        torch.manual_seed(42)
        original = DeepseekV2Moe(DeepseekV2Config(
            hidden_size=16, n_routed_experts=8, num_attention_heads=4, num_key_value_heads=4,
            num_experts_per_tok=3, n_shared_experts=2, moe_intermediate_size=4,
            topk_method='greedy', routed_scaling_factor=1.4)).bfloat16().eval()
        engine = Mock(fp32_routing=True, _output_router_logits=False, _observe_prediction=False)
        block = DeepSeekBlock(original, 1, engine)
        with torch.no_grad():
            for parameter in original.parameters():
                parameter.normal_(0, .2)
            hidden = torch.randn(1, 16, dtype=torch.bfloat16)
            _, weights, ids = original.gate(hidden)
            self.assertEqual(weights.dtype, torch.float32)
            self.assertFalse(torch.equal(weights, weights.bfloat16().float()))
            engine.gpu_predictor.read_route.return_value = (ids[0].tolist(), None)
            def expert(key, inputs, next_key=None):
                index = key[1]
                gate, up = torch.nn.functional.linear(
                    inputs, original.experts.gate_up_proj[index]).chunk(2, dim=-1)
                return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up,
                                                  original.experts.down_proj[index])

            def routed(order, inputs, coef, *_):
                out = torch.zeros_like(inputs)
                for rank, key in order:
                    # The released Triton kernel multiplies in FP32, rounds the
                    # product to BF16, then rounds after adding to the accumulator.
                    out.add_((expert(key, inputs).float() * coef[rank]).bfloat16())
                return out, None

            engine.cache.compute_routed.side_effect = routed
            engine.cache.compute.side_effect = expert
            block._graph_shared = None
            for h in (hidden[None], torch.randn(1, 11, 16, dtype=torch.bfloat16)):
                self.assertTrue(torch.equal(block(h), original(h)))
            dispatched = engine.cache.compute_routed.call_args.args[2]
            self.assertEqual(dispatched.dtype, torch.float32)
            self.assertTrue(torch.equal(dispatched, weights[0]))
            self.assertFalse(torch.cuda.is_initialized())

    def test_fp32_accumulation_offline_compile(self):
        import torch
        import triton
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget
        from finemoe.kernels.experts import _accumulate

        # Compile for a fixed target without opening a device. Triton's CPU
        # interpreter truncates BF16, so it cannot validate CUDA rounding.
        src = ASTSource(_accumulate,
                        signature=dict(Output='*bf16', Weight='*fp32', Accumulator='*bf16',
                                       H='constexpr', BLOCK='constexpr'),
                        constexprs=dict(H=2048, BLOCK=256))
        kernel = triton.compile(src, target=GPUTarget('cuda', 89, 32), options={'enable_fp_fusion': False})
        for instruction in ('ld.global.b32', 'mul.rn.f32', 'cvt.rn.bf16.f32'):
            self.assertIn(instruction, kernel.asm['ptx'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_dispatch_host_buffers(self):
        import torch
        from finemoe.runtime import expert_cache
        from moe_am.wc_finemoe_deepseek import cache_module
        from tests.test_finemoe_prompt_staging import FAKE_RUNTIME

        cache = cache_module()
        slot = SimpleNamespace(weights=[torch.empty((8, 16), dtype=torch.bfloat16)])
        self.assertIsNot(cache._cache, expert_cache._cache)
        self.assertEqual(expert_cache.DecodeWorkspace(slot).weight.dtype, torch.bfloat16)
        self.assertEqual(cache.DecodeWorkspace(slot).weight.dtype, torch.float32)
        native = cache._cache
        with TemporaryDirectory() as temp:
            library = Path(temp) / 'cuda.so'
            subprocess.run(['g++', '-x', 'c++', '-shared', '-fPIC', '-', '-o', str(library)],
                           input=FAKE_RUNTIME.encode(), check=True)
            src, dst, x, y, total = (ctypes.c_int(n) for n in (51, 0, 33, 0, 77))
            routing = (ctypes.c_float * 2)(.115634, .217876)
            coeff = (ctypes.c_float * 2)(-37., 3.125)
            ptr = ctypes.addressof
            handle = native.create(str(library), 0, 0, 4, [(0, ptr(src)), (0, ptr(src))],
                                   [ptr(dst)], (src, dst))
            native.configure(handle, [1], ptr(y), ptr(coeff), ptr(total), 4, (y, coeff, total))
            native.dispatch(handle, [(0, 0), (1, 1)], ptr(x), ptr(routing), 4, 1, 0)
            self.assertEqual((dst.value, y.value, total.value), (51, 33, 0))
            self.assertEqual(tuple(coeff), (routing[1], 3.125))
            del handle
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
