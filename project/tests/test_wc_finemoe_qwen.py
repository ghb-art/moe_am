"""Numerical CPU checks for FineMoE's real Qwen decoder functions, without CUDA capture."""

from copy import deepcopy
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import aligned_finemoe as fine


def cpu_capture(function, _stream):
    """Run the actual graph body eagerly into stable buffers for CPU comparison."""
    outputs = function()

    def refresh(dst, src):
        if isinstance(dst, tuple):
            for left, right in zip(dst, src, strict=True):
                refresh(left, right)
        else:
            dst.copy_(src)

    return SimpleNamespace(replay=Mock(side_effect=lambda: refresh(outputs, function()))), outputs


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers')
                     and importlib.util.find_spec('triton') and importlib.util.find_spec('fla') and sys.version_info[:2] == (3, 12),
                     'Run in the CPU-only worker image')
class QwenFineMoE(unittest.TestCase):
    def test_recurrent_offline_compile(self):
        """Compile one real decoder specialization without opening a CUDA device."""
        import torch
        import triton
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget
        from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd_kernel

        # DeltaNetKernels repeats 16 query/key heads to match 32 value heads.
        # One token, persistent FP32 state, and no packed inputs or backward pass.
        fn = fused_recurrent_gated_delta_rule_fwd_kernel.fn
        constants = dict(H=32, HV=32, K=128, V=128, BK=128, BV=8, USE_QK_L2NORM_IN_KERNEL=True,
                         IS_BETA_HEADWISE=True, USE_G=True, USE_GK=False, USE_GV=False, USE_INITIAL_STATE=True,
                         STORE_FINAL_STATE=True, STATE_V_FIRST=False, IS_VARLEN=False, USE_GATE_IN_KERNEL=False,
                         HAS_DT_BIAS=False, APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False,
                         gk=None, gv=None, A_log=None, dt_bias=None, cu_seqlens=None)
        inputs = dict(q='*bf16', k='*bf16', v='*bf16', g='*fp32', beta='*bf16', o='*bf16',
                      h0='*fp32', ht='*fp32', scale='fp32', T='i32')
        signature = {name: 'constexpr' if name in constants else inputs[name] for name in fn.arg_names}
        src = ASTSource(fn, signature=signature, constexprs=constants)
        kernel = triton.compile(src, target=GPUTarget('cuda', 89, 32), options=dict(num_warps=1, num_stages=3))
        self.assertTrue(kernel.asm['cubin'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_hybrid_attention_graph_bodies(self):
        fine.bind_author()
        import inspect
        import torch
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        from torch.nn import functional as F
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig, DynamicCache, GenerationConfig
        from finemoe.models import attention_qwen as graphs
        from finemoe.models.sparse_qwen import OffloadedQwenMoeBlock
        from moe_am import wc_finemoe_qwen as qwen, wc_finemoe_hf as hf_worker
        hf_worker.verify_runtime('qwen')

        torch.set_num_threads(1)
        torch.manual_seed(23)
        cfg = Qwen3_5MoeTextConfig(
            vocab_size=128, hidden_size=32, head_dim=8, num_attention_heads=4, num_key_value_heads=2,
            layer_types=['linear_attention', 'full_attention'], num_hidden_layers=2, num_experts=4,
            num_experts_per_tok=2, shared_expert_intermediate_size=16, moe_intermediate_size=16,
            linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
            rope_parameters=dict(partial_rotary_factor=1., rope_type='default', mrope_section=[1, 1, 2],
                                 rope_theta=10000.))
        base = Qwen3_5MoeForCausalLM._from_config(cfg, dtype=torch.bfloat16, attn_implementation='eager',
                                                  experts_implementation='eager').eval()
        source = SimpleNamespace(model=SimpleNamespace(language_model=base.model), lm_head=base.lm_head,
                                 generation_config=base.generation_config)
        model = qwen.text_model(source)
        self.assertIs(model.model, base.model)
        self.assertIs(model.lm_head, base.lm_head)
        self.assertEqual(model.config._attn_implementation, 'sdpa')
        reference = deepcopy(model)
        engine = Mock(device='cpu', contexts={'cpu': SimpleNamespace()}, model=model,
                      _output_router_logits=False, _observe_prediction=False)
        engine.cache.storage = model.lm_head.weight
        engine.options.collect_maps = False
        engine.gpu_predictor.read_route.side_effect = lambda _, ids: (ids[0].tolist(), None)

        def expert(key, inputs, _next=None):
            index, selected = key
            experts = reference.model.layers[index].mlp.experts
            gate, up = F.linear(inputs, experts.gate_up_proj[selected]).chunk(2, -1)
            return F.linear(F.silu(gate) * up, experts.down_proj[selected])

        def routed(order, inputs, weights, *_):
            result = torch.zeros_like(inputs)
            for rank, key in order:
                result.add_(expert(key, inputs) * weights[rank])
            return result, None

        engine.cache.compute.side_effect = expert
        engine.cache.compute_routed.side_effect = routed
        for idx, layer in enumerate(model.model.layers):
            layer.mlp = OffloadedQwenMoeBlock(layer.mlp, idx, engine)
            layer.mlp._graph_input = torch.zeros(1, 32, dtype=torch.bfloat16)
            layer.mlp._graph_shared = None
        qwen.attach_graph_layers(engine)
        model.eval()
        linear, full = model.model.layers
        self.assertIsInstance(linear.linear_attn, graphs.GraphedQwenDeltaNet)
        self.assertIsInstance(full.self_attn, graphs.GraphedQwenSdpaAttention)
        self.assertIs(engine.graph_positions, engine.contexts['cpu'].graph_positions)
        self.assertIs(type(linear.linear_attn), graphs.GraphedQwenDeltaNet)
        kernels = linear.linear_attn.kernels
        self.assertIs(kernels.conv, inspect.unwrap(hf.causal_conv1d_fn))
        self.assertIs(kernels.conv_update, inspect.unwrap(hf.causal_conv1d_update))
        self.assertIs(kernels.chunk, chunk_gated_delta_rule)
        self.assertIs(kernels.recurrent, fused_recurrent_gated_delta_rule)
        # CPU numerical oracle only. No production fallback for missing FLA.
        kernels.chunk = inspect.unwrap(hf.torch_chunk_gated_delta_rule)
        kernels.recurrent = inspect.unwrap(hf.torch_recurrent_gated_delta_rule)
        self.enterContext(patch.object(hf, "torch_chunk_gated_delta_rule", kernels.chunk))
        self.enterContext(patch.object(hf, "torch_recurrent_gated_delta_rule", kernels.recurrent))
        before, after = DynamicCache(config=cfg), DynamicCache(config=cfg)
        with torch.inference_mode(), patch.object(graphs, '_capture', side_effect=cpu_capture):
            for layer, attention in ((linear, linear.linear_attn), (full, full.self_attn)):
                attention.warmup_graphs(None)
                layer.warmup_graphs(None)
            for length in (5, 1, 1, 1):
                ids = torch.randint(0, cfg.vocab_size, (1, length))
                expected = reference(input_ids=ids, past_key_values=before, use_cache=True)
                actual = model(input_ids=ids, past_key_values=after, use_cache=True)
                self.assertTrue(torch.equal(expected.logits, actual.logits))
                for attr in ('conv_states', 'recurrent_states'):
                    self.assertTrue(torch.equal(getattr(before.layers[0], attr)[0], getattr(after.layers[0], attr)[0]))
                for attr in ('keys', 'values'):
                    self.assertTrue(torch.equal(getattr(before.layers[1], attr), getattr(after.layers[1], attr)))
        self.assertEqual(full._prefix_graph.replay.call_count, 3)
        for layer in (linear, full):
            self.assertEqual(layer._suffix_router_graph.replay.call_count, 3)
        self.assertEqual(engine.cache.compute_routed.call_count, 6)
        with torch.inference_mode():
            ids = torch.randint(3, cfg.vocab_size, (1, 16))
            config = GenerationConfig(max_new_tokens=4, min_new_tokens=4, do_sample=False, num_beams=1,
                                      use_cache=True, disable_compile=True, bos_token_id=0,
                                      eos_token_id=2, pad_token_id=1)
            kwargs = dict(attention_mask=torch.ones_like(ids), generation_config=config)
            for count in (1, 4):
                config.min_new_tokens = config.max_new_tokens = count
                expected = reference.generate(ids, **kwargs)
                with hf_worker.hf_request() as request:
                    generated = model.generate(ids, **kwargs)
                self.assertTrue(torch.equal(expected, generated))
                timing = request.finish(generated[0, ids.shape[-1]:].tolist())
                self.assertEqual(timing['tpot_ms'] is None, count == 1)
                self.assertEqual(timing['e2e_ns'], timing['ttft_ns'] + timing['token_span_ns'])
        for layer in (linear, full):
            self.assertEqual(layer._suffix_router_graph.replay.call_count, 6)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
