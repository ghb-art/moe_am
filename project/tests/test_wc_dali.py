"""DALI WildChat-only data and production call-site checks."""

from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import wc_dali as wc

try:
    import torch
except ImportError:
    torch = None


class DaliBinding(unittest.TestCase):
    def test_native_call_sites(self):
        for family in ('deepseek', 'qwen'):
            callback = Mock()
            factory = wc._factory(family, callback)
            self.assertIs(factory.__globals__['wildchat'], callback)
            names = factory.__code__.co_names
            self.assertIn('wildchat', names)
            self.assertIn('fit', names)
            self.assertIs(factory.__globals__['fit'], wc.calibrate)
            self.assertNotIn('qwen_delta', names)
            self.assertNotIn('load_existing_calibration', names)
            self.assertEqual(wc.environment(family)['FLASHINFER_WORKSPACE_BASE'], '/tmp/aligned-dali-flashinfer')
            if family == 'qwen':
                self.assertIs(factory.__globals__['qwen_banks'], wc._banks)
                self.assertIn('pinned_use_cuda_host_register:True', wc.environment(family)['PYTORCH_ALLOC_CONF'])

    def test_both_generated_factories_have_no_missing_global_references(self):
        # Ruff cannot see code compiled by the adapter at runtime.
        import builtins
        import dis
        from types import CodeType

        def references(code):
            for instruction in dis.get_instructions(code):
                if instruction.opname in ('LOAD_GLOBAL', 'LOAD_NAME'):
                    yield instruction.argval
            for item in code.co_consts:
                if isinstance(item, CodeType):
                    yield from references(item)

        for family in ('deepseek', 'qwen'):
            fn = wc._factory(family, Mock())
            missing = set(references(fn.__code__)) - set(fn.__globals__) - set(vars(builtins))
            self.assertEqual(missing, set(), family)

    def test_run_binds_current_source(self):
        context = SimpleNamespace(family='qwen', guard=Mock(), budget_bytes=0)
        with patch.object(wc, 'checked', return_value=[]), \
                patch.object(wc.dali, 'verify', return_value={'gpu_sample_bytes':1}):
            with self.assertRaisesRegex(ValueError, 'budget'):
                wc.run(context)


@unittest.skipUnless(torch is not None, 'Pinned CPU image required')
class DaliCalibration(unittest.TestCase):
    def test_deepseek_calibration_no_kv_and_generation_restored(self):
        from moe_am.wc_dali_calibration import prefill_only
        nn = torch.nn

        class Attention(nn.Module):
            q_lora_rank = None
            num_heads, q_head_dim, v_head_dim = 2, 4, 2
            kv_lora_rank, qk_rope_head_dim, qk_nope_head_dim = 2, 2, 2
            softmax_scale = 0.5
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(4, 8)
                self.kv_a_proj_with_mqa = nn.Linear(4, 4)
                self.kv_a_layernorm = nn.Identity()
                self.kv_b_proj = nn.Linear(2, 8)
                self.o_proj = nn.Identity()
                self.rotary_emb = lambda *a: (None, None)

            def forward(self, x, past_key_value=None, **kwargs):
                return past_key_value.max_pages

        module = SimpleNamespace(torch=torch, KDeepseekV2Attention=Attention, F=nn.functional,
                                 apply_rotary_pos_emb=lambda q,k,*a,**kw:(q,k))
        model = Attention().eval()
        original = Attention.forward
        x = torch.randn(16, 64, 4)
        with torch.no_grad(), prefill_only(module):
            y, weights, cache = model(x, use_cache=False)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertIsNone(weights)
            self.assertIsNone(cache)
            later = x.clone()
            later[:, 32:] = 0
            self.assertTrue(torch.equal(y[:, :32], model(later, use_cache=False)[0][:, :32]))
        self.assertIs(Attention.forward, original)
        self.assertEqual(model(x, past_key_value=SimpleNamespace(max_pages=9)), 9)

    def test_public_calibration_uses_quantized_body_and_resets_state(self):
        from moe_am.wc_dali_calibration import calibrate
        ns = SimpleNamespace
        class Block(torch.nn.Module):
            gate = True
            def forward(self, x):
                return x + 1

        class Decoder:
            def __init__(self, offset):
                self.layers = [ns(mlp=Block()) for _ in range(3+offset)]
                self.embed_tokens = torch.nn.Embedding(5, 4)
                self.embed_tokens.weight.data.fill_(1.)
                self.batches = []

            def __call__(self, inputs_embeds, position_ids, use_cache, **kwargs):
                self.batches.append(tuple(inputs_embeds.shape))
                for layer in self.layers:
                    inputs_embeds = layer.mlp(inputs_embeds)

        for offset in (1, 0):
            cfg = ns(num_hidden_layers=3+offset, hidden_size=4, first_k_dense_replace=offset,
                     architectures=['DeepseekV2ForCausalLM' if offset else 'Qwen3_5MoeForCausalLM'])
            body = Decoder(offset)
            model = ns(model=body,config=cfg) if offset else ns(
                     model=ns(language_model=body),config=ns(get_text_config=lambda:cfg))
            rt = ns(config=ns(use_prefetch=True,enable_cache_update=True))
            api = ns(rt=rt, prefetch=ns(device='cpu',use_prefetch=True),cache=ns(enable_update=True))
            pipeline = ns(model=model,offset=offset,api=api,request=lambda index:nullcontext(),
                          operators=[None]*3,layer=0,profile={})
            def tokenize(rows, **kwargs):
                self.assertFalse(api.prefetch.use_prefetch or api.cache.enable_update)
                self.assertFalse(rt.config.use_prefetch or rt.config.enable_cache_update)
                self.assertEqual(kwargs['max_length'],64)
                return {'input_ids':torch.ones(len(rows),64,dtype=torch.long)}
            tokenize.pad_token = None
            tokenize.eos_token = 'end'
            rows = [dict(prompt=str(i)) for i in range(50)]
            self.assertEqual(calibrate(ns(guard=Mock()),tokenize,pipeline,rows,cpu_test=True),3200)
            self.assertEqual(body.batches,[(16,64,4)]*3+[(2,64,4),(16,64,4)])
            self.assertIsNone(tokenize.pad_token)
            self.assertTrue(api.prefetch.use_prefetch and api.cache.enable_update)
            self.assertTrue(rt.config.use_prefetch and rt.config.enable_cache_update)
            self.assertTrue(all(not layer.mlp._forward_pre_hooks for layer in body.layers))
            self.assertTrue(torch.equal(torch.stack(api.prefetch.res_vec_list),
                                        torch.ones(2,4,dtype=torch.bfloat16)))

    def test_residual_training_excludes_measured_prompts(self):
        from moe_am import wc_data, wc_run
        cfg = wc_run.options('qwen','dali')
        self.assertNotIn('asset_dir', cfg)
        ctx = SimpleNamespace(rows=wc_data.load('d3'),options=cfg)
        self.assertEqual(len(wc.checked(ctx)),50)
        ctx.rows = wc_data.load('calibration')
        with self.assertRaises(ValueError):
            wc.checked(ctx)

    def test_qwen_lazy_slices_and_release(self):
        from moe_am.wc_dali_quant import qwen_layers
        x = torch.randn(4, 16, 32, dtype=torch.bfloat16)
        d = torch.randn(4, 32, 8, dtype=torch.bfloat16)
        block = SimpleNamespace(experts=SimpleNamespace(gate_up_proj=x, down_proj=d))
        modules = {0:(None, None, block, None)}
        self.assertEqual(wc._banks(torch, {}, None, Mock()), ())
        self.assertIs(wc._banks(torch, modules, None, Mock())[0].block, block)
        source = qwen_layers(modules)
        layer, read = next(source)
        self.assertEqual(layer, 0)
        gate, up, down = read(3)
        self.assertEqual(gate.data_ptr(), x[3].data_ptr())
        self.assertEqual(up.data_ptr(), x[3, 8].data_ptr())
        self.assertEqual(down.data_ptr(), d[3].data_ptr())
        self.assertEqual(list(source), [])
        self.assertFalse(hasattr(block, 'experts'))


class Precision(unittest.TestCase):
    def test_both_layouts_and_cap(self):
        from moe_am import wc_dali_quant as q
        from moe_am import wc_dali_native as n
        for family, size, target in [('deepseek', 4595712, 32), ('qwen', 3244032, 128)]:
            layers = q.GEOMETRY[family][0]
            self.assertEqual(q.expert_bytes(family), size)
            self.assertEqual(q.slots(family, 90_000_000_000), target)
            self.assertEqual(q.slots(family, 11 * layers * size - 1), 10)
            with self.assertRaises(MemoryError):
                q.slots(family, layers * size - 1)
            self.assertEqual(wc.environment(family)['PYTHONPATH'].split(':')[0], str(n.build.ROOT))
        self.assertEqual(q.kinds('deepseek', 1), ('q4_K', 'q4_K', 'q8_0'))
        self.assertEqual(q.kinds('deepseek', 3)[-1], 'q5_0')
        self.assertEqual(q.kinds('qwen', 39), ('q8_0',)*3)
        with self.assertRaises(ValueError):
            q.kinds('deepseek', 0)
        fake = Mock()
        fake.cuda.mem_get_info.return_value = (40_000_000_000, 46_000_000_000)
        fake.cuda.memory_reserved.return_value = 6_000_000_000
        guard = Mock(latest={'used_bytes': 9_000_000_000})
        plan = n.cache_plan(fake, guard, 'qwen', 24_000_000_000, 22_000_000_000)
        self.assertLess(plan['slots'], 128)
        self.assertLessEqual(plan['slots']*40*3244032 + (1536<<20), 15_000_000_000)


@unittest.skipUnless(torch is not None and Path('/dali/llama-shared/libllama.so').exists(),
                     'Requires the pinned offline DALI image and model mount')
class DaliNative(unittest.TestCase):
    def test_compiled_assign_and_native_bindings(self):
        from moe_am import wc_dali_native as n
        import sys
        with patch.object(sys, 'path', [str(n.build.ROOT), *sys.path]), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)):
            modules = n.native_modules()
            api = n.bindings(torch, native=modules)
        self.assertIs(api.expert.forward.__globals__['KTransformersOps'], modules.ops)
        self.assertIs(api.solver.assign.__globals__['greedy_cuda'], modules.greedy)
        self.assertTrue(hasattr(api.pool, 'load_host_marlin_weights'))
        work = torch.arange(10, dtype=torch.float32)
        result = modules.greedy.greedy_assign_dali_cpu(torch.tensor([4,0,2], dtype=torch.int32),
                torch.tensor([1,0,0], dtype=torch.uint8), work, work, 1., 20)
        self.assertEqual(tuple(result[:3]), ([0], [], [2]))

    def test_deepseek_backbone(self):
        from moe_am import wc_dali_quant as q
        from moe_am.wc_run import OLD
        from ktransformers.util.custom_gguf import GGUFLoader
        loader = GGUFLoader('/dali/model')
        self.assertIsNone(q.backbone_kind('blk.2.ffn_gate_inp.weight', (64,2048)))
        self.assertEqual(q.backbone_kind('blk.0.ffn_down.weight', (2048,10944)), 'q8_0')
        self.assertEqual(q.backbone_kind('output.weight', (102400,2048)), 'q6_K')
        self.assertEqual(q.backbone_kind('blk.1.ffn_down_shexp.weight', (2048,2816)), 'q6_K')
        self.assertEqual(q.backbone_kind('blk.3.ffn_down_shexp.weight', (2048,2816)), 'q4_K')
        read, seen = q.deepseek_backbone(OLD.MODELS['deepseek'][1], q.Codec(), Mock())
        for name in ('blk.1.ffn_down_shexp.weight', 'blk.3.attn_q.weight', 'blk.1.ffn_gate_inp.weight'):
            matrix = read(loader, name, target_dtype=torch.bfloat16)
            self.assertGreater(float(matrix.float().norm()), 0)
            self.assertEqual(matrix.dtype, torch.bfloat16)
        self.assertEqual(set(seen.values()), {'q6_K', 'q4_K', 'unquantized'})

    def test_cpuinfer_real_projections(self):
        import cpuinfer_ext
        from contextlib import ExitStack
        from moe_am.wc_dali_probe import real_layer
        from moe_am import wc_dali_quant as q
        codec = q.Codec()
        cpu = cpuinfer_ext.CPUInfer(3)
        rng = torch.Generator().manual_seed(3)
        for family, layer in [('deepseek', 1), ('deepseek', 3), ('qwen', 0)]:
            with ExitStack() as stack:
                values = real_layer(family, layer, stack)(0)
                kinds = q.kinds(family, layer)
                raw = [codec.encode(w, t) for w,t in zip(values, kinds)]
                decoded = [codec.decode(r,t).view(w.shape) for r,t,w in zip(raw,kinds,values)]
                for w, d, t in zip(values, decoded, kinds):
                    limit = {'q8_0':0.015, 'q4_K':0.12, 'q5_0':0.08}[t]
                    self.assertLess(float((d-w).norm()/w.float().norm()), limit)
                one = SimpleNamespace(data=raw, kinds=kinds)
                core = q.LayerWeights.cpu(one, cpuinfer_ext.moe, 1, values[0].size(0))
                for length in (1, 16):
                    x = torch.randn(length, 2048, generator=rng, dtype=torch.bfloat16)
                    ids = torch.zeros(length, 1, dtype=torch.long)
                    probs = torch.ones(length, 1, dtype=torch.float32)
                    y = torch.zeros_like(x)
                    cpu.submit(core.forward(length, 1, ids.data_ptr(), probs.data_ptr(), x.data_ptr(), y.data_ptr()))
                    cpu.sync()
                    g,u,d = decoded
                    ref = (torch.nn.functional.silu(x.float()@g.T)*(x.float()@u.T))@d.T
                    self.assertLess(float((ref-y).norm()/ref.norm()), 0.035)
