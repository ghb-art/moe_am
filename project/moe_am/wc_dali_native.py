"""DALI public fused CPU/GPU runtime for the WildChat v2 cohort."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import wc_dali_build as build
from . import wc_dali_quant as quant
from .aligned_dali_runtime import Pipeline, configure_policy
from .aligned_dali_source import bindings
from .common import sha_file


MARLIN_HASHES = {
    'marlin_utils.py': '0ffd6552b9775430472cabbcd3b29f6f9289850c7e32b2c3fd6290a18d89abc6',
    'quant_utils.py': '63395243d617cf33d2c6a7a70679095e52227efc54d9b81af943fbf9d258259f',
    'marlin_perms.py': 'daa010f45d0d7a1f4511b1bfcf0dd2a9a1e894d38aebb680d6100afe9c417176',
    'marlin_24_perms.py': 'a9d8e716bab4a660467d85a0d6511ea51cab4d32cc5587ae5e2bc5362d58f9ba',
    'format_24.py': '6262d1c4ddbeb213c8552575f13a3847a970db814be0a5657396f9d02e7a3bdc',
}


def native_modules():
    import KTransformersOps as ops
    import greedy_cuda as greedy
    from ktransformers.ktransformers_ext.operators.custom_marlin.quantize.utils import marlin_utils as marlin

    manifest = build.verify()
    root = Path(marlin.__file__).resolve().parent
    if any(sha_file(root/name) != expected for name, expected in MARLIN_HASHES.items()):
        raise ValueError('DALI Marlin packing utilities differ from the pinned commit')
    for mod in (ops, greedy):
        path = Path(mod.__file__).resolve()
        if path.parent != build.ROOT or sha_file(path) != manifest['binaries'][mod.__name__]:
            raise RuntimeError(f'Unexpected DALI extension {path}')
    if not (hasattr(greedy, 'greedy_assign_dali_cpu') and hasattr(ops, 'marlin_moe_cached_forward')
            and hasattr(ops, 'marlin_moe_single_forward')):
        raise RuntimeError('Missing public DALI scheduler or fused kernel')
    return SimpleNamespace(ops=ops, greedy=greedy, marlin=marlin)


class _RoutedBank:
    """An identity for the loader's MoE hook. Only PublicPipeline owns weights."""
    device = 'cuda'

    def __init__(self, key, loader, config, count, **kwargs):
        if count != 64:
            raise ValueError('Unexpected DeepSeek expert geometry')
        self.key, self.config = key, config

    def load(self, *args, **kwargs):
        pass

    def unload(self):
        pass

    def forward(self, *args, **kwargs):
        raise RuntimeError('Unexpected fallback to legacy DeepSeek experts')


def load_backbone(author, cfg, chat, guard):
    from collections import Counter
    from ktransformers.util.custom_gguf import GGUFLoader
    from ktransformers.operators.experts import EXPERTS_MAP

    # Avoid allocating a second, stale set of routed weights in the v4 GGUF adapter.
    read, seen = quant.deepseek_backbone(Path(cfg['model_path']), quant.Codec(), guard)
    with patch.dict(EXPERTS_MAP, KExpertsCPUGPU=_RoutedBank), patch.object(GGUFLoader, 'load_gguf_tensor', read):
        model, tokenizer = author.load_model(cfg, chat)
    if not all(isinstance(layer.mlp.experts.generate_experts, _RoutedBank)
               for layer in model.model.layers[1:]):
        raise RuntimeError('DeepSeek routed bank injection failed')
    if len(seen) != 299:
        raise RuntimeError(f'Expected 299 DeepSeek backbone tensors, loaded {len(seen)}')
    model.dali_backbone = dict(Counter(seen.values()))
    return model, tokenizer


def operator(api, layer, family, weights, cpu):
    import cpuinfer_ext
    import numpy as np
    import torch

    _, n, inter, top_k, bits = quant.GEOMETRY[family]
    cfg = SimpleNamespace(hidden_size=2048, num_experts_per_tok=top_k,
                          moe_intermediate_size=inter, hidden_act='silu')
    pool = api.pool(layer, weights.key, weights, cfg, n, num_bits=bits, group_size=64, device='cuda')
    pool.scale_dtype = torch.bfloat16
    pool.load_host_marlin_weights(*weights.data)
    if pool.layout.total_bytes != quant.expert_bytes(family) or pool.gu_pad or pool.dn_pad:
        raise RuntimeError('Unexpected public Marlin packing geometry')
    if family == 'qwen' and not pool._host_registered_ptr:
        raise MemoryError('Qwen requires exact-size registered host slabs')
    op = api.expert()
    op.config, op.pool, op.layer_id, op.expert_num = cfg, pool, layer, n
    op.cpu_infer, op.moe = cpu, weights.cpu(cpuinfer_ext.moe, top_k, inter)
    op.device, op.out_device, op.act_dtype = 'cuda', 'cuda', torch.bfloat16
    op._is_silu, op._has_cpp_moe_batch, op.num_bits = True, True, bits
    op._cpu_mask_np = np.zeros(n, dtype=np.bool_)
    op._cpu_lut_host = torch.zeros(n, dtype=torch.bool, device='cpu', pin_memory=True)
    return op


def cache_plan(torch, guard, family, budget, allocator):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    guard()
    free, total = torch.cuda.mem_get_info()
    used = max(total - free, guard.latest['used_bytes'])
    reserved = torch.cuda.memory_reserved()
    # Leave transient space for attention, logits, the KV cache and allocator rounding.
    available = min(free, budget - used, allocator - reserved) - (1536 << 20)
    return dict(slots=quant.slots(family, available), available=available,
                reserved=reserved, whole_card_used=used, target=quant.GEOMETRY[family][1]//2)


class PublicPipeline(Pipeline):
    def __init__(self, model, banks, gates, residual, experts, top_k, unused_v4_slots, offset, guard,
                 *, family, model_path, budget, allocator):
        import torch
        import cpuinfer_ext

        layers, n, inter, k, bits = quant.GEOMETRY[family]
        if (len(banks), len(gates), experts, top_k, offset) != (layers, layers, n, k, int(family == 'deepseek')):
            raise ValueError('DALI model geometry changed')
        self.model, self.banks, self.offset, self.top_k = model, banks, offset, top_k
        native = native_modules()
        self.api = bindings(torch, native=native)
        codec = quant.Codec()
        cpu = cpuinfer_ext.CPUInfer(3)
        if offset:
            backbone = model.dali_backbone
            source = quant.deepseek_layers(model_path)
        else:
            from .wc_dali_linear import pack_qwen
            backbone = pack_qwen(model, codec, native, guard)
            source = quant.qwen_layers({i: (None, None, bank.block, None) for i, bank in enumerate(banks)})
        self.operators = []
        for index, (physical, read) in enumerate(source):
            if physical != index + offset:
                raise ValueError('DALI expert checkpoint layer order mismatch')
            weights = quant.LayerWeights(codec, family, physical, read, guard)
            self.operators.append(operator(self.api, index, family, weights, cpu))
            guard()
        if len(self.operators) != layers:
            raise ValueError('Missing DALI expert layers')
        self.profile = self.api.warm_up(self.operators[0], model_tag=f'{family}-marlin{bits}', save=False)
        plan = cache_plan(torch, guard, family, budget, allocator)
        configure_policy(self.api, gates, residual, n, k, plan['slots'])
        self.profile.update(backbone=backbone, trans_ms=self.api.solver.trans_time, expert_bytes=quant.expert_bytes(family),
                            cache_plan=plan, ggml_types=[list(op.pool.gguf_loader.kinds) for op in self.operators])
        guard()

    def request(self, index):
        # Same independent initialization as CacheTool.init_cache() on each request.
        return super().request(0)
