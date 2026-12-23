"""GPU worker for Fate on the frozen DeepSeek-V2-Lite and Qwen3.6 checkpoints."""

from math import isfinite
from statistics import fmean
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

from . import aligned_fate_engine as engine, aligned_fate_vendor as vendor
from .common import digest


# Endpoint budgets and allocator headroom are shared with the previous two-model run.
GEOMETRY = {
    'deepseek': (13_000_000_000, 27, 1, 64, 6, .5),
    'qwen': (24_000_000_000, 40, 0, 256, 8, .3),
}
RESERVE_BYTES = 3_500_000_000
PROMPT = 'Hey, are you conscious? Can you talk to me?'


def mounts():
    return [(str(vendor.UPSTREAM), str(vendor.UPSTREAM))]


def environment(family=None):
    return {'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}


def settings(family, budget_bytes):
    cap, layers, offset, experts, top_k, int2_rate = GEOMETRY[family]
    if budget_bytes != cap:
        raise ValueError('Unexpected Fate GPU budget')
    return SimpleNamespace(family=family, device='cuda:0', hidden_act='silu',
                           allocator_bytes=cap-2_000_000_000, num_hidden_layers=layers, offset=offset,
                           num_experts=experts, num_experts_per_tok=top_k, int2_rate=int2_rate,
                           quan_map=[4] * layers)


def load_model(ctx, cfg):
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory < cfg.allocator_bytes:
        raise RuntimeError('Fate requires one guarded GPU with sufficient allocator space')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    if cfg.family == 'qwen':
        from .qwen36_grouped_runtime import load_model as load_qwen
        model, _, tokenizer, _ = load_qwen(ctx.model_path, ctx.guard)
        return model, model.model.language_model, tokenizer

    from transformers import AutoTokenizer
    from .native_author_workload import load_deepseek, setup_gpu
    setup_gpu(vars(cfg))
    model = load_deepseek(ctx.model_path)
    tokenizer = AutoTokenizer.from_pretrained(ctx.model_path, trust_remote_code=False, local_files_only=True)
    return model, model.model, tokenizer


def resident_ms(torch, model, text, block, probe_ids, cfg, guard):
    """Time one resident decoder layer using the released 10+5 by 32-step protocol."""
    from transformers.cache_utils import DynamicCache

    def forward(input_ids, position_ids, past_key_values, **kwargs):
        hidden = text.embed_tokens(input_ids)
        pos = position_ids if cfg.family == 'deepseek' else position_ids.unsqueeze(0).expand(3, 1, -1)
        rotary = text.rotary_emb(hidden, pos)
        begin = perf_counter()
        hidden = block(hidden, position_embeddings=rotary, position_ids=position_ids,
                       past_key_values=past_key_values, attention_mask=None)
        elapsed = perf_counter() - begin
        # Only the whole decoder duration enters prefetch_k. There are no sublayer measures.
        return model.lm_head(text.norm(hidden)), past_key_values, 0., 0., elapsed

    probe = SimpleNamespace(config=cfg, forward=forward)
    generate = vendor.resident_generate(cfg.family, lambda: DynamicCache(config=text.config))
    prompt = torch.tensor([probe_ids], device=cfg.device, dtype=torch.long)
    timings = []
    for repeat in range(15):
        guard()
        _, elapsed, _, _ = generate(probe, prompt)
        if repeat >= 10:
            timings.append(1000 * elapsed)
    torch.cuda.synchronize()
    return timings


def transfer_ms(author, expert, device):
    """Use the released synchronous INT4 round trips for layer 1, expert 0."""
    weights = (expert.down_cpu[4], expert.up_cpu[4], expert.gate_cpu[4])
    samples = []
    author.measure_transfer(SimpleNamespace(device=device), *weights, samples)
    return samples


def calibration(layers, copies, experts):
    if len(layers) != 5 or len(copies) != 5 or not all(isfinite(x) and x > 0 for x in layers + copies):
        raise ValueError('Invalid Fate calibration')
    raw = int(fmean(layers) // fmean(copies))
    return dict(layer_samples_ms=layers, transfer_samples_ms=copies, raw_prefetch_k=raw,
                prefetch_k=min(experts, raw))


def prepare(torch, ctx, cfg, model, text, probe_ids, author):
    blocks = {idx: block for idx, block in enumerate(text.layers) if idx >= cfg.offset}
    if len(blocks) != cfg.num_hidden_layers - cfg.offset:
        raise ValueError('Unexpected Fate layer count')
    masters = {}
    for index, block in blocks.items():
        masters[index] = block.mlp.experts
        del block.mlp.experts
    if cfg.family == 'deepseek':
        model.to(cfg.device)
    # Qwen starts with a linear-attention layer. DeepSeek starts with one dense layer.
    first = blocks[cfg.offset]
    first.mlp.experts = masters[cfg.offset].to(cfg.device)
    compute = resident_ms(torch, model, text, first, probe_ids, cfg, ctx.guard)
    del first.mlp.experts
    if cfg.family == 'deepseek':
        masters[cfg.offset].cpu()
    layers, counters = engine.install(torch, author, cfg, blocks, masters, ctx.guard)
    reference = layers[1].experts[0]
    profile = calibration(compute, transfer_ms(author, reference, cfg.device), cfg.num_experts)
    cfg.prefetch_k = profile['prefetch_k']
    payload = sum(parts[4][key].nbytes for parts in (reference.gate_cpu, reference.up_cpu, reference.down_cpu)
                  for key in ('W_q', 'scale_zero'))
    torch.cuda.empty_cache()
    fixed = torch.cuda.memory_reserved()
    available = cfg.allocator_bytes - fixed - RESERVE_BYTES
    widths = engine.widths(len(layers), cfg.num_experts, available // payload, cfg.family == 'qwen')
    for layer, width in zip(layers.values(), widths, strict=True):
        ctx.guard()
        layer.populate(width)
    if cfg.family == 'deepseek' and widths[0] < cfg.num_experts:
        text.layers[0].post_attention_layernorm.register_forward_hook(
            lambda _module, _args, output: layers[1].forecast(output))
    torch.cuda.synchronize()
    counters.clear()
    metadata = dict(author_commit=vendor.COMMIT, author_files=vendor.FILES, family=cfg.family,
                    allocator_bytes=cfg.allocator_bytes, reserve_bytes=RESERVE_BYTES,
                    fixed_reserved_bytes=fixed, expert_int4_bytes=payload, layer_slots=widths,
                    slot_policy='memory_cost_' + cfg.family + '/offload',
                    available_int4_slots=available // payload,
                    first_moe_layer=cfg.offset, first_bf16=cfg.family == 'qwen',
                    calibration=profile, prediction_device=cfg.device, int2_rate=cfg.int2_rate,
                    max_new_tokens=ctx.max_new_tokens, native_gate=True)
    return metadata, counters


def probe_input(ctx, tokenizer):
    """Bind the WildChat-only probe to the frozen reserve before any calibration."""
    options = getattr(ctx, 'options', {})
    probe_id = options.get('probe_id')
    if probe_id is not None:
        from .wc_data import keys, load

        probe = load('calibration')[0]
        if probe['id'] != probe_id or probe['prompt'] != PROMPT:
            raise ValueError('Fate calibration does not match the reserved prompt')
        identity = keys(probe)
        if any(any(left == right for left, right in zip(identity, keys(row))) for row in ctx.rows):
            raise ValueError('Fate warmup overlaps a measurement')
    ids = tokenizer.encode(PROMPT, add_special_tokens=True, truncation=False)
    if not ids or (probe_id is not None and ctx.family == 'deepseek' and ids != probe['input_ids']):
        raise ValueError('Invalid Fate calibration tokens')
    return probe_id, ids


def warmup(ctx, cfg, model, probe, counters, generate):
    """Match main.py's three generations without writing responses into measurements."""
    probe_id, ids = probe
    count = vendor.warmup_count()
    options = getattr(ctx, 'options', {})
    if options.get('warmup_requests', count) != count or options.get('warmup_preserves_arc', True) is not True:
        raise ValueError('Unexpected Fate warmup options')
    lengths = []
    for _ in range(count):
        ctx.guard()
        result = generate(model, ids, cfg.device, ctx.max_new_tokens, ctx.guard)
        lengths.append(len(result['generated_ids']))
    ctx.guard()
    stats = dict(probe_id=probe_id, model_input_sha256=digest(ids), input_tokens=len(ids),
                 requests=count, preserves_arc=True, excluded_from_metrics=True,
                 generated_tokens=lengths, counters=dict(counters))
    counters.clear()
    return stats


def run(context):
    import torch
    from .wc_timing import generate

    cfg = settings(context.family, context.budget_bytes)
    if context.max_new_tokens < 1:
        raise ValueError('A positive generation limit is required')
    setup_started = perf_counter_ns()
    context.guard()
    author = vendor.load(cfg.family)
    context.guard()
    with torch.inference_mode():
        model, text, tokenizer = load_model(context, cfg)
        probe = probe_input(context, tokenizer)
        metadata, counters = prepare(torch, context, cfg, model, text, probe[1], author)
        metadata['warmup'] = warmup(context, cfg, model, probe, counters, generate)
        metadata['setup_ms'] = (perf_counter_ns() - setup_started) / 1e6
        for row in context.rows:
            context.guard()
            counters.clear()
            ids = (row['input_ids'] if cfg.family == 'deepseek' else
                   tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False))
            result = generate(model, ids, cfg.device, context.max_new_tokens, context.guard)
            context.guard()
            context.emit(row, dict(result, fate_counters=dict(counters)))
    return metadata
