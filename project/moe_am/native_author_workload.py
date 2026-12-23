"""Frozen inputs and outer timing for the independent author-engine processes."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

from .common import atomic_json, check_lease, read_json
from .native_infinity_13g import inputs


def parser(doc):
    result = ArgumentParser(description=doc)
    for field in ('config', 'output', 'lease', 'model'):
        result.add_argument('--' + field, type=Path, required=True)
    result.add_argument('--smoke', action='store_true')
    return result


def setup_gpu(config):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        config['allocator_bytes'] / torch.cuda.get_device_properties(0).total_memory, 0)


def load_deepseek(path):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
             local_files_only=True, trust_remote_code=False, attn_implementation='sdpa').eval()
    cfg = model.config
    if (cfg.model_type, cfg.num_hidden_layers, cfg.n_routed_experts, cfg.num_experts_per_tok,
            cfg.first_k_dense_replace, cfg.topk_method) != ('deepseek_v2', 27, 64, 6, 1, 'greedy'):
        raise ValueError('The requested checkpoint is not the frozen DeepSeek-V2-Lite Base')
    return model


def measure(engine, row, maximum):
    import torch

    engine.begin_request()
    model = engine.model
    ids = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda:0')
    mask = torch.ones_like(ids)
    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
    pad = model.generation_config.pad_token_id
    calls, first_decode = 0, None

    def stamp(_model, _args):
        nonlocal calls, first_decode
        if calls == 1:
            first_decode = perf_counter_ns()
        calls += 1

    hook = model.register_forward_pre_hook(stamp)
    started = perf_counter_ns()
    try:
        with torch.no_grad():
            output = model.generate(ids, attention_mask=mask, do_sample=False, use_cache=True,
                                    max_new_tokens=maximum, pad_token_id=pad if pad is not None else eos_ids[0])
        torch.cuda.synchronize()
        done = perf_counter_ns()
    finally:
        hook.remove()
        engine.end_request()
    sequence = output[0, ids.shape[1]:].cpu().tolist()
    total = len(sequence)
    if total != calls or not 1 <= total <= maximum:
        raise ValueError('Generated token and forward counts differ')
    stop = 'eos' if sequence[-1] in eos_ids else 'max_new_tokens' if total == maximum else 'other'
    return dict(id=row['id'], request_id=row['id'], category=row['category'], generated_ids=sequence,
                stop_reason=stop, input_ids_sha256=row['input_ids_sha256'], decode_steps=total - 1,
                decode_ms=(done - first_decode) / 1e6 if first_decode is not None else None,
                prefill_ms=((first_decode or done) - started) / 1e6,
                request_ms=(done - started) / 1e6, drain_ms=(perf_counter_ns() - done) / 1e6)


def run(args, build):
    import torch

    config = read_json(args.config)
    rows = inputs(config)
    check_lease(args.lease)
    setup_gpu(config)
    started = perf_counter_ns()
    engine = build(load_deepseek(args.model), config)
    setup_ms = (perf_counter_ns() - started) / 1e6
    args.output.mkdir(parents=True, exist_ok=True)
    selected = rows[:2] if args.smoke else rows
    try:
        for index, row in enumerate(selected):
            check_lease(args.lease)
            item = measure(engine, row, 9 if args.smoke else config['max_new_tokens'])
            atomic_json(args.output / f'{index:04d}.json', item)
            if (index + 1) % 20 == 0:
                print(f'{config["engine"]} {index + 1}/{len(selected)}', flush=True)
        settings = engine.receipt()
    finally:
        engine.close()
    atomic_json(args.output / 'complete.json',
                dict(passed=True, requests=len(selected), setup_ms=setup_ms, settings=settings,
                     allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                     reserved_peak_bytes=torch.cuda.max_memory_reserved()))
