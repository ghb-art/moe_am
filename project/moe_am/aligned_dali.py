"""WildChat model adapters for the pinned public DALI scheduler."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from types import MethodType
from unittest.mock import patch

from .aligned_dali_runtime import Pipeline
from .aligned_dali_source import COMMIT, HASHES, sources
from .common import digest, read_json, sha_file
from .wc_timing import timing


ROOT = Path('/opt/moe/data')
V4 = 'deepseek_qwen36_dali_release1600_v4'
RESULT = ROOT/'results'/V4
WORK = Path('/dev/shm/moe-dali-author-20261202')
CUDA = '/usr/local/lib/python3.12/site-packages/nvidia/cu13'
QUIET = ROOT/'execution'/V4/'dali_quiet_bf16.so'
CONFIG_HASH = {
    'deepseek': '769cf3bdc1397f3e75af0700a67ff6b6f1ebf3c32bcf5e38219b3e474d9f423b',
    'qwen': '73a0e28faeea65c7bf43ad465a091e6743ef61d9811f27515f92aab47273a479',
}


def mounts():
    compiler = Path('/dev/shm/moe_inf_a306c25_1127/compiler/nvidia/cu13')
    # The common launcher already mounts /opt/moe/data read-only, including
    # the pinned source bundle and the v4 calibration and CPUInfer receipts.
    return [(str(WORK), '/dali'),
            ('/usr/local/cuda-12.8/targets/x86_64-linux/lib', '/dali-cuda12'),
            *[(str(compiler/name), f'{CUDA}/{name}') for name in ('bin', 'nvvm', 'include/crt', 'include/cccl')]]


def environment(family='deepseek'):
    if family not in CONFIG_HASH:
        raise ValueError(f'Unknown DALI family {family}')
    paths = ['/opt/moe/project', '/dali/source', '/dali/source/ktransformers',
             '/dali/source/ktransformers/dali', '/dali/source/ktransformers/dali/util',
             '/dali/kernel', '/dali/kernel/KTransformersOps', '/dali/kernel/greedy_cuda',
             '/opt/moe/data/runtime_deps']
    if family == 'deepseek':
        paths.insert(1, '/dali/python')
    libraries = ['/dali-cuda12', '/usr/local/lib/python3.12/site-packages/torch/lib',
                 f'{CUDA}/lib', '/usr/local/nvidia/lib', '/usr/local/nvidia/lib64']
    return dict(HOME='/tmp', HF_HOME='/tmp/aligned-hf', PYTHONPATH=':'.join(paths), LD_PRELOAD=str(QUIET), LD_LIBRARY_PATH=':'.join(libraries),
                CUDA_HOME=CUDA, MAX_JOBS='2', LIBRARY_PATH='/dali/lib',
                # FlashInfer loads JIT shared objects here. The launcher gives /tmp an executable tmpfs.
                FLASHINFER_WORKSPACE_BASE='/tmp/aligned-dali-flashinfer', FLASHINFER_CUDA_ARCH_LIST='8.9',
                PYTORCH_ALLOC_CONF='expandable_segments:True', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')


def verify(family, work=WORK):
    sources()
    path = RESULT/'timing'/family/'config.json'
    if sha_file(path) != CONFIG_HASH[family]:
        raise ValueError('DALI v4 model configuration changed')
    cfg = read_json(path)
    for name, expected in cfg['vendor_files'].items():
        if sha_file(work/name) != expected:
            raise ValueError(f'DALI v4 model dependency changed: {name}')
    if sha_file(QUIET) != cfg['reference_files'][str(QUIET)]:
        raise ValueError('DALI BF16 logger changed')
    if family == 'deepseek' and (work/'model/base-q4_0.gguf').stat().st_size != cfg['gguf_bytes']:
        raise ValueError('DALI GGUF size changed')
    return cfg


def _install_qwen(modules, pipeline, stack):
    from .dali_release_runtime import qwen_gate
    from .qwen36_wildchat_other import shared

    def bind(bank):
        def forward(block, hidden_states):
            hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            ids, weights, _ = qwen_gate(block, hidden)
            out = pipeline.forward(bank, hidden, ids, weights, shared=lambda: shared(block, hidden))
            return out.reshape_as(hidden_states)
        return forward

    for layer, (_, _, block, _) in modules.items():
        stack.enter_context(patch.object(block, 'forward', MethodType(bind(pipeline.banks[layer]), block)))


def _deepseek(context, cfg, lifetime):
    import local_chat as chat
    import torch
    from . import native_dali_author_80 as author
    from .dali_release_1600 import finish
    from .dali_release_repair import padded_forward
    from .native_author_workload import setup_gpu
    from .paper_baselines_dali import load_existing_calibration
    from .retrace_review_dali import timed_generation
    from ktransformers.operators.linear import KLinearMarlin

    setup_gpu(cfg)
    chat.setup_seed(1234)
    lifetime.enter_context(torch.no_grad())
    model, tokenizer = author.load_model(cfg, chat)
    lifetime.enter_context(patch.object(KLinearMarlin, 'forward', padded_forward(KLinearMarlin.forward)))
    banks = tuple(layer.mlp.experts.generate_experts for layer in model.model.layers[1:])
    gates = []
    for layer in model.model.layers[1:]:
        gate = layer.mlp.gate
        weight = gate.weight if hasattr(gate, 'weight') else gate.orig_module.weight
        gates.append(weight.detach().to('cuda', torch.bfloat16).contiguous())
    calibration = load_existing_calibration()
    residual = calibration.mean[1:].to('cuda', torch.bfloat16)
    pipeline = Pipeline(model, banks, gates, residual, 64, 6, cfg['slots_per_layer'], 1, context.guard)
    generate = timed_generation(chat)
    conf = model.config
    opts = dict(use_flashinfer_mla=chat.flashinfer_enabled, num_heads=conf.num_attention_heads,
                head_dim_ckv=conf.kv_lora_rank, head_dim_kpe=conf.qk_rope_head_dim,
                q_head_dim=conf.qk_rope_head_dim + conf.qk_nope_head_dim)
    eos = _eos(model)

    def measure(row, index):
        start = perf_counter_ns()
        ids = torch.tensor([row['input_ids']], device='cuda', dtype=torch.long)
        with pipeline.request(index):
            ready = perf_counter_ns()
            tokens, decode, _, first, last = generate(model, tokenizer, ids, max_new_tokens=context.max_new_tokens,
                                                     chunk_prefill_size=512, use_cuda_graph=False, **opts)
        completed = perf_counter_ns()
        native, quality = pipeline.quality(len(tokens)-1)
        halt = 'eos' if tokens[-1] in eos else 'length'
        result = finish(start, ready, first, last, completed, decode, tokens, halt, quality, native)
        result.update(timing(start, first, last, completed, len(tokens)))
        return result, row['input_ids']

    return pipeline, measure, calibration.token_count


def _eos(model):
    value = model.generation_config.eos_token_id
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def _qwen(context, cfg, lifetime):
    import torch
    from .adapters import reset_request_state
    from .collector import generation_config
    from .dali_release_1600 import finish
    from .dali_release_runtime import load_qwen_release, qwen_banks, qwen_delta
    from .qwen36_grouped_runtime import load_model
    from .token_endpoint_timing import clock_scope, hf_endpoints

    lifetime.enter_context(torch.inference_mode())
    lifetime.enter_context(hf_endpoints())
    release = load_qwen_release()
    model, modules, tokenizer, _ = load_model(context.model_path, context.guard)
    residual, samples = qwen_delta(torch, model, modules, context.guard)
    banks = qwen_banks(torch, modules, release, context.guard)
    gates = tuple(block.gate.weight.detach() for _, _, block, _ in modules.values())
    pipeline = Pipeline(model, banks, gates, residual, 256, 8, cfg['slots_per_layer'], 0, context.guard)
    _install_qwen(modules, pipeline, lifetime)
    eos = _eos(model)

    def measure(row, index):
        ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
        if not 0 < len(ids) <= 1024:
            raise ValueError('Qwen input exceeds the v4 CPUInfer prompt geometry')
        with clock_scope() as clock:
            input_ids = torch.tensor([ids], dtype=torch.long, device='cuda')
            reset_request_state(model)
            with pipeline.request(index):
                ready = perf_counter_ns()
                result = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                        generation_config=generation_config(model, context.max_new_tokens))
                tokens = result.sequences[0, len(ids):].tolist()
        completed = perf_counter_ns()
        clock.metrics(tokens, completed)
        native, quality = pipeline.quality(len(tokens)-1)
        halt = 'eos' if tokens[-1] in eos else 'length'
        result = finish(clock.start, ready, clock.first[0], clock.last[0], completed,
                        pipeline.decode_start, tokens, halt, quality, native)
        result.update(timing(clock.start, clock.first[0], clock.last[0], completed, len(tokens)))
        return result, ids

    return pipeline, measure, samples


def run(context):
    """Run a guarded smoke subset or the full v4 stream, never writing legacy paths."""
    context.guard()
    cfg = verify(context.family, Path('/dali'))
    if (context.budget_bytes != cfg['gpu_sample_bytes'] or not 1 <= context.max_new_tokens <= 65
            or sha_file(context.model_path/'model.safetensors.index.json') != cfg['model_index_sha256']):
        raise ValueError('DALI checkpoint, memory budget or generation limit changed')
    cfg.update(model_directory=str(context.model_path), model_path=str(context.model_path))
    if context.family == 'deepseek' and any(not 0 < len(r['input_ids']) <= 512 for r in context.rows):
        raise ValueError('DeepSeek requires a single prefill call')
    order = {rid: index for index, rid in enumerate(cfg['request_ids'])}
    if any(row['id'] not in order for row in context.rows):
        raise ValueError('Expected requests from the frozen v4 WildChat cohort')
    with ExitStack() as lifetime:
        factory = _deepseek if context.family == 'deepseek' else _qwen
        pipeline, measure, samples = factory(context, cfg, lifetime)
        for row in context.rows:
            context.guard()
            result, ids = measure(row, order[row['id']])
            result.update(model_input_sha256=digest(ids), dali=pipeline.counters())
            context.guard()
            context.emit(row, result)
        return dict(commit=COMMIT, vendor_sha256=HASHES, binding_sha256=CONFIG_HASH[context.family],
                    weights=cfg['weights'], slots=cfg['slots_per_layer'], calibration_tokens=samples,
                    calibration='v4 GSM8K adjacent norm deltas', profile=pipeline.profile,
                    scheduler='FindExePlan.assign NumPy', top_k=pipeline.top_k,
                    prefetch=4, history=True, window=4, swaps=8, staging=24, cpu_threads=4,
                    host_copy='split pinned projections', actual_requests=len(context.rows))
