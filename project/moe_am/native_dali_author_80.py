"""Run the uploaded DALI KTransformers release on the frozen WildChat cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack
import faulthandler
import os
from pathlib import Path
import re
import shlex
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import native_author_recheck_80 as series
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .native_baselines_13g import child
from .paper1600_run_control import MODEL_PATH, MODEL_REVISION, require_controller_limits


ENTRY = 'moe_am.native_dali_author_80'
UNIT = 'moe-dali-author-13g-80-v1'
ENGINE = 'dali'
PARENT = series.ROOT / ENGINE
EXECUTION = series.EXECUTION / 'dali-author'
WORK = Path('/dev/shm/moe-dali-author-20261202')
MOUNT = Path('/dali')
CUDA13 = '/usr/local/lib/python3.12/site-packages/nvidia/cu13'
CUDA_COMPILER = Path('/dev/shm/moe_inf_a306c25_1127/compiler/nvidia/cu13')
ARCHIVE = Path('/opt/moe/data/DALI-1.zip')
ARCHIVE_SHA = '065c5107dcf43d6921ae8b93d59b84c802cdd6712e8bf52898fa754c6c252c5e'
CONFIG = PARENT / 'author-config.json'
GGUF = 'model/base-q4_0.gguf'
RULES = 'ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-Marlin.yaml'
ARTIFACTS = (
    'source/ktransformers/local_chat.py',
    'source/ktransformers/util/utils.py',
    'source/ktransformers/operators/attention.py',
    'source/ktransformers/ktransformers_ext/operators/llamafile/moe.cpp',
    'source/ktransformers/dali/expert_cpugpu.py',
    'source/ktransformers/dali/linear_cpugpu.py',
    'source/ktransformers/dali/util/prefetch_tool.py',
    'source/ktransformers/dali/util/cache_tool.py',
    'source/ktransformers/dali/util/find_exe_plan.py',
    'source/' + RULES,
    'kernel/cpuinfer_ext.cpython-312-x86_64-linux-gnu.so',
    'kernel/KTransformersOps/KTransformersOps.so',
    'kernel/greedy_cuda/greedy_cuda.so',
)


def publish(phase, **fields):
    series.publish(ENGINE, phase, **fields)


def launch():
    return [f'--unit={UNIT}' if token.startswith('--unit=') else
            ENTRY if token == series.ENTRY else token for token in series.launch()]


def configuration():
    cohort = series.workload_config()
    if sha_file(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError('Uploaded DALI release hash changed')
    return dict(**cohort, engine=ENGINE, model_path=str(MODEL_PATH),
                model_revision=MODEL_REVISION,
                model_index_sha256=sha_file(MODEL_PATH / 'model.safetensors.index.json'),
                gguf_bytes=(WORK / GGUF).stat().st_size, gguf_sha256=sha_file(WORK / GGUF),
                gpu_sample_bytes=13_000_000_000, allocator_bytes=11_000_000_000,
                archive_sha256=ARCHIVE_SHA, max_new_tokens=65,
                author_sha256={name: sha_file(WORK / name) for name in ARTIFACTS},
                adapter_sha256=sha_file(Path(__file__)))


def run():
    from . import gamma_async_guard

    require_controller_limits()
    PARENT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    series.budget(32 << 20)
    publish('validating_author_artifacts')
    cfg = configuration()
    atomic_json(CONFIG, cfg)
    (PARENT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n')
    proof = PARENT / 'measurement.json'
    label = series.summaries.label(ENGINE)
    job = dict(stage=label, policy='author_ktransformers', arm=ENGINE, round=0, binding=digest(cfg))
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=series.ROOT, EXECUTION=EXECUTION, budget=series.budget, publish=publish)
    original = gamma_async_guard.build_gpu_command

    def build(monitor, argv, **options):
        monitor.extra_mounts.extend(((str(WORK), str(MOUNT), True),
                                    ('/usr/local/cuda-12.8/targets/x86_64-linux/lib', '/dali-cuda12', True)))
        for name in ('bin', 'nvvm', 'include/crt', 'include/cccl'):
            monitor.extra_mounts.append((str(CUDA_COMPILER / name), f'{CUDA13}/{name}', True))
        return original(monitor, argv, **options)

    publish('waiting_for_idle_gpu')
    try:
        with patch.object(gamma_async_guard, 'build_gpu_command', build):
            attempt(label, proof, None, gpu=True, job=job)
        publish('complete')
        expected = series.previous.load_cohort(cfg)
        series.report(expected, {})
        series.publish_outer('complete', completed=list(series.ENGINES), failures={})
    except BaseException as error:
        publish('interrupted', error=repr(error))
        raise


def worker(path):
    import pynvml

    job = read_json(path)
    cfg = read_json(CONFIG)
    if job['binding'] != digest(cfg) or cfg['adapter_sha256'] != sha_file(Path(__file__)):
        raise ValueError('DALI adapter or job identity differs')
    checked_outputs(MOUNT, cfg['author_sha256'])
    if (MOUNT / GGUF).stat().st_size != cfg['gguf_bytes']:
        raise ValueError('Derived GGUF size changed')
    lease = job['lease_path']
    folder = PARENT / 'attempts' / job['attempt_nonce']
    folder.mkdir(parents=True)
    paths = ('/opt/moe/project', '/dali/python', '/dali/source', '/dali/source/ktransformers',
             '/dali/source/ktransformers/dali', '/dali/source/ktransformers/dali/util',
             '/dali/kernel', '/dali/kernel/KTransformersOps', '/dali/kernel/greedy_cuda',
             '/opt/moe/data/runtime_deps')
    env = dict(os.environ, PYTHONPATH=':'.join(paths), HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_HOME=CUDA13, MAX_JOBS='2',
               FLASHINFER_CUDA_ARCH_LIST='8.9',
               FLASHINFER_WORKSPACE_BASE=str(EXECUTION / 'flashinfer-cache'),
               LIBRARY_PATH='/dali/lib',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    env['LD_LIBRARY_PATH'] = ':'.join(('/dali-cuda12', '/usr/local/lib/python3.12/site-packages/torch/lib',
                                      f'{CUDA13}/lib', env.get('LD_LIBRARY_PATH', '')))
    lease = str(lease)
    peak = 0
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

    def sample():
        nonlocal peak
        peak = max(peak, int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used))
        if peak > cfg['gpu_sample_bytes']:
            raise RuntimeError(f'DALI exceeded the sampled 13 GB target: {peak}')

    try:
        publish('loading_author_engine', attempt=str(folder))
        child([sys.executable, '-B', '-m', ENTRY, 'engine', '--output', str(folder),
               '--lease', lease], folder / 'engine.log', env, lease, sample)
        for phase, count in (('smoke', 2), ('formal', cfg['requests'])):
            result = read_json(folder / phase / 'complete.json')
            if result['passed'] is not True or result['requests'] != count:
                raise ValueError(f'DALI returned an incomplete {phase} receipt')
    finally:
        pynvml.nvmlShutdown()
    files = {str(p.relative_to(PARENT)): sha_file(p) for p in folder.rglob('*.json')}
    atomic_json(PARENT / 'measurement.json',
                dict(**{key: job[key] for key in ('stage', 'policy', 'arm', 'round', 'binding')},
                     passed=True, peak_sample_bytes=peak, attempt=str(folder), files=files))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=cfg['requests'], at=now()))


def load_model(config, chat):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, GenerationConfig
    from ktransformers.models.configuration_deepseek import DeepseekV2Config

    # The author imports this same module by its short name when it injects the MoE.
    import linear_cpugpu as author_linear

    path = Path(config['model_path'])
    index = path / 'model.safetensors.index.json'
    if sha_file(index) != config['model_index_sha256']:
        raise ValueError('The frozen model index changed')
    weights = read_json(index)['weight_map']
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model_config = DeepseekV2Config.from_json_file(path / 'config.json')
    if (model_config.num_hidden_layers, model_config.n_routed_experts,
            model_config.num_experts_per_tok) != (27, 64, 6):
        raise ValueError('Expected DeepSeek-V2-Lite Base geometry')
    model_config._attn_implementation = 'eager'
    torch.set_default_dtype(torch.bfloat16)
    chat.Config().cpu_infer = 4
    with torch.device('meta'):
        model = chat.DeepseekV2ForCausalLM(model_config)
    pack_type = author_linear.KLinearMarlinCPUGPU
    pattern = re.compile(r'blk\.(\d+)\.(\d+)\.ffn_(gate|up|down)_exps\.weight')
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(str(path / name), framework='pt', device='cpu'))
                  for name in sorted(set(weights.values()))}

        def pack(projection, device=None, key='fn'):
            match = pattern.fullmatch(key)
            if match is None:
                raise ValueError(f'Unexpected DALI packed expert key {key}')
            layer, expert, matrix = match.groups()
            name = f'model.layers.{layer}.mlp.experts.{expert}.{matrix}_proj.weight'
            projection.load(torch.nn.Parameter(shards[weights[name]].get_tensor(name), requires_grad=False),
                            device='cuda')

        stack.enter_context(patch.object(pack_type, 'load_local_file', pack))
        chat.optimize_and_load_gguf(model, str(MOUNT / 'source' / RULES), str(MOUNT / 'model'),
                                    model_config)
    model.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    model.generation_config.do_sample = False
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    return model.eval(), tokenizer


def profile_planner(model, solver, output):
    """Measure the author's CPUInfer and Marlin paths for one expert at a time."""
    import numpy as np
    import torch

    bank = model.model.layers[10].mlp.experts.generate_experts
    batches = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    hidden = torch.randn((batches[-1], model.config.hidden_size), device='cuda', dtype=torch.bfloat16)
    route = torch.zeros((batches[-1], 1), device='cuda', dtype=torch.long)
    route_weight = torch.ones_like(route, dtype=torch.float32)

    def gpu(tokens):
        gate = bank.gate_projs[0].forward_warmup(tokens)
        up = bank.up_projs[0].forward_warmup(tokens)
        return bank.down_projs[0].forward_warmup(bank.act_fn(gate) * up)

    def measure(call):
        call()
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(3):
            started = perf_counter_ns()
            result = call()
            torch.cuda.synchronize()
            if not torch.isfinite(result).all().item():
                raise ValueError('DALI calibrated expert produced non-finite values')
            elapsed.append((perf_counter_ns() - started) / 1e9)
        return median(elapsed)

    cpu_times = [measure(lambda: bank.forward_cpu_warmup(hidden[:n], route[:n], route_weight[:n]))
                 for n in batches]
    gpu_times = [measure(lambda: gpu(hidden[:n])) for n in batches]
    grid = np.arange(batches[-1] + 1)
    solver.cpu_exe_time_raw = torch.tensor(np.interp(grid, (0, *batches), (0, *cpu_times)),
                                           device='cuda', dtype=torch.float32)
    solver.gpu_exe_time_raw = torch.tensor(np.interp(grid, (0, *batches), (0, *gpu_times)),
                                           device='cuda', dtype=torch.float32)
    solver.set_delay(1, 1)
    atomic_json(output / 'planner-profile.json',
                dict(workloads=batches, cpu_seconds=cpu_times, gpu_seconds=gpu_times))


class SilentStream:
    def __init__(self, tokenizer):
        pass

    def put(self, token):
        return ''

    def end(self):
        return ''


def timed_generation(chat):
    return _derive(chat.prefill_and_generate, (
        ('None, do_sample=True', 'None, do_sample=False'),
        ('    tokens = []', '    tokens = []\n    eos = model.generation_config.eos_token_id\n'
         '    eos_ids = eos if isinstance(eos, (tuple, list)) else (eos,)'),
        ('        stream = TextStreamer(tokenizer)', '        stream = SilentStream(tokenizer)'),
        ('        if past_key_values != None:\n            past_key_values.change_seq_length(1)',
         '        if use_cuda_graph and past_key_values is not None:\n            past_key_values.change_seq_length(1)'),
        ('        first_token_time = time.time() - start_time',
         "        if not torch.isfinite(logits).all().item():\n"
         "            raise ValueError('DALI prefill produced non-finite logits')\n"
         '        first_token_time = time.time() - start_time'),
        ('        if(torch.isnan(logits).any()):\n'
         "            return torch.tensor([323],device='cuda').repeat(inputs_embeds.size(0))",
         "        if not torch.isfinite(logits).all().item():\n"
         "            raise ValueError('DALI decode produced non-finite logits')"),
        ('        print(stream.put(next_token[0].item()), end="", flush=True)\n        generated_ids[:, seq_length]',
         '        generated_ids[:, seq_length]'),
        ('        for i in range(1, max_new_tokens):',
         '        decode_started = None\n'
         '        for i in range(1, max_new_tokens if tokens[-1] not in eos_ids else 1):\n'
         '            if decode_started is None:\n                decode_started = perf_counter_ns()'),
        ("            if next_token[0].item() == tokenizer.eos_token_id or tokenizer.decode(next_token[0].tolist()) == '<|im_end|>':\n"
         '                print(stream.end(), end="", flush=True)\n'
         '                break\n'
         '            else:\n'
         '                print(stream.put(next_token[0].item()), end="", flush=True)',
         '            if tokens[-1] in eos_ids:\n                break'),
        ('    total_time = time.time() - start_time',
         '    torch.cuda.synchronize()\n    finished = perf_counter_ns()\n'
         '    total_time = max(time.time() - start_time, 1e-9)'),
        ('    return tokens', '    return tokens, decode_started, finished'),
    ), perf_counter_ns=perf_counter_ns, SilentStream=SilentStream)


def engine(output, lease):
    import local_chat as chat
    import torch
    from .native_author_workload import setup_gpu
    from .paper_baselines_dali import load_existing_calibration

    faulthandler.enable()
    cfg = read_json(CONFIG)
    rows = series.previous.load_cohort(cfg)
    check_lease(lease)
    setup_gpu(cfg)
    chat.setup_seed(1234)
    torch.set_grad_enabled(False)
    generate = timed_generation(chat)
    started = perf_counter_ns()
    model, tokenizer = load_model(cfg, chat)
    print('DALI model and author operators loaded', flush=True)
    profile_planner(model, chat.plan_solver, output)
    calibration = load_existing_calibration()
    residuals = calibration.mean[1:].cuda().unsqueeze(1)
    if residuals.shape != (25, 1, model.config.hidden_size):
        raise ValueError('DALI expected the 25 adjacent routed layer residuals')

    def use_base_calibration():
        chat.prefetcher.res_mat_list = list(residuals.unbind(0))

    with patch.object(chat.prefetcher, 'build_res_mat_from_locl_file', use_base_calibration):
        chat.prefetcher.set_attr(model, '', 1, topk=4, use_prefetch=True,
                                use_random_index=False, use_res_mat=True)
    chat.cache_manager.set_attr(model, cache_expert_num=32, w_size=4, update_size=8,
                               random_init=True, enable_update=True, max_new_token=cfg['max_new_tokens'])
    torch.cuda.empty_cache()
    setup_ms = (perf_counter_ns() - started) / 1e6
    options = dict(use_flashinfer_mla=chat.flashinfer_enabled, num_heads=model.config.num_attention_heads,
                   head_dim_ckv=model.config.kv_lora_rank, head_dim_kpe=model.config.qk_rope_head_dim,
                   q_head_dim=model.config.qk_rope_head_dim + model.config.qk_nope_head_dim)
    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, (tuple, list)) else (eos,)
    settings = dict(runtime='uploaded DALI KTransformers', planner='author CUDA greedy assignment',
                    expert_weights_cpu='GGUF Q4_0', expert_weights_gpu='Marlin INT4 group size 64',
                    activations='BF16', batch_size=1, cache_experts_per_layer=32, cache_window=4,
                    cache_update=8, prefetch=4, residual_calibration_tokens=calibration.token_count,
                    attention='flashinfer' if chat.flashinfer_enabled else 'triton')
    for phase, selected, maximum in (('smoke', rows[:2], 9), ('formal', rows, cfg['max_new_tokens'])):
        folder = output / phase
        folder.mkdir()
        publish(phase, attempt=str(output), requests=len(selected), completed=0)
        for index, row in enumerate(selected):
            check_lease(lease)
            chat.cache_manager.evicit_cache()
            chat.cache_manager.reset_score()
            chat.cache_manager.init_cache()
            chat.prefetcher.current_layer = 0
            if chat.prefetcher.pending_prefetch:
                raise ValueError('Author prefetch has unfinished layer state')
            ids = torch.tensor([row['input_ids']], dtype=torch.long, device='cuda')
            torch.cuda.synchronize()
            if phase == 'smoke':
                print(f'DALI smoke request {index + 1}, {ids.shape[-1]} input tokens', flush=True)
            begin = perf_counter_ns()
            generated, first_decode, done = generate(model, tokenizer, ids, max_new_tokens=maximum,
                                                     chunk_prefill_size=512, use_cuda_graph=False, **options)
            if not 1 <= len(generated) <= maximum:
                raise ValueError('Invalid DALI output length')
            stop = ('eos' if generated[-1] in eos_ids else
                    'max_new_tokens' if len(generated) == maximum else 'other')
            item = dict(id=row['id'], request_id=row['id'], category=row['category'],
                        input_ids_sha256=row['input_ids_sha256'], generated_ids=generated,
                        stop_reason=stop, decode_steps=len(generated) - 1,
                        prefill_ms=((first_decode or done) - begin) / 1e6, request_ms=(done - begin) / 1e6,
                        decode_ms=(done - first_decode) / 1e6 if first_decode is not None else None)
            atomic_json(folder / f'{index:04d}.json', item)
            publish(phase, attempt=str(output), requests=len(selected), completed=index + 1)
        atomic_json(folder / 'complete.json',
                    dict(passed=True, requests=len(selected), settings=settings, setup_ms=setup_ms,
                         allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                         reserved_peak_bytes=torch.cuda.max_memory_reserved()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'launch', 'worker', 'engine'))
    for name in ('job', 'output', 'lease'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        print(shlex.join(launch()))
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'engine':
        engine(args.output, args.lease)
    else:
        run()


if __name__ == '__main__':
    main()
