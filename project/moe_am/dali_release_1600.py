"""Run both frozen WildChat streams through the same released DALI policy."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from functools import partial
import os
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import native_dali_author_80 as author, wildchat1600_queue as queue, wildchat1600_runtime as base
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .dali_release_runtime import PREFETCH, SEED, UPDATE, WINDOW
from .deepseek_grouped_13g import rebind
from .paper_wildchat_supervisor import budget as storage_budget


ENTRY = 'moe_am.dali_release_1600'
UNIT = 'moe-dali-release-wildchat1600-20261213-v4'
ORIGINAL = queue.ROOT
ROOT = ORIGINAL.with_name('deepseek_qwen36_dali_release1600_v4')
EXECUTION = queue.EXECUTION.with_name(ROOT.name)
QUIET = EXECUTION/'dali_quiet_bf16.so'
COUNT = queue.COUNT
COHORT = rebind(queue.cohort, COUNT=COUNT)
SLOTS = {'deepseek': 32, 'qwen': 58}
SMOKE_COUNT = 2
SOURCES = tuple(Path(__file__).with_name(name) for name in (
    'dali_release_1600.py', 'dali_release_runtime.py', 'native_dali_author_80.py',
    'native_dali_paper_80.py', 'retrace_review_dali.py', 'wildchat1600_runtime.py',
    'qwen36_grouped_runtime.py', 'qwen36_grouped_cpu.py', 'qwen36_wildchat_other.py',
    'paper_baselines_dali.py', 'token_endpoint_timing.py', 'dali_quiet_bf16.c'))
launch = rebind(queue.launch, ENTRY=ENTRY, UNIT=UNIT)


def reserve(additional=0):
    result = storage_budget(additional, root=ROOT, execution=EXECUTION)
    if result['new_bytes'] + additional > 128 << 20:
        raise RuntimeError('The DALI release experiment exceeds 128 MiB')
    return result


def folder(family, policy):
    return ROOT / policy / family


def progress(family, method, phase, **details):
    atomic_json(ROOT/'status.json', dict(family=family, method=method, phase=phase, at=now(), **details))


def inputs(policy):
    rows, stream = COHORT()
    if policy == 'smoke':
        return rows[:SMOKE_COUNT], stream
    return rows, stream


def configuration():
    rows, _ = COHORT()
    if sha_file(author.ARCHIVE) != author.ARCHIVE_SHA:
        raise ValueError('The source package differs from the supplied DALI archive')
    old = {}
    for model in SLOTS:
        accepted = queue.accepted(model, 'dali', rows)
        if accepted is None or len(accepted[0]) != COUNT:
            raise ValueError(f'Missing the expected previous {model} DALI result')
        path = ORIGINAL / model / 'dali'
        old[model] = {str(path/name): sha_file(path/name) for name in ('config.json', 'measurement.json')}
    reference = read_json(ORIGINAL/'deepseek/dali/config.json')
    checked_outputs(author.WORK, reference['author_sha256'])
    if (author.WORK/author.GGUF).stat().st_size != reference['gguf_bytes']:
        raise ValueError('The existing DeepSeek Q4_0 weights changed')
    release_files = set(reference['author_sha256']) | {
        'source/README.md', 'source/LICENSE', 'source/ktransformers/operators/cpuinfer.py',
        'source/ktransformers/warm_up.py', 'prepare-source.py', 'source/third_party/llamafile/iqk_mul_mat.inc',
    }
    # Record the original archive and the previously built compatibility copy.
    vendor = {name: sha_file(author.WORK/name) for name in sorted(release_files)}
    return dict(archive=str(author.ARCHIVE), archive_sha256=author.ARCHIVE_SHA,
                vendor_files=vendor, previous=old, sources={p.name: sha_file(p) for p in SOURCES},
                geometry=SLOTS, prefetch=PREFETCH, window=WINDOW, update=UPDATE, seed=SEED,
                ordering='native release workload topk with its tie order',
                cpu_gpu_assignment='DALI released FindExePlan.solve_wrapper, CUDA greedy solver',
                cache_reset='release random per-request initialization, seed plus stream index')


def case_config(family, policy, study):
    rows, stream = inputs(policy)
    old = read_json(ORIGINAL/family/'dali/config.json')
    cap = queue.MODELS[family][2]
    cfg = {k: old[k] for k in ('model_directory', 'model_index_sha256', 'top_k', 'last_layer',
                               'gpu_sample_bytes', 'allocator_bytes')}
    if cfg['gpu_sample_bytes'] != cap:
        raise ValueError('The frozen model memory target changed')
    if family == 'deepseek':
        cfg.update({k: old[k] for k in ('model_path', 'model_revision', 'gguf_bytes', 'gguf_sha256')})
    cfg.update(family=family, method='dali', policy=policy, requests=len(rows),
               request_ids=[row['id'] for row in rows], input_path=stream['path'],
               input_sha256=stream['rows_sha256'], order_sha256=queue.order_sha256([r['id'] for r in rows]),
               max_new_tokens=9 if policy == 'smoke' else 65, slots_per_layer=SLOTS[family],
               queue_sources=study['sources'], vendor_files=study['vendor_files'],
               reference_files={**study['previous'][family], str(QUIET): sha_file(QUIET)},
               weights='GGUF Q4_0 CPU / INT4 Marlin GPU' if family == 'deepseek' else 'native BF16 CPU/GPU')
    return cfg


@contextmanager
def workspace(policy):
    with patch.multiple(queue, ROOT=ROOT/policy, EXECUTION=EXECUTION, ENTRY=ENTRY,
                        COUNT=SMOKE_COUNT if policy == 'smoke' else COUNT,
                        directory=lambda family, _method: folder(family, policy),
                        cohort=lambda: inputs(policy), budget=reserve, progress=progress):
        yield


class Requests(base.Requests):
    save = _derive(base.Requests.save, (
        ("    if disk_usage(queue.ROOT.parent).free <", "    values.update({key: item[key] for key in (\n"
         "        'setup_ms', 'service_ttft_ms', 'tpot_ms', 'service_ms', 'dali_layers')})\n"
         "    if disk_usage(queue.ROOT.parent).free <"),
    ))


release_environment = _derive(base.environment, (
    ("    if run.family == 'deepseek':", "    if run.family in ('deepseek', 'qwen'):"),
))


def environment(run):
    env = release_environment(run)
    if run.family == 'qwen':
        env['PYTHONPATH'] = ':'.join(path for path in env['PYTHONPATH'].split(':') if path != '/dali/python')
    env['FLASHINFER_WORKSPACE_BASE'] = str(EXECUTION/'flashinfer')
    env['LD_PRELOAD'] = ':'.join(value for value in (str(QUIET), env.get('LD_PRELOAD')) if value)
    return env


def worker(path):
    rebind(base.worker, Requests=Requests, environment=environment)(path)


def cpu_contract():
    """Exercise the released CPUInfer's BF16 path at Qwen's hidden geometry."""
    import torch
    import torch.nn.functional as F
    from cpuinfer_ext import CPUInfer
    from cpuinfer_ext.moe import MOE, MOEConfig
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(SEED)
    gate, up, down = [torch.randn(shape, generator=generator).mul_(.02).bfloat16()
                     for shape in ((8, 512, 2048), (8, 512, 2048), (8, 2048, 512))]
    cpu = CPUInfer(2)
    moe = MOE(MOEConfig(8, 8, 2048, 512, 64, 4, 1024, gate.data_ptr(), up.data_ptr(), down.data_ptr(),
                        30, 30, 30, 30))
    for n in (1, 16, 512):
        x = torch.randn((n, 2048), generator=generator).bfloat16()
        ids = torch.full((n, 8), 2048, dtype=torch.long)
        ids[:, 0] = 7
        w = torch.full((n, 8), .25)
        result = torch.empty_like(x)
        cpu.submit(moe.forward(n, 8, ids.data_ptr(), w.data_ptr(), x.data_ptr(), result.data_ptr()))
        cpu.sync()
        expected = (F.linear(F.silu(F.linear(x.float(), gate[7].float())) * F.linear(x.float(), up[7].float()),
                             down[7].float()) * .25).bfloat16()
        torch.testing.assert_close(result, expected, atol=.005, rtol=.025)
    tokenizer = AutoTokenizer.from_pretrained(queue.MODELS['qwen'][1], local_files_only=True)
    rows, _ = COHORT()
    token_ids = [tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False) for row in rows]
    lengths = [len(ids) for ids in token_ids]
    if min(lengths) < 1 or max(lengths) > 1024:
        raise ValueError('The original Qwen tokenization exceeds the release CPUInfer group geometry')
    atomic_json(ROOT/'cpu_contract.json', dict(passed=True, batches=[1, 16, 512], torch=torch.__version__,
                    logger_sha256=sha_file(QUIET),
                    qwen_inputs=len(lengths), qwen_max_input_tokens=max(lengths), qwen_input_sha256=digest(token_ids)))


def build_contract():
    source = Path(__file__).with_name('dali_quiet_bf16.c')
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', str(source), '-o', str(QUIET)], check=True, timeout=30)
    # Test both BF16 numerical paths using the same tiny logging shim as GPU runs.
    env = dict(os.environ, LD_PRELOAD=str(QUIET))
    checked = subprocess.run([sys.executable, '-B', '-m', ENTRY, 'cpu-contract'], env=env,
                             check=True, stdout=subprocess.PIPE, timeout=90)
    if b'case:30' in checked.stdout:
        raise ValueError('The measured BF16 fallback still prints inside its hot path')
    if checked.stdout:
        sys.stdout.buffer.write(checked.stdout)


def cpu_stage():
    from . import c4_guarded_docker_v1 as cpu

    runner = cpu.run_cpu_container

    def mounted(monitor, command, **options):
        monitor.extra_mounts.extend(((str(author.WORK), str(author.MOUNT), True),
                                     ('/usr/local/cuda-12.8/targets/x86_64-linux/lib', '/dali-cuda12', True)))
        return runner(monitor, command, **options)

    stage = rebind(stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION, budget=reserve,
                   publish=partial(progress, None, 'dali'))
    with patch.object(cpu, 'run_cpu_container', mounted):
        stage('dali-qwen-cpu-contract', ROOT/'cpu_contract.json', [
            'env', 'PYTHONPATH=/opt/moe/project:/dali/kernel',
            'LD_LIBRARY_PATH=/dali-cuda12:/usr/local/lib/python3.12/site-packages/torch/lib:/dali/lib',
            'python3', '-B', '-m', ENTRY, 'build-contract'])
    if read_json(ROOT/'cpu_contract.json')['logger_sha256'] != sha_file(QUIET):
        raise ValueError('The validated BF16 logger changed')


def finish(start, ready, first, last, completed, decode_start, generated, halt, rows, native):
    steps = len(generated) - 1
    if (not 0 <= steps < 65 or not start <= ready <= first <= last <= completed
            or (steps and (decode_start is None or not ready <= decode_start <= completed))):
        raise ValueError('DALI returned inconsistent token endpoints')
    return dict(generated_ids=generated, decode_steps=steps, stop_reason=halt, native_sha256=native,
                prefill_ms=(first-ready)/1e6, request_ms=(completed-start)/1e6,
                decode_ms=(completed-decode_start)/1e6 if steps else None,
                setup_ms=(ready-start)/1e6, service_ttft_ms=(first-start)/1e6,
                tpot_ms=(last-first)/(steps*1e6) if steps else None, service_ms=(completed-start)/1e6,
                dali_layers=rows)


def measure_deep(run, lifetime):
    import local_chat as chat
    import torch
    from cache_tool import CacheTool
    from expert_cpugpu import KExpertsCPUGPU
    from prefetch_tool import PrefetchTool
    from .dali_release_runtime import ReleaseDali
    from .native_author_workload import setup_gpu
    from .paper_baselines_dali import load_existing_calibration
    from .retrace_review_dali import timed_generation

    setup_gpu(run.cfg)
    chat.setup_seed(SEED)
    lifetime.enter_context(torch.no_grad())
    model, tokenizer = author.load_model(run.cfg, chat)
    banks = tuple(layer.mlp.experts.generate_experts for layer in model.model.layers[1:])
    gates = tuple(layer.mlp.gate for layer in model.model.layers[1:])
    calibration = load_existing_calibration()
    delta = calibration.mean[1:].to('cuda', torch.bfloat16).unsqueeze(1)
    release = SimpleNamespace(cache=CacheTool, prefetch=PrefetchTool, experts=KExpertsCPUGPU, solver=chat.plan_solver)
    pipeline = ReleaseDali(model, release, banks, gates, delta, 64, 6, run.cfg['slots_per_layer'], 1, run.attempt)
    generate = timed_generation(chat)
    cfg = model.config
    opts = dict(use_flashinfer_mla=chat.flashinfer_enabled, num_heads=cfg.num_attention_heads,
                head_dim_ckv=cfg.kv_lora_rank, head_dim_kpe=cfg.qk_rope_head_dim,
                q_head_dim=cfg.qk_rope_head_dim + cfg.qk_nope_head_dim)
    eos = model.generation_config.eos_token_id
    eos = tuple(eos) if isinstance(eos, (tuple, list)) else (eos,)

    def measure(row, index, maximum):
        start = perf_counter_ns()
        ids = torch.tensor([row['input_ids']], device='cuda', dtype=torch.long)
        with pipeline.request(index):
            ready = perf_counter_ns()
            tokens, decode, _, first, last = generate(model, tokenizer, ids, max_new_tokens=maximum,
                chunk_prefill_size=512, use_cuda_graph=False, **opts)
        completed = perf_counter_ns()
        native, quality = pipeline.quality(len(tokens)-1)
        halt = 'eos' if tokens[-1] in eos else 'length'
        return finish(start, ready, first, last, completed, decode, tokens, halt, quality, native)

    return measure, dict(calibration_tokens=calibration.token_count, weights=run.cfg['weights'])


def measure_qwen(run, lifetime):
    import torch
    from .adapters import reset_request_state
    from .cache_transfer_probe import nvml_snapshot
    from .collector import generation_config
    from .dali_release_runtime import ReleaseDali, install_qwen, load_qwen_release, qwen_banks, qwen_delta, qwen_gate
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .qwen36_grouped_24g import enforce
    from .qwen36_grouped_runtime import load_model
    from .qwen36_spec import EXPERTS, TOP_K
    from .token_endpoint_timing import clock_scope, hf_endpoints

    guard = SampledMemoryGuard(nvml_snapshot, enforce, run.job['lease_path'],
                               fault_path=run.attempt/'memory_fault.json').start()
    lifetime.callback(guard.stop)
    lifetime.enter_context(torch.inference_mode())
    lifetime.enter_context(hf_endpoints())
    release = load_qwen_release()
    model, modules, tokenizer, metadata = load_model(Path(run.cfg['model_directory']), guard)
    residual, samples = qwen_delta(torch, model, modules, guard)
    banks = qwen_banks(torch, modules, release, guard)
    gates = tuple(partial(qwen_gate, block) for _, _, block, _ in modules.values())
    pipeline = ReleaseDali(model, release, banks, gates, residual, EXPERTS, TOP_K,
                           run.cfg['slots_per_layer'], 0, run.attempt)
    lifetime.enter_context(install_qwen(model, modules, pipeline))
    eos = model.generation_config.eos_token_id
    eos = tuple(eos) if isinstance(eos, (tuple, list)) else (eos,)

    def measure(row, index, maximum):
        start = perf_counter_ns()
        ids = tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)
        if not 0 < len(ids) <= 1024:
            raise ValueError('A frozen Qwen input exceeded the supported prefill geometry')
        input_ids = torch.tensor([ids], dtype=torch.long, device='cuda')
        reset_request_state(model)
        with pipeline.request(index), clock_scope() as clock:
            result = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    generation_config=generation_config(model, maximum))
            tokens = result.sequences[0, len(ids):].tolist()
        completed = perf_counter_ns()
        clock.metrics(tokens, completed)
        native, quality = pipeline.quality(len(tokens)-1)
        halt = 'eos' if tokens[-1] in eos else 'length'
        return dict(finish(start, clock.start, clock.first[0], clock.last[0], completed,
                           pipeline.decode_start, tokens, halt, quality, native), input_ids=ids)

    return measure, dict(metadata, calibration_tokens=samples, weights=run.cfg['weights'])


def run_engine(run, lifetime):
    checked_outputs(author.MOUNT, run.cfg['vendor_files'])
    if run.family == 'deepseek' and (author.MOUNT/author.GGUF).stat().st_size != run.cfg['gguf_bytes']:
        raise ValueError('The DeepSeek DALI weight file differs from the accepted one')
    if any(not 0 < len(row['input_ids']) <= 512 for row in run.rows):
        raise ValueError('The fixed DALI stream requires a single prefill forward')
    measure, setup = (measure_deep if run.family == 'deepseek' else measure_qwen)(run, lifetime)
    atomic_json(run.attempt/'setup.json', setup)
    run.guard()
    for row in run.pending:
        measured = measure(row, run.index, run.cfg['max_new_tokens'])
        if run.cfg['policy'] == 'smoke':
            repeated = measure(row, run.index, run.cfg['max_new_tokens'])
            keys = ('generated_ids', 'stop_reason', 'native_sha256', 'dali_layers')
            if not measured['decode_steps'] or any(measured[key] != repeated[key] for key in keys):
                raise ValueError(f'The released DALI route or generation changed across smoke repeats for {row["id"]}')
        run.save(dict(measured, id=row['id'], category=row['category'], input_ids_sha256=row['input_ids_sha256']))


def stage(family, policy, cfg):
    from .retrace_hyperparams import recover_completed
    from .six_method_ttft_80 import mounts

    label = f'dali-release-{policy}-{family}'
    proof = folder(family, policy)/'measurement.json'
    job = dict(stage=label, policy=policy, arm='dali', round=0, binding=digest(cfg), family=family, method='dali')
    recover = rebind(recover_completed, TIMING_REQUESTS=cfg['requests'])
    run_stage = _derive(stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover(path,job,proof)):"),
        ("                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         '                return accept(path)'),
    ), ROOT=ROOT/policy, EXECUTION=EXECUTION, budget=reserve, publish=partial(progress, family, 'dali'),
       model_path=Path(cfg['model_directory']), recover=recover)
    progress(family, 'dali', 'waiting_for_gpu', policy=policy, total=cfg['requests'])
    with mounts('dali'):
        run_stage(label, proof, None, gpu=True, job=job)


def metrics(family, policy):
    from .speculating_experts import usable

    where = folder(family, policy)
    proof, owner = where/'measurement.json', ROOT/policy/'owners'/f'dali-release-{policy}-{family}.json'
    if not owner.exists():
        return None
    path = Path(read_json(owner)['attempt'])
    cfg, verified = read_json(where/'config.json'), read_json(proof)
    if (not verified['passed'] or read_json(owner)['sha256'] != sha_file(proof) or not usable(path, True)
            or verified['binding'] != digest(cfg) or verified['requests'] != cfg['requests']
            or verified['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError(f'Unverified DALI run for {family}/{policy}')
    checked_outputs(where, verified['files'])
    rows = queue.completed_rows(where, inputs(policy)[0], digest(cfg))
    if len(rows) != cfg['requests']:
        raise ValueError('DALI result coverage changed')
    decoded = [row for row in rows if row['decode_steps']]
    main = [row for row in decoded if row['decode_steps'] > 1]
    def quality(key, denominator):
        return 100 * fmean(fmean(l[key] for l in row['dali_layers']) / denominator(row) for row in main) if main else None
    return dict(requests=len(rows), recall=quality('main_hits', lambda r: (r['decode_steps']-1)*cfg['top_k']),
                exact=quality('main_exact', lambda r: r['decode_steps']-1),
                prefill_ms=fmean(r['prefill_ms'] for r in rows), setup_ms=fmean(r['setup_ms'] for r in rows),
                ttft_ms=fmean(r['service_ttft_ms'] for r in rows), tpot_ms=fmean(r['tpot_ms'] for r in decoded),
                decode_ms_per_token=fmean(r['decode_ms']/r['decode_steps'] for r in decoded),
                tokens_per_second=1000 * sum(r['decode_steps'] for r in decoded) / sum(r['decode_ms'] for r in decoded),
                service_ms=fmean(r['service_ms'] for r in rows), peak_bytes=verified['peak_sample_bytes'])


def report():
    results = {model: result for model in SLOTS if (result := metrics(model, 'timing')) is not None}
    out = ROOT/'report'
    atomic_json(out/'metrics.json', results)
    lines = ['# 两模型 DALI 作者源码对齐复测', '',
             '使用同一冻结顺序的 WildChat 1600 题。DeepSeek 保留 Q4_0 和 Marlin INT4，'
             'Qwen3.6 保留 BF16 原权重和原生 Qwen 注意力。两者共用作者 CUDA 贪心分派、'
             '下一层残差预测、按工作量预取前四及每四步最多更新八位专家的层内缓存。', '',
             '主准确率取真实运行的完整预测专家集合，排除首个 decode 步，目标覆盖 DeepSeek 物理层 2–26 '
             '和 Qwen 物理层 1–39。服务 TTFT 与完整请求计入冷缓存填充，Prefill 从缓存准备完成算起。', '',
             '| 模型 | 题数 | Recall@K | 完整 Top-K | Prefill ms | Decode ms/Token | Token/s | 服务 TTFT ms | TPOT ms | 完整请求 s |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family, row in results.items():
        lines.append(f"| {queue.MODELS[family][0]} | {row['requests']} | {row['recall']:.2f}% | {row['exact']:.2f}% | "
                     f"{row['prefill_ms']:.3f} | {row['decode_ms_per_token']:.3f} | {row['tokens_per_second']:.2f} | "
                     f"{row['ttft_ms']:.3f} | {row['tpot_ms']:.3f} | {row['service_ms']/1000:.3f} |")
    temp = out/'summary.tmp'
    temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temp.replace(out/'summary.md')
    return results


def run():
    from .retrace_hyperparams import freeze

    queue.require_controller_limits()
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT/'complete.json'
        if complete.exists():
            checked_outputs(ROOT, read_json(complete)['files'])
            return
        reserve(32 << 20)
        cfg = configuration()
        freeze(ROOT/'config.json', cfg)
        snapshot = EXECUTION/'source'
        snapshot.mkdir(exist_ok=True)
        for path in SOURCES:
            target = snapshot/path.name
            if not target.exists():
                shutil.copyfile(path, target)
        checked_outputs(snapshot, cfg['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
        progress(None, 'dali', 'cpu_contract')
        try:
            cpu_stage()
        except Exception as error:
            progress(None, 'dali', 'interrupted', policy='cpu_contract', error=repr(error))
            raise
        for policy in ('smoke', 'timing'):
            for family in ('qwen', 'deepseek') if policy == 'smoke' else SLOTS:
                spec = case_config(family, policy, cfg)
                freeze(folder(family, policy)/'config.json', spec)
                try:
                    stage(family, policy, spec)
                    if metrics(family, policy) is None:
                        raise ValueError('DALI scientific or resource release receipt is missing')
                except Exception as error:
                    progress(family, 'dali', 'interrupted', policy=policy, error=repr(error))
                    raise
                if policy == 'timing':
                    report()
        files = ('config.json', 'cpu_contract.json', 'REPRODUCE.txt', 'report/metrics.json', 'report/summary.md')
        atomic_json(complete, dict(passed=True, requests=2*COUNT, at=now(), storage=reserve(),
                                   files={name: sha_file(ROOT/name) for name in files}))
        progress(None, 'dali', 'complete', total=2*COUNT)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'engine', 'status', 'report',
                                           'build-contract', 'cpu-contract'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        audit = configuration()
        print(dict(past_completed=tuple(audit['previous']), settings=audit['geometry'],
                   archive_sha256=audit['archive_sha256'], storage=reserve(32 << 20)))
    elif args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report()
    elif args.action == 'cpu-contract':
        cpu_contract()
    elif args.action == 'build-contract':
        build_contract()
    elif args.action == 'status':
        status = ROOT/'status.json'
        print(dict(state=read_json(status) if status.exists() else None,
                   completed={f'{family}/{policy}': len(tuple((folder(family, policy)/'requests').glob('*.json')))
                              for policy in ('smoke', 'timing') for family in SLOTS}))
    else:
        with workspace(read_json(args.job)['policy']):
            if args.action == 'worker':
                worker(args.job)
            else:
                rebind(base.engine, Requests=Requests, deep_engine=run_engine, qwen_engine=run_engine)(args.job)


if __name__ == '__main__':
    main()
