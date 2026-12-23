"""Guarded repeat of the Qwen3.6 WildChat 80 comparison with repaired ports."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import fmean
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
import fcntl
import json
import shlex
import shutil
import subprocess
import sys

from paper80_v2.resident import _derive

from . import qwen36_baseline_repairs as repairs, qwen36_group_live as grouped
from . import qwen36_wildchat_24g as original, qwen36_wildchat_author as author
from . import qwen36_spec as spec
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget as stream_budget


ROOT = original.ROOT.with_name('qwen36_wildchat_retest_80_v1')
EXECUTION = spec.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.qwen36_wildchat_retest'
UNIT = 'moe-qwen36-wildchat-retest-20261205'
METHODS = ('ours', 'finemoe', 'dali', 'infinity')
NAMES = dict(ours='我们的分组预测', finemoe='FineMoE', dali='DALI', infinity='MoE-Infinity')
DETAILS = dict(ours='第 0 层独立预测，其余每三层一组。粗库 384、LRU64，预测使用 Qwen 的原生 Top-8 标签。',
               finemoe='使用作者激活图、异步预测和全局缓存。Qwen 权重从常驻 pinned CPU 内存直传。',
               dali='保留 CPU/GPU 分派及热度换入规则。GPU 专家从 pinned 原权重直传。',
               infinity='使用作者 EAM、LFU 和原生分派。只提交下层的真实支持候选，使用作者的 decode Top-k 上限。')
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)
publish = rebind(original.publish, ROOT=ROOT)
requests = original.requests


def configuration(method):
    if method not in METHODS:
        raise ValueError('Unknown Qwen retest method')
    cfg = original.configuration(method)
    paths = [Path(__file__), Path(repairs.__file__)]
    cfg.update(retest=DETAILS[method], smoke=list(original.REQUEST_IDS[:2]))
    if method in ('ours', 'finemoe', 'dali'):
        paths.extend([Path(repairs.prefill.__file__), Path(repairs.decode.__file__)])
        cfg['pinned_checkpoint_master_bytes'] = spec.LAYERS * spec.EXPERTS * repairs.old.EXPERT_BYTES
    if method == 'ours':
        from . import qwen36_prefill_opt

        paths.extend((Path(grouped.__file__), Path(grouped.replay.__file__), Path(grouped.triplets.__file__),
                      Path(qwen36_prefill_opt.__file__)))
        pilot = grouped.triplets.ROOT / 'config.json'
        archived = read_json(pilot)
        if archived['groups'] != [list(g) for g in grouped.GROUPS] or archived['scale'] != grouped.replay.SCALE:
            raise ValueError('Qwen live grouping differs from the latest measured layout')
        cfg.update(groups=archived['groups'], grouping_sha256=sha_file(pilot), scale=archived['scale'],
                   sources=archived['sources'], fine=64, coarse=384, single_layer_accuracy=True,
                   prefetch_caps=grouped.CAPS)
        # JSON object keys are strings on both readback and publication.
        cfg['prefetch_caps'] = {str(k): v for k, v in cfg['prefetch_caps'].items()}
    if method == 'infinity':
        review = repairs.infinity.REVIEW
        paths.extend(review / path for path in ('moe_infinity/memory/expert_predictor.py',
                     'moe_infinity/memory/expert_tracer.py', 'moe_infinity/memory/expert_prefetcher.py',
                     'moe_infinity/utils/config.py', 'moe_infinity/distributed/expert_executor.py'))
        cfg.update(eam_scope='supported next-layer experts', native_eviction_policy='lfu',
                   legacy_executor_correction=False, fresh_timing_worker=True)
    cfg['source'].update({str(path): sha_file(path) for path in paths})
    return cfg


run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def build_engine(model, modules, method, attempt, guard, history):
    import torch

    scored = build_banks(model, modules, history, guard) if method == 'ours' else (None, None, None, None)
    pinned = repairs.prefill.pin_projections(modules, guard)
    if pinned != spec.LAYERS * spec.EXPERTS * repairs.old.EXPERT_BYTES:
        raise ValueError('Qwen pinned masters must cover both projections of every expert')
    if method == 'dali':
        backend = repairs.Dali(torch, model, modules, history, guard)
        engine = repairs.old.Standalone(model, modules, backend)
        return engine, scored, dict(backend.setup, host_pinned_expert_bytes=pinned, expert_direct_copy=True)

    from . import qwen36_finemoe_cache as cache, qwen36_wildchat_native as native

    binary = repairs.build_finemoe(cache.AUTHOR, attempt / 'native')
    sys.path.insert(0, str(cache.AUTHOR))
    extension = cache.install(binary)
    cache_instance = cache.construct(modules, extension, local=method == 'ours')
    if method == 'ours':
        from .qwen36_prefill_opt import prompt_forward

        class RoutedGraph(grouped.Graph):
            _forward = prompt_forward

        engine = RoutedGraph(model, modules, cache_instance, extension, method)
        extension.set_decode_mode(cache_instance._native, 2)
    else:
        engine = native.GraphEngine(model, modules, cache_instance, extension, method)
        extension.set_decode_mode(cache_instance._native, 1)
    return engine, scored, dict(engine=DETAILS[method], host_pinned_expert_bytes=pinned,
                                pinned_staging_bytes=cache_instance.staging.nbytes,
                                slots=cache_instance.capacity, expert_direct_copy=True)


def build_banks(model, modules, history, guard):
    return grouped.build_banks(modules, model.config.text_config.rms_norm_eps, history, guard)


measure = _derive(original.measure, (
    ('result = model.generate(', 'generator = engine.moe if hasattr(engine, "moe") else model\n'
     '            result = generator.generate('),
    ('        from .qwen36_wildchat_native import quality\n', ''),
), quality=grouped.quality)


def verify_smoke(method, result, route, trace):
    from .qwen36_evaluate import load_record
    import torch

    expected = load_record(trace)['expert_ids'][:len(route)]
    tokens = read_json(trace['metadata_path'])['generated_token_ids'][:9]
    if tuple(route.shape) != tuple(expected.shape) or len(route) != 8:
        raise ValueError(f'{method}: incomplete Qwen real smoke')
    result.update(reference_tokens=result['generated_ids'] == tokens, reference_routes=torch.equal(route, expected),
                  native_shared_experts=int((route[..., None] == expected[..., None, :]).any(-1).sum()))
    if method in ('ours', 'finemoe') and not (result['reference_tokens'] and result['reference_routes']):
        raise ValueError(f'{method}: BF16 real smoke diverged from the reference')


def worker(path):
    from .local_single_thread_worker import configure_environment
    configure_environment({'threads': 1})
    import torch

    from .cache_transfer_probe import nvml_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .paper1600_cleanup import close_resources
    from .token_endpoint_timing import hf_endpoints

    job = read_json(path)
    method = job['arm']
    folder = ROOT / method
    cfg = read_json(folder / 'config.json')
    if cfg != configuration(method) or job['binding'] != digest(cfg):
        raise ValueError('The frozen Qwen configuration changed before launch')
    torch.set_num_threads(1)
    lease = job['lease_path']
    check_lease(lease)
    attempt = folder / 'attempts' / job['attempt_nonce']
    attempt.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    files = {}

    def save(path, item):
        budget(192 << 10)
        atomic_json(path, item)
        files[str(path.relative_to(folder))] = sha_file(path)

    def track(phase, completed, total):
        atomic_json(folder / 'progress.json', dict(phase=phase, completed=completed, total=total, updated=now()))

    sampler = SampledMemoryGuard(nvml_snapshot, original.prior.enforce, lease, interval=.5, stale_after=3.,
                                 fault_path=attempt / 'memory_fault.json').start()
    engine, n = None, 0
    smoke_ids = cfg['smoke'] if method != 'infinity' or job['policy'] == 'smoke' else ()
    try:
        track('load', 0, 80)
        labels, traces, history = original.prior.inputs()
        with (torch.no_grad() if method == 'infinity' else torch.inference_mode(), hf_endpoints()):
            track('engine', 0, 80)
            if method == 'infinity':
                model, tokenizer, setup, engine = repairs.load_infinity(sampler)
                scored = (None, None, None, None)
                setup.update(eam_decode_top_k=engine.policy.decode_prefetch_top_k, repaired_eam=True)
            else:
                model, modules, tokenizer, setup = original.prior.runtime.load_model(spec.MODEL_PATH, sampler)
                engine, scored, metadata = build_engine(model, modules, method, attempt, sampler, history)
                setup.update(metadata)
            scorer, bank, single_scorer, single_bank = scored
            sampler()
            setup.update(initialized_seconds=monotonic()-started, reserved_bytes=torch.cuda.memory_reserved())
            save(attempt / 'setup.json', setup)
            audit_bank = (grouped.GROUPED.history(scorer, ((bank.coarse_keys, bank.coarse_delta), bank.coarse_ids))
                          if bank is not None and smoke_ids else None)
            for i, rid in enumerate(smoke_ids):
                track('smoke', i, len(smoke_ids))
                prompt = labels[rid]
                result, route = measure(model, tokenizer, engine, scorer, bank, prompt, sampler, 9)
                verify_smoke(method, result, route, traces[rid])
                if audit_bank is not None:
                    cpu = grouped.replay_accuracy(engine, prompt, scorer, audit_bank, grouped.GROUPED)
                    if cpu['prediction_sha256'] != result['prediction_sha256']:
                        raise ValueError('Native grouped publication differs from causal CPU replay')
                    result['grouped_cpu_replay_equal'] = True
                save(attempt / f'smoke_{i}.json', result)
                print(f'{method} smoke {i + 1}/{len(smoke_ids)}', flush=True)
            if method != 'infinity':
                engine.cache.clear()
            if getattr(engine, 'maps', None) is not None:
                from .qwen36_wildchat_native import AuthorMaps

                engine.maps.close()
                engine.maps = AuthorMaps(engine.cache)
            if bank is not None:
                bank.clock.clear()
                bank.group.clear()
            if job['policy'] != 'smoke':
                for n, prompt in enumerate(requests(), 1):
                    track('timing', n-1, 80)
                    sampler()
                    item, _ = measure(model, tokenizer, engine, scorer, bank, prompt, sampler, cfg['max_new_tokens'])
                    if single_bank is not None:
                        began = monotonic()
                        item['single_accuracy'] = grouped.replay_accuracy(engine, prompt, single_scorer, single_bank)
                        item['single_accuracy_seconds'] = monotonic()-began
                    if method == 'infinity':
                        item['native_eam_calls'] = engine.predictions - engine.predictions_start
                        item['eam_offers'] = engine.eam_offers - engine.eam_offers_start
                        for phase in ('decode', 'prefill'):
                            item[f'expert_h2d_{phase}_copies'] = item.pop(f'{phase}_demand_copies')
                            item.pop(f'{phase}_prefetch_copies')
                    save(attempt / 'timing' / f'{n:03d}.json', item)
                    print(f'{method} WildChat {n}/80', flush=True)
    finally:
        close_resources(engine, sampler, sys.exception(), close_slots=lambda value: value.close())
    check_lease(lease)
    receipt = dict({key: job[key] for key in ('stage', 'arm', 'policy', 'round', 'binding')}, passed=True,
                   files=files, requests=n, seconds=monotonic()-started, peak_sample_bytes=sampler.max_device_used_bytes,
                   results=str(attempt), host_peak_bytes=int(Path('/sys/fs/cgroup/memory.peak').read_text()))
    atomic_json(folder / (job['policy'] + '.json'), receipt)
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
                stage=job['hint_stage'], resources_closed=True, completed=n+len(smoke_ids), at=now()))
    track('worker_finished', n, n)


def run_method(method, phase):
    from . import gamma_async_guard

    folder = ROOT / method
    path = folder / 'config.json'
    result = folder / (phase + '.json')
    cfg = read_json(path) if result.exists() else configuration(method)
    if path.is_file() and read_json(path) != cfg:
        raise ValueError(f'{method}: the saved configuration differs')
    if not path.exists():
        budget(32 << 20)
        atomic_json(path, cfg)
        snapshot = EXECUTION / 'source' / method
        snapshot.mkdir(parents=True, exist_ok=True)
        for source, stamp in cfg['source'].items():
            if Path(source).suffix != '.so':
                shutil.copyfile(source, snapshot / (stamp[:12] + '_' + Path(source).name))
    binding = digest(cfg)
    job = dict(stage=phase, arm=method, policy=phase, round=0, binding=binding)
    publish('waiting_for_idle_gpu', method=method, run_phase=phase)
    with author.guarded(method, gamma_async_guard.build_gpu_command):
        return run_stage(f'qw36-{method}-{phase}-{binding[:8]}', result, None, gpu=True, job=job)


def report():
    from . import qwen36_wildchat_report as original_report

    view = SimpleNamespace(ROOT=ROOT, METHODS=METHODS, NAMES=NAMES, requests=requests, budget=budget)
    load = rebind(original_report.load, base=view)
    path = rebind(original_report.report, base=view, load=load, DETAILS=DETAILS)()
    loaded = load('ours', [row['id'] for row in requests()])
    if loaded is None:
        return path
    rows = [row for row in loaded[0] if row['recall'] is not None]
    single = [row['single_accuracy'] for row in rows]
    quality = dict(requests=len(rows), grouped=fmean(row['recall'] for row in rows),
                   single=fmean(row['recall'] for row in single), grouped_exact=fmean(row['exact'] for row in rows),
                   single_exact=fmean(row['exact'] for row in single),
                   single_seconds=sum(row['single_accuracy_seconds'] for row in loaded[0]), groups=[])
    for i, group in enumerate(grouped.GROUPS):
        items = [row['groups'][i] for row in rows]
        width = len(group) * spec.TOP_K
        quality['groups'].append(dict(layers=group, recall=100*fmean(r['hits']/(r['main_steps']*width) for r in items),
            token_at_least_75=100*fmean(r['token_at_least_75']/r['main_steps'] for r in items)))
    atomic_json(path.parent / 'quality.json', quality)
    with path.open('a', encoding='utf-8') as stream:
        stream.write('\n## 同批请求的单层预测与分组预测\n\n')
        stream.write(f"有效请求 {len(rows)}/80。物理层 0–39 的 Recall@8 为分组 **{quality['grouped']:.2f}%**，"
                     f"逐层 **{quality['single']:.2f}%**。逐层回放使用同批真实残差，耗时另列。\n\n")
        stream.write('| 层组 | Recall@8 | Token 达到 75% |\n|---|---:|---:|\n')
        for group in quality['groups']:
            layers = group['layers']
            label = str(layers[0]) if len(layers) == 1 else f'{layers[0]}–{layers[-1]}'
            stream.write(f"| {label} | {group['recall']:.2f}% | {group['token_at_least_75']:.2f}% |\n")
        stream.write('\nDALI 使用 CPU 和 GPU 专家计算，MoE-Infinity 使用作者的 FP32 专家合并。'
                     '真实生成与路由的一致性见上表，跨引擎的时间差包含这些执行差异。\n')
    return path


def run():
    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget(64 << 20)
        (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n', encoding='utf-8')
        for method in METHODS:
            if method == 'infinity':
                run_method(method, 'smoke')
            run_method(method, 'timing')
            report()
        publish('complete', methods=METHODS, requests_per_method=80)


def launch_command():
    old = author.launch('finemoe', False)
    return [f'--unit={UNIT}' if part.startswith('--unit=') else ENTRY if part == author.ENTRY else part
            for part in old[:old.index('run')+1]]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(json.dumps({method: configuration(method) for method in METHODS}, indent=2, ensure_ascii=False))
    elif args.action == 'launch':
        for method in METHODS:
            configuration(method)
        budget(64 << 20)
        subprocess.run(launch_command(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    elif args.action == 'report':
        print(report())
    else:
        for path in (ROOT / 'status.json', *(ROOT / method / 'progress.json' for method in METHODS)):
            if path.exists():
                print(path.parent.name, read_json(path))


if __name__ == '__main__':
    main()
