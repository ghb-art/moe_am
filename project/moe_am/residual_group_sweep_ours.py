"""Retest the four early-residual plans with our ordinary layer-local LRU."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import sys
from time import monotonic

from paper80_v2.resident import _derive

from . import residual_anchor_bench, residual_group_sweep as previous
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .residual_group_sweep_core import PLANS
from .residual_group_sweep_ours_runtime import COUNTS, SLOTS


ROOT = previous.ROOT.with_name('deepseek_residual_group_sweep_ours_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_group_sweep_ours'
UNIT = 'moe-residual-group-sweep-ours-20261127-v1'
ORDER = tuple(method for phase, method in previous.SEQUENCE if phase == 'timing0')
SOURCES = (Path(__file__), Path(__file__).with_name('residual_group_sweep_ours_runtime.py'))
publish = _derive(residual_anchor_bench.publish, (), ROOT=ROOT)
budget = _derive(previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    from .paper1600_run_control import ROOT as paper, MODEL_PATH

    old = previous.ROOT
    receipt, cfg = (read_json(old/name) for name in ('complete.json', 'config.json'))
    checked_outputs(old, receipt['files'])
    checked_outputs(old, read_json(old/'measurement.json')['files'])
    if (not receipt['passed'] or receipt['config_sha256'] != sha_file(old/'config.json')
            or sha_file(paper/'inputs/repeat80.jsonl') != cfg['input_sha256']
            or sha_file(Path(MODEL_PATH)/'.moe_am_verified.json') != cfg['model_receipt_sha256']
            or cfg['plans'] != {name: list(p.caps) for name, p in PLANS.items()}):
        raise ValueError('The prior four-arm experiment or model differs')
    previous.replay_proof()
    return dict(
        engine='native Transformers + project layer-local expert slots',
        expert_slot_counts={str(k): v for k, v in COUNTS.items()}, expert_slots=SLOTS,
        expert_quota_bytes=cfg['expert_quota_bytes'], resident_layers=[],
        warm_across_requests=True, new_prefetch_copies_inflight=1, order=list(ORDER),
        smoke_requests=cfg['smoke_requests'], timing_requests=cfg['timing_requests'],
        timing_rounds=cfg['timing_rounds'], full_ids=cfg['full_ids'],
        plan=cfg['plans'], anchor_sources=cfg['anchor_sources'], predictor=cfg['predictor'],
        gpu_sample_bytes=cfg['gpu_sample_bytes'], allocator_bytes=cfg['torch_allocator_bytes'],
        original_replay_sha256=cfg['replay_from'], original_seal_sha256=sha_file(old/'complete.json'),
        model_revision=cfg['model_revision'], input_sha256=cfg['input_sha256'],
        sources={p.name: sha_file(p) for p in (*SOURCES, *previous.SOURCES)})


def cell(config, phase, method):
    path = ROOT/phase/method
    receipt = read_json(path/'complete.json')
    checked_outputs(path, receipt['files'])
    rows = [read_json(path/name) for name in sorted(receipt['files'])]
    size = config['smoke_requests' if phase == 'smoke' else 'timing_requests']
    plan = PLANS[method]
    if (receipt['binding'] != digest(config) or not receipt['passed'] or len(rows) != size
            or [r['id'] for r in rows] != config['full_ids'][:size]
            or not all(r['decode_steps'] > 0 and r['queue']['anchor_queries'] == len(plan.anchors)*r['decode_steps']
            and r['queue']['input_d2h_bytes'] == (54+len(plan.inputs))*4096*r['decode_steps']
            and r['queue']['bf16_residual_checks'] == (len(plan.anchors)*r['decode_steps'] if phase == 'smoke' else 0)
            for r in rows)):
        raise ValueError(f'Wrong or incomplete coverage for {phase}/{method}')
    return rows


def pairs_identical(cells, phase):
    reference = cells['6544']
    for name, rows in cells.items():
        for r, ref in zip(rows, reference, strict=True):
            if any(r[k] != ref[k] for k in ('generated_ids', 'native_sha256', 'stop_reason')):
                raise ValueError(f'Native routes or generation differ for {phase}/{name}/{r["id"]}')
            if name in ('6544', '6788') and r['forecast_sha256'] != ref['forecast_sha256']:
                raise ValueError('Changing the offer width altered the top six predictions')


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from . import cache_transfer_probe, paper1600_model, paper1600_system_worker as system
    from . import prefetch_p75_cache, prefetch_native_h2d
    from . import residual_group_sweep_ours_runtime as live
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .collector import json_native_info
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .paper1600_run_control import MODEL_PATH
    from .residual_group_sweep_core import load_predictors
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .wildchat_oneahead_metadata import canonicalize_setup_keys

    config = read_json(ROOT/'config.json')
    job = read_json(path)
    if (job['binding'] != digest(config) or torch.__version__ != '2.11.0+cu130'
            or any(sha_file(Path(__file__).with_name(name)) != h for name, h in config['sources'].items())):
        raise ValueError('The admitted local engine experiment differs')
    lease = job['lease_path']
    guard = lambda: check_lease(lease)
    guard()
    torch.set_num_threads(1)
    _apply_precision(torch)
    model_job, (rows, metadata, refroot, _) = original_inputs(
        'local', 'residual_ours_'+job['attempt_nonce'][:12], lease)
    if [row['id'] for row in rows] != config['full_ids']:
        raise ValueError('The native reference stream uses different requests')
    chosen = rows[:config['timing_requests']]
    records = [system._reference_for(row, metadata[row['id']], refroot, 'demand', torch)[0] for row in chosen]
    start = monotonic()
    files = {}
    with ExitStack() as scopes:
        scopes.enter_context(prefetch_p75_cache.memory_target())
        scopes.enter_context(live.layout_scope())
        scopes.enter_context(cache_binding())
        predictors = scopes.enter_context(load_predictors(
            config['predictor'], Path(MODEL_PATH), guard, budget, rows, ORDER))
        history_seconds = monotonic()-start
        sampler = SampledMemoryGuard(cache_transfer_probe.nvml_snapshot, cache_transfer_probe.enforce_device_limit,
            lease, interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, setup = paper1600_model.build(
                    model_job, sampler, arm='demand',
                    records={r['id']: r for r in chosen}, metadata={r['id']: metadata[r['id']] for r in chosen})
            if (plan.cache_payload_bytes != config['expert_quota_bytes']
                    or cap.total_process_target_bytes != config['gpu_sample_bytes']
                    or cap.allocator_limit_bytes != config['allocator_bytes']
                    or ctx.expert_slot_engine.slot_count != config['expert_slots']
                    or setup['allocation']['resident_layers'] != [] or ctx.resident_initialization['experts']):
                raise ValueError('Model allocation differs from the 24 GB ordinary cache')
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            components = sampler, layout, plan, cap, move, compute, prefetch_native_h2d.load(), live.request_runner()
            setup.update(resident_layers=[], history_seconds=history_seconds, engine=config['engine'],
                         setup_wall_seconds=monotonic()-start, expert_slot_counts=config['expert_slot_counts'],
                         predictor_history=[384,64])
            setup_path = ROOT/'attempts'/job['attempt_nonce']/'setup.json'
            budget(1 << 20)
            atomic_json(setup_path, json_native_info(canonicalize_setup_keys(setup)))
            files[str(setup_path.relative_to(ROOT))] = sha_file(setup_path)

            def measure(phase, method, count):
                folder = ROOT/phase/method
                complete = folder/'complete.json'
                if not complete.is_file():
                    ctx.expert_slot_engine.reset_stream()
                    short = phase == 'smoke'
                    p = predictors[method] if not short else live.fresh(predictors[method])
                    Buffer, Capture = live.capture_types(p.plan)
                    pool = Buffer(torch, short)
                    ctx.prediction_stream = pool.stream
                    hashes = {}
                    for i, row in enumerate(chosen[:count]):
                        guard()
                        atomic_json(ROOT/'progress.json', dict(phase=phase, method=method,
                            completed=i, total=count, updated=now()))
                        result = live.measure_request(ctx, components, records[i],
                            metadata[row['id']], records[i]['expert_ids'], maximum=9 if short else 65,
                            buffers=(pool, Capture), predictor=p, smoke=short)
                        item = live.summarize(p.plan, row, result)
                        item['forecast_sha256'] = digest([r['ranked_prediction_ids'] for r in result['gate_events']])
                        storage = ctx.expert_slot_engine.snapshot_metadata()['slots']
                        item['layer1_residents_after'] = sum(key is not None and key[0] == 1 for key, _, _ in storage)
                        if not 0 < item['layer1_residents_after'] <= COUNTS[1]:
                            raise ValueError('The first MoE layer did not use its normal LRU partition')
                        if i == 0:
                            item['layer1_prefill_copies'] = sum(t['layer'] == 1 and t['phase'] == 'prefill'
                                and t['kind'] == 'demand' for t in result['transfers'])
                            if not item['layer1_prefill_copies']:
                                raise ValueError('The first MoE layer did not start empty')
                        output = folder/f'{i:03d}.json'
                        budget(1 << 16)
                        atomic_json(output, item)
                        hashes[output.name] = sha_file(output)
                        print(f'{phase} {method} {i+1}/{count}', flush=True)
                    atomic_json(complete, dict(passed=True, binding=digest(config), files=hashes))
                observed = cell(config, phase, method)
                files[str(complete.relative_to(ROOT))] = sha_file(complete)
                return observed

            short = {m: measure('smoke', m, config['smoke_requests']) for m in ORDER}
            pairs_identical(short, 'smoke')
            measured = {m: measure('timing', m, config['timing_requests']) for m in ORDER}
            pairs_identical(measured, 'timing')
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    receipt = {k: job[k] for k in ('stage', 'arm', 'policy', 'round', 'binding')}
    count = sum(map(len, measured.values()))
    atomic_json(ROOT/'measurement.json', dict(**receipt, passed=True, files=files, requests=count,
        seconds=monotonic()-start, peak_sample_bytes=peak))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=count, at=now()))


def report(config):
    from .residual_group_sweep_report import METHODS
    from .residual_anchor_report import paired

    old = read_json(previous.ROOT/'report/metrics.json')
    measured = {m: cell(config, 'timing', m) for m in ORDER}
    pairs_identical(measured, 'timing')
    fields = ('request_ms', 'decode_ms_per_token', 'prefill_ms', 'tail_ms',
              'decode_demand_copies', 'decode_prefetch_copies', 'layer1_demand_copies')
    timing, pairs, rows, accuracy = {}, {}, [], {}
    for method, runs in measured.items():
        timing[method] = {k: fmean(r[k] for r in runs) for k in fields}
        for r in runs:
            rows.append(dict(method=method, id=r['id'], steps=r['decode_steps'], **{k:r[k] for k in fields}))
        if method != '6544':
            pairs[method] = {field: paired([(r['category'], r[field]-ref[field]) for r, ref in
                                           zip(runs, measured['6544'], strict=True)], stratified=False)
                             for field in ('request_ms', 'decode_ms_per_token')}
        accuracy[method] = {scope: {name: fmean(
            fmean(q[key]*100/(den*q['events']) for q in r['quality'] if q['first'] == first)
            for r in runs) for name, key, den in (
                ('recall_at_6','hits',6), ('exact_top6','exact',1), ('candidate_coverage','offer_hits',6),
                ('all_native_6_offered','offer_all',1))}
            for scope, first in (('main',0), ('first',1))}

    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', rows)
    write_csv(out/'live_accuracy_by_request_layer.csv', [dict(method=m, id=r['id'], **q)
        for m, runs in measured.items() for r in runs for q in r['quality']])
    atomic_json(out/'metrics.json', dict(live_accuracy=accuracy, timing=timing, timing_paired=pairs,
        replay_80=old['accuracy'], prior_infinity_timing=old['timing'],
        peak_sample_bytes=read_json(ROOT/'measurement.json')['peak_sample_bytes']))
    lines = [
        '# 自研引擎的四组提前残差预测对照', '',
        '相同 8 道 WildChat 知识类题，每组一轮。组内跨请求保留专家缓存和细库。首组从空缓存出发，预填充正常加载专家。',
        '24 GB 显存采样目标，895 个槽。各层按普通 LRU 管理，第 1–11 层各 35 个槽，第 12–26 层各 34 个。',
        '第一个 MoE 层由真实路由按需加载。四组继续预测物理层 2–26，单 H2D 流、整专家搬运、最多一笔预取在途。',
        '线上准确率来自真机原生专家选择，排除首 decode。原 80 题固定轨迹回放见 metrics.json。', '',
        '| 方法 | 线上 Recall@6 | 完整 Top-6 | 候选覆盖 | Decode ms/Token | 完整请求 ms | 按需／预取复制每题 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in PLANS:
        a, s = accuracy[m]['main'], timing[m]
        lines.append(f"| {METHODS[m]} | {a['recall_at_6']:.2f}% | {a['exact_top6']:.2f}% | "
                     f"{a['candidate_coverage']:.2f}% | {s['decode_ms_per_token']:.3f} | {s['request_ms']:.2f} | "
                     f"{s['decode_demand_copies']:.1f} / {s['decode_prefetch_copies']:.1f} |")
    lines += ['', '四组逐题核对生成 Token、停止原因、原生专家 ID。6788 与 6544 的前六名逐题一致。',
              '上轮 MoE-Infinity 使用全局 LRU 和不同的搬运队列。跨轮耗时差同时反映这些运行配置。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir() if p.is_file()}


def control():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = ROOT/'complete.json'
        if done.exists():
            checked_outputs(ROOT, read_json(done)['files'])
            return
        cfg, name = configuration(), ROOT/'config.json'
        if name.exists() and read_json(name) != cfg:
            raise ValueError('The running experiment configuration has changed')
        budget(8 << 20)
        atomic_json(name, cfg)
        source = EXECUTION/'source'
        source.mkdir(exist_ok=True)
        for p in SOURCES:
            shutil.copyfile(p, source/p.name)
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(previous.launch(ENTRY, UNIT))+'\n', encoding='utf-8')
        attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                          ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
        try:
            publish('waiting_for_idle_gpu')
            job = dict(stage='timing', arm='ours_residual_group_sweep', policy='lru', round=0, binding=digest(cfg))
            attempt('ours_residual_group_sweep', ROOT/'measurement.json', None, gpu=True, job=job)
            files = report(cfg)
            atomic_json(done, dict(passed=True, files=files, measurement_sha256=sha_file(ROOT/'measurement.json')))
            checked_outputs(ROOT, files)
            publish('complete', report=str(ROOT/'report/summary.md'))
        except BaseException as error:
            publish('interrupted', error=repr(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            p = ROOT/name
            if p.is_file():
                print(p.read_text())
