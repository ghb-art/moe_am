"""Measure demand-only LRU for the matched eight-request residual sweep."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
import sys
from time import monotonic

from paper80_v2.resident import _derive

from . import residual_anchor_bench, residual_group_sweep_ours as sweep, residual_group_sweep_replay
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .residual_anchor_report import paired


ROOT = sweep.ROOT.with_name('deepseek_residual_group_sweep_demand_v1')
EXECUTION = sweep.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_group_sweep_demand'
UNIT = 'moe-residual-group-sweep-demand-20261127-v1'
SOURCES = (Path(__file__),)
publish = _derive(residual_anchor_bench.publish, (), ROOT=ROOT)
budget = _derive(residual_group_sweep_replay.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    path = sweep.ROOT/'config.json'
    parent = read_json(path)
    seal = read_json(sweep.ROOT/'complete.json')
    if not seal['passed'] or parent != sweep.configuration():
        raise ValueError('The matching self-hosted sweep differs')
    checked_outputs(sweep.ROOT, seal['files'])
    checked_outputs(sweep.ROOT, read_json(sweep.ROOT/'measurement.json')['files'])
    return dict(parent, plan={'lru': []}, order=['lru'], new_prefetch_copies_inflight=0,
                parent_config_sha256=sha_file(path), parent_seal=sha_file(sweep.ROOT/'complete.json'),
                sources={**parent['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def worker(path):
    from .local_single_thread_worker import configure_environment

    configure_environment({'threads': 1})
    import torch
    from . import cache_transfer_probe as probe, paper1600_model, paper1600_prefill, paper1600_system_worker
    from . import prefetch_cache_fast, prefetch_hotpath, prefetch_native_h2d, prefetch_p75_cache
    from . import prefetch_transfer_finish, warm_block_native_ids
    from .cache_ablation_gpu import _apply_precision
    from .cache_followup_live import original_inputs
    from .collector import json_native_info
    from .cpu_prefetch_live import run as demand
    from .cpu_shared_completion import installed as shared
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .layer_ahead_13g import execution
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .paper1600_cleanup import close_resources
    from .residual_group_sweep_ours_runtime import layout_scope
    from .shared_during_copy import cache_binding, SharedDuringCopies
    from .wildchat_oneahead_metadata import canonicalize_setup_keys

    config, job = read_json(ROOT/'config.json'), read_json(path)
    if (job['binding'] != digest(config) or torch.__version__ != '2.11.0+cu130'
            or any(sha_file(Path(__file__).with_name(name)) != check for name, check in config['sources'].items())):
        raise ValueError('The admitted demand comparison changed')
    lease = job['lease_path']
    guard = lambda: check_lease(lease)
    guard()
    torch.set_num_threads(1)
    _apply_precision(torch)
    model_job, (rows, metadata, refroot, _) = original_inputs('demand', 'residual_lru_'+job['attempt_nonce'][:12], lease)
    if [r['id'] for r in rows] != config['full_ids']:
        raise ValueError('The reference inputs changed')
    rows = rows[:config['timing_requests']]
    records = [paper1600_system_worker._reference_for(
        row, metadata[row['id']], refroot, 'demand', torch)[0] for row in rows]
    parent = read_json(sweep.ROOT/'config.json')
    expected = {phase: sweep.cell(parent, phase, '6544') for phase in ('smoke','timing')}
    started = monotonic()
    files = {}
    with prefetch_p75_cache.memory_target(), layout_scope(), cache_binding():
        sampler = SampledMemoryGuard(probe.nvml_snapshot, probe.enforce_device_limit, lease,
            interval=.5, stale_after=3., fault_path=ROOT/'memory_fault.json').start()
        ctx = None
        try:
            with execution('l1', torch), shared():
                ctx, layout, plan, cap, move, _, _, setup = paper1600_model.build(
                    model_job, sampler, arm='demand',
                    records={r['id']: r for r in rows}, metadata={r['id']: metadata[r['id']] for r in rows})
            if (ctx.cpu_history is not None or ctx.expert_slot_engine.slot_count != config['expert_slots']
                    or plan.cache_payload_bytes != config['expert_quota_bytes']
                    or cap.total_process_target_bytes != config['gpu_sample_bytes']
                    or cap.allocator_limit_bytes != config['allocator_bytes']
                    or setup['allocation']['resident_layers'] or ctx.resident_initialization['experts']):
                raise ValueError('Demand LRU placement differs from the four prefetch arms')
            compute = SharedDuringCopies(torch, ctx.model, ctx.modules, ctx.model_stream)
            h2d = prefetch_native_h2d.load()
            setup.update(resident_layers=[], engine=config['engine'], predictor_history=None,
                         setup_wall_seconds=monotonic()-started, expert_slot_counts=config['expert_slot_counts'])
            setup_path = ROOT/'attempts'/job['attempt_nonce']/'setup.json'
            atomic_json(setup_path, json_native_info(canonicalize_setup_keys(setup)))
            files[str(setup_path.relative_to(ROOT))] = sha_file(setup_path)

            for phase, references in expected.items():
                ctx.expert_slot_engine.reset_stream()
                for i, reference in enumerate(references):
                    guard()
                    record = records[i]
                    atomic_json(ROOT/'progress.json', dict(phase=phase, complete=i, total=len(references), updated=now()))
                    with ExitStack() as scopes:
                        ids = scopes.enter_context(warm_block_native_ids.dispatch(reuse=True))
                        scopes.enter_context(execution('demand', torch))
                        scopes.enter_context(shared())
                        scopes.enter_context(paper1600_prefill.installed())
                        scopes.enter_context(prefetch_native_h2d.installed(ctx, module=h2d))
                        scopes.enter_context(prefetch_transfer_finish.installed(True))
                        scopes.enter_context(prefetch_cache_fast.installed(True))
                        scopes.enter_context(prefetch_hotpath.installed(True))
                        scopes.enter_context(ids.install_capture())
                        scopes.enter_context(compute.installed(audit=False))
                        result = demand(ctx, layout, plan, cap, move, sampler, record, metadata[record['id']],
                                        mode='demand', maximum=9 if phase == 'smoke' else 65)
                        steps = result['decode_steps']
                        compute.validate(steps)
                    copies = result['transfers']
                    storage = ctx.expert_slot_engine.snapshot_metadata()['slots']
                    item = dict(id=record['id'], category=record['category'], decode_steps=steps,
                        native_sha256=result['native_expert_sha256'], generated_ids=result['generated_token_ids'],
                        stop_reason=result['stop_reason'], decode_ms_per_token=result['decode_ms']/steps,
                        request_ms=result['request_ms'], prefill_ms=result['prefill_ms'], tail_ms=result['tail_drain_ms'],
                        decode_demand_copies=sum(t['phase']=='decode' for t in copies),
                        layer1_prefill_copies=sum(t['phase']=='prefill' and t['layer']==1 for t in copies),
                        layer1_demand_copies=sum(t['phase']=='decode' and t['layer']==1 for t in copies),
                        layer1_residents_after=sum(k is not None and k[0]==1 for k,_,_ in storage))
                    if (any(item[k]!=reference[k] for k in ('id','decode_steps','native_sha256','generated_ids','stop_reason'))
                            or result['prediction_events'] or result['gate_events']
                            or any(t['kind']!='demand' for t in copies)
                            or not 0 < item['layer1_residents_after'] <= 35
                            or (i==0 and not item['layer1_prefill_copies'])):
                        raise ValueError('Demand-only execution changed the matched workload or its cache')
                    output = ROOT/phase/f'{i:03d}.json'
                    atomic_json(output, item)
                    files[str(output.relative_to(ROOT))] = sha_file(output)
                    print(f'{phase} demand LRU {i+1}/{len(references)}', flush=True)
                atomic_json(ROOT/'progress.json', dict(phase=phase, complete=len(references),
                    total=len(references), updated=now()))
            peak = sampler.max_device_used_bytes
        finally:
            close_resources(ctx, sampler, sys.exception(), close_slots=close_persistent_slots)
    guard()
    identity = {k: job[k] for k in ('stage','arm','policy','round','binding')}
    count = len(rows)
    atomic_json(ROOT/'measurement.json', dict(**identity, passed=True, files=files, requests=count,
        peak_sample_bytes=peak, seconds=monotonic()-started))
    atomic_json(job['completion_hint'], dict(nonce=job['attempt_nonce'], identity=job['identity'],
        stage=job['hint_stage'], resources_closed=True, completed=count, at=now()))


def report(config):
    measurement = read_json(ROOT/'measurement.json')
    checked_outputs(ROOT, measurement['files'])
    rows = [read_json(ROOT/'timing'/f'{i:03d}.json') for i in range(config['timing_requests'])]
    if not measurement['passed'] or measurement['binding']!=digest(config) or measurement['requests']!=len(rows):
        raise ValueError('Incomplete demand-only timing')
    parent = read_json(sweep.ROOT/'config.json')
    fields = ('request_ms','decode_ms_per_token','prefill_ms','tail_ms','decode_demand_copies','layer1_demand_copies')
    own = {k: fmean(r[k] for r in rows) for k in fields}
    comparisons = {}
    lines = ['# 同条件按需 LRU 对照', '',
        '自研引擎，24 GB 显存采样目标，895 个分层 LRU 槽，首个 MoE 层分配 35 槽。每组从空缓存启动，组内跨请求保留映射。',
        '同一批八道 WildChat 题。四个预取组沿用已封存的同设置结果，按需 LRU 补跑一轮。逐题核对真实路由、生成和停止原因。',
        '', '| 方法 | Decode ms/Token | 完整请求 ms | Decode 总专家复制/题 | 对按需 LRU 的 Decode 差值 |',
        '|---|---:|---:|---:|---:|',
        f"| 按需 LRU | {own['decode_ms_per_token']:.3f} | {own['request_ms']:.2f} | {own['decode_demand_copies']:.1f} | — |"]
    from .residual_group_sweep_report import METHODS
    for method, label in METHODS.items():
        group = sweep.cell(parent, 'timing', method)
        matched = list(zip(group, rows, strict=True))
        if any(a['id']!=b['id'] or a['native_sha256']!=b['native_sha256']
                or a['generated_ids']!=b['generated_ids'] or a['stop_reason']!=b['stop_reason'] for a,b in matched):
            raise ValueError('Demand and prefetch requests are not aligned')
        contrasts = {k: paired([(a['category'], a[k]-b[k]) for a,b in matched], stratified=False)
                     for k in ('request_ms','decode_ms_per_token')}
        comparisons[method] = contrasts
        delta = contrasts['decode_ms_per_token']
        lines.append(f"| {label} | {fmean(r['decode_ms_per_token'] for r in group):.3f} | "
            f"{fmean(r['request_ms'] for r in group):.2f} | "
            f"{fmean(r['decode_demand_copies']+r['decode_prefetch_copies'] for r in group):.1f} | "
            f"{delta['difference']:+.3f} [{delta['low']:+.3f}, {delta['high']:+.3f}] |")
    lines += ['', '区间采用 2,000 次整题配对重采样。跨轮差值包含运行时波动。']
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    write_csv(folder/'timing_by_request.csv', [dict(id=r['id'], category=r['category'], decode_steps=r['decode_steps'],
        **{k:r[k] for k in fields}) for r in rows])
    atomic_json(folder/'metrics.json', dict(demand=own, comparisons=comparisons,
        gpu_sample_peak=measurement['peak_sample_bytes'], requests=len(rows)))
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir() if p.is_file()}


control = _derive(sweep.control, (
    ("arm='ours_residual_group_sweep'", "arm='ours_residual_lru'"),
    ("attempt('ours_residual_group_sweep',", "attempt('ours_residual_lru',"),
), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, UNIT=UNIT, SOURCES=SOURCES,
   configuration=configuration, report=report, budget=budget, publish=publish)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run','worker','status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action=='run':
        control()
    elif args.action=='worker':
        worker(args.job)
    else:
        for name in ('status.json','progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
