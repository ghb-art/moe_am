"""Diagnose complete-token fine history on the fixed eight-group Top-6 path."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from paper80_v2.resident import _derive

from . import residual_prefetch_fill as baseline
from . import residual_history_overlap_probe as probe
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .residual_anchor_report import paired


previous = baseline.previous
ROOT = baseline.ROOT.with_name('deepseek_residual_history_overlap_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_history_overlap'
UNIT = 'moe-residual-history-overlap-20261127-v1'
SOURCES = (Path(__file__), Path(probe.__file__))
METHODS = ('normal', 'probe')
ORDERS = (METHODS, METHODS[::-1])
SIX = [6] * len(baseline.LAYERS)
CappedLayout = baseline.CappedLayout
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    folder = baseline.ROOT
    old, seal, measured = (read_json(folder/f'{name}.json') for name in ('config', 'complete', 'measurement'))
    owner = read_json(folder/'owners/residual_prefetch_fill.json')
    if (not seal['passed'] or not measured['passed'] or measured['binding'] != digest(old)
            or not usable(Path(owner['attempt']), True)
            or seal['measurement_sha256'] != owner['sha256']
            or sha_file(folder/'measurement.json') != owner['sha256']):
        raise ValueError('Expected the accepted eight-group Top-6 scan experiment')
    checked_outputs(folder, seal['files'])
    checked_outputs(folder, measured['files'])
    cohort = old['heldout_ids'][:8]
    old_rows = [read_json(folder/f'timing0/scan6/{i:03d}.json') for i in range(len(cohort))]
    if len({r['category'] for r in old_rows}) != 8 or [r['id'] for r in old_rows] != cohort:
        raise ValueError('Expected one original request from each of the eight categories')
    paths = (*SOURCES, *baseline.SOURCES, Path(probe.make_capture.__code__.co_filename),
             Path(probe.EventClock.bounds.__code__.co_filename), Path(probe.GPUClockProbe._run.__code__.co_filename))
    return dict(old, heldout_ids=cohort, methods=list(METHODS), orders=[list(o) for o in ORDERS],
                sources={**old['sources'], **{p.name: sha_file(p) for p in paths}},
                baseline_receipt_sha256=owner['sha256'], fixed_caps=SIX, scheduler='scan6')


def measure(arm, ctx, components, row, metadata, truth, *, maximum, buffers, predictor, smoke):
    with baseline.scheduling('scan6'):
        replay = baseline.diagnosis.prior.measure_forecast
        if arm == 'normal':
            return replay(ctx, components, row, metadata, truth, maximum=maximum, buffers=buffers,
                          predictor=predictor, smoke=smoke, method='scan6')
        pool, capture = buffers
        stride = len(predictor.plan.anchors) + 1
        if not hasattr(pool, 'history_probe'):
            pool.history_probe = (probe.capture_type(capture, predictor.plan),
                                  probe.diagnostic_events(ctx.torch, pool, stride))
        capture, events = pool.history_probe
        with probe.observe(ctx, pool, events) as (anchors, sampler):
            result = replay(ctx, components, row, metadata, truth, maximum=maximum, buffers=(pool, capture),
                            predictor=predictor, smoke=smoke, method='scan6')
        result['_history_overlap'] = probe.resolve(ctx.last_gpu_actor, events, anchors, sampler, result, predictor.plan)
        return result


def verify_reference(streams):
    validate = previous.existing.balance.validate_pair
    for rows in streams.values():
        for i, row in enumerate(rows):
            ref = read_json(baseline.ROOT/f'timing0/scan6/{i:03d}.json')
            validate(row, ref, forecasts=True)


worker = _derive(previous.worker, (
    ("'layer_topk_'+job['attempt_nonce'][:12]", "'history_overlap_'+job['attempt_nonce'][:12]"),
    ("loader = mixed.make_loader({'fixed': BASE})", "loader = mixed.make_loader({'fixed': CappedLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('''                            result = measure_forecast(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke, method=arm)''',
     '''                            result = measure(arm, ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke)'''),
    ("                    save(result_path, item)",
     "                    if arm == 'probe':\n"
     "                        item['overlap'] = result['_history_overlap']\n"
     "                    save(result_path, item, space=256 << 10)"),
    ('''            smoke = {'fixed': stream('smoke', 'fixed', fit_ids[:2], list(BASE.caps), smoke=True),
                     'small': stream('smoke', 'small', fit_ids[:2], [0]+[1]*(len(LAYERS)-1), smoke=True)}
            verify_streams(smoke, smoke=True)
            profile = stream('profile', 'shadow', fit_ids, [6]*len(LAYERS), diagnose=True)
            counts['profile'] = len(profile)
            proposal = calibration.allocations([r['calibration'] for r in profile], BASE.caps)
            save(ROOT/'allocations.json', proposal)
            tuning = {m: stream('tuning', m, fit_ids, proposal['caps'][m]) for m in cfg['tuning_order']}
            verify_streams(tuning)
            verify_streams(dict(shadow=profile, fixed=tuning['fixed']))
            tune_ms = {m: fmean(r['request_ms'] for r in results) for m, results in tuning.items()}
            best = min(TUNING[1:], key=lambda m: tune_ms[m])
            counts['tuning'] = sum(map(len, tuning.values()))
            arms = ('demand', 'fixed', best)
            save(ROOT/'selection.json', dict(method=best, request_ms=tune_ms, criterion='minimum mean complete request',
                 holdout_order=[list(arms[i:]+arms[:i]) for i in range(ROUNDS)]))
            for i in range(ROUNDS):
                order = arms[i:]+arms[:i]
                holdout_arms = {m: stream(f'confirm{i}', m, heldout_ids, proposal['caps'].get(m)) for m in order}
                verify_streams(holdout_arms)
                counts[f'confirm{i}'] = sum(map(len, holdout_arms.values()))''',
     '''            smoke = {m: stream('smoke', m, fit_ids[:2], SIX, smoke=True) for m in METHODS}
            verify_streams(smoke, smoke=True)
            counts['smoke'] = sum(map(len, smoke.values()))
            for i, order in enumerate(ORDERS):
                arms = {m: stream(f'timing{i}', m, heldout_ids, SIX) for m in order}
                verify_streams(arms)
                verify_reference(arms)
                counts[f'timing{i}'] = sum(map(len, arms.values()))'''),
    ("requests=sum(counts.values())-counts['profile']", "requests=sum(counts[f'timing{i}'] for i in range(len(ORDERS)))"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, ORDERS=ORDERS, SIX=SIX, CappedLayout=CappedLayout,
   measure=measure, verify_reference=verify_reference)


def summarize_transitions(rows):
    classified = [r for r in rows if r['classification'] != 'unmeasured']
    status = Counter(r['classification'] for r in rows)
    delays = {stage: [fmean(r[f'{stage}_{side}_ns'] for r in classified)/1e6 for side in ('low', 'high')]
              for stage in ('history', 'd2h', 'cpu', 'delta')} if classified else {}
    return dict(events=len(rows), status=dict(status), delay_per_transition_ms=delays,
                host_publication_precedes_end=sum(r['host_published_before_commit_done_ns'] > 0 for r in rows),
                late_first_ids=sum(r['gate_lead_ns'] <= 0 for r in rows),
                late_with_definite_history_overlap=sum(r['gate_lead_ns'] <= 0 and r['classification'] == 'blocked'
                                                       for r in rows),
                source_ready_error_ms=fmean((r['source_ready_high_ns']-r['source_ready_low_ns']) / 1e6
                                            for r in classified) if classified else None)


def report(cfg):
    measured = read_json(ROOT/'measurement.json')
    n = len(ORDERS)*len(cfg['heldout_ids'])
    if not measured['passed'] or measured['binding'] != digest(cfg) or measured['requests'] != 2*n:
        raise ValueError('Incomplete paired history timing')
    checked_outputs(ROOT, measured['files'])
    timings, transitions, history = [], [], []
    keyed = defaultdict(list)
    for j in range(len(ORDERS)):
        for i, rid in enumerate(cfg['heldout_ids']):
            for arm in METHODS:
                raw = read_json(ROOT/f'timing{j}'/arm/f'{i:03d}.json')
                if raw['id'] != rid:
                    raise ValueError('Unexpected history timing order')
                detail = dict(id=rid, category=raw['category'], method=arm, round=j+1, steps=raw['decode_steps'],
                              history_cpu_ms_per_token=raw['queue']['history_commit_ns']/raw['decode_steps']/1e6,
                              **{k: raw[k] for k in previous.FIELDS})
                timings.append(detail)
                keyed[rid, arm].append(detail)
                if arm == 'probe':
                    prefix = dict(id=rid, category=raw['category'], round=j+1)
                    transitions.extend(dict(prefix, **r) for r in raw['overlap']['transitions'])
                    history.extend(dict(prefix, **r) for r in raw['overlap']['history'])
    scope = dict(all=summarize_transitions(transitions),
                 first_to_second=summarize_transitions([r for r in transitions if r['previous_step'] == 0]),
                 later=summarize_transitions([r for r in transitions if r['previous_step'] != 0]))
    fields = ('request_ms', 'decode_ms_per_token', 'history_cpu_ms_per_token', 'tail_ms')
    means = {arm: {k: fmean(fmean(r[k] for r in keyed[rid, arm]) for rid in cfg['heldout_ids'])
                   for k in fields} for arm in METHODS}
    effects = {k: paired([('all', fmean(r[k] for r in keyed[rid, 'probe'])
                         - fmean(r[k] for r in keyed[rid, 'normal'])) for rid in cfg['heldout_ids']], stratified=False)
               for k in fields[:2]}
    out = ROOT/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', timings)
    write_csv(out/'history_by_token.csv', history)
    write_csv(out/'overlap_by_transition.csv', transitions)
    atomic_json(out/'metrics.json', dict(scope=scope, timing=means, probe_minus_normal=effects,
                peak_gpu_sample_bytes=measured['peak_sample_bytes'], startup_and_worker_seconds=measured['seconds']))
    lines = ['# 八组 Top-6 的真实轨迹提交诊断', '',
        f'使用 WildChat 八类各一题，每种计时两轮，共 {2*n} 次完整请求。两组使用相同的 895 专家槽、粗库 384 和 LRU64 细库。',
        '两组的生成、停止原因、原生路由及预测 Top-6 逐事件核验通过，并与上一轮同顺序记录比对。', '',
        '| 方法 | 完整请求 ms | Decode ms/Token | 轨迹 CPU 处理 ms/Token | 尾排空 ms/请求 |',
        '|---|---:|---:|---:|---:|']
    for arm in METHODS:
        label = '常规路径' if arm == 'normal' else '独立探针路径'
        lines.append(f"| {label} | {' | '.join(f'{means[arm][k]:.3f}' for k in fields)} |")
    diff = effects['decode_ms_per_token']
    lines += ['', f"探针对 decode 的配对差值为 {diff['difference']:+.3f} ms/Token，95% 区间 [{diff['low']:+.3f}, {diff['high']:+.3f}]。",
        '', '| 前一步与下一步 | 相邻步数 | 确定阻挡 | 确定已完成 | 边界不确定 | 未测 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, row in zip(('全部', '首步 → 第二步', '其余'), scope.values(), strict=True):
        counts = [row['status'].get(k, 0) for k in ('blocked', 'clear', 'uncertain', 'unmeasured')]
        lines.append(f"| {label} | {row['events']} | {' | '.join(map(str, counts))} |")
    lines += ['', '| 下一首组合法输入可用后，仍占用预测 worker 的工作 | 平均 ms/相邻步下界–上界 |',
        '|---|---:|']
    for label, k in (('上一轨迹合计', 'history'), ('回传提交及等待', 'd2h'),
                     ('CPU 重建、建键和更新', 'cpu'), ('其中写入后的投影增量计算', 'delta')):
        bounds = scope['all']['delay_per_transition_ms'].get(k)
        lines.append(f'| {label} | {f"{bounds[0]:.3f}–{bounds[1]:.3f}" if bounds else "未测"} |')
    row = scope['all']
    lines += ['', f"有 {row['late_first_ids']} 次下一 Token 首层预测 ID 到达晚于 CPU 侧原生 Gate 入口，其中 {row['late_with_definite_history_overlap']} 次同时观测到上一轨迹工作仍占用预测线程。",
        '区间均值包含已完成的零值，时钟不能判定的事件留空。增量投影已计入 CPU 阶段。',
        '可用时间取 GPU 生产完成与消息入队中较晚者。使用已排空事件和同步锚点换算，其他复制策略沿用既有实现。',
        '相邻步的阻挡表示首组预测线程的等待。模型线程继续推进，准确的 decode 净收益需要同条件改动对照。', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in out.iterdir() if p.is_file()}


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_history_overlap'"),
                                     ("run_stage('residual_layer_topk',", "run_stage('residual_history_overlap',")),
                  ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
                  budget=budget, publish=publish, run_stage=run_stage, report=report, launch=lambda: launch())


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'audit':
        print(configuration())
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
