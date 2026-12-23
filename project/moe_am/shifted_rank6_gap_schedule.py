"""Compare zero estimated time threshold and idle-copy recovery at 13 GB."""

from argparse import ArgumentParser
from contextlib import nullcontext
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import shifted_rank6_gap_precision as precision
from . import shifted_rank6_gap_scheduler as recovery
from . import shifted_rank6_wait_causes as archived
from .common import atomic_json, digest, now, read_json, sha_file
from .shifted_rank6_wait_readback import refine


ENTRY = 'moe_am.shifted_rank6_gap_schedule'
UNIT = 'moe-shifted-rank6-gap-schedule-13g-v3'
ROOT = archived.ROOT.with_name('deepseek_shifted_rank6_gap_schedule_13g_v3')
EXECUTION = archived.EXECUTION.with_name(ROOT.name)
ARM, FORMAT = archived.ARM, archived.FORMAT
DIRECTORY = ROOT/FORMAT/ARM
STAGE = 'shifted-rank6-gap-schedule'
BASE, ZERO, FILL = ARMS = ('current', 'zero_threshold', 'idle_recovery')
ORDERS = (ARMS, ARMS[::-1])
DIAG_ARMS = (BASE, FILL)
LABELS = {BASE: '原动态第六名', ZERO: '取消估时门槛', FILL: '取消门槛＋空档调度修复'}
original = archived.previous
cost = original.cost
budget = partial(original.handoff.stream_budget, root=ROOT, execution=EXECUTION)
launch = original.rebind(original.controller.launch, ENTRY=ENTRY, UNIT=UNIT)
publish = original.rebind(original.publish, ROOT=ROOT)
run_stage = _derive(original.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)

summarize_fill = _derive(original.handoff.summarize, ((
    '        allowed = ids[:layout.width(layer)]', '        allowed = ids',
),))


def configuration():
    cfg = archived.configuration()
    sources = (*[Path(m.__file__) for m in (archived, precision, recovery)], Path(__file__),
               Path(__file__).with_name('shifted_rank6_wait_readback.py'))
    refs = (archived.ROOT/'complete.json', archived.DIRECTORY/'measurement.json',
            archived.ROOT/'report_refined'/'receipt.json', archived.ROOT/'report_refined'/'metrics.json')
    observed, *_ = precision.inspect()
    group, = (row for row in observed if row['window'] == 'short' and row['pool'] == 'all')
    if 2*group['selected'] <= group['candidates']:
        raise ValueError('The short-window candidate audit did not meet the requested majority')
    return dict(cfg, sources={**cfg['sources'], **{p.name: sha_file(p) for p in sources}},
        frozen_references={**cfg['frozen_references'], **{str(p): sha_file(p) for p in refs}},
        observed_short_candidates=group, diagnostic_only=False, wait_methods=list(DIAG_ARMS),
        orders=[list(order) for order in ORDERS], timing_runs=cfg['requests']*len(ARMS)*len(ORDERS),
        idle_fill_layers=sorted(recovery.TAILS))


def case(method, ctx, components, record, metadata, *, buffers, predictor, baseline_model, smoke, diagnostic):
    recorder = archived.probe.Probe(ctx, record['id']) if diagnostic else None
    routing = (recovery.installed(cost.runtime.readback.REPLAY.measure_forecast) if method == FILL
               else nullcontext((cost.score.scheduler.run_scheduler, {})))
    with routing as (scheduler, scheduling):
        model = baseline_model if method == BASE else SimpleNamespace(native_ready={}, scheduler=lambda: scheduler)
        with (recorder.installed() if recorder is not None else nullcontext()):
            result = cost.measure(cost.FULL, ctx, components, record, metadata, maximum=9 if smoke else 65,
                                  buffers=buffers, predictor=predictor, smoke=smoke, model=model)
    if method == BASE:
        item = cost.summarize_rank6(record, result, ARM, predictor, 0, smoke, model=model, native_ready=model.native_ready)
    else:
        summarize = summarize_fill if method == FILL else original.handoff.summarize
        item = summarize(record, result, ARM)
    from .shifted_compact_history import retained_digest

    count, kept, delayed = 0, 0, 0
    for event in result['gate_events']:
        ids = event['ranked_prediction_ids']
        if len(ids) != 6:
            continue
        step, target, rank6 = event['step'], event['target'], ids[5]
        if target in recovery.TAILS and rank6 in event.get('started_generations', {}):
            count += 1
            kept += rank6 in result['native_actual_ids'][step][target-1]
        delayed += sum(1 for at in event.get('admitted_ns', {}).values() if at > event['native_gate_cpu_ns'])
    if count != scheduling.get('idle_fill_starts', 0):
        raise ValueError('Idle-cover transfers did not match recorded group-tail admissions')
    item.update(arm=method, retained_history_sha256=retained_digest(predictor.state), scheduling=dict(scheduling),
                group_tail_rank6=count, group_tail_selected=kept, bookkeeping_after_cutoff=delayed)
    trace = None if recorder is None else recorder.resolve(result)
    if trace is not None and len(trace['misses']) != item['decode_demand_copies']:
        raise ValueError('The diagnostic did not cover every physical demand miss')
    return item, trace


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker

    counts = {}
    smoke_rows = [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']]

    def one_pass(phase, methods, rows, *, smoke=False, diagnostic=False):
        for method in methods:
            predictor, _ = fresh()
            baseline_model = cost.score.RankSix(cfg['rank6_score'], {}) if method == BASE else None
            for index, row in enumerate(rows):
                guard()
                sampler()
                rid = row['id']
                record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
                item, trace = case(method, ctx, components, record, metadata[rid], buffers=buffers,
                    predictor=predictor, baseline_model=baseline_model, smoke=smoke, diagnostic=diagnostic)
                ref_phase = 'smoke' if smoke else 'waits'
                reference = read_json(archived.DIRECTORY/ref_phase/cost.FULL/f'{index:03d}.json')
                original.verify_native(item, reference)
                for field in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                    if item[field] != reference[field]:
                        raise ValueError(f'{method} changed the generation, history or forecast for {rid}: {field}')
                path = folder/phase/method/f'{index:03d}.json'
                atomic_json(path, item)
                files[str(path.relative_to(folder))] = sha_file(path)
                if trace is not None:
                    trace.update(id=rid, category=row['category'])
                    raw = path.with_suffix('.json.gz')
                    archived.save_trace(raw, trace)
                    files[str(raw.relative_to(folder))] = sha_file(raw)
                counts[phase] = counts.get(phase, 0) + 1
                atomic_json(ROOT/'progress.json', dict(phase=phase, arm=method, request=index+1,
                    total=len(rows), completed=dict(counts), at=now()))
            print(phase, method, len(rows), flush=True)

    one_pass('smoke', ARMS, smoke_rows, smoke=True)
    for repeat, order in enumerate(ORDERS):
        one_pass(f'timing/{repeat}', order, chosen)
    one_pass('diagnostic', DIAG_ARMS, chosen, diagnostic=True)
    return dict(counts=counts)


def worker_factory():
    return original.rebind(original.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                           budget=budget, experiment=experiment)


def diagnostics(ids):
    result, cases = {}, {}
    for method in DIAG_ARMS:
        traces, cases[method] = [], []
        for i, rid in enumerate(ids):
            path = DIRECTORY/'diagnostic'/method/f'{i:03d}.json.gz'
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                trace = json.load(stream)
            if trace['id'] != rid:
                raise ValueError('Incorrect diagnostic request order')
            refine(trace)
            traces.append(trace)
            cases[method].append(trace)
        counts, _, extras, req = archived.partition(traces, archived.probe.IDLE_NS)
        other = sum(dep['wait_ns'] for trace in traces for dep in trace['other_dependencies'])
        result[method] = dict(confirmed_clocks=sum(t['copy_bounds_valid'] for t in traces),
            counts={cause: counts[cause, 'copies'] for cause in archived.LABELS},
            wait_ms={cause: fmean(r['waits'].get(cause, 0)/(1e6*r['steps']) for r in req) for cause in archived.LABELS},
            idle_details={k: dict(v) for k, v in extras.items()}, other_wait_ms=other/(1e6*sum(r['steps'] for r in req)))
    recovered, former, lost = 0, 0, 0
    for old, new in zip(*(cases[m] for m in DIAG_ARMS), strict=True):
        def key(row):
            return row['step'], row['layer'], row['expert']

        cohort = {key(r) for r in old['misses'] if r['cause'] == 'idle_unsent'}
        later_demand = {key(r) for r in new['misses']}
        filled = {(r['origin_step'], r['layer'], r['expert']) for r in new['copies'] if r['kind'] == 'prefetch'}
        former += len(cohort)
        recovered += len((cohort & filled) - later_demand)
        lost += len((cohort & filled) & later_demand)
    return dict(methods=result, previous_idle_misses=former, now_prefetched_without_redemand=recovered,
                now_prefetched_and_reloaded=lost)


def report(cfg):
    proof = read_json(DIRECTORY/'measurement.json')
    original.checked_outputs(DIRECTORY, proof['files'])
    ids = cfg['cases'][FORMAT]['ids']
    counts = dict(smoke=2*len(ARMS), diagnostic=len(ids)*len(DIAG_ARMS))
    counts.update({f'timing/{i}': len(ids)*len(ARMS) for i in range(len(ORDERS))})
    if proof['binding'] != digest(cfg) or proof['stream']['counts'] != counts:
        raise ValueError('Missing a formal or diagnostic round')
    offline = precision.run(ROOT/'offline')
    selected = cfg['observed_short_candidates']
    if selected not in offline:
        raise ValueError('The audited offline candidate count has changed')
    rows = []
    fields = ('decode_ms_per_token', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies',
              'group_tail_rank6', 'group_tail_selected')
    for method in ARMS:
        for i, rid in enumerate(ids):
            repeats = [read_json(DIRECTORY/f'timing/{repeat}'/method/f'{i:03d}.json') for repeat in range(len(ORDERS))]
            if any(row['id'] != rid or row['arm'] != method for row in repeats):
                raise ValueError('Formal receipt lost request pairing')
            rows.append(dict(arm=method, id=rid, category=repeats[0]['category'],
                             **{field: fmean(row[field] for row in repeats) for field in fields}))
    means = {method: {field: fmean(row[field] for row in rows if row['arm'] == method) for field in fields}
             for method in ARMS}
    comparisons = {}
    for a, b in ((BASE, ZERO), (ZERO, FILL), (BASE, FILL)):
        left = [row for row in rows if row['arm'] == a]
        right = [row for row in rows if row['arm'] == b]
        comparisons[f'{b}_minus_{a}'] = {field: original.paired([
            (r['category'], r[field] - l[field]) for l, r in zip(left, right, strict=True)], stratified=False)
            for field in fields[:4]}
    diag = diagnostics(ids)
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    original.csv_table(folder/'by_request.csv', rows)
    atomic_json(folder/'metrics.json', dict(precision=offline, means=means, comparisons=comparisons, diagnostic=diag,
                counted_runs=counts, peak_sample_bytes=proof['peak_sample_bytes']))
    lines = ['# 13 GB 短空档候选与调度修复', '',
             f"全层 {selected['selected']:,}/{selected['candidates']:,} 个缺失且未发出的短空档候选"
             f"被真实 Gate 选中，命中率 {selected['precision']:.2f}%。"
             '0.10 ms 表示离线统计口径。程序中的 0.20 ms 估时分数只对指定层的第六名生效。', '',
             '实机继续使用原 8 题、原权重槽和一笔预取在途。新版取消估时阈值，复制完成后重查候选。'
             '组尾第六名在主候选无可提交且复制流确实空闲时补位。真实需求优先，使用原 Gate 入口截止。', '',
             '| 配置 | Decode ms/Token | 完整请求 s | 按需复制/题 | 预取复制/题 |',
             '|---|---:|---:|---:|---:|']
    for method, values in means.items():
        lines.append(f"| {LABELS[method]} | {values['decode_ms_per_token']:.3f} | {values['request_ms']/1000:.3f} | "
                     f"{values['decode_demand_copies']:.1f} | {values['decode_prefetch_copies']:.1f} |")
    lines += ['', '| 对照 | Decode 差值 ms/Token | 95% 请求配对区间 |', '|---|---:|---:|']
    for label, group in comparisons.items():
        c = group['decode_ms_per_token']
        lines.append(f"| {label} | {c['difference']:+.3f} | [{c['low']:+.3f}, {c['high']:+.3f}] |")
    lines += ['', '## 独立探针轮', '', '| 配置 | 有空档但未发出的真实缺失 | 总等待 ms/Token |', '|---|---:|---:|']
    for method, d in diag['methods'].items():
        lines.append(f"| {LABELS[method]} | {d['counts']['idle_unsent']:,} | "
                     f"{sum(d['wait_ms'].values())+d['other_wait_ms']:.3f} |")
    lines += ['', f"同一批真实专家中，原版的 {diag['previous_idle_misses']:,} 笔有空档未提交，"
              f"新版有 {diag['now_prefetched_without_redemand']:,} 笔发出了预取且没有再次按需复制。", '',
              '主计时与探针轮分开，计时两轮逆序。生成、原生路由、预测名次和细库逐请求核对一致。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for path in (folder, ROOT/'offline') for p in path.iterdir()}


run = original.rebind(original.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
                      configuration=configuration, budget=budget, launch=launch, run_stage=run_stage,
                      publish=publish, report=report)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'offline', 'run', 'worker', 'status', 'report'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'offline':
        budget(64 << 20)
        print(precision.run(ROOT/'offline'))
    elif args.action == 'audit':
        cfg = configuration()
        worker_factory()
        print(dict(precision=cfg['observed_short_candidates'], timing=cfg['timing_runs'], binding=digest(cfg),
                   budget=budget(64 << 20)))
    elif args.action == 'worker':
        worker_factory()(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    else:
        for path in (ROOT/'status.json', ROOT/'progress.json'):
            if path.is_file():
                print(read_json(path))
