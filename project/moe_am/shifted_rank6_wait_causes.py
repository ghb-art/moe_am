"""Measure the causes of true expert-weight waits on all MoE layers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import fmean

from paper80_v2.resident import _derive

from . import shifted_rank6_cost as previous
from . import shifted_rank6_wait_probe as probe
from .common import atomic_json, digest, now, read_json, sha_file


ENTRY = 'moe_am.shifted_rank6_wait_causes'
UNIT = 'moe-shifted-rank6-wait-causes-13g-v1'
ROOT = previous.ROOT.with_name('deepseek_shifted_rank6_wait_causes_13g_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ARM, FORMAT = previous.ARM, previous.FORMAT
DIRECTORY = ROOT / FORMAT / ARM
STAGE = 'shifted-rank6-wait-causes'
FULL = previous.cost.FULL
LABELS = dict(missed_top6='预测漏选（真实专家未进 Top-6）', late_id='预测命中，ID 迟到',
              short_window='预测命中，ID 提前量不足', evicted='当步已就绪的副本被换出',
              busy='ID 提前，通道无足够空档', idle_unsent='ID 提前，通道有空档但未发出',
              unknown='空档不确定')
budget = partial(previous.handoff.stream_budget, root=ROOT, execution=EXECUTION)
publish = previous.rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(previous.stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
launch = previous.rebind(previous.controller.launch, ENTRY=ENTRY, UNIT=UNIT)


def configuration():
    cfg = previous.configuration()
    case = cfg['cases'][FORMAT]
    sealed = read_json(previous.ROOT/'complete.json')
    if not sealed['passed'] or sealed['requests'] != len(case['ids']):
        raise ValueError('The prerequisite diagnostic is incomplete')
    previous.checked_outputs(previous.ROOT, sealed['files'])
    archived = previous.DIRECTORY/'measurement.json'
    measurement = read_json(archived)
    if measurement['binding'] != digest(cfg):
        raise ValueError('The new diagnostic must use the same frozen eight-request setup')
    refs = [archived, previous.ROOT/'complete.json']
    for phase, size in (('smoke', len(case['smoke_ids'])), ('waits', len(case['ids']))):
        for index in range(size):
            path = previous.DIRECTORY/phase/FULL/f'{index:03d}.json'
            if sha_file(path) != measurement['files'][str(path.relative_to(previous.DIRECTORY))]:
                raise ValueError('A reference run changed since the sealed cost diagnostic')
            refs.append(path)
    sources = (Path(__file__), Path(probe.__file__), Path(probe.__file__).with_name('gap80_probe.py'),
               Path(probe.__file__).with_name('history_live_clock.py'))
    return dict(cfg, sources={**cfg['sources'], **{p.name: sha_file(p) for p in sources}},
                frozen_references={**cfg['frozen_references'], **{str(p): sha_file(p) for p in refs}},
                timing_runs=0, diagnostic_only=True, idle_thresholds_ns=list(probe.IDLE_LIMITS_NS),
                primary_idle_ns=probe.IDLE_NS, wait_methods=[FULL], orders=[[FULL]])


def save_trace(path, trace):
    data = json.dumps(trace, allow_nan=False, separators=(',', ':')).encode()
    draft = path.with_suffix('.tmp')
    draft.write_bytes(gzip.compress(data, compresslevel=3, mtime=0))
    draft.replace(path)


def experiment(ctx, components, buffers, cfg, chosen, by_id, metadata, refroot, fresh, files, folder, guard, sampler):
    from . import paper1600_system_worker

    counts = {}
    smoke_rows = [by_id[rid] for rid in cfg['cases'][FORMAT]['smoke_ids']]
    for phase, rows in (('smoke', smoke_rows), ('waits', chosen)):
        smoke = phase == 'smoke'
        predictor, _ = fresh()
        model = previous.cost.score.RankSix(cfg['rank6_score'], {})
        for index, row in enumerate(rows):
            guard()
            sampler()
            rid = row['id']
            record, *_ = paper1600_system_worker._reference_for(row, metadata[rid], refroot, 'demand', ctx.torch)
            recorder = probe.Probe(ctx, rid)
            with recorder.installed():
                result = previous.cost.measure(FULL, ctx, components, record, metadata[rid],
                    maximum=9 if smoke else 65, buffers=buffers, predictor=predictor, smoke=smoke, model=model)
            trace = recorder.resolve(result)
            item = previous.cost.summarize_rank6(record, result, ARM, predictor, index, smoke,
                                                 model=model, native_ready=model.native_ready)
            from .shifted_compact_history import retained_digest
            item['retained_history_sha256'] = retained_digest(predictor.state)
            archive = read_json(previous.DIRECTORY/phase/FULL/f'{index:03d}.json')
            previous.verify_native(item, archive)
            for name in ('forecast_order_sha256', 'retained_history_sha256', 'layers', 'input_d2h_bytes'):
                if item[name] != archive[name]:
                    raise ValueError(f'The diagnostic changed forecast or history for {rid}: {name}')
            if item['decode_demand_copies'] != len(trace['misses']):
                raise ValueError('The trace and ordinary demand counters do not agree')
            trace.update(id=rid, category=row['category'])
            path = folder/phase/FULL/f'{index:03d}.json'
            atomic_json(path, item)
            raw = path.with_suffix('.json.gz')
            save_trace(raw, trace)
            for target in (path, raw):
                files[str(target.relative_to(folder))] = sha_file(target)
            counts[phase] = index + 1
            atomic_json(ROOT/'progress.json', dict(phase=phase, requests_in_pass=len(rows), completed=dict(counts), at=now()))
            print(phase, index + 1, '/', len(rows), trace['counts'], flush=True)
    return dict(counts=counts)


def worker_factory():
    return previous.rebind(previous.worker_factory(), ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION,
                           budget=budget, experiment=experiment)


def partition(traces, threshold):
    totals = Counter()
    per_layer, extras = defaultdict(Counter), defaultdict(Counter)
    per_request = []
    for trace in traces:
        counts, waits = Counter(), Counter()
        for row in trace['misses']:
            label = probe.cause(row['predicted_rank'], row['ready_ns'], row['cutoff_ns'], row['eviction_copy_id'],
                                row['idle_bounds_ns'], threshold)
            if threshold == probe.IDLE_NS and label != row['cause']:
                raise ValueError('The saved and recalculated wait category differs')
            values = {'copies': 1, 'with_wait': int(row['wait_ns'] > 0), 'wait_ns': row['wait_ns']}
            for table in (totals, per_layer[row['layer']]):
                table.update({(label, key): value for key, value in values.items()})
            counts[label] += 1
            waits[label] += row['wait_ns']
            if label == 'idle_unsent':
                detail = 'outside_prefetch_cap' if not row['offered'] else row['action'] or 'no_action'
                extras[detail].update(values)
            if label == 'evicted' and row['predicted_rank'] is None:
                extras['evicted_and_missed_top6'].update(values)
        per_request.append(dict(id=trace['id'], category=trace['category'], steps=trace['decode_steps'],
                                counts=dict(counts), waits=dict(waits)))
    return totals, per_layer, extras, per_request


def report(cfg):
    measurement = read_json(DIRECTORY/'measurement.json')
    if (measurement['passed'] is not True or measurement['binding'] != digest(cfg)
            or measurement['stream']['counts'] != {'smoke': 2, 'waits': cfg['requests']}):
        raise ValueError('The measured pass is incomplete')
    previous.checked_outputs(DIRECTORY, measurement['files'])
    traces = []
    ids = cfg['cases'][FORMAT]['ids']
    for index, rid in enumerate(ids):
        path = DIRECTORY/'waits'/FULL/f'{index:03d}.json.gz'
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            trace = json.load(stream)
        if trace['id'] != rid or trace['decode_steps'] <= 0:
            raise ValueError('Wrong request order or no real decode steps')
        traces.append(trace)
    totals, layers, extras, requests = partition(traces, probe.IDLE_NS)
    copies = sum(totals[label, 'copies'] for label in LABELS)
    wait_ns = sum(totals[label, 'wait_ns'] for label in LABELS)
    tokens = sum(t['decode_steps'] for t in traces)
    by_cause = []
    for cause, label in LABELS.items():
        n, w, ns = (totals[cause, key] for key in ('copies', 'with_wait', 'wait_ns'))
        by_cause.append(dict(cause=cause, label=label, copies=n, copies_pct=100*n/copies,
            with_wait=w, wait_ns=ns, wait_pct=100*ns/wait_ns,
            wait_ms_per_token=fmean(r['waits'].get(cause, 0) / (1e6*r['steps']) for r in requests)))
    sensitivity = []
    for threshold in probe.IDLE_LIMITS_NS:
        counter, *_ = partition(traces, threshold)
        sensitivity.append(dict(threshold_ns=threshold, **{
            f'{cause}_{key}': counter[cause, key] for cause in ('busy', 'idle_unsent', 'short_window', 'unknown')
            for key in ('copies', 'wait_ns')}))
    other = defaultdict(Counter)
    for trace in traces:
        for dep in trace['other_dependencies']:
            other[dep['kind']].update(events=1, wait_ns=dep['wait_ns'])
    folder = ROOT/'report'
    folder.mkdir(exist_ok=True)
    previous.csv_table(folder/'by_cause.csv', by_cause)
    previous.csv_table(folder/'by_layer.csv', [dict(layer=layer, cause=cause, **{
        key: layers[layer][cause, key] for key in ('copies', 'with_wait', 'wait_ns')})
        for layer in probe.LAYERS for cause in LABELS])
    previous.csv_table(folder/'by_request.csv', [dict(id=row['id'], category=row['category'], steps=row['steps'],
        cause=cause, copies=row['counts'].get(cause, 0), wait_ns=row['waits'].get(cause, 0))
        for row in requests for cause in LABELS])
    previous.csv_table(folder/'idle_sensitivity.csv', sensitivity)
    idle_details = {key: dict(counts) for key, counts in sorted(extras.items())}
    clock_valid = sum(trace['copy_bounds_valid'] for trace in traces)
    atomic_json(folder/'metrics.json', dict(requests=len(traces), layers=list(probe.LAYERS), decode_tokens=tokens,
        native_expert_accesses=tokens*len(probe.LAYERS)*6, demand_copies=copies, demand_wait_ns=wait_ns,
        causes=by_cause, observed_details=idle_details, clock_valid_requests=clock_valid,
        other_dependencies=other, peak_sample_bytes=measurement['peak_sample_bytes']))

    lines = ['# 全部 26 个 MoE 层的真实缺失专家等待', '',
             f'沿用上轮八类各一题、同一请求顺序、13 GB 采样目标、256 个分层槽和 0.20 ms 动态预取。'
             f'本次独立探针覆盖 {tokens:,} 个 decode Token、{tokens*26*6:,} 次原生专家访问。', '',
             '| 归因 | 现场复制次数 | 次数占比 | GPU 等待 ms/Token | 等待占比 |',
             '|---|---:|---:|---:|---:|']
    lines += [f"| {row['label']} | {row['copies']:,} | {row['copies_pct']:.2f}% | "
              f"{row['wait_ms_per_token']:.3f} | {row['wait_pct']:.2f}% |" for row in by_cause]
    wait_ms = sum(row['wait_ms_per_token'] for row in by_cause)
    lines += [f'| 合计 | {copies:,} | 100% | {wait_ms:.3f} | 100% |', '',
              '分母为真实 Gate 触发的物理按需复制，含被计算覆盖的零等待复制。'
              '等待由模型流 CUDA 事件测量，比例按各类累计实际等待计算。'
              '已提交预取的依赖单列，CPU 槽位及提交等待留在模型墙钟。', '',
              '同一 Token 内，被先行预取换出的就绪副本优先归入换出项。'
              '跨 Token 旧换出仍在逐事件文件保留，晚到的预测命中单独计数。', '',
              f'空档从预测 ID 交给调度器至目标 Gate 入口截止。'
              f'{clock_valid}/{len(traces)} 题的 CPU/GPU 时钟对齐可用。'
              '主表要求连续 0.10 ms，0.05、0.30、0.70 ms 口径见 CSV。'
              '空档只衡量本实验专家复制流，受候选名次、槽位及真实需求优先约束。', '',
              '诊断保持生成、原生路由、预测顺序及细库状态一致。新增探针会影响调度时序，'
              '本轮测量用于归因。']
    if idle_details:
        lines += ['', '## 空档仍未发出的候选或归因重叠', '']
        lines += [f"- `{key}`　{values['copies']:,} 次，累计等 {values['wait_ns']/1e6:.3f} ms。"
                  for key, values in idle_details.items()]
    if other:
        lines += ['', '## 其他来源的模型流依赖', '']
        lines += [f"- `{key}`　{values['events']:,} 次依赖，累计等 {values['wait_ns']/1e6:.3f} ms。"
                  for key, values in sorted(other.items())]
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(p.relative_to(ROOT)): sha_file(p) for p in folder.iterdir()}


run = previous.rebind(previous.run, ROOT=ROOT, DIRECTORY=DIRECTORY, EXECUTION=EXECUTION, STAGE=STAGE,
                      configuration=configuration, budget=budget, launch=launch,
                      run_stage=run_stage, publish=publish, report=report)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status', 'report', 'launch'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        cfg = configuration()
        worker_factory()
        print(dict(requests=cfg['requests'], layers=len(probe.LAYERS), binding=digest(cfg), budget=budget(64 << 20)))
    elif args.action == 'worker':
        worker_factory()(args.job)
    elif args.action == 'run':
        run()
    elif args.action == 'report':
        report(read_json(DIRECTORY/'config.json'))
    elif args.action == 'launch':
        import shlex

        print(shlex.join(launch()))
    else:
        for path in (ROOT/'status.json', ROOT/'progress.json'):
            if path.is_file():
                print(read_json(path))
