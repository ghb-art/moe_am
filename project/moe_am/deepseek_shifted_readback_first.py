"""Benchmark only the readback-first variant of the 13 GB shifted groups."""

import argparse
from inspect import getsource
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_shifted_gate_readback as previous
from . import deepseek_shifted_gate_register as timeline_reference
from . import shifted_readback_first as order
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file


trial = previous.trial
ROOT = previous.ROOT.with_name('deepseek_shifted_readback_first_13g_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_readback_first'
UNIT = 'moe-deepseek-shifted-readback-first-13g-v1'
METHOD = 'after_readback'
METHODS = (METHOD,)
ORDERS = (METHODS, METHODS)
SOURCES = (*previous.SOURCES, Path(timeline_reference.__file__), Path(order.__file__), Path(__file__))
budget = previous.rebind(previous.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = previous.rebind(previous.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def reference_path(phase, index, method='shifted'):
    if phase == 'timing/1':
        return timeline_reference.ROOT/f'timing/0/{method}/{index:03d}.json'
    return previous.ROOT/f'{phase}/{method}/{index:03d}.json'


def configuration():
    old = previous.configuration()
    references = {}
    for experiment, label in ((previous, 'shifted-gate-readback'),
                              (timeline_reference, 'shifted-gate-register')):
        root = experiment.ROOT
        cfg, seal, measurement = (read_json(root/f'{name}.json')
                                  for name in ('config', 'complete', 'measurement'))
        owner = read_json(root/'owners'/f'{label}.json')
        measured = sha_file(root/'measurement.json')
        if (not seal['passed'] or not measurement['passed'] or not usable(Path(owner['attempt']), True)
                or measurement['binding'] != digest(cfg)
                or seal['measurement_sha256'] != measured or owner['sha256'] != measured):
            raise ValueError('Missing sealed historical control')
        common = ('ids', 'smoke_ids', 'native_sha256', 'predictor', 'shifted_groups', 'shifted_caps')
        if any(cfg[key] != old[key] for key in common):
            raise ValueError('Benchmark inputs or predictor differ from historical control')
        checked_outputs(root, measurement['files'])
        references[label] = dict(root=str(root), measurement_sha256=measured)
    return dict(old, methods=list(METHODS), orders=[list(o) for o in ORDERS],
                sources={**old['sources'], **{p.name: sha_file(p) for p in SOURCES}},
                historical_controls=references, score_release='after_native_cpu_id_list',
                measurement_notes=['Run only the modified full prefetch method.',
                    'timing/0 uses the previous Gate readback probe and timing/1 reuses '
                    'the older full layer timeline probe for weight waits.'],
                timeline_fields={k: list(v) for k, v in trial.timeline.FIELDS.items()})


def measure(phase, ctx, components, record, metadata, *, maximum, buffers, predictor, smoke):
    with order.installed(buffers[0]) as release:
        if phase == 'timing/1':
            with patch.object(trial.timeline, 'capture', timeline_reference.capture_host):
                result = trial.measure('shifted', ctx, components, record, metadata, maximum=maximum,
                                       buffers=buffers, predictor=predictor, smoke=smoke)
        else:
            result = previous.measure('shifted', ctx, components, record, metadata, maximum=maximum,
                                      buffers=buffers, predictor=predictor, smoke=smoke)
    result['score_release_count'] = release.released
    return result


def summarize(row, result, method, predictor):
    item = previous.summarize(row, result, method, predictor)
    item['score_release_count'] = result['score_release_count']
    return item


def verify_reference(item, phase, index):
    archived = read_json(reference_path(phase, index))
    forecasts = archived if phase != 'timing/1' else read_json(reference_path('timing/0', index))
    trial.base.comparison.verify_native(item, archived)
    if (item['layers'] != archived['layers'] or item['score_release_count'] != item['decode_steps']*len(order.SOURCE_LAYERS)
            or any(item[k] != forecasts[k] for k in ('forecast_order_sha256', 'history_sha256', 'layers'))):
        raise ValueError(f'The scoring order changed predictions or history for {item["id"]}')


def worker_source():
    base = trial.base.worker
    source = getsource(base)
    setup = source[source.index('                predictor = prepared = None'):source.index('                output = []')]
    start = source.index("                    if method == 'demand':")
    finish = source.index('                    save(output_path, item)', start)
    return _derive(base, (
        ("loader = mixed.make_loader({'fixed': accepted.BankLayout([8]*len(TARGETS))})",
         "loader = trial_loader(accepted.RequestLayout(cfg['prefetch_caps']))"),
        ("            ctx.fate_gate = ScoredFateGate({l: ctx.modules[l][2].gate.weight.detach().to('cpu', torch.float32)\n"
         '                                           for l in range(1, 27)})\n', ''),
        (setup, "                predictor = stream_predictor(banks, method, cfg['prefetch_caps'])\n"),
        (source[start:finish],
         '                    result = measure(phase, ctx, components, records[rid], metadata[rid],\n'
         '                                     maximum=maximum, buffers=(pool, capture), predictor=predictor, smoke=smoke)\n'
         '                    item = summarize(all_rows[rid], result, method, predictor)\n'
         '                    verify_reference(item, phase, i)\n'),
        ("streams['demand']", 'streams[orders[0]]'),
    ), ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget, measure=measure, summarize=summarize,
       trial_loader=trial.trial_loader, stream_predictor=previous.stream_predictor,
       verify_reference=verify_reference)


def worker(job):
    worker_source()(job)


def host_metrics(items):
    same = set.intersection(*({tuple(row[:2]) for row in item['timeline']['rows'] if row[2] is not None}
                             for item in items))
    for item in items:
        rows = [row for row in item['timeline']['rows'] if tuple(row[:2]) in same]
        touched = [row for row in rows if row[1] in order.SOURCE_LAYERS]
        scale = item['decode_steps'] * 1e6
        yield dict(aligned_events=len(rows), expected_events=item['decode_steps']*26,
                   gate_to_cpu_ms_per_token=sum((r[2]+r[3])/2 for r in rows)/scale if rows else None,
                   source_gate_to_cpu_ms_per_token=sum((r[2]+r[3])/2 for r in touched)/scale if touched else None,
                   cpu_to_registered_ms_per_token=sum(r[8] for r in rows)/scale if rows else None)


def layer_metrics(item):
    fields = trial.timeline.FIELDS['layers']
    rows = [dict(zip(fields, row, strict=True)) for row in trial.timeline.unpack('layers', item['timeline']['layers'])]
    heads = {targets[0] for source, targets in trial.shifted.GROUPS if source}
    margins = [r['native_ids_ready_cpu_us'] - r['prediction_ready_cpu_us'] for r in rows
               if r['layer'] in heads and r['prediction_ready_cpu_us'] >= 0]
    return dict(weight_wait_ms_per_token=sum(r['explicit_wait_us'] for r in rows)/(1000*item['decode_steps']),
                group_head_lead_p50_ms=median(margins)/1000 if margins else None,
                group_head_id_before_demand=sum(m > 0 for m in margins),
                group_head_events=item['decode_steps']*len(heads))


def report(root, cfg):
    proof = read_json(root/'measurement.json')
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 2*len(cfg['ids'])
            or proof['counts']['smoke'] != len(cfg['smoke_ids'])):
        raise ValueError('Incomplete readback-first evaluation')
    checked_outputs(root, proof['files'])
    out = root/'report'
    out.mkdir(exist_ok=True)
    summary = dict(gpu_sample_peak_bytes=proof['peak_sample_bytes'])
    labels = ('demand', 'shifted', METHOD)
    metrics = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_ms',
               'decode_demand_copies', 'decode_prefetch_copies')
    for name, phase in (('readback', 'timing/0'), ('layer_timeline', 'timing/1')):
        rows = []
        for i, rid in enumerate(cfg['ids']):
            candidate = read_json(root/phase/METHOD/f'{i:03d}.json')
            verify_reference(candidate, phase, i)
            items = [read_json(reference_path(phase, i, m)) for m in labels[:2]] + [candidate]
            for item in items:
                trial.base.comparison.verify_native(candidate, item)
            extra = host_metrics(items) if name == 'readback' else map(layer_metrics, items)
            for method, item, details in zip(labels, items, extra, strict=True):
                rows.append(dict(id=rid, method=method, archived=method != METHOD,
                                 recall=item.get('recall'), exact=item.get('exact'),
                                 **{k: item[k] for k in metrics}, **details))
        write_csv(out/f'{name}_by_request.csv', rows)
        summary[name] = {}
        for method in labels:
            matching = [r for r in rows if r['method'] == method]
            summary[name][method] = {field: fmean(r[field] for r in matching)
                for field in matching[0].keys() - {'id', 'method', 'archived'}
                if all(r[field] is not None for r in matching)}
        pairs = [b['decode_ms_per_token']-a['decode_ms_per_token']
                 for a, b in zip((r for r in rows if r['method'] == 'shifted'),
                                 (r for r in rows if r['method'] == METHOD), strict=True)]
        summary[name]['delta_decode_ms_per_token_by_request'] = pairs
    atomic_json(out/'summary.json', summary)

    result = summary['readback']
    names = ('按需 LRU（旧记录）', '原八组预取（旧记录）', '真实 ID 返回后评分')
    text = ['# 13 GB 八组预取评分顺序对照', '',
            '仅运行新版本。四道原题按原顺序各生成 64 步，另做两道短程一致性校验。'
            '两个历史对照引用各自相同探针的归档。跨轮波动可能影响小幅差值。', '',
            '| 方法 | Decode ms/Token | 完整请求 ms | Gate → CPU ID ms/Token | 按需复制/题 | 预取复制/题 |',
            '|---|---:|---:|---:|---:|---:|']
    for method, label in zip(labels, names, strict=True):
        a = result[method]
        gate = a.get('gate_to_cpu_ms_per_token')
        gate_label = '未测' if gate is None else f'{gate:.3f}'
        text.append(f"| {label} | {a['decode_ms_per_token']:.3f} | {a['request_ms']:.2f} "
                    f"| {gate_label} | {a['decode_demand_copies']:.1f} "
                    f"| {a['decode_prefetch_copies']:.1f} |")
    text += ['', '逐层探针独立运行。组首预测提前量以目标层真实 ID 已登记为终点，'
             '使用同一 CPU 时钟。权重等待取已有 CUDA 依赖区间。', '',
             '| 方法 | Decode ms/Token | 权重等待 ms/Token | 逐题组首提前量中位数的均值 ms |',
             '|---|---:|---:|---:|']
    for method, label in zip(labels, names, strict=True):
        a = summary['layer_timeline'][method]
        lead = a.get('group_head_lead_p50_ms')
        lead_label = '—' if lead is None else f'{lead:.3f}'
        text.append(f"| {label} | {a['decode_ms_per_token']:.3f} | {a['weight_wait_ms_per_token']:.3f} "
                    f"| {lead_label} |")
    text += ['', '预测排序、细库摘要、原生路由和生成结果逐题通过历史校验。']
    (out/'summary.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in sorted(out.iterdir())}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == previous.ENTRY else arg
            for arg in previous.launch()]


run = _derive(trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_readback_first'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-readback-first'"),
    ('comparison.report(ROOT, config)', 'report(ROOT, config)'),
), ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration,
   budget=budget, publish=publish, run_stage=run_stage, report=report, launch=launch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            path = ROOT/name
            if path.is_file():
                print(path.read_text())
