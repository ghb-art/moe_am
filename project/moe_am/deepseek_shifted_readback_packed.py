"""Compare the combined residual handoff and packed-history path against LRU."""

import argparse
from pathlib import Path
from statistics import fmean, median

from paper80_v2.resident import _derive

from . import deepseek_shifted_phase_check as phase
from . import shifted_phase_runtime as runtime
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .residual_anchor_report import paired
from .shifted_phase_report import phase_metrics


ROOT = phase.ROOT.with_name('deepseek_shifted_readback_packed_13g_v1')
EXECUTION = phase.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.deepseek_shifted_readback_packed'
UNIT = 'moe-deepseek-shifted-readback-packed-13g-v1'
METHODS = ('demand', 'readback_handoff', runtime.READBACK_PACKED)
ORDERS = tuple(METHODS[i:]+METHODS[:i] for i in range(len(METHODS)))
LABELS = dict(demand='按需 LRU', readback_handoff='真实 ID 后交接',
              readback_packed='真实 ID 后交接＋合并历史回传')
SOURCES = (*phase.SOURCES, Path(__file__))
rebind = phase.trial.base.rebind
budget = rebind(phase.budget, ROOT=ROOT, EXECUTION=EXECUTION)
publish = rebind(phase.publish, ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    old = read_json(phase.ROOT/'config.json')
    measure = read_json(phase.ROOT/'measurement.json')
    complete = read_json(phase.ROOT/'complete.json')
    owner = read_json(phase.ROOT/'owners/shifted-phase-check.json')
    measurement_sha256 = sha_file(phase.ROOT/'measurement.json')
    if (not measure['passed'] or not complete['passed'] or measure['binding'] != digest(old)
            or measurement_sha256 != complete['measurement_sha256'] or measurement_sha256 != owner['sha256']
            or not usable(Path(owner['attempt']), True)):
        raise ValueError('The previous matched configuration has not been sealed')
    checked_outputs(phase.ROOT, complete['files'])
    checked_outputs(phase.ROOT, measure['files'])
    expected = phase.configuration()
    for key in ('ids', 'smoke_ids', 'expert_slots', 'native_sha256', 'predictor', 'shifted_groups', 'shifted_caps'):
        if expected[key] != old[key]:
            raise ValueError(f'Previous workload or engine identity changed for {key}')
    sources = dict(expected['sources'], **{p.name: sha_file(p) for p in SOURCES})
    return dict(expected, methods=list(METHODS), orders=[list(order) for order in ORDERS], sources=sources,
                baseline_measurement_sha256=measurement_sha256,
                measurement_notes=[
                    'Four requests, each tested for 64 decode steps in three rotated orders.',
                    'Separate two-request, eight-step diagnosis includes CUPTI and model-stream events.',
                    'The only new runtime arm composes native-readback handoff with a packed history D2H.',
                ])


def verify_reference(item, part, index):
    phase.verify_reference(item, part, index)
    if item['method'] != 'demand':
        old_part = 'smoke' if part == 'smoke' else 'timing/0'
        old = read_json(phase.ROOT/old_part/'readback_handoff'/f'{index:03d}.json')
        if (item['input_d2h_bytes'] != old['input_d2h_bytes']
                or item['forecast_order_sha256'] != old['forecast_order_sha256']
                or item['history_sha256'] != old['history_sha256']):
            raise ValueError('The combined transport changed the history or prediction payload')


def worker(job):
    build = rebind(phase.worker_source, ROOT=ROOT, METHODS=METHODS, ORDERS=ORDERS, budget=budget,
                   verify_reference=verify_reference)
    build()(job)


def read_streams(root, subdir, ids):
    for i, rid in enumerate(ids):
        items = [read_json(root/subdir/m/f'{i:03d}.json') for m in METHODS]
        for method, item in zip(METHODS, items, strict=True):
            if item['id'] != rid or item['method'] != method:
                raise ValueError('Timing receipt ordering changed')
            verify_native(item, items[0])
        yield items


def report(root, cfg):
    receipt = read_json(root/'measurement.json')
    counts = dict(smoke=len(METHODS)*len(cfg['smoke_ids']))
    counts.update({f'timing/{i}': len(o)*len(cfg['ids']) for i, o in enumerate(ORDERS)})
    if not receipt['passed'] or receipt['binding'] != digest(cfg) or receipt['counts'] != counts:
        raise ValueError('The timed comparison is incomplete')
    checked_outputs(root, receipt['files'])
    out = root/'report'
    out.mkdir(exist_ok=True)

    metrics = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_ms',
               'decode_demand_copies', 'decode_prefetch_copies')
    rows, by_request = [], {}
    for part in range(len(ORDERS)):
        for items in read_streams(root, f'timing/{part}', cfg['ids']):
            for item in items:
                lead = [x for x in item['head_lead_ms'] if x is not None]
                row = dict(id=item['id'], method=item['method'], round=part,
                           **{k: item[k] for k in metrics}, recall=item.get('recall'), exact=item.get('exact'),
                           head_lead_median_ms=median(lead) if lead else None,
                           head_ids_before_cutoff=sum(x > 0 for x in lead),
                           head_events=len(item['head_lead_ms']))
                rows.append(row)
                by_request[part, item['id'], item['method']] = row
    paired_rows = []
    for method, reference in ((METHODS[1], 'demand'), (METHODS[2], 'demand'), (METHODS[2], METHODS[1])):
        for field in ('decode_ms_per_token', 'request_ms'):
            differences = [
                fmean(by_request[i, rid, method][field] - by_request[i, rid, reference][field]
                      for i in range(len(ORDERS))) for rid in cfg['ids']
            ]
            paired_rows.append(dict(method=method, reference=reference, metric=field,
                                    faster_requests=sum(v < 0 for v in differences),
                                    **paired([('all', v) for v in differences], stratified=False)))
    diagnostics = []
    for items in read_streams(root, 'smoke', cfg['smoke_ids']):
        native_streams = items[0]['diagnostic']['d2h_streams']
        for item in items:
            data, steps = item['diagnostic'], item['decode_steps']
            streams = data['d2h_streams']
            copy_count = (sum(value[0] for stream, value in streams.items() if stream not in native_streams)
                          if len(native_streams) == 1 and all(k in streams for k in native_streams) else None)
            diagnostics.append(dict(id=item['id'], method=item['method'],
                predictor_d2h_per_token=copy_count/steps if copy_count is not None else None,
                input_d2h_bytes_per_token=item['input_d2h_bytes']/steps,
                **{f'{k}_ms_per_token': v for k, v in phase_metrics(data['timeline'], steps).items()}))
    for name, data in (('timing_by_request', rows), ('paired', paired_rows), ('diagnostic_by_request', diagnostics)):
        write_csv(out/(name+'.csv'), data)

    averages = {}
    sections = ['# 13 GB 残差交接和历史回传合用对照', '',
        '同一 worker，用原四题各跑三轮，每轮轮换三组的方法顺序。完整 decode 关闭逐层探针。'
        '原生路由、生成、预测排序、细库摘要及输入回传字节均通过校验。', '',
        '| 方法 | Decode ms/Token | 完整请求 ms | 按需复制/题 | 预取复制/题 | 组首提前量 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        avg = {key: fmean(r[key] for r in group)
               for key in ('decode_ms_per_token', 'request_ms', 'decode_demand_copies', 'decode_prefetch_copies')}
        leads = [r['head_lead_median_ms'] for r in group if r['head_lead_median_ms'] is not None]
        avg['group_head_lead_ms'] = lead = fmean(leads) if leads else None
        averages[method] = avg
        lead_text = '—' if lead is None else f'{lead:.3f}'
        sections.append(f"| {LABELS[method]} | {avg['decode_ms_per_token']:.3f} | {avg['request_ms']:.2f} "
                        f"| {avg['decode_demand_copies']:.1f} | {avg['decode_prefetch_copies']:.1f} | {lead_text} |")
    sections += ['', '组首提前量以目标 Gate 的 CPU 截止为终点，先取每题每轮中位数。'
                 '配对区间在每题内平均三轮后按四道题重采样。', '',
                 '| 短程诊断 | 预测输入 D2H 笔/Token | 显式等专家权重 ms/Token |',
                 '|---|---:|---:|']
    for method in METHODS:
        group = [row for row in diagnostics if row['method'] == method]
        n = [r['predictor_d2h_per_token'] for r in group if r['predictor_d2h_per_token'] is not None]
        copies = f'{fmean(n):.1f}' if n else '未测'
        sections.append(f"| {LABELS[method]} | {copies} | {fmean(r['wait_ms_per_token'] for r in group):.3f} |")
    sections += ['', '诊断使用两题各八步。显式权重等待来自模型流依赖区间。']
    (out/'summary.md').write_text('\n'.join(sections)+'\n', encoding='utf-8')
    atomic_json(out/'summary.json', dict(means=averages, paired=paired_rows, diagnostics=diagnostics,
        requests=receipt['counts'], gpu_sample_peak_bytes=receipt['peak_sample_bytes']))
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir()}


def launch():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == phase.ENTRY else arg
            for arg in phase.launch()]


run = _derive(phase.trial.base.control, (
    ("arm='deepseek13g'", "arm='shifted_readback_packed'"),
    ("run_stage('deepseek13g'", "run_stage('shifted-readback-packed'"),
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
