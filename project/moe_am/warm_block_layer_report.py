"""Read the matched timelines and account for the model-stream difference."""

from collections import Counter, defaultdict
import csv
import gzip
import json
from statistics import fmean

from .cache_followup_live import require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import atomic_json, sha_file
from .warm_block_layer_probe import DENSE_FIELDS, LAYER_FIELDS


PHASES = {
    'attention': '层入口到 attention 输出',
    'attention_to_gate': 'attention 输出到 Gate 入口',
    'gate': 'Gate 入口到输出',
    'ids_handoff': 'Gate 输出到 CPU 取得真实 ID',
    'lease_prep': 'CPU ID 就绪到专家槽和复制准备结束',
    'pre_routed': '准备结束到路由计算入口（含提前算的共享分支）',
    'weight_dependency': '路由计算中显式等待专家权重',
    'routed_remaining': '路由计算区间扣除显式权重等待',
    'post_routed': '路由计算结束到 FFN 输出（含未提前算的共享分支）',
    'ffn_to_exit': 'FFN 输出到层退出',
    'dense_ffn': '第 0 层 attention 输出到 dense FFN 输出',
    'outside_blocks': '层间、Token 间和生成头等层外时间',
}


def stages(marks, wait, layer):
    if not layer:
        start, attn, ffn, end = marks
        return {'attention': attn-start, 'dense_ffn': ffn-attn, 'ffn_to_exit': end-ffn}
    start, attn, gate, gate_end, ids, leases, routed, done, ffn, end = marks
    require(0 <= wait <= done-routed, 'Explicit copy wait exceeds routed interval')
    return {
        'attention': attn-start, 'attention_to_gate': gate-attn, 'gate': gate_end-gate,
        'ids_handoff': ids-gate_end, 'lease_prep': leases-ids,
        'pre_routed': routed-leases, 'weight_dependency': wait,
        'routed_remaining': done-routed-wait, 'post_routed': ffn-done, 'ffn_to_exit': end-ffn,
    }


def load(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def summarize_request(tokens):
    totals = Counter()
    layer_rows = [Counter() for _ in range(27)]
    for (start, _), (_, _), rows in tokens:
        for i, (gpu, cpu, wait, copies, deps) in enumerate(rows):
            phase = stages(gpu, wait, i)
            totals.update(phase)
            r = layer_rows[i]
            r.update(phase)
            r.update(layer_ns=gpu[-1]-gpu[0], exit_from_token_ns=gpu[-1]-start, demand_copies=copies,
                     dependency_events=deps, cpu_layer_ns=cpu[-1]-cpu[0])
            if i:
                r.update(routed_end_from_token_ns=gpu[7]-start, routed_ns=gpu[7]-gpu[6],
                         cpu_ids_handoff_ns=cpu[4]-cpu[3], cpu_lease_ns=cpu[5]-cpu[4],
                         cpu_routed_issue_ns=cpu[7]-cpu[6])
    total = tokens[-1][1][0] - tokens[0][0][0]
    totals['outside_blocks'] = total - sum(totals.values())
    require(totals['outside_blocks'] >= 0, 'Layer totals exceed decode span')
    totals['timeline_total'] = total
    steps = len(tokens)
    return ({k: totals[k] / (steps * 1e6) for k in (*PHASES, 'timeline_total')},
            [{k: v / steps / (1e3 if k.endswith('_ns') or k in PHASES else 1)
              for k,v in r.items()} for r in layer_rows])


def historical(cfg, ctl):
    file = ctl.cfg_path('deepseek_wildchat_lru24g_wait_cost80_v1', 'report/system.csv')
    whole = ctl.sealed.ROOT / 'complete.json'
    require(sha_file(file) == cfg['historical_lru_summary'] and
            sha_file(whole) == cfg['historical_whole_seal'], 'Historical timing sources changed')
    with file.open(newline='') as stream:
        historical_lru = list(csv.DictReader(stream))[0]
    with (whole.parent / 'report/system.csv').open(newline='') as stream:
        historical_whole = next(row for row in csv.DictReader(stream) if row['arm'] == 'whole')
    return float(historical_lru['decode_ms_per_token']), float(historical_whole['decode_ms_per_token'])


def align(writer, index, rid, left, right, groups):
    for step, (a, b) in enumerate(zip(left, right, strict=True)):
        for layer, (x, y) in enumerate(zip(a[2], b[2], strict=True)):
            a_marks, b_marks = x[0], y[0]
            routed_base, routed_alt = (a_marks[7], b_marks[7]) if layer else (None, None)
            x_time = routed_base - a[0][0] if layer else None
            y_time = routed_alt - b[0][0] if layer else None
            a_span, b_span = a_marks[-1] - a_marks[0], b_marks[-1] - b_marks[0]
            writer.writerow((index, rid, step, layer, x_time, y_time, y_time-x_time if layer else None,
                             routed_base, routed_alt, a_marks[-1]-a[0][0], b_marks[-1]-b[0][0],
                             a_span, b_span, x[2], y[2], x[3], y[3]))
            if layer:
                group = 'both_no_demand' if x[3] == y[3] == 0 else (
                    '6544_fewer_demand' if y[3] < x[3] else
                    '6544_more_demand' if y[3] > x[3] else 'same_nonzero_demand')
                g = groups[group]
                g.update(steps=1, lru_layer_ns=a_span, trial_layer_ns=b_span,
                         lru_wait_ns=x[2], trial_wait_ns=y[2])


def kernel_summary(ctl):
    sources = {code: load(ctl.OUTPUT / code / 'smoke1.json.gz') for code in ctl.CODES}
    raw = {key: val['kernel_profile'] for key, val in sources.items()}
    if any('unavailable' in entry for entry in raw.values()):
        return dict(status='unavailable', **raw)
    baseline, trial = (raw[code]['rows'] for code in ctl.CODES)
    require(len(baseline) == len(trial) == 208 and all(
        (a['step'], a['layer']) == (b['step'], b['layer']) for a,b in zip(baseline, trial, strict=True)),
        'Unmatched kernel profile')
    data = dict(status='measured', id=next(iter(sources.values()))['id'], tokens=8, rows={})
    for code, rows in zip(ctl.CODES, (baseline, trial), strict=True):
        spans = sources[code]['tokens']
        results = summarize_request(spans)[0]
        data['rows'][code] = dict(
            kernels_per_token=sum(r['kernels'] for r in rows)/8,
            active_ms_per_token=sum(r['active_ns'] for r in rows)/8e6,
            routed_with_wait_ms_per_token=results['weight_dependency']+results['routed_remaining'],
            routed_excluding_explicit_wait_ms_per_token=results['routed_remaining'])
    return data


def report(cfg):
    from . import warm_block_layer_timeline as ctl

    receipts = {arm: ctl.read_cell(arm, cfg)[1] for arm in ctl.CODES}
    path = ctl.ROOT / 'report'
    path.mkdir(exist_ok=True)
    ctl.budget(12 << 20)
    systems = []
    layers = {}
    groups = defaultdict(Counter)
    paired = path / 'aligned_layers.csv.gz'
    partial = path / 'aligned_layers.part.gz'
    with gzip.open(partial, 'wt', encoding='utf8', newline='', compresslevel=2) as stream:
        writer = csv.writer(stream)
        writer.writerow(('index','id','decode_step','layer',
                         'routed_done_lru_from_token_ns','routed_done_6544_from_token_ns','routed_lag_ns',
                         'routed_done_lru_from_decode_start_ns','routed_done_6544_from_decode_start_ns',
                         'block_exit_lru_from_token_ns','block_exit_6544_from_token_ns',
                         'layer_lru_ns','layer_6544_ns','explicit_wait_lru_ns','explicit_wait_6544_ns',
                         'demand_copies_lru','demand_copies_6544'))
        for index, (a, b) in enumerate(zip(*(receipts[arm] for arm in ctl.CODES), strict=True)):
            require(a['id'] == b['id'], 'Paired request order changed')
            compared = []
            for code, row in zip(ctl.CODES, (a,b), strict=True):
                trace = load(ctl.OUTPUT / code / f'timeline/{index:03d}.json.gz')
                count = int(row['decode_steps'])
                require((trace['index'], trace['id'], trace['steps']) == (index, row['id'], count)
                        and len(trace['tokens']) == count, 'Wrong timeline identity')
                compared.append(trace['tokens'])
                totals, by_layer = summarize_request(trace['tokens'])
                systems.append(dict(arm=code, index=index, id=row['id'], steps=count,
                                    category=row['category'], request_ms=float(row['request_ms']),
                                    wall_decode=float(row['decode_ms'])/count,
                                    demand_copies=int(row['decode_demand_copies']),
                                    prefetch_copies=int(row['decode_prefetch_copies']), **totals))
                layers[index, code] = by_layer
            align(writer, index, a['id'], *compared, groups)
    partial.replace(paired)
    totals_by_arm = [[r for r in systems if r['arm'] == arm] for arm in ctl.CODES]
    phase_rows = []
    for field in (*PHASES, 'timeline_total', 'wall_decode', 'request_ms', 'demand_copies', 'prefetch_copies'):
        a, b = ([r[field] for r in arm] for arm in totals_by_arm)
        delta, low, high = paired_bootstrap([y-x for x,y in zip(a,b,strict=True)],
                                           [r['category'] for r in totals_by_arm[0]])
        phase_rows.append(dict(stage=field, meaning=PHASES.get(field,''), lru=fmean(a), block6544=fmean(b),
                               difference=delta, lo95=low, hi95=high))
    totals = {r['stage']: r for r in phase_rows}
    require(abs(sum(totals[s]['difference'] for s in PHASES)-totals['timeline_total']['difference']) < 1e-6,
            'Stage deltas do not reconcile with total')

    by_layer = []
    fields = sorted(set().union(*(set(r) for data in layers.values() for r in data)))
    for layer in range(27):
        fields_for_layer = fields if layer else ('layer_ns', 'exit_from_token_ns', 'cpu_layer_ns',
                                                   'attention', 'dense_ffn', 'ffn_to_exit')
        row = {'layer': layer}
        for field in fields:
            if field not in fields_for_layer:
                a = b = delta = None
            else:
                a,b = [fmean(layers[i,c][layer].get(field,0.) for i in range(len(receipts[c])))
                       for c in ctl.CODES]
                delta = b-a
            label = field.removesuffix('_ns')+'_us' if field.endswith('_ns') or field in PHASES else field
            row.update({label+'_lru':a,label+'_6544':b,label+'_delta':delta})
        by_layer.append(row)

    grouped = []
    for group,c in sorted(groups.items()):
        a,b = (c[k]/(c['steps']*1e3) for k in ('lru_layer_ns','trial_layer_ns'))
        x,y = (c[k]/(c['steps']*1e3) for k in ('lru_wait_ns','trial_wait_ns'))
        grouped.append(dict(group=group, layer_steps=c['steps'], lru_layer_us=a, trial_layer_us=b,
                            layer_delta_us=b-a, lru_wait_us=x, trial_wait_us=y))
    profile = kernel_summary(ctl)
    atomic_json(path/'routed_kernels.json',profile)
    atomic_json(path/'timeline_fields.json',dict(routed_layer=LAYER_FIELDS, dense_layer=DENSE_FIELDS,
                per_layer=['GPU ns','CPU ns','explicit weight wait ns','new demand copies','wait events'],
                origin='First true decode entry separately on GPU and host clocks'))
    for name,values in (('phases',phase_rows),('by_layer',by_layer),('by_request',systems),
                         ('matched_miss_counts',grouped)):
        write_csv(path/(name+'.csv'),values)
    prior_lru, prior_alt = historical(cfg, ctl)
    lines = [
        '# 按需 LRU 与整专家 6544 逐层对齐',
        '',
        '同序 80 道 WildChat，两组各 5,093 个真实 decode Token。采用 24 GB 显存采样目标、895 个分层 LRU 槽与相同的共享分支执行优化。各组从同一初始状态开始，组内跨请求保持暖缓存。真实路由、生成及停止原因逐题一致。',
        '',
        f'此前分开封存的无探针计时为 {prior_lru:.3f} 和 {prior_alt:.3f} ms/Token。'
        '本次两组各跑一次逐层诊断，探针会增加开销。以下差值的 95% 区间按请求分层配对重采样 2,000 次。',
        '',
        '| 区间 | 按需 LRU ms/Token | 6544 ms/Token | 6544 − LRU | 95% 区间 |',
        '|---|---:|---:|---:|---:|',
    ]
    for name in (*PHASES, 'timeline_total', 'wall_decode'):
        r = totals[name]
        label = PHASES.get(name, {'timeline_total':'首个 decode 入口到最后一次模型输出',
                                  'wall_decode':'诊断 decode 墙钟'} .get(name))
        lines.append(f"| {label} | {r['lru']:.3f} | {r['block6544']:.3f} | {r['difference']:+.3f} | "
                     f"[{r['lo95']:+.3f}, {r['hi95']:+.3f}] |")
    lines.extend(['', '各区间在模型流时间线上首尾相接，权重等待从路由区间扣除后单列。'
                  '区间里会同时出现 GPU 工作和等待 CPU 提交的间隙。CPU 墙钟另存于原始记录，'
                  '不可与 GPU 流各区间直接相加。', '',
                  '| 物理层 | 路由完成 LRU ms | 路由完成 6544 ms | 6544 累计差 ms | 本层总差 µs |',
                  '|---:|---:|---:|---:|---:|'])
    for r in by_layer[1:]:
        prefix = 'routed_end_from_token_us_'
        a,b,d = (r[prefix+k] / 1000 for k in ('lru','6544','delta'))
        lines.append(f"| {r['layer']} | {a:.3f} | {b:.3f} | {d:+.3f} | {r['layer_us_delta']:+.1f} |")
    lines += ['', '完成时点以各自当前 Token 的模型入口为零点。配对明细也保存自首个真实 decode 起算的累计时点。'
              '路由完成在六个原生专家的最后一次累加之后。']
    if profile['status']=='measured':
        a,b = (profile['rows'][arm]['active_ms_per_token'] for arm in ctl.CODES)
        lines += ['', f'另在相同的短请求上用 8 个真实 decode 步记录实际 GPU kernel。'
                  f'路由分支 GPU kernel 共占 {a:.3f} 和 {b:.3f} ms/Token。此项只覆盖该短请求。']
    else:
        lines += ['', '短请求 profiler 未能核验路由 GPU kernel 归属，核验细节见 routed_kernels.json。']
    lines += ['', '[逐层统计](by_layer.csv) · [逐 Token 层配对](aligned_layers.csv.gz) · [同缺失数对照](matched_miss_counts.csv)', '']
    (path/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    return {p.name:sha_file(p) for p in sorted(path.iterdir()) if p.is_file()}
