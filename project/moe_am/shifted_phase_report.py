"""Reconcile the stage controls and summarize phase and end-to-end receipts."""

from collections import defaultdict
from statistics import fmean, median

from . import deepseek_shifted_timeline as timeline
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .grouped_budget_compare import verify_native
from .shifted_phase_runtime import CONCURRENT_CONTROLS, EDITED, METHODS


PHASES = dict(
    entry='Token 进入模型 → 第 0 层',
    attention='层入口 → Attention 输出',
    publish='Attention 输出 → Gate 入口',
    gate='Gate 入口 → 出口',
    slots='Gate 出口 → 专家槽准备好',
    shared='槽准备好 → 路由开始',
    routed='路由执行扣显式权重等待',
    tail='第 0 层后半段、层尾及层间',
    next_token='第 26 层退出 → 下一 Token',
    wait='显式权重等待',
)
LABELS = dict(demand='按需 LRU', cache_only='仅并发缓存', input_only='并发缓存＋输入回传',
              score_only='再加评分与细库更新', full='上一版完整预取',
              readback_handoff='真实 ID 后交接残差', packed_history='历史向量合并回传')
DELTAS = (('cache_only', 'demand'), ('input_only', 'cache_only'), ('score_only', 'input_only'),
          ('full', 'score_only'), *((m, 'full') for m in EDITED))


def phase_metrics(data, steps):
    layers = defaultdict(list)
    for values in timeline.unpack('layers', data['layers']):
        row = dict(zip(timeline.FIELDS['layers'], values, strict=True))
        layers[row['step']].append(row)
    if sorted(layers) != list(range(steps)):
        raise ValueError('Unexpected model-stream decode coordinates')
    spans = defaultdict(int)
    for step, rows in sorted(layers.items()):
        if [r['layer'] for r in rows] != list(range(27)):
            raise ValueError('Incomplete model-stream layers')
        dense = rows[0]
        spans['entry'] += dense['enter_gpu_us']-dense['token_enter_gpu_us']
        spans['tail'] += dense['exit_gpu_us']-dense['attention_end_gpu_us']
        for row, prior in zip(rows[1:], rows[:-1], strict=True):
            spans['publish'] += row['gate_enter_gpu_us']-row['attention_end_gpu_us']
            spans['gate'] += row['gate_end_gpu_us']-row['gate_enter_gpu_us']
            spans['slots'] += row['leases_gpu_us']-row['gate_end_gpu_us']
            spans['shared'] += row['routed_start_gpu_us']-row['leases_gpu_us']
            spans['routed'] += row['routed_end_gpu_us']-row['routed_start_gpu_us']-row['explicit_wait_us']
            spans['tail'] += row['enter_gpu_us']-prior['exit_gpu_us']+row['exit_gpu_us']-row['routed_end_gpu_us']
            spans['wait'] += row['explicit_wait_us']
        spans['attention'] += sum(r['attention_end_gpu_us']-r['enter_gpu_us'] for r in rows)
        if step+1 < steps:
            spans['next_token'] += layers[step+1][0]['token_enter_gpu_us']-rows[-1]['exit_gpu_us']
    return {phase: spans[phase]/(1000*steps) for phase in PHASES}


def cpu_metrics(diag, steps):
    grouped = defaultdict(lambda: [0, 0, 0])
    for name, _t, layer, start, end, cpu in diag['cpu_spans']:
        group = 'dense_publish' if name=='publish_group' and layer==0 else name
        row = grouped[group]
        row[0] += 1
        row[1] += end-start
        row[2] += cpu
    root = diag['host_root']['rows']
    fields = diag['host_root']['phase_order']
    for name in fields[:6]:
        values = [r['phases'][name] for r in root]
        grouped[name] = [len(values), sum(r[0] for r in values), sum(r[1] for r in values)]
    native = diag['native_cpu']
    copied = sum(r[3]-r[2] for r in native)
    registered = sum(r[6]-r[5] for r in native)
    segments = [
        dict(operation=name, calls=n, wall_ms_per_token=wall/(steps*1e6),
             thread_cpu_ms_per_token=cpu/(steps*1e6))
        for name, (n, wall, cpu) in sorted(grouped.items())
    ]
    segments += [dict(operation='native_id_copy_call', calls=len(native), wall_ms_per_token=copied/(steps*1e6),
                      thread_cpu_ms_per_token=None),
                 dict(operation='native_demand_registered', calls=len(native), wall_ms_per_token=registered/(steps*1e6),
                      thread_cpu_ms_per_token=None)]
    return segments


def kernel_metrics(diag, steps):
    grouped = defaultdict(list)
    for row in diag['kernels']:
        grouped[row['role']].append(row)
    for role, rows in sorted(grouped.items()):
        fields = ('active_ns', 'between_kernel_ns', 'late_host_launch_lower_ns', 'h2d_overlap_ns')
        yield dict(role=role, coverage=len(rows), kernels=sum(r['kernels'] for r in rows), **{
            key: sum(r[key] for r in rows)/(steps*1e6) if all(r[key] is not None for r in rows) else None
            for key in fields})


def load(root, phase, methods, ids):
    for index, rid in enumerate(ids):
        entries = {m: read_json(root/phase/m/f'{index:03d}.json') for m in methods}
        ref = entries[methods[0]]
        for method, data in entries.items():
            if data['id'] != rid or data['method'] != method:
                raise ValueError('Measured stream coordinate differs')
            verify_native(data, ref)
        if 'demand' in entries:
            no_speculation = [entries[m] for m in ('demand', *CONCURRENT_CONTROLS, 'score_only')]
            if len({r['demand_copy_sha256'] for r in no_speculation}) != 1:
                raise ValueError('A no-prefetch control changed the real LRU copy sequence')
            if (any(entries[m]['input_d2h_bytes'] for m in ('demand', 'cache_only'))
                    or len({entries[m]['input_d2h_bytes'] for m in methods if m not in ('demand','cache_only')}) != 1
                    or entries['input_only']['input_d2h_bytes'] <= 0):
                raise ValueError('Input delivery controls do not match the real byte count')
        yield rid, entries


def timing_metrics(by_round, methods):
    average = {}
    for nm in methods:
        ma = [r for r in by_round if r['method'] == nm]
        average[nm] = {}
        for field in tuple(ma[0].keys() - {'method', 'round', 'id'}):
            if any(r[field] is None for r in ma):
                continue
            grouped = defaultdict(list)
            for r in ma:
                grouped[r['id']].append(r[field])
            average[nm][field] = fmean(fmean(r) for r in grouped.values())
    return average


def report(root, cfg):
    proof = read_json(root/'measurement.json')
    expected = dict(smoke=len(METHODS)*len(cfg['smoke_ids']))
    expected.update({f'timing/{i}': len(order)*len(cfg['ids']) for i, order in enumerate(cfg['orders'])})
    if not proof['passed'] or proof['binding'] != digest(cfg) or proof['counts'] != expected:
        raise ValueError('Incomplete controlled phase comparison')
    checked_outputs(root, proof['files'])
    folder = root/'report'
    folder.mkdir(exist_ok=True)
    phases, kernels, cpu, d2h, timing = [], [], [], [], []
    for rid, entries in load(root, 'smoke', METHODS, cfg['smoke_ids']):
        for method, data in entries.items():
            key = dict(id=rid, method=method)
            diag, steps = data['diagnostic'], data['decode_steps']
            phases.append(dict(key, **phase_metrics(diag['timeline'], steps)))
            kernels.extend(dict(key, **k) for k in kernel_metrics(diag, steps))
            d2h.append(dict(key, total_cuda_d2h_activities=sum(r[0] for r in diag['d2h_streams'].values()),
                            duration_ms_per_token=sum(r[1] for r in diag['d2h_streams'].values())/(steps*1e6),
                            cuda_streams=len(diag['d2h_streams']), kernel_error=diag['kernel_error']))
            cpu.extend(dict(key, **content) for content in cpu_metrics(diag, steps))
    fields = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_ms',
              'decode_demand_copies', 'decode_prefetch_copies', 'input_d2h_bytes', 'recall', 'exact')
    for r, order in enumerate(cfg['orders']):
        for rid, data in load(root, f'timing/{r}', tuple(order), cfg['ids']):
            for method, item in data.items():
                leads = [v for v in item['head_lead_ms'] if v is not None]
                timing.append(dict(id=rid, method=method, round=r, **{k: item.get(k) for k in fields},
                                   group_head_p50_ms=median(leads) if leads else None,
                                   group_head_before_cutoff=sum(x > 0 for x in leads),
                                   group_head_events=len(item['head_lead_ms'])))
    for name, rows in (('phase_by_request', phases), ('cpu_calls', cpu), ('cuda_kernel_roles', kernels),
                       ('cuda_d2h_activities', d2h), ('timing_by_request', timing)):
        if rows:
            write_csv(folder/(name+'.csv'), rows)
    phase_means = {m: {k: fmean(row[k] for row in phases if row['method']==m) for k in PHASES} for m in METHODS}
    phase_deltas = [{'method': a, 'reference': b, **{k: phase_means[a][k]-phase_means[b][k] for k in PHASES}}
                    for a, b in DELTAS]
    write_csv(folder/'phase_deltas.csv', phase_deltas)
    first = timing_metrics([r for r in timing if r['round']==0], METHODS)
    paired = timing_metrics(timing, ('full', *EDITED))
    atomic_json(folder/'summary.json', dict(phase_ms_per_token=phase_means, phase_deltas=phase_deltas,
        wall_round0=first, wall_prefetch_two_orders=paired, requests=expected,
        gpu_sample_peak_bytes=proof['peak_sample_bytes']))
    lines = ['# 13 GB 八组预取分段诊断', '',
        '同机同一 worker。两题各八步开逐层探针，四题各 64 步测完整 decode。'
        '三种预取方案再反向测试一轮。模型原生路由、生成与停止原因一致，'
        '无预取对照的实际按需复制序列一致。', '',
        '| 方案 | 第一轮 decode ms/Token | 请求 ms | 按需复制/题 | 预取复制/题 |',
        '|---|---:|---:|---:|---:|']
    for method, row in first.items():
        lines.append(f"| {LABELS[method]} | {row['decode_ms_per_token']:.3f} | {row['request_ms']:.2f} "
                     f"| {row['decode_demand_copies']:.1f} | {row['decode_prefetch_copies']:.1f} |")
    lines += ['', '| 预取方案 | 两轮 decode ms/Token | 请求 ms | 首层预测到目标 Gate CPU 截止的中位提前量 ms |',
              '|---|---:|---:|---:|']
    for method, row in paired.items():
        lead = row.get('group_head_p50_ms')
        margin = '未测' if lead is None else f'{lead:.3f}'
        lines.append(f"| {LABELS[method]} | {row['decode_ms_per_token']:.3f} | {row['request_ms']:.2f} | {margin} |")
    lines += ['', '逐层探针只用于定位。CPU 调用耗时、GPU 活跃时间、H2D 重叠和模型流区间可以相互覆盖。', '',
              '| 区间 ms/Token | 并发缓存增量 | 输入交接增量 | 评分与细库增量 | 专家预取增量 | 延后交接减原版 | 合并历史减原版 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for k, label in PHASES.items():
        lines.append('| '+label+' | '+' | '.join(f'{d[k]:+.3f}' for d in phase_deltas)+' |')
    (folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {str(path.relative_to(root)): sha_file(path) for path in folder.iterdir()}
