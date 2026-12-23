"""Build the paired whole-versus-half expert transfer report from sealed rows."""

from collections import Counter
from statistics import fmean

from .cache_followup_live import require, write_csv
from .common import atomic_json, read_json, sha_file
from .paired_residual_6544_report import quality
from .paired_residual_live import NATIVE
from .projected_begin80_report import FORECAST, QUALITY_COUNTS
from .projected_progress_report import paired_range, request_draws
from .warm_block_half_transport import EXPERT_BYTES, HALF_BYTES
from .warm_block_handoff_bench import read_cell

METHODS = ('new6544', 'half6544')
LABELS = {'new6544': '整专家', 'half6544': '对半分块'}
HOST_LABELS = {
    'prefetch_initial_submit': '发起整专家或第一半预取',
    'demand_initial_submit': '发起全量按需复制',
    'second_half_submit': '提交第二半，含按需接管',
    'first_half_wait': '后台等第一半完成',
    'gate_or_demand_pause': '后台让行等待',
    'terminal_copy_wait': '后台等最终完成',
    'native_demand_control': '模型线程检查尾块，含接管或取消',
    'abandon_slot': '取消尾块并撤掉不完整映射',
}
TRACE_LABELS = {
    'future_fifo_lower_bound_ns': '之前提交的后层预取占用搬运流',
    'model_dependency_ns': '模型流显式等权重',
    'future_fifo_overlapping_model_dependency_lower_bound_ns': '前两项已证实的交集',
}
METRICS = (
    'decode_ms_per_token', 'request_ms', 'tail_drain_ms', 'decode_demand_copies', 'decode_prefetch_copies',
    'decode_transfer_bytes', 'decode_abandoned_experts', 'decode_abandoned_bytes', 'decode_promoted_experts',
    'decode_promoted_bytes', 'decode_prefetch_pieces', 'decode_memcpy_calls', 'decode_recorded_copy_events',
)


def formal_row(item, method):
    row = dict(item)
    fields = ('decode_demand_copies', 'decode_prefetch_copies', 'decode_transfer_bytes',
              'decode_speculative_bytes', 'decode_demand_bytes', 'decode_abandoned_bytes',
              'decode_abandoned_experts', 'decode_promoted_experts', 'decode_promoted_bytes',
              'decode_prefetch_pieces', 'decode_prefetch_finished', 'decode_memcpy_calls',
              'decode_recorded_copy_events', 'decode_paused_experts')
    row.update({key: int(item[key]) for key in fields})
    steps = int(item['decode_steps'])
    demand, prefetch, cancelled, promoted = (
        row[field] for field in ('decode_demand_copies', 'decode_prefetch_copies',
                                 'decode_abandoned_experts', 'decode_promoted_experts'))
    require(row['decode_transfer_bytes'] == row['decode_speculative_bytes'] + row['decode_demand_bytes']
            and row['decode_transfer_bytes'] + row['decode_abandoned_bytes'] == EXPERT_BYTES * (demand + prefetch)
            and row['decode_prefetch_finished'] + cancelled == prefetch,
            'Logical and physical expert transfers do not reconcile')
    if method == 'half6544':
        require(row['decode_abandoned_bytes'] == cancelled * HALF_BYTES
                and row['decode_promoted_bytes'] == promoted * HALF_BYTES
                and row['decode_prefetch_pieces'] == 2 * prefetch - promoted - cancelled
                and row['decode_memcpy_calls'] == 2 * demand + 3 * prefetch - 2 * cancelled
                and row['decode_recorded_copy_events'] == 2 * demand + 3 * prefetch - cancelled,
                'Half-expert fences, launches or byte accounting changed')
    else:
        require(not cancelled and not promoted and row['decode_memcpy_calls'] == 2 * (demand + prefetch)
                and row['decode_recorded_copy_events'] == row['decode_memcpy_calls'],
                'The whole-expert control is not using the native two-copy path')
    row.update(decode_ms_per_token=float(item['decode_ms']) / steps, request_ms=float(item['request_ms']),
               tail_drain_ms=float(item['tail_drain_ms']), prefill_ms=float(item['prefill_ms']))
    row.update(quality(item, range(1, 5)))
    return row


def diagnostic_metrics(items):
    host, h2d = {}, {}
    for item in items:
        for stage, values in item['host_timing'].items():
            host.setdefault(stage, Counter()).update(values)
        for unit in item['h2d_units']:
            key = unit['kind'], unit['bytes_per_unit']
            h2d.setdefault(key, Counter()).update(copies=unit['copies'], total_stream_ms=unit['total_stream_ms'])
    steps = sum(item['steps'] for item in items)
    host_rows = [dict(stage=label, calls=v['calls'], wall_us_per_call=v['wall_ns'] / v['calls'] / 1000,
                      thread_cpu_us_per_call=v['thread_cpu_ns'] / v['calls'] / 1000,
                      wall_ms_per_token=v['wall_ns'] / steps / 1e6,
                      thread_cpu_ms_per_token=v['thread_cpu_ns'] / steps / 1e6)
                 for label, v in host.items()]
    device_rows = [dict(kind=kind, bytes_per_unit=size, copies=v['copies'],
                        mean_stream_ms=v['total_stream_ms'] / v['copies'],
                        stream_ms_per_token=v['total_stream_ms'] / steps)
                   for (kind, size), v in sorted(h2d.items())]
    trace = {field: fmean(item['totals'][field] / item['steps'] / 1e6 for item in items)
             for field in TRACE_LABELS}
    return host_rows, device_rows, trace


def report(root, cfg):
    control = root / 'full'
    receipts, formal, diagnostic = {}, {}, {}
    for method in METHODS:
        for run, size in enumerate((80, cfg['diagnostic_size'])):
            receipt, rows = read_cell(control, cfg, run, method, size)
            folder = control / f'r{run}' / method
            receipts[str(folder.relative_to(root))] = sha_file(folder / 'complete.json')
            accepted = [formal_row(item, method) for item in rows]
            if not run:
                require('diagnostic.json' in receipt['files'], 'Missing two-prompt native smoke')
                formal[method] = accepted
                continue
            diagnostic[method] = []
            for i, row in enumerate(accepted):
                name = f'profile{i}.json'
                require(name in receipt['files'], 'Missing sealed copy probe')
                item = read_json(folder / name)
                require(item['id'] == row['id'] and item['steps'] == int(row['decode_steps'])
                        and item['totals']['prefetch_bytes'] == row['decode_speculative_bytes']
                        and item['totals']['demand_bytes'] == row['decode_demand_bytes'],
                        'Profile does not match the measured request and bytes')
                diagnostic[method].append(item)
            for i, row in enumerate(accepted):
                require(all(row[k] == formal[method][i][k] for k in (*NATIVE, *FORECAST, *QUALITY_COUNTS)),
                        'Diagnostic changed prediction or native outputs')

    for before, after in zip(*(formal[method] for method in METHODS), strict=True):
        require(all(before[k] == after[k] for k in (*NATIVE, *FORECAST, *QUALITY_COUNTS)),
                'Splitting copies changed the predictor or native results')
    draws = request_draws([row['category'] for row in formal[METHODS[0]]])
    sample = {
        method: dict(method=method, requests=80, steps=sum(int(r['decode_steps']) for r in formal[method]),
                     **{key: fmean(r[key] for r in formal[method]) for key in
                        (*METRICS, 'recall_at_6', 'exact_top6', 'prefill_ms')})
        for method in METHODS
    }
    base, split = [sample[method] for method in METHODS]
    paired = {}
    for key in METRICS:
        differences = [b[key] - a[key] for a, b in zip(*(formal[m] for m in METHODS), strict=True)]
        lower, upper = paired_range(differences, draws)
        paired[key] = dict(metric=key, difference=fmean(differences), lower95=lower, upper95=upper)

    host_rows, device_rows, traces = [], [], {}
    for method in METHODS:
        host, device, traces[method] = diagnostic_metrics(diagnostic[method])
        host_rows.extend(dict(method=method, **row) for row in host)
        device_rows.extend(dict(method=method, **row) for row in device)

    out = root / 'report'
    out.mkdir(exist_ok=True)
    write_csv(out / 'requests.csv', [row for method in METHODS for row in formal[method]])
    write_csv(out / 'system.csv', list(sample.values()))
    write_csv(out / 'paired.csv', list(paired.values()))
    write_csv(out / 'host_timing.csv', host_rows)
    write_csv(out / 'h2d_units.csv', device_rows)
    write_csv(out / 'copy_wait.csv', [dict(method=method, **values) for method, values in traces.items()])
    atomic_json(out / 'provenance.json', dict(receipts=receipts, formal_requests_per_arm=80,
                diagnostic_requests_per_arm=cfg['diagnostic_size'], bootstrap_draws=2000, seed=17))

    lines = ['# 6544 整专家与对半预取', '',
             '24 GB 显存采样目标，895 个分层 LRU 槽。正式计时用相同顺序的 80 道 WildChat 请求，'
             '每组 5,093 个真实 decode 步，无细分探针。两组各自清空缓存，随后在同一请求流内保留暖缓存。', '',
             '| 方法 | Decode ms/Token | 完整请求秒 | 按需整专家/题 | 预取起始/题 | 搬运量 GB/题 |',
             '|---|---:|---:|---:|---:|---:|']
    for method, row in sample.items():
        lines.append(f"| {LABELS[method]} | {row['decode_ms_per_token']:.3f} | {row['request_ms'] / 1000:.3f} | "
                     f"{row['decode_demand_copies']:.2f} | {row['decode_prefetch_copies']:.2f} | "
                     f"{row['decode_transfer_bytes'] / 1e9:.3f} |")
    d = paired['decode_ms_per_token']
    lines += ['', f"对半减整专家的配对差为 **{d['difference']:+.3f} ms/Token**，"
              f"95% 区间 [{d['lower95']:+.3f}, {d['upper95']:+.3f}]。"
              "区间按类别配对重采样整条请求 2,000 次，每组正式计时一轮。", '',
              f"第二半被取消 **{split['decode_abandoned_experts']:.2f} 次/题**，"
              f"对应未提交 **{split['decode_abandoned_bytes'] / 1e9:.3f} GB/题**。"
              f"真实需求只补第二半 **{split['decode_promoted_experts']:.2f} 次/题**。"
              "取消前已经提交的第一半仍需完成，部分权重所在槽在复制结束前保留完成事件。", '',
              f"每题 CUDA H2D API 调用由 **{base['decode_memcpy_calls']:.2f} 增至 "
              f"{split['decode_memcpy_calls']:.2f}**，正式复制计时及完成事件记录由 "
              f"**{base['decode_recorded_copy_events']:.2f} 增至 "
              f"{split['decode_recorded_copy_events']:.2f}**。第二半跨越两块原始 CPU 张量，"
              "完整补齐会比原来多一条实际复制命令。", '',
              '## 分项诊断', '',
              f"另跑相同的前 {cfg['diagnostic_size']} 道请求，先测整专家再测对半。"
              "下表是区间累计，其中模型线程检查包含接管或取消。后台等待、CUDA 活动与模型计算可以交叠。", '',
              '| 操作 | 整专家墙钟 ms/Token | 对半墙钟 ms/Token | 对半线程 CPU ms/Token |',
              '|---|---:|---:|---:|']
    hosts = {(r['method'], r['stage']): r for r in host_rows}
    for stage, label in HOST_LABELS.items():
        old, new = [hosts.get((method, stage)) for method in METHODS]
        values = [(old, 'wall_ms_per_token'), (new, 'wall_ms_per_token'), (new, 'thread_cpu_ms_per_token')]
        lines.append(f"| {label} | " + ' | '.join(f'{row[k]:.3f}' if row else '—' for row, k in values) + ' |')
    lines += ['', '| GPU 时间线，ms/Token | 整专家 | 对半分块 |', '|---|---:|---:|']
    for field, label in TRACE_LABELS.items():
        lines.append(f"| {label} | {traces[METHODS[0]][field]:.3f} | {traces[METHODS[1]][field]:.3f} |")
    lines += ['', '后层预取占流及交集按按需提交后的 GPU 标记计算下界。各段用时可重叠，整体差值以无探针轮为准。'
              '单次复制的流内耗时另见 h2d_units.csv，其中包含复制命令及其流内间隙。', '',
              f"三类模型结果逐题一致，包括生成 ID、停止原因和原生路由。两组匹配行及预测 ID 一致，"
              f"Recall@6 为 {split['recall_at_6']:.2%}，完整集合命中率为 {split['exact_top6']:.2%}。"]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {name: sha_file(out / name) for name in ('requests.csv', 'system.csv', 'paired.csv',
            'host_timing.csv', 'h2d_units.csv', 'copy_wait.csv', 'provenance.json', 'summary.md')}
