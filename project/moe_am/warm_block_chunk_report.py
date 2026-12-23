"""Paired 6544 timings and independently measured copy-queue statistics."""

from collections import Counter, defaultdict
import gzip
import json
from statistics import fmean

from .cache_followup_live import require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import sha_file
from .warm_lookahead import _metrics, NATIVE


def timing(row):
    result = _metrics(row)
    for field in ('prefill_ms', 'text_ready_ms', 'decode_speculative_bytes', 'decode_demand_bytes',
                  'decode_prefetch_pieces', 'decode_promoted_experts', 'decode_promoted_bytes',
                  'decode_paused_experts', 'device_sample_peak'):
        result[field] = float(row[field])
    result['prediction_cpu_ms_per_token'] = (int(row['prediction_core_ns']) + int(row['auxiliary_route_ns'])) / (
        1e6 * int(row['decode_steps']))
    return result


def verify_diagnostic(directory, receipt, index, row):
    path = f'diagnostic/{index:03d}.json.gz'
    require(receipt['files'].get(path) == sha_file(directory/path), 'Diagnostic request receipt changed')
    with gzip.open(directory/path, 'rt', encoding='utf8') as stream:
        value = json.load(stream)
    layers, totals = value['layers'], value['totals']
    require(value['id'] == row['id'] and value['index'] == index
            and [r['layer'] for r in layers] == list(range(1, 27))
            and all(r['steps'] == int(row['decode_steps']) for r in layers),
            'Incomplete per-layer coverage')
    require(all(sum(r[k] for r in layers) == v for k,v in totals.items())
            and totals['prefetch_bytes'] == int(row['decode_speculative_bytes'])
            and totals['demand_bytes'] == int(row['decode_demand_bytes'])
            and totals['prefetch_pieces'] == int(row['decode_prefetch_pieces']),
            'Per-piece instrumentation differs from the actual transfer ledger')
    return totals, layers


def report(cfg):
    from . import warm_block_chunk as control
    codes, diag_codes = cfg['timed_arms'], cfg['diagnostic_arms']
    sealed = control.sealed_rows(cfg)
    cells = {code: control.read_cell(code, cfg) for code in codes + diag_codes}
    native = (*NATIVE, 'prediction_sha256')
    require(all(all(all(ref[f] == row[f] for f in native) for ref, row in zip(sealed, rows, strict=True))
                for _, rows in cells.values()), 'Native output or prediction changed')
    out = control.ROOT / 'report'
    control.budget(2 << 20)
    out.mkdir(exist_ok=True)
    per_request, all_system, contrasts = [], {}, []
    raw_time = {}
    for code in codes:
        receipt, rows = cells[code]
        raw_time[code] = vals = [timing(r) for r in rows]
        starts = sum(int(r['decode_prefetch_copies']) for r in rows)
        hits = sum(sum(int(r[f'h{h}_hits']) for h in range(1, 5)) for r in rows)
        eligible = sum(int(r['decode_steps'])*25 for r in rows)
        all_system[code] = dict(arm=code, requests=len(rows), steps=eligible//25,
                                **{k:fmean(v[k] for v in vals) for k in vals[0]},
                                max_gpu_sample_bytes=max(int(r['device_sample_peak']) for r in rows),
                                recall_of_rank_prefix=hits/(eligible*6),
                                continuous_s=receipt['wall']['continuous_ms']/1000,
                                speculative_starts=starts)
        per_request.extend(dict(arm=code, id=r['id'], category=r['category'], **val)
                           for r, val in zip(rows, vals, strict=True))

    def paired(stage, a, b, fields):
        for field in fields:
            delta = [r[field]-q[field] for q,r in zip(a, b, strict=True)]
            avg, lo, hi = paired_bootstrap(delta, [r['category'] for r in sealed])
            contrasts.append(dict(stage=stage, metric=field, diff_chunk_minus_whole=avg, lo95=lo, hi95=hi))

    paired('timing', raw_time[codes[0]], raw_time[codes[1]], (
        'decode_ms_per_token', 'request_ms', 'tail_drain_ms', 'demand_per_request',
        'prefetch_per_request', 'copies_per_request', 'copy_bytes_per_request', 'prediction_cpu_ms_per_token'))
    layer_table, trace_table, by_diag_request, distributions = [], [], {}, {}
    fields = dict(future_fifo_lower_bound_ms_per_token='future_fifo_lower_bound_ns',
                  exposed_weight_wait_ms_per_token='model_dependency_ns',
                  exposed_future_fifo_lower_bound_ms_per_token='future_fifo_overlapping_model_dependency_lower_bound_ns')
    for code in diag_codes:
        receipt, rows = cells[code]
        totals = Counter()
        by_layer, request_rows = defaultdict(Counter), []
        for index, r in enumerate(rows):
            counts, layers = verify_diagnostic(control.OUTPUT/code, receipt, index, r)
            totals.update(counts)
            for layer in layers:
                by_layer[layer['layer']].update({k:v for k,v in layer.items() if k != 'layer'})
            request_rows.append(dict(id=r['id'], category=r['category'], arm=code, **counts,
                                 **{k:counts[v]/(1e6 * int(r['decode_steps'])) for k,v in fields.items()}))
        by_diag_request[code] = request_rows
        tokens = sum(int(r['decode_steps']) for r in rows)
        distributions[code] = dict(arm=code, requests=len(rows), decode_tokens=tokens, **totals,
                                   **{k:fmean(r[k] for r in request_rows) for k in fields})
        trace_table.extend(request_rows)
        for layer, counts in sorted(by_layer.items()):
            layer_table.append(dict(arm=code, layer=layer, **counts,
                                  wait_us_per_layer_step=counts['model_dependency_ns']/(1e3*counts['steps']),
                                  future_fifo_lower_bound_us_per_layer_step=counts['future_fifo_lower_bound_ns']/(1e3*counts['steps'])))
    paired('diagnostic', by_diag_request[diag_codes[0]], by_diag_request[diag_codes[1]], fields)
    for name, data in (('system', list(all_system.values())), ('by_request', per_request), ('paired', contrasts),
                       ('diagnostic', list(distributions.values())), ('diagnostic_by_layer', layer_table),
                       ('diagnostic_by_request', trace_table)):
        write_csv(out/(name+'.csv'), data)
    names = {'whole':'整专家', 'chunk4m':'4 MiB 分块'}
    lines = ['# 6544 整专家与分块预取对照', '',
             '同序 80 道 WildChat、每组 5,093 次真实 decode。24 GB 采样目标、895 槽分层暖缓存，每流独立重置。'
             '两组的生成、停止原因、原生路由和完整预测排序均与原 6544 一致。', '',
             '| 正式计时 | decode ms/Token | 完整请求 s | 每题按需新载入 | 每题预取新载入 | 每题按需接管部分专家 | 每题实际搬运 GB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for code in codes:
        row = all_system[code]
        lines.append(f"| {names[code]} | {row['decode_ms_per_token']:.3f} | {row['request_ms']/1000:.3f} | "
                     f"{row['demand_per_request']:.2f} | {row['prefetch_per_request']:.2f} | "
                     f"{row['decode_promoted_experts']:.2f} | {row['copy_bytes_per_request']/1e9:.3f} |")
    d = next(c for c in contrasts if c['metric']=='decode_ms_per_token')
    finding = ('本轮观察到分块降低 decode 耗时。' if d['hi95'] < 0 else
               '本轮观察到分块增加 decode 耗时。' if d['lo95'] > 0 else '本轮数据未能确定哪组 decode 更快。')
    lines += ['', f"分块相对整专家的配对差为 {d['diff_chunk_minus_whole']:+.3f} ms/Token，"
             f"95% 区间 [{d['lo95']:+.3f}, {d['hi95']:+.3f}]。{finding}"
             '正式计时每组一轮，以请求等权并在各类别内以整条请求配对重采样 2,000 次。', '',
             '| 单独诊断 | 本层提交按需时确认后层预取仍未完成的层步数 | '
             '后层预取在已提交按需前占流的实测下界 ms/Token | 模型流等权重 ms/Token | 两段相交下界 ms/Token |',
             '|---|---:|---:|---:|---:|']
    for code in diag_codes:
        t = distributions[code]
        lines.append(f"| {names[code.removesuffix('_diag')]} | {t['steps_future_pending_after_demand_submit']} | "
                     f"{t['future_fifo_lower_bound_ms_per_token']:.4f} | {t['exposed_weight_wait_ms_per_token']:.4f} | "
                     f"{t['exposed_future_fifo_lower_bound_ms_per_token']:.4f} |")
    lines += ['', '提交后查询前一笔后层预取的完成事件，未完成即确认实际排队。独立流在按需提交后打点，'
              '与同一 H2D 流前序后层预取的设备区间取交集，每端收紧 4 微秒，并对每个层步取并集。'
              '该值会漏掉提交至打点之间的真实等待。模型流等待单独测量，含本层需要的权重传输本身。'
              '诊断探针会扰动调度，诊断阶段耗时不参与正式速度排名。', '',
              '专家启动数按最初由预取或按需加载归类；部分预取被按需接管后只搬剩余字节。'
              '分块数是传输提交单元数，一个跨越张量边界的单元可以包含多条 CUDA 拷贝。'
              '专家级首尾时间会跨越主动暂停，实际字节与逻辑完成分别核算。', '',
              '[逐层诊断](diagnostic_by_layer.csv) · [配对区间](paired.csv) · [正式计时](system.csv)', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return {p.name:sha_file(p) for p in sorted(out.iterdir()) if p.is_file()}
