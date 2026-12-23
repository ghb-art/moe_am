"""Summarize paired warm-stream measurements and separate short diagnostics."""

from collections import defaultdict
import random
from statistics import fmean

from .cache_followup_live import require, write_csv
from .cache_followup_report import paired_bootstrap
from .common import read_json, sha_file
from .warm_lookahead import NATIVE


LABELS = {'lru': '按需 LRU', '6544': '原始 6544', 'grouped': '只合并输入',
          'deferred': '只延后细库键', 'combined': '两项合用'}


def decode(row):
    return float(row['decode_ms']) / int(row['decode_steps'])


def _collapse(cells):
    pool = defaultdict(list)
    baseline = next(rows for (_, code), rows in cells.items() if code == '6544')
    for (_, method), rows in cells.items():
        for row, control in zip(rows, baseline, strict=True):
            require(all(row[k] == control[k] for k in NATIVE), 'Paired native inference differs')
            if method != 'lru':
                require(all(row[k] == control[k] for k in ('prediction_sha256', 'anchor_metadata_sha256')),
                        'Full request prediction metadata changed')
        pool[method].append(rows)
    return pool


def _interval(differences, categories):
    if len(set(categories)) == 8:
        return paired_bootstrap(differences, categories)
    rng = random.Random(17)
    values = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return fmean(differences), values[49], values[1950]


def compare(cells, label):
    pool = _collapse(cells)
    summary, raw, pairs, qualifying = [], [], [], []
    for method, rounds in pool.items():
        raw.extend(dict(phase=label, **row) for rows in rounds for row in rows)

        def mean_of(field):
            return fmean(fmean(map(field, same_request)) for same_request in zip(*rounds, strict=True))

        def mean_column(key):
            return mean_of(lambda row: float(row[key]))

        summary.append(dict(phase=label, method=method, requests=len(rounds[0]), rounds=len(rounds),
                            decode_ms_per_token=mean_of(decode), request_ms=mean_column('request_ms'),
                            tail_drain_ms=mean_column('tail_drain_ms'), input_waits_per_token=rounds[0][0]['input_waits_per_token'],
                            input_bytes_per_token=rounds[0][0]['input_bytes_per_token'],
                            anchor_ID_wait_mean_us=mean_column('anchor_ID_wait_mean_us') if method != 'lru' else None,
                            anchor_ID_wait_p95_us_request_mean=mean_column('anchor_ID_wait_p95_us') if method != 'lru' else None,
                            anchor_ID_before_Gate=mean_column('anchor_ID_before_Gate') if method != 'lru' else None,
                            anchor_ID_lead_mean_us=mean_column('anchor_ID_lead_mean_us') if method != 'lru' else None,
                            demand_copies=mean_column('decode_demand_copies'), prefetch_copies=mean_column('decode_prefetch_copies'),
                            max_retained_input_bytes=max(int(row['max_retained_input_bytes']) for rows in rounds for row in rows),
                            gpu_sample_peak=max(int(row['device_sample_peak']) for rows in rounds for row in rows)))
        if method == '6544' and label == 'screen':
            continue
        for control in ('6544', 'lru'):
            if method == control or (label == 'screen' and control == 'lru'):
                continue
            match = [(rows, cells[r, control]) for (r, m), rows in cells.items() if m == method]
            by_round = [[decode(a) - decode(b) for a, b in zip(x, y, strict=True)] for x, y in match]
            categories = [row['category'] for row in rounds[0]]
            for metric, number in (('decode_ms_per_token', decode), ('request_ms', lambda r: float(r['request_ms']))):
                differences = ([number(a) - number(b) for a, b in zip(x, y, strict=True)] for x, y in match)
                ds = [fmean(repeats) for repeats in zip(*differences, strict=True)]
                mean, low, high = _interval(ds, categories)
                pairs.append(dict(phase=label, method=method, reference=control, metric=metric,
                                  difference=mean, low95=low, high95=high,
                                  decode_round_differences=';'.join(f'{fmean(v):+.5f}' for v in by_round)))
                if metric == 'decode_ms_per_token' and control == '6544' and method != 'lru':
                    if high < 0 and all(fmean(row) < 0 for row in by_round):
                        qualifying.append((mean, method))
    return summary, raw, pairs, min(qualifying)[1] if qualifying else None


def diagnostics(root):
    proofs, metrics = {}, []
    for method in LABELS:
        records = read_json(root / 'screen/r0' / method / 'diagnostic.json')
        require(len(records) == 2 and len({r['id'] for r in records}) == 2, 'Missing two real smoke requests')
        if method != 'lru':
            proofs[method] = [(r['id'], r['anchor_sha256'], r['equivalence']) for r in records]
            require(all(e['tokens'] == 8 and e['routed'] >= 56 for _, _, e in proofs[method]),
                    'Incomplete BF16 state smoke')
        for scope in ('stream_ns', 'cpu_ns'):
            values = defaultdict(list)
            for record in records:
                tokens = defaultdict(lambda: defaultdict(int))
                for row in record['layers']:
                    for key, ns in row[scope].items():
                        tokens[row['step']][key] += ns
                require(len(tokens) == 8, 'Incomplete diagnostic phases')
                for scores in tokens.values():
                    for key, ns in scores.items():
                        values[key].append(ns / 1e6)
            metrics.extend(dict(method=method, clock=scope, interval=interval, ms_per_token=fmean(vals))
                           for interval, vals in values.items())
    require(all(value == proofs['6544'] for value in proofs.values()), 'Truth, key or BF16 route smoke differs')
    return metrics


def create_report(root, screen, winner, full):
    summary, raw, pairs, selected = compare(screen, 'screen')
    require(winner is None or winner == selected, 'Confirmation method differs from the frozen screen')
    phases = diagnostics(root)
    if full:
        confirmed, raw_full, pairs_full, _ = compare(full, 'full')
        summary.extend(confirmed)
        raw.extend(raw_full)
        pairs.extend(pairs_full)

    folder = root / 'report'
    folder.mkdir(exist_ok=True)
    files = ('system.csv', 'requests.csv', 'paired.csv', 'diagnostic.csv', 'summary.md')
    columns = dict.fromkeys(k for row in raw for k in row)
    raw = [{k: row.get(k, '') for k in columns} for row in raw]
    for name, data in zip(files, (summary, raw, pairs, phases)):
        write_csv(folder / name, data)
    lines = ['# 6544 输入交接与细库维护优化', '',
             'DeepSeek-V2-Lite，24 GB 显存采样目标，895 槽分层暖 LRU。'
             '各方法使用已封存的 WildChat 顺序，第一阶段固定取前十题，反转方法顺序复测一轮。'
             '生成、停止原因、原生专家、预测排序和锚点检索逐题一致。'
             '另用两题各八步核对真实向量、细库键和预测 BF16 状态。', '',
             '| 阶段 | 方法 | Decode ms/Token | 请求 s | 每 Token D2H 等待次数 | 锚点 ID 平均 µs | Gate 前收到锚点 ID | 按需／预取复制每题 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summary:
        wait = f"{r['anchor_ID_wait_mean_us']:.1f}" if r['anchor_ID_wait_mean_us'] is not None else '—'
        lead = f"{r['anchor_ID_before_Gate']:.2%}" if r['anchor_ID_before_Gate'] is not None else '—'
        lines.append(f"| {'10 题筛选' if r['phase'] == 'screen' else '80 题复测'} | {LABELS[r['method']]} | "
                     f"{r['decode_ms_per_token']:.3f} | {r['request_ms']/1000:.3f} | "
                     f"{float(r['input_waits_per_token']):g} | {wait} | {lead} | "
                     f"{r['demand_copies']:.1f}／{r['prefetch_copies']:.1f} |")
    lines.extend(['', '晋级条件为两轮 decode 均快于原始 6544，且请求级配对 95% 区间上界低于零。'
                  '筛选通过后才启动 80 题同轮对照。'])
    if selected:
        lines.append(f"筛选选出**{LABELS[selected]}**。" + (' 80 题复测已完成。' if full else ' 80 题复测尚未完成。'))
    else:
        lines.append('各改动均未达到晋级条件，保留原始 6544。')
    lines.extend(['', '正式 decode 不开启细分探针。另存短程两题诊断中的真实 CPU ID 回传、解包、需求登记、'
                  'attention、Gate 和 GPU 模型流显式权重等待。CPU 区间与 GPU 区间各自计算。'
                  'D2H 等待次数包含首层输入及 Token 尾部，合并组仍传同样的 225,280 字节/Token。'
                  'Gate 前 ID 以 CPU 截止通知为基准。', '',
                  '[请求级计时](requests.csv) · [配对区间](paired.csv) · [独立诊断](diagnostic.csv)', ''])
    (folder / 'summary.md').write_text('\n'.join(lines), encoding='utf8')
    return selected, {name: sha_file(folder / name) for name in files}
