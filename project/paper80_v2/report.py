"""Compare one new system flow with the same 80 previously measured requests."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from moe_am.common import atomic_json, read_json, sha_file
from moe_am.paper1600_report import paired_system
from moe_am.paper_wildchat_supervisor import budget
from paper80_optimization.report import MEASURES, fine_checkpoint, load, mean, reference
from .observations import check_request
from .runner import OLD, OUTPUT, RESULT

NAMES = {'v2': '本轮局部预测', 'v1': '上轮优化版', 'original': '最初的局部预测',
         'fate': 'Fate 核心适配', 'demand': '按需 LRU'}
COMMON = ('request_ms', 'ms_per_token', 'prefill_ms', 'tail_drain_ms',
          'core_nonresident_ms', 'ready_nonresident_ms', 'demand_copies_per_request',
          'prefetch_copies_per_request', 'sync_wall_ms_per_token')


def details(rows):
    for row in rows:
        nonresident = [x for k, x in row['layers'].items() if 2 <= int(k) <= 26]
        n = sum(x['predictions'] for x in nonresident)
        for out, field in [('core_nonresident_ms', 'prediction_core_ns'), ('ready_nonresident_ms', 'enqueue_to_ready_ns')]:
            row[out] = sum(x[field] for x in nonresident) / n / 1e6 if n else None
        row['sync_wall_ms_per_token'] = (sum(x['demand_transfer_sync_wall_ns'] for x in row['layers'].values())
                                          / row['decode_steps'] / 1e6 if row['decode_steps'] else None)
    return rows


def past(arm):
    from paper80_optimization.report import STREAMS
    rows = reference(arm)
    replicates = [details(load(STREAMS / f'repeat_round_{i:02d}' / arm)) for i in (1,2,3)]
    for i, row in enumerate(rows):
        for key in set(COMMON).difference(MEASURES):
            row[key] = mean([r[i][key] for r in replicates])
    return rows


def publish():
    receipt = read_json(RESULT / 'accepted.json')
    assert receipt['passed'] and receipt['requests'] == 80
    data = dict(v2=details(load(OUTPUT)), v1=details(load(OLD)), original=past('local'),
                fate=past('fate'), demand=past('demand'))
    new, old = (p / 'block-0000-0080' for p in (OUTPUT, OLD))
    if fine_checkpoint(new) != fine_checkpoint(old):
        raise ValueError('Fine history or final LRU order differs')
    categories = Counter(row['category'] for row in data['v2'])
    if len(categories) != 8 or set(categories.values()) != {10}:
        raise ValueError('Expected ten requests from each of eight categories')
    quality = defaultdict(list)
    events = lookups = 0
    for i, row in enumerate(data['v2']):
        for control in data.values():
            if any(row[k] != control[i][k] for k in ('request_id','category','decode_steps','generated_token_ids',
                                                     'stop_reason','native_expert_sha256')):
                raise ValueError(f'Different request, generation or native routing at {i}')
        rel = f'requests/{i:04d}'
        n, f, (hits, exact, eligible) = check_request(old / rel, new / rel)
        events += n
        lookups += f
        if eligible:
            quality[row['category']].append((hits/(6*eligible), exact/eligible))
    scores = [mean([mean([q[i] for q in cat]) for cat in quality.values()]) for i in (0, 1)]
    means = {arm: {k: mean([row[k] for row in rows]) for k in COMMON} for arm, rows in data.items()}
    deltas = {arm: {k: paired_system(rows, data['v2'], k, block_size=1, draws=2000, seed=17)
                    for k in ('request_ms','ms_per_token')} for arm, rows in data.items() if arm != 'v2'}
    budget(256 << 10)
    path = RESULT / 'paired_requests.csv'
    with path.with_suffix('.tmp').open('w', newline='', encoding='utf-8') as stream:
        columns = ('method','rounds','request_id','category','decode_steps',*COMMON)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for arm, rows in data.items():
            for row in rows:
                writer.writerow(dict(method=arm, rounds=1 if arm in ('v1','v2') else 3,
                                     **{k: row[k] for k in columns[2:]}))
    path.with_suffix('.tmp').replace(path)
    result = dict(acceptance_sha256=sha_file(RESULT/'accepted.json'), report_sha256=sha_file(Path(__file__)),
                  requests=80, decode_steps=lookups, layers_2_to_26_events=events,
                  layer1_real_matches=lookups, main_valid_requests=sum(map(len, quality.values())),
                  main_recall=scores[0], main_exact=scores[1], means=means, deltas=deltas,
                  csv_sha256=sha_file(path))
    atomic_json(RESULT/'comparison.json', result)
    lines = ['# WildChat 80 题真实推理', '',
             '本轮新测一轮优化版，沿用原先 80 题的顺序、模型和 895 槽暖缓存。上轮优化版测过一轮，其余对照使用已封存三轮的逐题均值。', '',
             '| 方法 | 请求 ms | decode ms/Token | 第 2–26 层 CPU 预测 ms/次 | 入队至 ID ms/次 | 按需复制/题 | 预取复制/题 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm in NAMES:
        keys = ('request_ms','ms_per_token','core_nonresident_ms','ready_nonresident_ms',
                'demand_copies_per_request','prefetch_copies_per_request')
        vals = [means[arm][k] for k in keys]
        lines.append('| ' + ' | '.join([NAMES[arm]] + [f'{v:.3f}' if v is not None else '—' for v in vals]) + ' |')
    lines += ['', f'第 2–26 层 {events:,} 次实际预测的历史坐标、分数、回退和专家 ID 与上轮逐事件一致。首 decode 单列后主集 Recall@6 为 {scores[0]:.3%}，完整命中率为 {scores[1]:.3%}。',
              f'第 1 层 {lookups:,} 次实际检索均已核对，64 位专家全驻留，省去该层的预测路由和结果交付。最终细库载荷及替换顺序一致。', '']
    for arm, pair in deltas.items():
        for k, unit in [('request_ms','ms/请求'), ('ms_per_token','ms/Token')]:
            a = pair[k]
            lines.append(f'本轮减{NAMES[arm]}为 {a["difference"]:+.3f} {unit}，逐题配对 95% 区间 [{a["ci_low"]:+.3f}, {a["ci_high"]:+.3f}]。')
    lines += ['', '各类别内以整请求为单位配对 bootstrap 2,000 次。新版本仅测一轮，跨时段波动仍会影响比较。正式计时沿用原有采样边界，未追加需求点就绪探针。', '',
              '复现命令为 `python3 -m paper80_v2.runner run`，使用原实验资源控制器运行。独立复核报告执行 `python3 -m paper80_v2.runner report`。', '']
    temp = RESULT/'comparison.md.tmp'
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(RESULT/'comparison.md')
    return result
