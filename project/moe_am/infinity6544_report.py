"""Verify the native 6544 runs and report paired WildChat request timings."""
from collections import Counter
import csv
import random
from statistics import fmean

from .common import atomic_json, digest, read_json, sha_file
from .official_infinity_worker import PAYLOAD


def mean(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return fmean(values) if values else None


def interval(control, tested, field, *, seed=17):
    categories = {}
    for left, right in zip(control, tested, strict=True):
        if left['id'] != right['id'] or left['category'] != right['category']:
            raise ValueError('Paired request identity differs')
        if left[field] is not None and right[field] is not None:
            categories.setdefault(left['category'], []).append(right[field] - left[field])
    if not categories:
        return None
    randomizer = random.Random(seed)
    draws = sorted(fmean(x for values in categories.values()
                         for x in randomizer.choices(values, k=len(values))) for _ in range(2000))
    return dict(delta=fmean(x for values in categories.values() for x in values),
                lo=draws[50], hi=draws[1949], pairs=sum(map(len, categories.values())))


def report(root):
    from .infinity6544 import compare, SEQUENCE

    measured = read_json(root/'measurement.json')
    cfg = read_json(root/'config.json')
    if (not measured['passed'] or measured['binding'] != digest(cfg)
            or any(sha_file(root/name) != expected for name, expected in measured['files'].items())):
        raise ValueError('Measurement source or files differ')
    checks = {phase: compare(phase, cfg) for phase in ('smoke','formal')}
    if any(checked != measured[phase] for phase, checked in checks.items()):
        raise ValueError('Paired result differs from worker receipt')
    groups = {arm: [read_json(root/'formal'/arm/f'{i:03d}.json') for i in range(80)]
              for phase, arm in SEQUENCE if phase == 'formal'}
    formal_lru, formal_prefetch = [groups[arm] for arm in ('lru', 'prefetch6544')]
    if sorted(Counter(r['category'] for r in formal_lru).values()) != [10]*8:
        raise ValueError('Expected ten requests per category')
    for lru, pref in zip(formal_lru, formal_prefetch, strict=True):
        for row in (lru, pref):
            routed = PAYLOAD * sum(row[field] for field in
                                  ('prefill_routed_copies', 'decode_demand_copies', 'decode_prefetch_copies'))
            if (row['routed_h2d_bytes'] != routed
                    or row['total_h2d_bytes'] != routed + row['nonrouted_h2d_bytes']
                    or row['decode_steps'] != len(row['generated_ids']) - 1):
                raise ValueError('Routed expert copies and physical total disagree')
        if pref['anchor_queries'] != pref['decode_steps'] * 7:
            raise ValueError('6544 group count is inconsistent with real decode')
    output = root/'report'
    output.mkdir(exist_ok=True)
    timings = ('request_ms','prefill_ms','decode_ms_per_token','text_ready_ms','tail_ms')
    counters = ('prefill_routed_copies','decode_demand_copies','decode_prefetch_copies',
                'total_h2d_bytes','routed_h2d_bytes','decode_h2d_bytes','nonrouted_h2d_bytes')
    fields = (*timings, *counters)
    summary = {name: {field: mean(rows,field) for field in fields}
               for name, rows in groups.items()}
    comparisons = {k: interval(formal_lru,formal_prefetch,k) for k in fields}
    admitted = sum(row['prefetch']['admitted'] for row in formal_prefetch)
    outcomes = Counter()
    for row in formal_prefetch:
        outcomes.update(row['prefetch']['outcome_counts'])
    if sum(outcomes.values()) != admitted:
        raise ValueError('Native prefetch jobs were counted twice or not retired')
    smoke_targets = [read_json(root/'smoke/prefetch6544'/f'{i:03d}.json') for i in range(2)]
    metrics = Counter()
    for row in smoke_targets:
        for step, layer, predicted in row['forecasts']:
            expected = row['native_ids'][step*26+layer-1]
            horizon = (layer-2)%4
            metrics['targets'] += 1
            metrics['top6_hits'] += len(set(predicted).intersection(expected))
            metrics['prefix_hits'] += len(set(predicted[:cfg['caps'][horizon]]).intersection(expected))
    if metrics['targets'] != sum(r['decode_steps']*25 for r in smoke_targets):
        raise ValueError('Smoke prediction coverage is incomplete')
    summary['prefetch_diagnostics'] = dict(admitted=admitted, outcomes=dict(outcomes),
        offered=sum(r['prefetch']['offered'] for r in formal_prefetch),
        already_resident=sum(r['prefetch']['already_resident'] for r in formal_prefetch),
        late=sum(r['prefetch']['late'] for r in formal_prefetch),
        budget_rejected=sum(r['prefetch']['budget_rejected'] for r in formal_prefetch),
        anchor_core_us=mean(formal_prefetch, 'anchor_cpu_core_mean_us'),
        input_publish_ms_per_request=mean(formal_prefetch, 'input_publish_ms'),
        history_commit_ms_per_request=mean(formal_prefetch, 'history_commit_ms'),
        prefetch_copy_wall_ms_per_request=fmean(r['prefetch']['copy_wall_ms'] for r in formal_prefetch))
    summary['paired'] = comparisons
    summary['smoke_prediction'] = dict(metrics, bf16_residual_checks=sum(r['bf16_residual_checks'] for r in smoke_targets))
    atomic_json(output/'summary.json', summary)
    names = ('arm','index','id','category','decode_steps','stop_reason','generated_sha256',*fields,
             'anchor_queries','anchor_cpu_core_mean_us','input_publish_ms','input_d2h_bytes',
             'queue_and_d2h_ms','history_commit_ms')
    with (output/'requests.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction='ignore')
        writer.writeheader()
        writer.writerows([*formal_lru, *formal_prefetch])
    history = root.parent/'deepseek_official_infinity_lru80_v1'
    previous_official = read_json(history/'official_engine_standalone/complete.json')
    previous_project = read_json(history/'gpu_policy/run/complete.json')
    title = '# MoE-Infinity 按需 LRU 与 6544 预取实测'
    labels = {'lru':'官方引擎按需 LRU','prefetch6544':'官方引擎＋6544'}
    lines = [title, '',
        '同一套 DeepSeek-V2-Lite BF16 模型、MoE-Infinity C++ 专家调度器及全局 LRU。'
        '两组用相同顺序的 WildChat 80 题，每组首题从空专家缓存开始，随后跨请求保留权重缓存。'
        '模型采用官方引擎的 Hugging Face 生成入口。两组同一原生扩展包含可取消的预取队列及分项搬运计数。'
        '6544 复用 384 条粗库、64 条 LRU 细库和残差单键的分数补偿。'
        '每个组首预测四层的候选，预取上限依次为 6、5、4、4。'
        '队列按最近层和预测概率排序，真实专家派发期间暂停启动下一笔预取，已开始的复制正常完成。'
        '到目标 Gate 前取消剩余队列条目。', '',
        '| 方法 | 完整请求秒 | Prefill ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 全请求 H2D GB/题 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm in labels:
        s = summary[arm]
        lines.append(f'| {labels[arm]} | {s["request_ms"]/1000:.3f} | {s["prefill_ms"]:.2f} | '
                     f'{s["decode_ms_per_token"]:.3f} | {s["decode_demand_copies"]:.2f} | '
                     f'{s["decode_prefetch_copies"]:.2f} | {s["total_h2d_bytes"]/1e9:.3f} |')
    labels2 = {'request_ms':'完整请求 ms','decode_ms_per_token':'Decode ms/Token',
               'decode_demand_copies':'Decode 按需复制/题','total_h2d_bytes':'全请求 H2D GB/题'}
    lines.extend(['','| 6544 减同引擎按需 LRU | 差值 | 配对 95% 区间 |','|---|---:|---:|'])
    for field,label in labels2.items():
        cmp = comparisons[field]
        unit = 1e9 if field.endswith('_bytes') else 1
        lines.append(f'| {label} | {cmp["delta"]/unit:+.3f} | [{cmp["lo"]/unit:+.3f}, {cmp["hi"]/unit:+.3f}] |')
    n = metrics['targets']
    diag = summary['prefetch_diagnostics']
    lines.extend(['',
        f'两组全部 {checks["formal"]["requests"]} 题的生成 ID 和停止原因一致。'
        f'两题短测核对了 {sum(r["decode_steps"]*26 for r in smoke_targets)} 个真实路由，'
        f'BF16 残差逐位一致 {summary["smoke_prediction"]["bf16_residual_checks"]} 次。'
        f'这两题的预测 Top-6 Recall 为 {metrics["top6_hits"]/(6*n):.2%}，'
        f'6544 实际前缀覆盖为 {metrics["prefix_hits"]/(6*n):.2%}。'
        '正式计时去除逐层路由探针。', '',
        f'6544 共给出 {diag["offered"]:,} 个按排名截取的候选，'
        f'其中 {diag["late"]:,} 个在目标截止后提交给调度器，'
        f'{diag["already_resident"]:,} 个提交时已驻留，'
        f'{diag["admitted"]:,} 个获准进入队列，'
        f'{outcomes["copied"]:,} 个完成物理预取，'
        f'{outcomes["canceled"]:,} 个在 Gate 前截止时从队列取消。'
        f'设备显存取样峰值 {measured["peak_device_bytes"]/1e9:.3f} GB。'
        '表中完整请求包含生成、文本交付和尾排空，模型和 history 装载另存。'
        'Decode 每题按实际步数换算后等权，区间对八类分别按整请求配对重采样 2,000 次。', '',
        '### 上轮的引擎差距', '',
        f'逐题冷缓存的历史结果中，项目运行栈接入同一官方全局 LRU 为 '
        f'{previous_project["decode_ms_per_token"]:.3f} ms/Token，'
        f'独立官方引擎为 {previous_official["decode_ms_per_token"]:.3f} ms/Token。'
        '项目的非路由权重常驻，官方引擎共享字节预算并也会搬运非路由节点。'
        '项目可在专家权重到达前计算共享专家分支，官方 DeepSeek 包装器在 routed dispatch 等待之后计算。'
        '上轮只有 51/80 题生成序列完全相同，执行栈的差距包含数值路径、搬运和调度。'
        '本轮两组跨请求暖缓存，按需 LRU 与 6544 的差值以本轮为准。', '',
        '[逐题结果](requests.csv) · [可重算汇总](summary.json) · [复现命令](../REPRODUCE.txt)', ''])
    (output/'summary.md').write_text('\n'.join(lines))
    return {str(p.relative_to(root)): sha_file(p) for p in
            (output/'summary.md', output/'summary.json', output/'requests.csv', root/'measurement.json') }
