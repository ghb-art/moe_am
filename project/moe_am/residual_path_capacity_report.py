"""Report isolated execution changes and physical-copy capacity by target layer."""

from math import ceil
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .residual_transfer_validation80_report import paired_interval


LABELS = dict(demand='按需 LRU', ref='当前组尾限额', wake='只合并唤醒', fine='只批量准备细库')
METRICS = dict(decode_ms_per_token='完整 decode，ms/Token', request_ms='完整请求，ms',
               history_ms_per_token='细库 CPU 处理，ms/Token', demand_copies='按需复制，次/题',
               prefetch_copies='预取复制，次/题', total_copies='总复制，次/题')


def capacity_summary(rows, groups):
    layers = {l: [] for group in groups for l in group}
    conflicts = {l: 0 for l in layers}
    targets = list(layers)
    for row in rows:
        data = row['capacity']
        if len(data['events']) != row['decode_steps'] * len(targets):
            raise ValueError('Capacity observation misses a target')
        for l, count in zip(targets, data['conflict_by_layer'], strict=True):
            conflicts[l] += count
        for i, (issued, ready, safe) in enumerate(data['events']):
            if not 0 <= safe <= ready <= issued <= 6:
                raise ValueError('Impossible physical-copy count')
            layers[targets[i % len(targets)]].append((issued, ready, safe))

    stats, attempts = [], []
    for group, members in enumerate(groups, 1):
        for position, l in enumerate(members, 1):
            data = layers[l]
            issued, ready, prefixes = map(list, zip(*data, strict=True))
            prefixes.sort()
            conservative = 0
            for count in range(1, 7):
                enough = [e for e in data if e[0] >= count]
                successes = sum(e[2] >= count for e in enough)
                usable = bool(enough) and all(p >= min(count, n) for n, _, p in data)
                if usable:
                    conservative = count
                attempts.append(dict(layer=l, group=group, position=position, copies=count,
                                     attempted_at_least_this_many=len(enough), safe_at_least_this_many=successes,
                                     all_available_prefixes_safe=usable))
            stats.append(dict(layer=l, group=group, position=position, events=len(data),
                issued=sum(issued), ready=sum(ready), without_contention_prefix=sum(prefixes),
                conflicts=conflicts[l], incomplete_or_missing=sum(issued)-sum(ready),
                positive_events=sum(v > 0 for v in prefixes), safe_mean=fmean(prefixes),
                safe_p50=prefixes[ceil(.50*len(prefixes))-1], safe_p90=prefixes[ceil(.90*len(prefixes))-1],
                observed_max=prefixes[-1], verified_prefix_cap=conservative))
    return stats, attempts


def report(root, cfg):
    ids, episodes = cfg['heldout_ids'], cfg['episodes']
    capacity_ids, check_ids = cfg['capacity_ids'], cfg['confirmation_ids']
    expected = dict(smoke=8, smoke_capacity=4, timing80=4*len(ids),
                    capacity=2*len(capacity_ids), confirmation=len(check_ids))
    proof = read_json(root/'measurement.json')
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['counts'] != expected
            or proof['requests'] != expected['timing80'] + expected['capacity'] + expected['confirmation']):
        raise ValueError('Incomplete isolated paths or physical-capacity experiment')
    checked_outputs(root, proof['files'])

    def load(phase, method, cohort):
        rows = [read_json(root/phase/method/f'{i:03d}.json') for i in range(len(cohort))]
        if [r['id'] for r in rows] != cohort:
            raise ValueError('Frozen request order differs from the saved results')
        return rows

    timing = {}
    for arm in LABELS:
        timing[arm] = {r['id']: dict(method=arm, id=r['id'], category=r['category'], steps=r['decode_steps'],
            decode_ms_per_token=r['decode_ms_per_token'], request_ms=r['request_ms'],
            history_ms_per_token=r['queue'].get('history_commit_ns', 0)/r['decode_steps']/1e6 if arm != 'demand' else 0,
            demand_copies=r['decode_demand_copies'], prefetch_copies=r['decode_prefetch_copies'],
            total_copies=r['total_copies']) for r in load('timing80', arm, ids)}
    means = {arm: {k: fmean(timing[arm][rid][k] for rid in ids) for k in METRICS} for arm in LABELS}
    differences = {}
    for arm in ('wake', 'fine'):
        blocks = [[{k: timing[arm][rid][k] - timing['ref'][rid][k] for k in METRICS} for rid in episode]
                  for episode in episodes]
        differences[arm] = {k: paired_interval(blocks, k) for k in METRICS}

    scenarios = [('capacity', arm, capacity_ids) for arm in cfg['capacity_methods']]
    scenarios.append(('confirmation', 'window6', check_ids))
    capacity, detail = {}, []
    for phase, arm, cohort in scenarios:
        rows = load(phase, arm, cohort)
        stats, attempts = capacity_summary(rows, cfg['groups'])
        capacity[phase+'_'+arm] = dict(requests=len(rows), layers=stats,
            overlapping_submissions=sum(r['capacity']['overlap_demand_submissions'] for r in rows),
            overlapping_batches=sum(r['capacity']['overlap_native_batches'] for r in rows))
        detail.extend(dict(stage=phase, method=arm, **record) for record in attempts)

    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'timing_by_request.csv', [r for arm in LABELS for r in timing[arm].values()])
    write_csv(out/'capacity_by_layer.csv', [dict(scenario=case, **l) for case, a in capacity.items() for l in a['layers']])
    write_csv(out/'capacity_by_count.csv', detail)
    atomic_json(out/'metrics.json', dict(timing=means, differences=differences, capacity=capacity,
                counts=expected, peak_bytes=proof['peak_sample_bytes'], worker_seconds=proof['seconds']))

    lines = ['# 八组预测的执行路径对照与逐层搬运数量', '',
             '同序 WildChat 80 题，每种执行路径各跑一遍。当前组尾限额是两项独立优化的共同参照。',
             '24 GB 显存采样目标、895 槽分层 LRU。预测排序、细库内容与顺序、真实路由和生成均经过核对。', '',
             '| 指标 | 按需 LRU | 当前组尾限额 | 只合并唤醒 | 只批量准备细库 |',
             '|---|---:|---:|---:|---:|']
    for k, label in METRICS.items():
        lines.append(f"| {label} | " + ' | '.join(f'{means[arm][k]:.3f}' for arm in LABELS) + ' |')
    lines += ['', '| 独立改动 | Decode 差值 [95% 区间]，ms/Token | 请求差值 [95% 区间]，ms |',
              '|---|---:|---:|']
    for arm, ds in differences.items():
        parts = [f"{d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"
                 for d in (ds['decode_ms_per_token'], ds['request_ms'])]
        lines.append(f"| {LABELS[arm]} | {' | '.join(parts)} |")
    lines += ['', '配对区间使用固定顺序中的连续八题为块，重采样 2,000 次。', '',
              '## 各组逐层搬运数量', '',
              '三轮独立探针相对真实 CPU 专家需求入口检查复制完成和槽位仍驻留。'
              '已发起的预取若在有未就绪真实权重的层开始获取时仍未完成，或新的按需复制提交时仍未完成，就保守记为有冲突。'
              '安全前缀只计连续发起、全部就绪且未观测冲突的复制。已在缓存中的专家不会计作新复制。',
              '窗口策略维持 Top-6，对单条空闲 H2D 逐笔准入。使用前三个 Token 的最短同位置间隔估计下一 Gate，'
              '预留至少 0.90 ms。此估计和探针只覆盖本批观测的复制与需求时点。', '',
              '| 组 | 物理层 | 全额开放最大安全笔数 | 窗口组最大安全笔数 | 另 16 题窗口组 P50／P90／最大 | 另 16 题保守上限 |',
              '|---:|---:|---:|---:|---:|---:|']
    o, w, v = (capacity[name]['layers'] for name in ('capacity_open6', 'capacity_window6', 'confirmation_window6'))
    for unbounded, windowed, confirmed in zip(o, w, v, strict=True):
        n = confirmed
        lines.append(f"| {n['group']} | {n['layer']} | {unbounded['observed_max']} | {windowed['observed_max']} | "
                     f"{n['safe_p50']}／{n['safe_p90']}／{n['observed_max']} | {n['verified_prefix_cap']} |")
    lines += ['', '保守上限需要该数实际发起过，且所有事件发出的该数量内前缀均通过检查。'
              '窗口不足或缺失候选不到这个数时仍按实际数量执行。0 表示本批没有证实正的上限。', '',
              '| 诊断轮 | 发起／就绪 | 与真实需求发生冲突的不同预取 | 按需物理提交遇到未完成预取 |',
              '|---|---:|---:|---:|']
    for name, r in capacity.items():
        started, ready, conflicts = (sum(x[k] for x in r['layers']) for k in ('issued','ready','conflicts'))
        lines.append(f"| {name} | {started:,}／{ready:,} | {conflicts:,} | {r['overlapping_submissions']:,} |")
    lines += ['', '容量探针用于确认时序，主计时不使用容量探针。'
              '无冲突判据覆盖当前权重需求与在途复制的重叠，缓存替换对以后 Token 的影响另有边界。', '']
    (out/'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir() if p.is_file()}
