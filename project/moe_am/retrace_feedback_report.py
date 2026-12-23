"""Report first and pre-Gate forecasts separately from measured decode latency."""

from collections import Counter
from statistics import fmean

from . import retrace_review_80 as study
from . import retrace_review_report as baseline
from .cache_followup_live import write_csv
from .common import atomic_json, read_json, sha_file
from .paper1600_report import paired_system


NAMES = dict(demand='按需 LRU', packed='原单轨迹', static3='Top-3 固定融合',
             progressive='Top-3＋真实路由反馈', joint='反馈＋联合搬入换出')
PAIRS = (('packed', 'static3'), ('static3', 'progressive'), ('progressive', 'joint'),
         ('packed', 'progressive'), ('packed', 'joint'), ('demand', 'joint'))


def selection(groups):
    positions = {'head': [], 'middle': [], 'tail': []}
    for group in groups:
        layers = group['targets']
        positions['head'].append(layers[0])
        positions['middle'].extend(layers[1:-1])
        positions['tail'].append(layers[-1])
    return dict(positions, all=list(range(1, 27)))


def quality(request, boundary, first, selected):
    rows = [x for x in request.get(boundary + '_layers', ()) if x['first'] == first and x['layer'] in selected]
    if not rows:
        return None
    if len(rows) != len(selected) or len({r['events'] for r in rows}) != 1:
        raise ValueError('Quality must compare all selected layers on the same request')
    events = sum(x['events'] for x in rows)
    return dict(recall=100 * sum(x['hits'] for x in rows) / (6 * events),
                exact=100 * sum(x['exact'] for x in rows) / events,
                offered=100 * (1 - sum(x['missing'] for x in rows) / events), events=events)


def average_quality(rows):
    valid = [x for x in rows if x is not None]
    if not valid:
        return dict(recall=None, exact=None, offered=None, events=0, requests=0)
    return dict({key: fmean(x[key] for x in valid) for key in ('recall', 'exact', 'offered')},
                events=sum(x['events'] for x in valid), requests=len(valid))


def compare_fingerprints(arms):
    if 'demand' in arms:
        for rows in arms.values():
            for reference, row in zip(arms['demand'], rows, strict=True):
                baseline.verify_generation(reference, row)
    if 'packed' in arms:
        for method in ('static3', 'progressive', 'joint'):
            for a, b in zip(arms['packed'], arms.get(method, arms['packed']), strict=True):
                if a['group_head_sha256'] != b['group_head_sha256']:
                    raise ValueError('A feedback method changed the original group-head forecast')
    if 'static3' in arms:
        for method in ('progressive', 'joint'):
            for a, b in zip(arms['static3'], arms.get(method, arms['static3']), strict=True):
                if a['forecast_sha256'] != b['forecast_sha256']:
                    raise ValueError('Feedback or admission changed the initial Top-3 forecast')


def values(row, key, digits=3):
    return '—' if row[key] is None else f'{row[key]:.{digits}f}'


def report():
    root = study.ROOT
    cfg = read_json(root/'config.json')
    arms, proofs, files = {}, {}, []
    for case, arm, policy, _ in study.schedule():
        result = baseline.accepted(case, policy)
        if result is not None:
            arms[arm], proofs[arm] = result
            files.append(root/'owners'/(case+'.json'))
    compare_fingerprints(arms)

    positions = selection(cfg['groups'])
    per_layer, per_request, methods = [], [], {}
    for method, rows in arms.items():
        summary = baseline.aggregate([rows])
        summary.update(prefill_ms=fmean(r['prefill_ms'] for r in rows),
                       demand_copies=fmean(r['decode_demand_copies'] for r in rows),
                       prefetch_copies=fmean(r['decode_prefetch_copies'] for r in rows),
                       peak_sample_bytes=proofs[method]['peak_sample_bytes'])
        revisions, utility = Counter(), Counter()
        for row in rows:
            revisions.update((row.get('delivery') or {}).get('feedback_counts', {}))
            utility.update(row.get('utility', {}))
        summary.update(feedback=dict(revisions), utility=dict(utility))
        summary['feedback_ms_per_token'] = sum((r.get('delivery') or {}).get('feedback_ns', 0) for r in rows) / (
            1e6 * sum(r['decode_steps'] for r in rows))
        if method != 'demand':
            summary['quality'] = {}
            for boundary in ('initial', 'cutoff'):
                summary['quality'][boundary] = {}
                for first in (False, True):
                    phase = 'first' if first else 'main'
                    summary['quality'][boundary][phase] = {
                        position: average_quality(quality(row, boundary, first, layers) for row in rows)
                        for position, layers in positions.items()}
                    per_layer.extend(dict(method=method, boundary=boundary, phase=phase, layer=layer,
                                          **average_quality(quality(row, boundary, first, [layer]) for row in rows))
                                     for layer in positions['all'])
                    for row in rows:
                        for position, layers in positions.items():
                            record = quality(row, boundary, first, layers)
                            if record is not None:
                                per_request.append(dict(method=method, id=row['id'], category=row['category'],
                                                        boundary=boundary, phase=phase, position=position, **record))
        methods[method] = summary

    comparisons = {}
    for before, after in PAIRS:
        if before not in arms or after not in arms:
            continue
        left = baseline.average_rounds([arms[before]])
        right = baseline.average_rounds([arms[after]])
        changes = {metric: paired_system(left, right, metric, block_size=5)
                   for metric in ('decode_ms_per_token', 'service_ms', 'decode_total_copies')}
        if before != 'demand':
            for name in ('initial', 'cutoff'):
                for position, layers in positions.items():
                    metric = f'{name}_{position}_recall'
                    for output, rows in ((left, arms[before]), (right, arms[after])):
                        for target, raw in zip(output, rows, strict=True):
                            observed = quality(raw, name, False, layers)
                            target[metric] = observed['recall'] if observed is not None else None
                    changes[metric] = paired_system(left, right, metric, block_size=5)
        comparisons[f'{before} to {after}'] = changes

    output = root/'report'
    output.mkdir(exist_ok=True)
    metrics, text = output/'metrics.json', output/'summary.md'
    atomic_json(metrics, dict(methods=methods, paired=comparisons, positions=positions))
    lines = [
        '# DeepSeek‑V2‑Lite 的多轨迹反馈与联合预取', '',
        '在同一批 80 道独立 WildChat 请求上，每组执行一轮。使用 13 GB 采样上限、428 个相同的显存槽、'
        '固定八组、384 条粗库及 64 条 LRU 细库。', '',
        '| 配置 | Prefill ms/题 | Decode ms/Token | 完整请求 秒/题 | 按需复制/题 | 预取复制/题 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for method, row in methods.items():
        lines.append(f"| {NAMES[method]} | {row['prefill_ms']:.3f} | {row['decode_ms_per_token']:.3f} | "
                     f"{row['service_ms']/1000:.3f} | {row['demand_copies']:.1f} | {row['prefetch_copies']:.1f} |")
    lines += ['', '## Recall@6 与完整集合命中率', '',
              '主集排除首个 decode 步。及时结果取真实 Gate 开始前最后接受的预测，缺失按空集合计入。', '',
              '| 配置与时点 | 组首 Recall | 组中 Recall | 组尾 Recall | 全层 Recall | 完整命中 | 获得预测 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for method, row in methods.items():
        for boundary, stats in row.get('quality', {}).items():
            positions_ = stats['main']
            stamp = '首发' if boundary == 'initial' else 'Gate 前'
            fields = [values(positions_[name], 'recall', 2) for name in positions]
            fields += [values(positions_['all'], name, 2) for name in ('exact', 'offered')]
            lines.append(f"| {NAMES[method]} · {stamp} | {'% | '.join(fields)}% |")
    lines += ['', '## 配对变化', '',
              '按类别在固定顺序内用连续 5 题为块，做 2,000 次配对 bootstrap。区间反映这批请求上的差异。', '',
              '| 对照 | Decode 差 ms/Token | 95% 区间 | 最新全层 Recall 差百分点 |',
              '|---|---:|---:|---:|']
    for name, comparison in comparisons.items():
        change = comparison['decode_ms_per_token']
        accuracy = comparison.get('cutoff_all_recall')
        recall = '—' if accuracy is None else f"{accuracy['difference']:+.3f}"
        lines.append(f"| {name} | {change['difference']:+.3f} | "
                     f"[{change['ci_low']:+.3f}, {change['ci_high']:+.3f}] | {recall} |")
    for method, row in methods.items():
        if row['feedback']:
            counts = Counter(row['feedback'])
            late = counts['past_gate_before_rank'] + counts['past_gate_after_rank']
            lines += ['', f"{NAMES[method]}接受 {counts['accepted']:,} 次修订，其中 {counts['changed_set']:,} 次改变"
                          f"可用的 Top-6 集合。另有 {late:,} 次因真实 Gate 已开始而跳过。"
                          f"后台反馈工作耗时 {row['feedback_ms_per_token']:.3f} ms/Token。"]
    lines += ['', '组首维持原匹配和评分。其余层以三个合法近邻的评分修正量融合，初始权重取归一化余弦的 softmax，'
              '温度 0.10。动态组以 0.70 的旧分数权重滚动吸收真实 Top-6 重合率，每组仅扫描轨迹库一次。', '',
              '联合决策用不同的准入及换出规则，预测候选容量沿用原设定。候选命中率按排名累积，换出后复用概率用近期真实访问的 '
              'EMA 估计。参考复制时间 0.70 ms，层级窗口来自独立诊断中从预测发布到 Gate 入口的历史中位数。'
              '预计净收益是调度输入，进而实际快慢以完整 decode 和搬运计数判断。', '',
              '预测提前交付与专家已完成传输是不同的观测量。本轮正式计时沿用普通执行路径。', '']
    pending = text.with_suffix('.tmp')
    pending.write_text('\n'.join(lines), encoding='utf-8')
    pending.replace(text)
    files += [metrics, text, root/'config.json', root/'REPRODUCE.txt']
    if per_layer:
        for filename, rows in (('by_layer.csv', per_layer), ('by_request.csv', per_request)):
            path = output/filename
            write_csv(path, rows)
            files.append(path)
    for name in ('utility_native.json', 'owners/utility-native.json'):
        if (root/name).exists():
            files.append(root/name)
    return {str(path.relative_to(root)): sha_file(path) for path in files}
