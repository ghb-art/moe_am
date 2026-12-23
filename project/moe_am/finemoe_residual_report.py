"""Summarize the 80-request FineMoE migration and its paired references."""

from statistics import fmean

from .common import atomic_json, sha_file
from .grouped_budget_compare import interval
from .native_baselines_report import csv_table, statistics


def equal_output(a, b):
    return all(a[k] == b[k] for k in ('generated_ids', 'decode_steps', 'stop_reason'))


def decode(row):
    return row['decode_ms'] / row['decode_steps'] if row['decode_steps'] else None


def mean(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return fmean(values) if values else None


def paired(rows, reference, *, exact=False):
    diffs = [(row['category'], decode(row) - decode(old))
             for row, old in zip(rows, reference, strict=True)
             if row['decode_steps'] and old['decode_steps'] and (not exact or equal_output(row, old))]
    return dict(requests=len(diffs), difference_and_ci95_ms=interval(diffs))


def report(root, cfg, observed, proof, final, fine, prior_proof, prior_final, own, own_peak):
    path = root / 'report'
    path.mkdir(exist_ok=True)
    items, layers = [], []
    for row, author, local in zip(observed, fine, own, strict=True):
        if (row['id'] != author['id'] or row['id'] != local['id'] or
                row['forecast_events'] != row['decode_steps'] * 26 or
                row['decode_copy_bytes'] != (row['decode_demand_copies'] + row['decode_prefetch_copies']) * 17_301_504):
            raise ValueError('Inconsistent FineMoE migration receipt')
        items.append(dict(id=row['id'], category=row['category'], decode_steps=row['decode_steps'],
                          hybrid_decode_ms=decode(row), finemoe_decode_ms=decode(author),
                          local_decode_ms=decode(local), equal_finemoe_output=equal_output(row, author),
                          equal_local_output=equal_output(row, local), recall=row['recall'], exact=row['exact'],
                          cold_recall=row['cold_recall'], gate_eligible_recall=row['gate_eligible_recall'],
                          forecast_events=row['forecast_events'], on_time_forecasts=row['on_time_forecasts'],
                          demand_copies=row['decode_demand_copies'], speculative_copies=row['decode_prefetch_copies'],
                          copy_bytes=row['decode_copy_bytes'], request_ms=row['request_ms'], drain_ms=row['drain_ms']))
        layers.extend(dict(id=row['id'], category=row['category'], **layer) for layer in row['layers'])
    csv_table(path / 'by_request.csv', items)
    if layers:
        csv_table(path / 'by_request_layer.csv', layers)
    methods = {
        'hybrid': dict(statistics(observed), peak_bytes=proof['peak_sample_bytes'], slots=cfg['expert_slots'],
                       recall=mean(observed, 'recall'), exact=mean(observed, 'exact'),
                       first_recall=mean(observed, 'cold_recall'), gate_eligible_recall=mean(observed, 'gate_eligible_recall'),
                       full_forecast_events=sum(r['forecast_events'] for r in observed),
                       on_time_forecasts=sum(r['on_time_forecasts'] for r in observed),
                       demand_copies=mean(observed, 'decode_demand_copies'),
                       prefetch_copies=mean(observed, 'decode_prefetch_copies'),
                       decode_copy_bytes=mean(observed, 'decode_copy_bytes'),
                       prefill_demand_copies=mean(observed, 'prefill_demand_copies'),
                       tail_ms=mean(observed, 'drain_ms'), setup_ms=final['setup_ms'],
                       allocated_peak_bytes=final['allocated_peak_bytes'],
                       reserved_peak_bytes=final['reserved_peak_bytes'], settings=final['settings']),
        'fine': dict(statistics(fine), peak_bytes=prior_proof['peak_sample_bytes'],
                     slots=prior_final['settings']['capacity'], tail_ms=mean(fine, 'drain_ms')),
        'ours': dict(statistics(own), peak_bytes=own_peak, slots=256,
                     demand_copies=mean(own, 'decode_demand_copies'),
                     prefetch_copies=mean(own, 'decode_prefetch_copies'),
                     recall=mean(own, 'recall'), exact=mean(own, 'exact'), tail_ms=mean(own, 'tail_ms')),
    }
    differences = {key: dict(all=paired(observed, comparison),
                             same_output=paired(observed, comparison, exact=True),
                             equivalent=sum(equal_output(row, old) for row, old in zip(observed, comparison, strict=True)))
                   for key, comparison in (('fine', fine), ('ours', own))}
    categories = []
    for name in dict.fromkeys(row['category'] for row in observed):
        subset = [row for row in observed if row['category'] == name]
        categories.append(dict(category=name, recall=mean(subset, 'recall'),
                               exact=mean(subset, 'exact'), **statistics(subset)))
    csv_table(path / 'by_category.csv', categories)
    atomic_json(path / 'metrics.json', dict(methods=methods, differences=differences))
    names = {'hybrid': '残差预测＋FineMoE', 'fine': 'FineMoE 激活图，先前同序 80 题',
             'ours': '原引擎＋残差预测，先前同序 80 题'}
    lines = ['# 残差预测迁移到 FineMoE', '',
             'DeepSeek-V2-Lite BF16，13 GB 显存采样目标。沿用固定 80 道 WildChat 题及其顺序，'
             '请求流内复用缓存。两道 smoke 以相同 FineMoE 引擎关闭预测核对原生路由、生成和停止原因。', '',
             '| 方法 | Decode ms/Token | 完整请求秒 | 专家槽 | 采样峰值 GB |',
             '|---|---:|---:|---:|---:|']
    for name, row in methods.items():
        lines.append(f"| {names[name]} | {row['decode_ms_per_token']:.3f} | {row['full_request_ms']/1000:.3f} | "
                     f"{row['slots']} | {row['peak_bytes']/1e9:.3f} |")
    lines += ['', '候选生成仍为新八组 CPU 残差检索、384 条固定粗库和 LRU64 细库。'
                 '保留延后交接和原候选前缀。FineMoE 使用这六个实际预测分数调整调度与淘汰优先级，'
                 '其余概率质量均分。真实 Gate、专家计算、权重缓存与搬运仍由 FineMoE 执行。', '']
    for key, difference in differences.items():
        effect, low, high = difference['all']['difference_and_ci95_ms']
        lines.append(f"相对{names[key]}，迁移版差值 {effect:+.3f} ms/Token，"
                     f"95% 配对区间 [{low:+.3f}, {high:+.3f}]，生成与停止保持一致 {difference['equivalent']}/80 题。")
        if difference['same_output']['requests']:
            same, low, high = difference['same_output']['difference_and_ci95_ms']
            lines.append(f'一致输出子集差值 {same:+.3f} ms/Token，区间 [{low:+.3f}, {high:+.3f}]。')
    h = methods['hybrid']
    lines += ['', f"主集 Recall@6 为 {h['recall']:.3f}%，完整命中率 {h['exact']:.3f}%，"
                 f"首步 Recall@6 为 {h['first_recall']:.3f}%。在目标 Gate 入口前交付给调度器的预测为 "
                 f"{h['on_time_forecasts']:,}/{h['full_forecast_events']:,}，"
                 f"逾期按空集合计入时主集 Recall@6 为 {h['gate_eligible_recall']:.3f}%。", '',
              f"每题 decode 平均提交 {h['demand_copies']:.1f} 笔真实需求复制（含已确认的本层前视复制）和 "
              f"{h['prefetch_copies']:.1f} 笔猜测预取，合计 {h['decode_copy_bytes']/1e9:.3f} GB。"
              f"输入已交付后仍需完成权重复制，Gate 前实际权重就绪率未经采样。平均尾部排空 {h['tail_ms']:.2f} ms。", '',
              '迁移版正式计时仅运行一轮。两组基准来自已完成的先前实验，区间反映这批题的配对差别。'
              '原引擎使用 256 个分层槽，FineMoE 使用 352 个全局槽。', '',
              '[FineMoE 固定源码](https://github.com/IntelliSys-Lab/FineMoE-EuroSys26/tree/' + cfg['author_commit'] + ')']
    summary = path / 'summary.md'
    summary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in path.iterdir()}
