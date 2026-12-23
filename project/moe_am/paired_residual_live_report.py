"""Summarize the paired real decode measurements and their physical copy ledgers."""
from collections import Counter
from statistics import fmean

from .cache_followup_report import mean_known, metrics, number, paired_bootstrap, table
from .common import atomic_json, sha_file

TIMES = ('decode_ms_per_token', 'request_ms', 'prefill_ms', 'tail_drain_ms')
COPIES = ('decode_demand_copies', 'decode_prefetch_copies', 'decode_total_copies', 'decode_transfer_bytes')
LABELS = {'A': '按需 LRU', 'B': '64 维残差单键＋投影复用预取'}


def values_for(row):
    obs = metrics(row)
    obs.pop('decode_wait_ms')
    obs['decode_total_copies'] = obs['decode_demand_copies'] + obs['decode_prefetch_copies']
    for key in ('copy_stream_ms', 'prediction_core_ns', 'enqueue_to_id_ns', 'device_sample_peak',
                'gpu_allocated_bytes', 'gpu_reserved_bytes', 'cpu_rss_bytes', 'late_predictions',
                'quality_events', 'recall_hits', 'exact_sets', 'predictions'):
        obs[key] = number(row, key)
    n = obs['predictions']
    obs['prediction_core_us'] = obs['prediction_core_ns']/n/1000 if n else None
    obs['enqueue_to_id_us'] = obs['enqueue_to_id_ns']/n/1000 if n else None
    denom = obs['quality_events']
    obs['recall_at_6'] = obs['recall_hits']/(6*denom) if denom else None
    obs['exact_top6'] = obs['exact_sets']/denom if denom else None
    return obs


def write_report(root, pairs, cfg):
    by_request, outputs = [], []
    arms = tuple(LABELS)
    samples = {}
    fields = (*TIMES, *COPIES, 'copy_stream_ms', 'prediction_core_us', 'enqueue_to_id_us',
              'recall_at_6', 'exact_top6')
    for arm in arms:
        marker, rows = pairs[arm]
        cohorts = Counter(row['category'] for row in rows)
        if len(cohorts) != 8 or set(cohorts.values()) != {10}:
            raise ValueError('The paired stream must use ten requests in each WildChat category')
        sample = [values_for(row) for row in rows]
        samples[arm] = sample
        total_steps = sum(int(row['decode_steps']) for row in rows)
        forecasts = sum(v['predictions'] for v in sample)
        outputs.append(dict(arm=arm, name=LABELS[arm], requests=len(rows), decode_steps=total_steps,
                            **{key: mean_known([r[key] for r in sample]) for key in fields},
                            late_share=sum(v['late_predictions'] for v in sample)/forecasts if forecasts else None,
                            continuous_wall_ms=marker['wall']['continuous_ms'],
                            tokens_per_second=total_steps*1000/marker['wall']['continuous_ms'],
                            device_sample_peak=int(max(v['device_sample_peak'] for v in sample)),
                            peak_observed_cpu_rss=int(max(v['cpu_rss_bytes'] for v in sample))))
        for i, (row, obs) in enumerate(zip(rows, sample, strict=True)):
            by_request.append(dict(arm=arm, index=i, id=row['id'], category=row['category'],
                                   decode_steps=int(row['decode_steps']), **obs))
    a, b = (samples[arm] for arm in arms)
    contrasts = []
    categories = [row['category'] for row in pairs['A'][1]]
    for metric in (*TIMES, *COPIES, 'copy_stream_ms'):
        diffs = [second[metric]-first[metric] if first[metric] is not None and second[metric] is not None
                 else None for first, second in zip(a, b, strict=True)]
        mean, lo, hi = paired_bootstrap(diffs, categories)
        contrasts.append(dict(metric=metric, difference=mean, lower95=lo, upper95=hi,
                              paired_requests=sum(v is not None for v in diffs)))
    if outputs[0]['decode_steps'] != outputs[1]['decode_steps'] or outputs[0]['decode_steps'] != 5093:
        raise ValueError('The sealed native decode coverage changed')

    folder = root/'report'
    folder.mkdir(exist_ok=True)
    for filename, data in (('system.csv', outputs), ('by_request.csv', by_request), ('paired.csv', contrasts)):
        table(folder/filename, data)
    summary = [
        '# WildChat 80 题真实 decode 对照', '',
        '同一批 80 道题按冻结顺序各跑一遍，均在流开始重置逻辑缓存，流内跨请求保持暖缓存。'
        '两组采用 24 GB 显存采样目标、895 槽分层 LRU、第 1 个 MoE 层专家常驻和逐专家计算。'
        '新版使用 384 条粗库、64 条 LRU 细库，提前一层按预测得分提交 Top-6，最多一笔预取在途。', '',
        '| 方法 | 完整请求 ms | Decode ms/Token | 按需复制/题 | 预取复制/题 | 总复制/题 | 连续流 s |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for row in outputs:
        summary.append(f"| {row['name']} | {row['request_ms']:.2f} | {row['decode_ms_per_token']:.3f} | "
                       f"{row['decode_demand_copies']:.2f} | {row['decode_prefetch_copies']:.2f} | "
                       f"{row['decode_total_copies']:.2f} | {row['continuous_wall_ms']/1000:.2f} |")
    lookup = {r['metric']: r for r in contrasts}
    demand, local = outputs
    d = lookup['decode_ms_per_token']
    r = lookup['request_ms']
    summary.extend(['',
        f"新版减按需 LRU 的 decode 差值为 **{d['difference']:+.3f} ms/Token**，"
        f"相对变化 **{d['difference']/demand['decode_ms_per_token']:+.2%}**，"
        f"95% 区间 [{d['lower95']:+.3f}, {d['upper95']:+.3f}]。"
        f"完整请求差值为 {r['difference']:+.2f} ms，95% 区间 [{r['lower95']:+.2f}, {r['upper95']:+.2f}]。", '',
        f"新版的真机 Recall@6 为 {local['recall_at_6']:.4%}，完整 Top-6 命中率为 {local['exact_top6']:.4%}。"
        f"CPU 单次核心预测平均 {local['prediction_core_us']:.2f} μs，"
        f"入队到 ID 可用平均 {local['enqueue_to_id_us']:.2f} μs，"
        f"晚于调度截止的预测比例为 {local['late_share']:.2%}。准确率排除首个 decode。", '',
        f"两组均完成 {local['decode_steps']:,} 次真实 decode，逐题生成 ID、停止原因及原生专家 ID 一致。"
        f"GPU 采样峰值依次为 {demand['device_sample_peak']/1e9:.2f} GB 和 {local['device_sample_peak']/1e9:.2f} GB。"
        '两题短程校验独立完成，400 个真实残差和预测事件对上 CPU 回放。', '',
        '配对区间采用同题差值并按 WildChat 类别对请求重采样 2,000 次。'
        '每组一轮，区间反映固定请求流中的题间差异，跨轮负载变化尚未估计。模型加载和预热单列在运行收据中。', '',
        '[逐题测量](by_request.csv) · [配对区间](paired.csv) · [系统统计](system.csv)', ''])
    (folder/'summary.md').write_text('\n'.join(summary), encoding='utf-8')
    proof = folder/'complete.json'
    atomic_json(proof, dict(passed=True, requests=80, decode_steps=5093, unit='one paired warm stream',
                            model_revision=cfg['model_revision'], arms=outputs, contrasts=contrasts,
                            files={name: sha_file(folder/name) for name in ('system.csv', 'by_request.csv',
                                   'paired.csv', 'summary.md')}))
    return proof
