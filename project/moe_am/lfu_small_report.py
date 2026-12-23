"""Read-only report of new paired LRU/LFU observations, never old timings."""
from .common import atomic_json, read_json, sha_file, now
from .lfu_small import ROOT, ARMS

CONTRASTS = (
    ('lfu_minus_lru_demand', {'lfu_demand': 1, 'lru_demand': -1}),
    ('lfu_minus_lru_prefetch', {'lfu_prefetch': 1, 'lru_prefetch': -1}),
    ('prefetch_minus_demand_lru', {'lru_prefetch': 1, 'lru_demand': -1}),
    ('prefetch_minus_demand_lfu', {'lfu_prefetch': 1, 'lfu_demand': -1}),
    ('lfu_prefetch_minus_lru_demand', {'lfu_prefetch': 1, 'lru_demand': -1}),
)


def report():
    from . import cache_ablation_report as old
    saved = old.ARMS, old.CONTRASTS
    old.ARMS, old.CONTRASTS = ARMS, CONTRASTS
    evidence, rows, layers, memory, native, signatures = {}, [], [], [], {}, {}
    prediction_checks = 0
    try:
        _, requests, references = old._references(ROOT, evidence)
        trials, _ = old._sealed_trials(ROOT/'timing', 'pilot', evidence)
        if len(trials) != 60:raise RuntimeError('LFU formal panel incomplete')
        for raw, detail, _ in trials:
            row, per_layer, truth, signature = old.flatten_trial(raw, detail)
            rid = raw['request_id']
            if raw['generated_token_ids'] != requests[rid]['generated_token_ids'] or raw['stop_reason'] != requests[rid]['stop_reason']:
                raise RuntimeError('Native generation changed')
            real = raw['generated_token_ids'], raw['stop_reason'], raw['native_expert_sha256'], truth
            if rid in native and native[rid] != real:raise RuntimeError('Native route differs across replacement policies')
            native[rid] = real
            if signature:
                if signature != references[rid]:raise RuntimeError('Prediction differs from original CPU reference')
                if rid in signatures and signatures[rid] != signature:raise RuntimeError('Prediction differs between LRU/LFU')
                signatures[rid] = signature; prediction_checks += len(signature)
            if raw['arm'].startswith('lfu_'):
                if raw['replacement']['actual_acquires'] != len(detail['demand_events']):raise RuntimeError('LFU frequency count mismatch')
            rows.append(row); layers.extend(per_layer); memory.append(old.memory_observations(raw))
        per_request, summary, paired = old.aggregate_trials(rows)
    finally:old.ARMS, old.CONTRASTS = saved
    out = ROOT/'report'; out.mkdir(exist_ok=True)
    for name, values in (('timing_by_trial.csv', rows), ('timing_by_request.csv', per_request),
                         ('timing_summary.csv', summary), ('paired_contrasts.csv', paired),
                         ('copies_by_layer.csv', layers), ('memory.csv', memory)):
        old._write_csv(out/name, values)
    decisions = {}
    for suffix in ('demand', 'prefetch'):
        p = next(x for x in paired if x['contrast'] == 'lfu_minus_lru_'+suffix and x['metric'] == 'decode_ms_per_token')
        decisions[suffix] = dict(keep_lfu=p['delta'] < 0 and p['ci95_high'] < 0, contrast=p)
    atomic_json(out/'decision.json', decisions)
    labels = dict(lru_demand='LRU按需', lfu_demand='LFU按需', lru_prefetch='LRU＋原预取', lfu_prefetch='LFU＋原预取')
    lines = ['只改变专家权重缓存的替换策略，四组固定5题×3轮，共60次正式请求。旧耗时未混入本轮。', '',
        'LFU按当前驻留专家实际成功acquire次数计频，prefetch不加频，驱逐/请求重置清零；同频按LRU，再按槽顺序。'
        '无衰减。prefill按实际专家调度次数计数，不按每个prompt Token加权。', '',
        '保持256个分层槽、4,429,185,024字节payload、pinned CPU权重、全50题历史、原单次提前一层联合预测、gamma-only、'
        '真实原生路由和需求优先。没有使用上轮未胜出的每层预取1个限制。', '',
        '| 方法 | 完整请求ms | prefill ms | decode ms/Token | ready访问 | 按需复制 | 预取复制 | 总复制 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        values = [r[k] for k in ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'decode_ready_accesses',
                                'decode_physical_demand_transfers', 'decode_physical_prefetch_transfers', 'decode_physical_transfers')]
        lines.append('| '+labels[r['arm']]+' | '+' | '.join(f'{x:.3f}' for x in values)+' |')
    lines += ['', '| 配对差值 | 指标 | 均值差 | 95%请求bootstrap区间 |', '|---|---|---:|---|']
    for r in paired:
        if r['metric'] in ('decode_ms_per_token', 'request_ms', 'decode_physical_transfers'):
            lines.append(f'| {r["contrast"]} | {r["metric"]} | {r["delta"]:+.4f} | [{r["ci95_low"]:+.4f}, {r["ci95_high"]:+.4f}] |')
    lines += ['', f'全部60次生成Token、停止原因和真实专家选择一致；{prediction_checks}次预测候选、回退和Top-6对齐原CPU参考。',
        '正式计时无就绪探针。8次真实smoke及4次预热在正式结果之外，检查真实分支、残差和预测BF16状态。',
        '先每题平均3轮，再5题等权；2000次整请求配对bootstrap/seed17，仅描述本机五题。'
        '时延为正表示变慢。只有decode均值下降且区间上界小于0才认定本轮支持提升。',
        'CPU RSS/PSS与cgroup计费分别保存。13 GB为显存采样目标，非瞬时硬上限。'
        '需求组保留相同公共预测资源但不运行预测。copy流Event区间不是纯DMA或精确GPU停顿。',
        '原LRU默认配置和旧冻结源码没有更改。复现：`python3 -m moe_am.lfu_small run`；已封存请求按收据复用。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    result = dict(passed=True, at=now(), trials=60, native_equality=True, prediction_checks=prediction_checks,
        decisions=decisions, inputs=evidence, report_sha256=sha_file(ROOT/'RESULTS.md'),
        outputs={p.name: sha_file(p) for p in out.iterdir() if p.name != 'complete.json'})
    atomic_json(out/'complete.json', result)
    return result
