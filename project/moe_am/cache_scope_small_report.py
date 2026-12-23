"""New same-round global/layer results. No historical timings are pooled."""
from .common import atomic_json, read_json, sha_file, now
from .cache_scope_small import ROOT, ARMS

CONTRASTS = tuple(
    (f'global_minus_layer_{p}_{m}', {f'global_{p}_{m}': 1, f'layer_{p}_{m}': -1})
    for p in ('lru', 'lfu') for m in ('demand', 'prefetch')) + tuple(
    (f'prefetch_minus_demand_{d}_{p}', {f'{d}_{p}_prefetch': 1, f'{d}_{p}_demand': -1})
    for d in ('layer', 'global') for p in ('lru', 'lfu')) + tuple(
    (f'lfu_minus_lru_global_{m}', {f'global_lfu_{m}': 1, f'global_lru_{m}': -1})
    for m in ('demand', 'prefetch'))


def report():
    from . import cache_ablation_report as old
    saved = old.ARMS, old.CONTRASTS
    old.ARMS, old.CONTRASTS = ARMS, CONTRASTS
    evidence, rows, layers, memory, native, signatures = {}, [], [], [], {}, {}
    prediction_checks = 0
    try:
        _, requests, references = old._references(ROOT, evidence)
        trials, _ = old._sealed_trials(ROOT/'timing', 'pilot', evidence)
        if len(trials) != 120:raise RuntimeError('Global/layer formal panel incomplete')
        for raw, detail, _ in trials:
            row, per_layer, truth, signature = old.flatten_trial(raw, detail)
            rid = raw['request_id']
            if raw['generated_token_ids'] != requests[rid]['generated_token_ids'] or raw['stop_reason'] != requests[rid]['stop_reason']:
                raise RuntimeError('Native generation changed')
            real = raw['generated_token_ids'], raw['stop_reason'], raw['native_expert_sha256'], truth
            if rid in native and native[rid] != real:raise RuntimeError('Native routes changed between domains')
            native[rid] = real
            if signature:
                if signature != references[rid]:raise RuntimeError('Original CPU prediction changed')
                if rid in signatures and signatures[rid] != signature:raise RuntimeError('Predictions differ between domains')
                signatures[rid] = signature; prediction_checks += len(signature)
            domain, replacement, mode = raw['arm'].split('_')
            observation = raw['replacement']
            if (observation['domain'] != domain or observation['replacement'] != replacement
                    or observation['logical_caches'] != 1 or observation['victim_selections'] < 1
                    or raw['cache_layout']['policy'] != domain
                    or raw['cache_layout']['unique_storage_bytes'] != 4429185024):
                raise RuntimeError('Actual victim domain or fixed arena differs')
            if replacement == 'lfu' and observation['frequency']['actual_acquires'] != len(detail['demand_events']):
                raise RuntimeError('LFU counter does not match real demand')
            rows.append(row); layers.extend(per_layer); memory.append(old.memory_observations(raw))
        per_request, summary, paired = old.aggregate_trials(rows)
    finally:old.ARMS, old.CONTRASTS = saved
    out = ROOT/'report'; out.mkdir(exist_ok=True)
    for name, values in (('timing_by_trial.csv', rows), ('timing_by_request.csv', per_request),
                         ('timing_summary.csv', summary), ('paired_contrasts.csv', paired),
                         ('copies_by_layer.csv', layers), ('memory.csv', memory)):
        old._write_csv(out/name, values)
    decisions = {}
    for p in ('lru', 'lfu'):
        for m in ('demand', 'prefetch'):
            contrast = f'global_minus_layer_{p}_{m}'
            r = next(x for x in paired if x['contrast'] == contrast and x['metric'] == 'decode_ms_per_token')
            decisions[p+'_'+m] = dict(global_improves=r['delta'] < 0 and r['ci95_high'] < 0, contrast=r)
    atomic_json(out/'decision.json', decisions)
    lines = ['本轮只比较专家替换范围及LRU/LFU，8组同轮固定5题×3轮，共120次正式请求。旧数字不混入本轮。', '',
        '分层：层1–22各10槽，层23–26各9槽。全局：所有MoE层共同竞争256槽，不保留每层配额。'
        '总物理容量仍为4,429,185,024字节，同一长期复用arena；每请求冷逻辑映射，由prefill自然填充。', '',
        'LRU保持原最近访问顺序；LFU复用上一轮驻留实际acquire计频、prefetch为0、驱逐/请求清零、同频LRU规则，无衰减。'
        '共享权重、完整50题历史、单次提前一层联合gamma-only预测、需求优先、单H2D及在途去重均保持原实现。'
        '全局组prefill可容纳完整真实专家批，不再受9/10槽逐层保护限制；专家遍历与数学计算不变。', '',
        '| 范围 | 策略 | 方法 | 完整请求ms | prefill ms | decode ms/Token | ready访问 | 按需copy | 预取copy | 总copy |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        d, p, m = r['arm'].split('_')
        values = [r[k] for k in ('request_ms', 'prefill_ms', 'decode_ms_per_token', 'decode_ready_accesses',
                                'decode_physical_demand_transfers', 'decode_physical_prefetch_transfers', 'decode_physical_transfers')]
        lines.append('| '+('全局' if d == 'global' else '分层')+' | '+p.upper()+' | '+('预测预取' if m == 'prefetch' else '按需')+' | '+' | '.join(f'{x:.3f}' for x in values)+' |')
    lines += ['', '| 全局−分层 | 指标 | 差值 | 95%请求bootstrap区间 |', '|---|---|---:|---|']
    for r in paired:
        if r['contrast'].startswith('global_minus_layer') and r['metric'] in ('decode_ms_per_token', 'request_ms', 'decode_physical_transfers'):
            lines.append(f'| {r["contrast"]} | {r["metric"]} | {r["delta"]:+.4f} | [{r["ci95_low"]:+.4f}, {r["ci95_high"]:+.4f}] |')
    lines += ['', f'120次正式生成、停止和原生专家集合一致；{prediction_checks}次预测候选、回退、Top-6对齐旧CPU参考。',
        '16次两请求真实smoke与8次预热在正式均值之外，检查真实分支、残差及BF16预测状态。没有增加就绪探针或新预测机制。',
        '三轮先在请求内平均，再五请求等权，2000次整请求配对bootstrap/seed17。'
        '只有时延均值下降且区间上界小于0才记为本批支持提升，不把120次运行视为120个独立题目。',
        'CPU RSS/PSS与cgroup计费分开；13GB是采样目标，非瞬时硬上限。纯按需组保留相同公共预测资源但不运行预测器。'
        'copy流Event区间非纯DMA或精确GPU stall；不将重叠分项相加解释端到端。',
        '旧源码、报告、默认分层LRU及site均未修改。复现：`python3 -m moe_am.cache_scope_small run`；封存阶段不重跑。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    result = dict(passed=True, at=now(), trials=120, native_equality=True, prediction_checks=prediction_checks,
        decisions=decisions, inputs=evidence, report_sha256=sha_file(ROOT/'RESULTS.md'),
        outputs={p.name: sha_file(p) for p in out.iterdir() if p.name != 'complete.json'})
    atomic_json(out/'complete.json', result)
    return result
