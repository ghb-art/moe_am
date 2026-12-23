"""Fixed 50:50 versus 70:30 retrieval weights, request-paired CPU summaries.

Only sealed metric rows are consumed.  No weights are selected, fitted, or
changed; all physical target layers2..26 are retained.  Bootstrap arithmetic
is borrowed unchanged from the separately frozen layer-1 reporting module.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

from . import layer1_formula_report as shared


BASELINE = 'a50_m50'
VARIANT = 'a70_m30'
METHODS = (BASELINE, VARIANT)
COHORTS = ('old50', 'new50')
SCOPES = ('main', 'cold')
LAYERS = tuple(range(2, 27))
PANELS = (2, 12, 25)
METRICS = shared.METRICS


def _adapt(row):
    return {'request_id': row['request_id'], 'cohort': 'confirmation', 'formula': row['method'],
            'scope': row['scope'], 'events': row['events'], **{key: row.get(key) for key in METRICS}}


def _checked(rows, by_layer=False):
    result, seen = [], set()
    for row in rows:
        cohort, method = row.get('cohort'), row.get('method')
        if cohort not in COHORTS or method not in METHODS:
            raise ValueError('Only fixed old50/new50 and a50_m50/a70_m30 metric identities are allowed')
        normalized = shared._checked([_adapt(row)])[0]
        item = {'cohort': cohort, 'request_id': normalized['request_id'], 'method': method,
                'scope': normalized['scope'], 'events': normalized['events'],
                **{key: normalized[key] for key in METRICS}}
        identity = tuple(item[key] for key in ('cohort', 'request_id', 'method', 'scope'))
        if by_layer:
            layer = shared._integer(row.get('target_layer'))
            if layer not in LAYERS:
                raise ValueError('Target physical layer must be2..26')
            item['target_layer'] = layer
            identity += (layer,)
        if identity in seen:
            raise ValueError('Duplicate request/method/scope/layer metric row')
        seen.add(identity)
        result.append(item)
    return result


def _request_metrics(request_rows, layer_rows):
    """Independently rebuild layer-equal per-request values, then verify input."""
    supplied = _checked(request_rows)
    layers = _checked(layer_rows, by_layer=True)
    lookup = {(r['cohort'], r['request_id'], r['method'], r['scope']): r for r in supplied}
    groups = defaultdict(list)
    for row in layers:
        groups[row['cohort'], row['request_id'], row['method'], row['scope']].append(row)
    if not lookup or set(groups) != set(lookup):
        raise ValueError('Request and layer metric identities do not match')
    derived = []
    for identity, group in sorted(groups.items()):
        if {row['target_layer'] for row in group} != set(LAYERS) or len(group) != len(LAYERS):
            raise ValueError('Every request/method/scope must retain all25 physical layers2..26')
        if len({row['events'] for row in group}) != 1:
            raise ValueError('Layer events differ inside one complete-token request')
        valid = [row for row in group if row['events'] > 0]
        item = dict(lookup[identity])
        events = sum(row['events'] for row in group)
        if item['events'] != events:
            raise ValueError('Per-request events must sum all25 layer event counts')
        for metric in METRICS:
            value = math.fsum(row[metric] for row in valid) / len(valid) if valid else None
            if ((value is None) != (item[metric] is None)
                    or (value is not None and not math.isclose(value, item[metric], rel_tol=0., abs_tol=1e-12))):
                raise ValueError('Per-request metric is not the equal mean over target layers: ' + metric)
            item[metric] = value
        derived.append(item)
    cohort_ids = {}
    for cohort in COHORTS:
        sets = {(method, scope): {r['request_id'] for r in derived
                                  if r['cohort'] == cohort and r['method'] == method and r['scope'] == scope}
                for method in METHODS for scope in SCOPES}
        expected = sets[BASELINE, 'main']
        if not expected or any(values != expected for values in sets.values()):
            raise ValueError('Each cohort must retain both methods/scopes for the identical request set')
        cohort_ids[cohort] = expected
    if cohort_ids['old50'] & cohort_ids['new50']:
        raise ValueError('Old/new query request identities must be disjoint')
    return derived, layers


def _summary(rows, cohort, layer=None):
    selected = [row for row in rows if row['cohort'] == cohort
                and (layer is None or row['target_layer'] == layer)]
    summaries = shared.summarize(_adapt(row) for row in selected)
    result = []
    for row in summaries:
        item = {'cohort': cohort, 'method': row['formula'], 'scope': row['scope'],
                **{key: row[key] for key in ('requests', 'valid_requests', 'zero_event_requests', 'events', *METRICS)}}
        if layer is not None:
            item['target_layer'] = layer
        result.append(item)
    return result


def _comparison(rows, cohort, scope, layer=None):
    selected = [_adapt(row) for row in rows if row['cohort'] == cohort
                and (layer is None or row['target_layer'] == layer)]
    result = shared.paired_comparison(selected, BASELINE, VARIANT, seed=17, scope=scope,
                                       cohort='confirmation', n_bootstrap=2000)
    result.update(cohort=cohort, baseline_method=BASELINE, variant_method=VARIANT)
    result.pop('baseline_formula'); result.pop('winner_formula')
    if layer is not None:
        result['target_layer'] = layer
    return result


def _flat(comparisons):
    rows = []
    for item in comparisons:
        for metric, values in item['metrics'].items():
            row = {'cohort': item['cohort'], 'scope': item['scope'],
                   'baseline_method': BASELINE, 'variant_method': VARIANT, 'metric': metric,
                   'requests': item['requests'], 'valid_paired_requests': item['valid_paired_requests'],
                   'baseline_mean': values['baseline_mean'], 'variant_mean': values['winner_mean'],
                   'delta': values['delta'], 'ci95_low': values['ci95'][0], 'ci95_high': values['ci95'][1],
                   'delta_pp': values['delta_pp'], 'ci95_low_pp': values['ci95_pp'][0],
                   'ci95_high_pp': values['ci95_pp'][1]}
            if 'target_layer' in item:
                row['target_layer'] = item['target_layer']
            rows.append(row)
    return rows


def _table_lines(summaries, comparisons, by_layer=False):
    by_key = {(item['cohort'], item['scope'], item.get('target_layer')): item for item in comparisons}
    lines = []
    if by_layer:
        lines += ['| 请求组 | 物理层 | 范围 | 权重 | 有效请求 | Recall@6 | 完整命中率 | 回退率 |',
                  '|---|---:|---|---|---:|---:|---:|---:|']
    else:
        lines += ['| 请求组 | 范围 | 权重 | 有效请求 | Recall@6 | 完整命中率 | 回退率 |',
                  '|---|---|---|---:|---:|---:|---:|']
    for row in sorted(summaries, key=lambda x: (COHORTS.index(x['cohort']), x.get('target_layer', 0),
                                               SCOPES.index(x['scope']), METHODS.index(x['method']))):
        prefix = f"| {row['cohort']} | " + (f"{row['target_layer']} | " if by_layer else '')
        lines.append(prefix + f"{row['scope']} | {row['method']} | {row['valid_requests']} | "
                     f"{shared._percent(row['recall_at6'])} | {shared._percent(row['exact_set_rate'])} | "
                     f"{shared._percent(row['fallback_rate'])} |")
        if row['method'] == VARIANT:
            item = by_key[row['cohort'], row['scope'], row.get('target_layer')]
            lines.append(prefix + f"{row['scope']} | 70:30−50:50（95%区间） | {item['valid_paired_requests']} | "
                         + ' | '.join(shared._interval(item['metrics'][metric]) for metric in METRICS) + ' |')
    return lines


def write_report(root, request_rows, layer_rows, metadata=None):
    """Validate equal-layer aggregation and write same-cohort fixed comparisons.

    Each input request row must aggregate all25 physical target layers, with
    ``events`` equal to their sum.  Zero-event rows remain missing rather than
    being converted into perfect or zero accuracy.  New50 never joins old50
    in a pooled effect estimate or participates in formula selection.
    """
    requests, layers = _request_metrics(request_rows, layer_rows)
    summary = [item for cohort in COHORTS for item in _summary(requests, cohort)]
    layer_summary = [item for cohort in COHORTS for layer in LAYERS for item in _summary(layers, cohort, layer)]
    comparisons = [_comparison(requests, cohort, scope) for cohort in COHORTS for scope in SCOPES]
    layer_comparisons = [_comparison(layers, cohort, scope, layer)
                         for cohort in COHORTS for layer in LAYERS for scope in SCOPES]
    panel_summary = [row for row in layer_summary if row['target_layer'] in PANELS]
    panel_comparisons = [row for row in layer_comparisons if row['target_layer'] in PANELS]
    report = Path(root) / 'report'
    report.mkdir(parents=True, exist_ok=True)
    shared._csv(report / 'per_request_metrics.csv', requests)
    shared._csv(report / 'accuracy_overall.csv', summary)
    shared._csv(report / 'accuracy_by_layer.csv', layer_summary)
    shared._csv(report / 'comparisons_overall.csv', _flat(comparisons))
    shared._csv(report / 'comparisons_by_layer.csv', _flat(layer_comparisons))
    shared._csv(report / 'panel_comparisons.csv', _flat(panel_comparisons))
    result = {'passed': True, 'methods': list(METHODS), 'cohorts': list(COHORTS),
              'target_layers': list(LAYERS), 'panels': list(PANELS),
              'summary': summary, 'comparisons': comparisons, 'layer_summary': layer_summary,
              'layer_comparisons': layer_comparisons, 'panel_comparisons': panel_comparisons,
              'metadata': shared._plain(metadata or {}),
              'aggregation': 'mean within request/target layer, equal mean across25 layers, equal mean across requests',
              'bootstrap': {'unit': 'whole request, paired within cohort', 'seed': 17, 'replicates': 2000,
                            'interval': 'percentile95%; identical seeded draws across layers within cohort'},
              'weight_selection': False,
              'scope': 'CPU gamma-only, INT8 historical a/m, FP32 retrieval keys; no new GPU collection or model timing'}
    shared._atomic(report / 'summary.json', shared._json_bytes(result))
    lines = ['# 局部联合检索固定权重：a50:m50 与 a70:m30', '',
             '本轮只比较两个预设，不选择权重、不按层调参。固定DeepSeek-V2-Lite，历史a/m为INT8、'
             '检索键为FP32，目标物理层2–26；每层只提前预测一次，CPU执行gamma-only预测Gate。真实模型保持原生路由。', '',
             '令qℓ(c)=L2单位化(Wℓ(γℓ⊙c)在专家维去均值)。'
             'sA为当前a[t,ℓ−1]与合法历史同位置attention键的余弦，sM为当前m[t,ℓ−2]与历史FFN/MoE键的余弦。'
             '原方法按0.5×(sA+sM)选行，新方法按0.7×sA+0.3×sM选行。'
             '两路仍选同一历史行并取配对后续m/a；保留候选、回退、稳定同分、在线截止和BF16状态合成规则。', '',
             'old50沿用留一及同源隔离，通常每次49个离线历史请求（3087行）；'
             'new50查询使用固定old50完整库（3150行），不纳入其他new50请求。'
             '两组都只追加当前请求已完整完成的真实Token。只比较同一cohort、同一库中的70:30−50:50；'
             '不能把old50与new50的绝对Recall差当作权重增益。', '',
             'main排除首decode，cold单列。先在请求和目标层内平均，再对25层等权，最后请求等权；'
             '区间为seed17、2000次整请求配对bootstrap。主表差值以百分点pp表示，回退率下降才是改善。', '']
    lines += _table_lines(summary, comparisons)
    lines += ['', '第2、12、25层观测如下；完整25层结果保留在accuracy_by_layer.csv与comparisons_by_layer.csv。', '']
    lines += _table_lines(panel_summary, panel_comparisons, by_layer=True)
    lines += ['', '这些区间只描述本机、固定历史库与当前GSM8K请求。'
              '原始a/m时间相似度热图计算的是不同Token分支向量的原空间余弦；'
              '本轮检索分数计算的是目标Gate投影、专家维中心化及L2归一化后的模式余弦。'
              'attention在时间上较稳定，并不保证它更能区分当前事件应该匹配哪条历史。'
              '本轮不据此宣称普遍最优、因果关系、模型decode加速或端到端收益。', '']
    shared._atomic(report / 'summary.md', '\n'.join(lines).encode('utf-8'))
    result['outputs'] = {name: shared._sha(report / name) for name in
                         ('per_request_metrics.csv', 'accuracy_overall.csv', 'accuracy_by_layer.csv',
                          'comparisons_overall.csv', 'comparisons_by_layer.csv', 'panel_comparisons.csv',
                          'summary.json', 'summary.md')}
    return result
