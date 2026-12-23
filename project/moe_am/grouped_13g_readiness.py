"""Measure ready expert copies at the native demand entry on diagnostic runs."""

from collections import Counter
from functools import wraps
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import wildchat_ready_probe as probe
from .cache_followup_live import write_csv
from .common import read_json


class Recorder(probe.ReadinessRecorder):
    checkpoint = _derive(probe.ReadinessRecorder.checkpoint, (
        ("predicted = None if event is None else _six(event['predicted_ids'])",
         "ids = () if event is None else event['predicted_ids']\n"
         "        predicted = _six(ids) if ids else None"),
    ))


def wrap(runner, request_id):
    """Observe inside the existing native H2D and cache scopes."""
    @wraps(runner)
    def measured(ctx, *args, **kwargs):
        with patch.object(probe, 'ReadinessRecorder', Recorder), probe.installed(ctx, request_id) as recorder:
            result = runner(ctx, *args, **kwargs)
            result['readiness'] = summarize(recorder.finalize(result), result['transfers'])
        return result
    return measured


def summarize(observation, transfers):
    """Preserve every physical copy and the full native Top-6 denominator."""
    layers = {layer: Counter() for layer in range(2, 27)}
    actual = {}
    for event in observation['checkpoints']:
        key = event['step'], event['layer']
        if key in actual:
            raise ValueError('Duplicate demand readiness checkpoint')
        actual[key] = set(event['actual_ids'])
        stats = layers[event['layer']]
        stats['checkpoints'] += 1
        stats['predictions_present'] += event['prediction_present']
        stats['all_predicted_ready'] += event['all_predicted_six_ready']
        stats['all_native_ready'] += event['all_native_six_ready']
    for row in observation['native']:
        stats = layers[row['layer']]
        stats['native_experts'] += 1
        stats['native_ready'] += row['status'] == 'cached_ready'
        stats['native_ready_from_prefetch'] += row['reason'] == 'prefetch_copy_ready'
    for row in observation['copies']:
        stats = layers[row['layer']]
        status = row['status']
        stats['copies'] += 1
        stats[status] += 1
        if status == 'ready':
            stats['ready_and_selected'] += row['expert'] in actual[row['step'], row['layer']]
    total = combine(layers.values())
    if (len(actual) != observation['steps'] * 25 or total['native_experts'] != len(actual) * 6
            or total['copies'] != observation['physical_prefetch_copies']
            or total['copies'] != sum(row['kind'] == 'prefetch' and row['phase'] == 'decode' for row in transfers)
            or total['copies'] != sum(total[status] for status in ('ready', 'incomplete', 'lost', 'unknown'))):
        raise ValueError('Demand checkpoints or physical copy counts do not reconcile')
    return dict(total=dict(total), layers=[dict(layer=k, **v) for k, v in layers.items()])


def combine(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return total


def rates(total):
    names = ('checkpoints', 'predictions_present', 'all_predicted_ready', 'all_native_ready',
             'native_experts', 'native_ready', 'native_ready_from_prefetch', 'copies', 'ready',
             'ready_and_selected', 'incomplete', 'lost', 'unknown')
    return {**{k: total[k] for k in names},
            'ready_pct': 100 * total['ready'] / total['copies'] if total['copies'] else None,
            'native_ready_pct': 100 * total['native_ready'] / total['native_experts'],
            'all_native_ready_pct': 100 * total['all_native_ready'] / total['checkpoints']}


def report(root, config, labels):
    groups = config['readiness_methods']
    proof = read_json(root/'measurement.json')
    ids = config['ids']
    if proof['counts']['readiness'] != len(groups) * len(ids):
        raise ValueError('Incomplete readiness diagnostics')
    requests, by_layer, methods = [], [], []
    for method in groups:
        per_request, layer_rows = [], {layer: [] for layer in range(2, 27)}
        for index, rid in enumerate(ids):
            row = read_json(root/'readiness'/method/f'{index:03d}.json')
            if rid != row['id'] or row['decode_steps'] * 25 != row['readiness']['total']['checkpoints']:
                raise ValueError('Wrong request or scope in readiness diagnostics')
            total = Counter(row['readiness']['total'])
            requests.append(dict(method=method, id=rid, category=row['category'], **rates(total)))
            per_request.append(total)
            for item in row['readiness']['layers']:
                layer_rows[item['layer']].append({k: v for k, v in item.items() if k != 'layer'})
        methods.append(dict(method=method, **rates(combine(per_request))))
        for layer, items in layer_rows.items():
            by_layer.append(dict(method=method, layer=layer, **rates(combine(items))))

    write_csv(root/'report/readiness.csv', methods)
    write_csv(root/'report/readiness_by_request.csv', requests)
    write_csv(root/'report/readiness_by_layer.csv', by_layer)
    lines = ['', '## 独立预取就绪诊断', '',
             f'同一批 {len(ids)} 题各跑一轮。真实路由 ID 已交付 CPU 后、首次按需获取前，查询原有复制完成事件及有效槽代次。',
             '下表包含首步。就绪预取按已启动的物理复制计数，正确与误预测均纳入。真实专家就绪包含此前缓存驻留。', '',
             '| 方法 | 已就绪／全部预取复制 | 就绪率 | 未完成／失去驻留／不确定 | 就绪且当步被选中 | 真实专家逐项就绪 | 真实 Top-6 全就绪 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in methods:
        percent = '—' if row['ready_pct'] is None else f"{row['ready_pct']:.2f}%"
        lines.append(f"| {labels[row['method']]} | {row['ready']:,}／{row['copies']:,} | {percent} | "
                     f"{row['incomplete']:,}／{row['lost']:,}／{row['unknown']:,} | {row['ready_and_selected']:,} | "
                     f"{row['native_ready_pct']:.2f}% | {row['all_native_ready_pct']:.2f}% |")
    with (root/'report/summary.md').open('a', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
