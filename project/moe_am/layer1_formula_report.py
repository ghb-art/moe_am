"""Request-equal selection and reporting for the independent layer-1 study.

Only exploration/main metrics select a formula.  The immutable selection binds
the exploration CSV and formula configuration before confirmation is evaluated.
No model, trajectories, GPU, or scientific runtime is imported by this module.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import dataclasses
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile


SEED = 17
BOOTSTRAPS = 2000
METRICS = ('recall_at6', 'exact_set_rate', 'fallback_rate')
CORE_FIELDS = ('request_id', 'cohort', 'formula', 'scope', 'events', *METRICS)
SELECTION_RULE = 'exploration/main request-equal Recall@6 descending; exact-set rate descending; fixed formula_order'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plain(value):
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError('Formula configuration/metadata must contain JSON values, not executable objects')


def _json_bytes(value):
    return (json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                       indent=2, allow_nan=False) + '\n').encode('utf-8')


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _integer(value):
    if type(value) is int:
        result = value
    elif isinstance(value, str) and value.isdecimal():
        result = int(value)
    else:
        raise ValueError('Event count must be a nonnegative integer')
    if result < 0:
        raise ValueError('Negative event count')
    return result


def _checked(rows):
    result, identities = [], set()
    for row in rows:
        item = {}
        for key in ('request_id', 'cohort', 'formula', 'scope'):
            value = row.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError('Missing nonempty metric identity: ' + key)
            item[key] = value
        if item['cohort'] not in ('exploration', 'confirmation') or item['scope'] not in ('main', 'cold'):
            raise ValueError('Unexpected cohort or scope')
        identity = tuple(item[key] for key in ('request_id', 'cohort', 'formula', 'scope'))
        if identity in identities:
            raise ValueError('Duplicate request/formula/scope metrics: ' + str(identity))
        identities.add(identity)
        item['events'] = _integer(row.get('events'))
        for key in METRICS:
            value = row.get(key)
            if value is None or value == '':
                if item['events']:
                    raise ValueError('Nonempty request has a missing metric: ' + key)
                item[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError('Expected a rate, not a Boolean metric: ' + key)
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError('Invalid metric: ' + key) from error
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Metric outside finite [0,1]: ' + key)
            if item['events'] == 0:
                raise ValueError('Zero-event requests must have missing rates rather than zero')
            item[key] = value
        result.append(item)
    return result


def summarize(rows):
    """Group by cohort/formula/scope; each valid request has equal weight."""
    groups = defaultdict(list)
    for row in _checked(rows):
        groups[row['cohort'], row['formula'], row['scope']].append(row)
    result = []
    for (cohort, formula, scope), group in sorted(groups.items()):
        valid = [row for row in group if row['events'] > 0]
        item = {'cohort': cohort, 'formula': formula, 'scope': scope,
                'requests': len(group), 'valid_requests': len(valid),
                'zero_event_requests': len(group) - len(valid),
                'events': sum(row['events'] for row in group)}
        for metric in METRICS:
            item[metric] = math.fsum(row[metric] for row in valid) / len(valid) if valid else None
        result.append(item)
    return result


def _order(values):
    order = list(values)
    if not order or any(not isinstance(item, str) or not item for item in order) or len(set(order)) != len(order):
        raise ValueError('Formula order must be a nonempty sequence of unique formula IDs')
    return order


def select_formula(rows, formula_order):
    """Select exclusively on exploration/main, without reading confirmation."""
    order = _order(formula_order)
    # Filtering before validation ensures confirmation values cannot affect
    # selection, not even through missing-value handling or shared summaries.
    exploration = [row for row in rows if row.get('cohort') == 'exploration' and row.get('scope') == 'main']
    checked = _checked(exploration)
    if {row['formula'] for row in checked} != set(order):
        raise ValueError('Exploration must report every preset formula and no extra formula')
    requests = {formula: {row['request_id'] for row in checked if row['formula'] == formula} for formula in order}
    expected = requests[order[0]]
    if not expected or any(requests[formula] != expected for formula in order):
        raise ValueError('Exploration formulas must cover the identical request list')
    by_event = {(row['request_id'], row['formula']): row['events'] for row in checked}
    if any(by_event[rid, formula] != by_event[rid, order[0]] for rid in expected for formula in order):
        raise ValueError('Exploration formulas do not cover identical events')
    summary = summarize(checked)
    if any(row['valid_requests'] == 0 for row in summary):
        raise ValueError('Cannot select a formula with no valid exploration requests')
    rank = {formula: i for i, formula in enumerate(order)}
    ranking = sorted(summary, key=lambda row: (-row['recall_at6'], -row['exact_set_rate'], rank[row['formula']]))
    return {'selected_formula': ranking[0]['formula'], 'baseline_formula': order[0],
            'formula_order': order, 'selection_cohort': 'exploration', 'selection_scope': 'main',
            'selection_rule': SELECTION_RULE, 'request_count': len(expected),
            'events_per_formula': ranking[0]['events'], 'ranking': ranking,
            'interpretation': 'best among these presets on exploration; not independent confirmation or universal optimality'}


def _percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_comparison(rows, baseline, winner, seed=SEED, scope='main',
                      cohort='confirmation', n_bootstrap=BOOTSTRAPS):
    """Paired whole-request percentile bootstrap; rates and pp are both given."""
    if seed != SEED or type(n_bootstrap) is not int or n_bootstrap < 1:
        raise ValueError('Bootstrap seed17 and positive replicate count required')
    if scope not in ('main', 'cold') or cohort not in ('exploration', 'confirmation'):
        raise ValueError('Unknown comparison cohort or scope')
    relevant = [row for row in rows if row.get('cohort') == cohort and row.get('scope') == scope
                and row.get('formula') in {baseline, winner}]
    checked = _checked(relevant)
    methods = {name: {row['request_id']: row for row in checked if row['formula'] == name}
               for name in {baseline, winner}}
    if set(methods[baseline]) != set(methods[winner]):
        raise ValueError('Paired comparison requires identical request lists')
    request_ids = sorted(methods[baseline])
    if any(methods[baseline][rid]['events'] != methods[winner][rid]['events'] for rid in request_ids):
        raise ValueError('Paired comparison requires identical event counts')
    valid = [rid for rid in request_ids if methods[baseline][rid]['events'] > 0]
    result = {'cohort': cohort, 'scope': scope, 'baseline_formula': baseline, 'winner_formula': winner,
              'requests': len(request_ids), 'valid_paired_requests': len(valid),
              'zero_event_requests': len(request_ids) - len(valid), 'seed': seed,
              'bootstrap_replicates': n_bootstrap, 'bootstrap_unit': 'whole request, paired with replacement',
              'metrics': {}}
    differences = {metric: [methods[winner][rid][metric] - methods[baseline][rid][metric] for rid in valid]
                   for metric in METRICS}
    draws = {metric: [] for metric in METRICS}
    if valid:
        rng = random.Random(seed)
        for _ in range(n_bootstrap):
            indices = [rng.randrange(len(valid)) for _ in valid]
            for metric in METRICS:
                draws[metric].append(math.fsum(differences[metric][i] for i in indices) / len(valid))
    for metric in METRICS:
        base = math.fsum(methods[baseline][rid][metric] for rid in valid) / len(valid) if valid else None
        new = math.fsum(methods[winner][rid][metric] for rid in valid) / len(valid) if valid else None
        delta = math.fsum(differences[metric]) / len(valid) if valid else None
        interval = [_percentile(draws[metric], p) for p in (.025, .975)] if valid else [None, None]
        result['metrics'][metric] = {'baseline_mean': base, 'winner_mean': new, 'delta': delta,
                                     'ci95': interval, 'delta_pp': None if delta is None else 100 * delta,
                                     'ci95_pp': [None if item is None else 100 * item for item in interval]}
    return result


def _read_metrics(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _canonical_exploration(rows):
    return sorted(_checked(row for row in rows if row.get('cohort') == 'exploration'),
                  key=lambda row: (row['request_id'], row['formula'], row['scope']))


def freeze_selection(root, rows, formula_order, exploration_metrics_path, formula_config):
    """Seal the selected formula before confirmation. Never overwrite a seal."""
    root, metrics_path = Path(root), Path(exploration_metrics_path).resolve()
    rows = list(rows)
    if any(row.get('cohort') == 'confirmation' for row in rows):
        raise ValueError('Do not freeze a new selection after confirmation metrics have been supplied')
    disk_rows = _read_metrics(metrics_path)
    if any(row.get('cohort') != 'exploration' for row in disk_rows):
        raise ValueError('The frozen exploration CSV must not contain confirmation metrics')
    if _canonical_exploration(rows) != _canonical_exploration(disk_rows):
        raise ValueError('In-memory exploration metrics differ from the CSV being frozen')
    config_payload = _json_bytes(formula_config)
    config_path = root / 'formula_config.json'
    if config_path.exists() and config_path.read_bytes() != config_payload:
        raise ValueError('Frozen formula configuration differs')
    selection = select_formula(disk_rows, formula_order)
    selection.update(exploration_metrics_path=str(metrics_path), exploration_metrics_sha256=_sha(metrics_path),
                     formula_config_path=str(config_path.resolve()),
                     formula_config_sha256=hashlib.sha256(config_payload).hexdigest())
    selection['selection_identity'] = _digest(selection)
    path = root / 'selected.json'
    if path.exists():
        old = json.loads(path.read_text())
        if {k: v for k, v in old.items() if k != 'frozen_at'} != selection:
            raise ValueError('Existing selection cannot be changed after freezing')
        return old
    if not config_path.exists():
        _atomic(config_path, config_payload)
    selection['frozen_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _atomic(path, _json_bytes(selection))
    return selection


def load_selection(root):
    result = json.loads((Path(root) / 'selected.json').read_text())
    binding = {key: value for key, value in result.items() if key not in ('selection_identity', 'frozen_at')}
    if result.get('selection_identity') != _digest(binding):
        raise ValueError('Frozen selection identity differs')
    for stem in ('exploration_metrics', 'formula_config'):
        if _sha(result[stem + '_path']) != result[stem + '_sha256']:
            raise ValueError('Frozen selection source changed: ' + stem)
    expected = select_formula(_read_metrics(result['exploration_metrics_path']), result['formula_order'])
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError('Frozen selection does not reproduce its exploration source')
    return result


def _csv(path, rows, fields=None):
    rows = list(rows)
    columns = list(fields or ())
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader(); writer.writerows(rows)
    _atomic(path, stream.getvalue().encode('utf-8'))


def _percent(value):
    return '未测' if value is None else f'{100 * value:.4f}%'


def _interval(metric):
    if metric['delta_pp'] is None:
        return '未测'
    low, high = metric['ci95_pp']
    return f"{metric['delta_pp']:+.4f} pp [{low:+.4f}, {high:+.4f}]"


def _formula_definition(formula, specs):
    item = specs.get(formula, {})
    beta = item.get('beta_embedding')
    alpha = None if beta is None else 1 - float(beta)
    if item.get('kind') == 'state' or formula == 'state_z0':
        description = '只比较q₁(z₀)余弦，不拆成A、E两路加权'
    elif item.get('kind') == 'exact_token' or formula == 'exact_token_then_a':
        description = '有合法同Token-ID历史时在其中按A选行，否则退原0.5/0.5联合公式'
    elif item.get('kind') == 'weighted':
        space = '原始embedding余弦' if item.get('embedding_space') == 'raw' else '目标Gate贡献空间的embedding余弦'
        description = 'αA+βE；E取' + space
    else:
        description = item.get('score', '见冻结formula_config.json及源码定义')
    return {'formula': formula, 'alpha_attention': alpha, 'beta_embedding': beta, 'definition': description}


def write_report(root, rows, formula_order, metadata=None):
    """Write exploration, confirmation, and paired tables from sealed metrics."""
    root = Path(root)
    rows = _checked(rows)
    order = _order(formula_order)
    selection = load_selection(root)
    if selection['formula_order'] != order:
        raise ValueError('Report formula order differs from the pre-confirmation selection')
    if _canonical_exploration(rows) != _canonical_exploration(_read_metrics(selection['exploration_metrics_path'])):
        raise ValueError('Report exploration differs from the frozen selection')
    baseline, winner = selection['baseline_formula'], selection['selected_formula']
    metadata = _plain(metadata or {})
    specs = metadata.get('formula_specs', {})
    if not isinstance(specs, dict):
        raise ValueError('formula_specs must map formula IDs to their frozen JSON definitions')
    frozen_config = json.loads(Path(selection['formula_config_path']).read_text())
    if isinstance(frozen_config, dict) and 'specs' in frozen_config and specs != frozen_config['specs']:
        raise ValueError('Report formula definitions differ from the pre-confirmation configuration')
    definitions = [_formula_definition(formula, specs) for formula in dict.fromkeys((baseline, winner))]
    confirmation = [row for row in rows if row['cohort'] == 'confirmation']
    if {row['formula'] for row in confirmation} != {baseline, winner}:
        raise ValueError('Confirmation must contain exactly the baseline and frozen winner')
    exploration_ids = {row['request_id'] for row in rows if row['cohort'] == 'exploration'}
    if exploration_ids & {row['request_id'] for row in confirmation}:
        raise ValueError('Exploration and confirmation request identities overlap')
    for cohort, formulas in (('exploration', order), ('confirmation', {baseline, winner})):
        for formula in formulas:
            requests = {scope: {row['request_id'] for row in rows if row['cohort'] == cohort
                                and row['formula'] == formula and row['scope'] == scope}
                        for scope in ('main', 'cold')}
            if not requests['main'] or requests['main'] != requests['cold']:
                raise ValueError('Report must retain main and cold rows for every request/formula')
    summary = summarize(rows)
    comparisons = [paired_comparison(rows, baseline, winner, scope=scope) for scope in ('main', 'cold')]
    report = root / 'report'
    report.mkdir(parents=True, exist_ok=True)
    exploration_table = sorted((row for row in summary if row['cohort'] == 'exploration'),
                               key=lambda row: (order.index(row['formula']), row['scope'] != 'main'))
    confirmation_table = sorted((row for row in summary if row['cohort'] == 'confirmation'),
                                key=lambda row: (row['scope'] != 'main', row['formula'] != baseline))
    paired_table = []
    for comparison in comparisons:
        for metric, values in comparison['metrics'].items():
            paired_table.append({'cohort': 'confirmation', 'scope': comparison['scope'],
                                 'baseline': baseline, 'winner': winner, 'metric': metric,
                                 'requests': comparison['requests'],
                                 'valid_paired_requests': comparison['valid_paired_requests'],
                                 'baseline_mean': values['baseline_mean'], 'winner_mean': values['winner_mean'],
                                 'delta': values['delta'], 'ci95_low': values['ci95'][0],
                                 'ci95_high': values['ci95'][1], 'delta_pp': values['delta_pp'],
                                 'ci95_low_pp': values['ci95_pp'][0], 'ci95_high_pp': values['ci95_pp'][1]})
    _csv(report / 'exploration_summary.csv', exploration_table)
    _csv(report / 'confirmation_summary.csv', confirmation_table)
    _csv(report / 'paired_comparisons.csv', paired_table)
    _csv(report / 'per_request_metrics.csv', rows, CORE_FIELDS)
    result = {'passed': True, 'selection': selection, 'summary': summary,
              'paired_comparisons': comparisons, 'metadata': metadata, 'selected_formula_definitions': definitions,
              'scope': 'physical layer1, single local prediction, INT8 historical a/m + FP32 keys, CPU gamma-only',
              'caution': 'Exploration is selected data; confirmation intervals describe these50 GSM8K requests only.'}
    _atomic(report / 'summary.json', _json_bytes(result))
    lines = ['# 第1层局部预测公式对照', '',
             '模型为固定 DeepSeek-V2-Lite；历史 a/m 使用 INT8、检索键使用 FP32，预测执行 CPU gamma-only。'
             '真实模型仍使用原生路由。只评价物理第1层，每个目标只预测一次。', '',
             f"从旧50题探索集的预设公式中选择 `{winner}`；同分顺序预先固定，基线 `{baseline}` 优先。"
             '选择只使用主集 Recall@6，其次完整集合命中率，最后使用固定公式顺序。', '',
             '令q₁(c)为W₁(γ₁⊙c)在64个专家维度去均值后做L2单位化。'
             'A是当前a₀与历史a₀的q₁余弦；Gate-E是当前e与历史e的q₁余弦；'
             'Raw-E直接计算原始embedding余弦，不做Gate投影或专家维去均值。'
             '加权公式得分为αA+βE，其中β是embedding路权重，α=1−β是attention路权重；'
             'α仅为1−β的记号，并非额外调参。原基线α=β=0.5；a_only的β=0也保留共同query有效性要求。'
             'state_z0只匹配z₀=e+a₀的贡献方向；'
             'exact_token_then_a先限合法同Token-ID行再按A选择，无同ID行时退原基线。'
             '选中同一历史行的配对m₀/a₁，依次执行两次BF16加法，再用CPU gamma-only Gate输出Top-6。', '',
             '| 确认使用的公式 | α（attention） | β（embedding） | 定义 |',
             '|---|---:|---:|---|']
    for item in definitions:
        alpha = '—' if item['alpha_attention'] is None else f"{item['alpha_attention']:g}"
        beta = '—' if item['beta_embedding'] is None else f"{item['beta_embedding']:g}"
        lines.append(f"| {item['formula']} | {alpha} | {beta} | {item['definition']} |")
    lines += ['',
             '旧50题用于探索和选择，并非独立确认。新增50题仅比较原基线和锁定公式；'
             '两组使用同一固定50请求历史库，并仅提交当前请求已完整完成的真实Token。', '',
             '探索时离线库排除查询自身，通常为49请求、3087个候选终点；确认时使用固定旧50请求、3150个候选终点。'
             '两者都仅允许历史终点u≥1及当前请求已完整提交的在线Token。'
             '只有同一确认库内原公式与锁定公式的配对差值用于判断改进；不能直接把两个cohort的绝对Recall之差解释为公式收益。', '',
             '| 探索公式 | 范围 | 请求数/有效数 | Recall@6 | 完整集合命中率 | 回退率 |',
             '|---|---|---:|---:|---:|---:|']
    for row in exploration_table:
        lines.append(f"| {row['formula']} | {row['scope']} | {row['requests']}/{row['valid_requests']} | "
                     f"{_percent(row['recall_at6'])} | {_percent(row['exact_set_rate'])} | {_percent(row['fallback_rate'])} |")
    lines += ['', '| 确认公式 | 范围 | 请求数/有效数 | Recall@6 | 完整集合命中率 | 回退率 |',
              '|---|---|---:|---:|---:|---:|']
    for row in confirmation_table:
        lines.append(f"| {row['formula']} | {row['scope']} | {row['requests']}/{row['valid_requests']} | "
                     f"{_percent(row['recall_at6'])} | {_percent(row['exact_set_rate'])} | {_percent(row['fallback_rate'])} |")
    lines += ['', '| 确认范围 | 配对有效请求 | Recall差值及95%区间 | 完整命中差值及95%区间 | 回退差值及95%区间 |',
              '|---|---:|---:|---:|---:|']
    for comparison in comparisons:
        parts = comparison['metrics']
        lines.append(f"| {comparison['scope']} | {comparison['valid_paired_requests']} | "
                     f"{_interval(parts['recall_at6'])} | {_interval(parts['exact_set_rate'])} | {_interval(parts['fallback_rate'])} |")
    main = comparisons[0]['metrics']['recall_at6']
    if winner == baseline:
        conclusion = '探索选择保留了原基线；确认只执行该公式一次，配对差值按同一结果计算。'
    elif main['delta'] is None:
        conclusion = '确认主集无可计分事件，无法判断变化。'
    elif main['ci95'][0] > 0:
        conclusion = '锁定公式在这50条确认请求上提高Recall@6，配对区间支持这一方向。'
    elif main['ci95'][1] < 0:
        conclusion = '锁定公式在这50条确认请求上降低Recall@6，配对区间支持这一方向。'
    else:
        conclusion = '确认Recall差值区间跨0，尚不足以判断锁定公式稳定优于原基线。'
    lines += ['', conclusion, '',
              '区间为seed17、2000次整请求配对bootstrap，主集排除首decode，首步单列。'
              '结果只描述当前重叠历史库及这批GSM8K请求；预设内最佳不代表普遍最优，独立确认获胜也不保证跨任务泛化。', '',
              '旧GPU第1层89.4762%仅作历史参考；它不是本轮CPU基线，不与新确认结果直接相减。'
              '本轮不测真实decode延迟、专家搬运或端到端收益。', '']
    _atomic(report / 'summary.md', '\n'.join(lines).encode('utf-8'))
    result['outputs'] = {name: _sha(report / name) for name in
                         ('exploration_summary.csv', 'confirmation_summary.csv', 'paired_comparisons.csv',
                          'per_request_metrics.csv', 'summary.json', 'summary.md')}
    return result
