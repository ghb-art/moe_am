"""Report the locked capacity choice on the original WildChat request stream."""
from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

from . import paper1600_stream as stream, paper_wildchat_stats as stats
from . import wildchat_weight_1600 as reference
from .common import atomic_json, read_json, sha_file
from .history_bank_review import completed_weight_report
from .wildchat_weight_completion_report import SCOPES, write_csv

ROLES = ('baseline', 'candidate')
BASELINE = 'c1000-f64-lru-s1'
SPANS = {'layers2_26': tuple(range(2, 27)), 'layers1_26': stats.LAYERS, 'layer1': (1,)}
MAX_LOSS_PP = {'recall': 0.25, 'exact': 0.80}


def _request_counts(result, old, row, index):
    """Return per-request summaries only after comparing archived baseline counts."""
    n = result['decode_steps']
    ident = (row['id'], row['category'])
    for receipt in (result, old):
        if (receipt['request_id'], receipt['category']) != ident or receipt['decode_steps'] != n:
            raise ValueError(f'Request order or decode length changed at {index}')
    if not (type(n) is int and 0 <= n <= 64 and result['native_labels_verified'] == 26*n
            and result['original_50_reference_checked'] is (index < 2)
            and old['original_trace_reproduced'] and old['original_events_checked'] == 26*n):
        raise ValueError(f'Incomplete native verification for {ident[0]}')
    output = {role: dict(request_id=ident[0], category=ident[1], layers={}) for role in ROLES}
    if (set(result['counts']) != set(ROLES) or len(old['counts']) != len(SCOPES)
            or any(len(result['counts'][role]) != len(SCOPES) for role in ROLES)):
        raise ValueError('Unexpected number of arms or decode scopes')
    for s, scope in enumerate(SCOPES):
        den = max(0, n-1) if scope == 'main' else int(n > 0)
        phases = {role: result['counts'][role][s] for role in ROLES}
        if any(len(part) != 26 for part in (*phases.values(), old['counts'][s])):
            raise ValueError('Missing physical layer in request receipt')
        for layer in stats.LAYERS:
            archived = old['counts'][s][layer-1]
            if phases['baseline'][layer-1] != [archived[j] for j in (0, 1, 3, 5)]:
                raise ValueError(f'Baseline counts differ at {ident[0]}, {scope}, layer {layer}')
            for role in ROLES:
                counts = phases[role][layer-1]
                events, hits, exact, fallback = counts
                if not (all(type(x) is int for x in counts) and events == den and 0 <= fallback <= den
                        and 0 <= exact <= den and 6*exact <= hits <= 6*exact + 5*(den-exact)):
                    raise ValueError(f'Invalid Top-6 counts at {ident[0]}, {scope}, layer {layer}')
                dest = output[role]['layers'].setdefault(str(layer), {})
                dest[scope] = dict(n=den, recall=hits/(6*den) if den else None,
                                   exact=exact/den if den else None, fallback=fallback/den if den else None)
    return output


def _load(folder, rows, choice, original):
    """Read the new and archived streams in the same frozen order."""
    finished = read_json(folder/'worker_complete.json')
    prior = read_json(reference.ROOT/'worker_complete.json')
    binding = finished['binding']
    if (finished['choice'] != choice or binding['choice_sha256'] != sha_file(folder.parent/'choice.json')
            or binding['original'] != original or prior['binding'] != original
            or binding['weight'] != [0.5, 0.5] or binding['policy'] != 'lru' or binding['stride'] != 1):
        raise ValueError('Completed stream capacity differs from the locked choice')
    sources = ((folder, finished), (reference.ROOT, prior))
    streams = []
    for directory, receipt in sources:
        identity = stream._identity('local', rows, receipt['binding'])
        if (receipt['stream']['identity'] != identity or receipt['stream']['completed'] != 1600
                or receipt['stream']['blocks'] != 1600//stream.BLOCK_SIZE):
            raise ValueError(f'Expected all 1,600 requests in {directory}')
        streams.append((directory/'stream', identity))
    data = {role: [] for role in ROLES}
    for start in range(0, 1600, stream.BLOCK_SIZE):
        end = start + stream.BLOCK_SIZE
        files = []
        for directory, identity in streams:
            block = directory/f'block-{start:04d}-{end:04d}'
            if stream._read_completed(block, identity, start, rows[start:end]) is None:
                raise ValueError(f'Missing block {block}')
            files.append(block/'requests')
        for index in range(start, end):
            filename = f'{index:04d}.json'
            records = _request_counts(read_json(files[0]/filename), read_json(files[1]/filename),
                                      rows[index], index)
            for role in ROLES:
                data[role].append(records[role])
    for arm in data.values():
        stats.require_full_cohort(arm)
    return data, finished


def _summary(cohort, methods):
    overall, categories, layers, paired = [], [], [], []
    for scope in SCOPES:
        for span, physical in SPANS.items():
            with patch.object(stats, 'LAYERS', physical):
                for role in ROLES:
                    requests = cohort[role]
                    result = stats.summarize(requests, scope=scope)
                    size = [sum(row['layers'][str(l)][scope]['n'] for l in physical) for row in requests]
                    overall.append(dict(role=role, method=methods[role], span=span,
                                        valid_requests=sum(n > 0 for n in size), events=sum(size),
                                        **result['overall']))
                    categories.extend(dict(role=role, method=methods[role], scope=scope, span=span, **row)
                                      for row in result['by_category'])
                    if span == 'layers1_26':
                        layers.extend(dict(role=role, method=methods[role], scope=scope, **row)
                                      for row in result['global_layers'])
                ci = stats.paired_block_bootstrap(cohort['baseline'], cohort['candidate'],
                                                  scope=scope, draws=2000, seed=17, block_size=40)
                paired.append(dict(reference=methods['baseline'], candidate=methods['candidate'],
                                   scope=scope, span=span, **ci))
    with (reference.ROOT/'quality.csv').open() as handle:
        old = {(r['span'], r['scope']):r for r in csv.DictReader(handle) if r['method']=='50:50'}
    for record in (r for r in overall if r['role']=='baseline'):
        expected = old[record['span'], record['scope']]
        if (any(record[k] != int(expected[k]) for k in ('requests','events','valid_requests'))
                or any(abs(record[k]-float(expected[k])) > 1e-12 for k in stats.METRICS)):
            raise ValueError('Final aggregation did not reproduce the sealed 50:50 baseline')
    return overall, categories, layers, paired


def _by_request(cohort, methods):
    for role, rows in cohort.items():
        for row in rows:
            for layer, phases in row['layers'].items():
                for scope, counts in phases.items():
                    yield dict(role=role, method=methods[role], request_id=row['request_id'],
                               category=row['category'], layer=layer, scope=scope, **counts)


def assess_limits(shift):
    """Compare candidate-minus-baseline estimates and marginal CIs with the locked limits."""
    metrics = {}
    for metric, limit in MAX_LOSS_PP.items():
        minimum = -limit / 100
        result = shift[metric]
        delta = result['difference']
        low, high = result['ci95']
        if low >= minimum:
            status = 'within_limit'
        elif high < minimum:
            status = 'exceeds_limit'
        else:
            status = 'spans_limit'
        metrics[metric] = dict(max_loss_pp=limit, delta_pp=100*delta,
                               ci95_pp=[100*low, 100*high],
                               point_within_limit=delta >= minimum, marginal_ci_status=status)
    return dict(scope='main', span='layers2_26', metrics=metrics,
                both_points_within_limits=all(item['point_within_limit'] for item in metrics.values()),
                both_marginal_intervals_within_limits=all(
                    item['marginal_ci_status']=='within_limit' for item in metrics.values()))


def _render(main, shift, cost, choice, limits):
    lines = ['# WildChat 1,600 题粗细库容量验证', '',
             f"80 题容量筛选和 200 题两种请求顺序的复核后，锁定粗库 {choice['coarse']} 条、"
             f"细库 {choice['fine']} 条，再与原 1000＋64 配对验证。检索权重保持 50:50，细库采用 LRU，"
             '每个合法真实 Token 完成后写入。选点排名和原请求顺序沿用封存版本。',
             '', '主表使用物理第 2–26 层、排除首个 decode；请求和层等权，八类各占八分之一。','',
             '| 配置 | 有效题数 | 事件 | Recall@6 | 完整 Top-6 | 回退率 | 库数值数据 MB | 开发 CPU 回放 ms/Token |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for role in ROLES:
        r = main[role]
        c = cost[role]
        label = '原 1000＋64' if role=='baseline' else f"锁定 {choice['coarse']}＋{choice['fine']}"
        lines.append(f"| {label} | {r['valid_requests']:,} | {r['events']:,} | {r['recall']:.4%} | "
                     f"{r['exact']:.4%} | {r['fallback']:.4%} | {int(c['numeric_payload_bytes'])/1e6:.2f} | "
                     f"{float(c['mean_token_ms']):.3f} |")
    lines += ['', '## 锁定配置减原配置','',
              '| 指标 | 配对差值，百分点 | 95% 区间，百分点 |', '|---|---:|---:|']
    for metric, name in (('recall','Recall@6'),('exact','完整 Top-6'),('fallback','回退率')):
        d = shift[metric]
        lo, hi = d['ci95']
        lines.append(f"| {name} | {100*d['difference']:+.4f} | [{100*lo:+.4f}, {100*hi:+.4f}] |")
    lines += ['', '## 1,600 题的预定损失上限','',
              '候选在两种 200 题顺序上均须满足 Recall 损失至多 0.25 个百分点、完整命中率损失至多 0.80 个百分点，'
              '合格容量中选择数值数据最小者。以下在 1,600 题上沿用同一上限。','',
              '| 指标 | 允许损失（百分点） | 点估计 | 单项配对 95% 区间 |',
              '|---|---:|---|---|']
    ci_labels = {'within_limit':'整个区间均满足上限', 'exceeds_limit':'整个区间均超过允许损失',
                 'spans_limit':'区间同时包含合格和超限的差值，尚不能确定'}
    for key, label in (('recall','Recall@6'), ('exact','完整 Top-6')):
        item = limits['metrics'][key]
        outcome = '满足上限' if item['point_within_limit'] else '超过允许损失'
        lines.append(f"| {label} | {item['max_loss_pp']:.2f} | {outcome} | {ci_labels[item['marginal_ci_status']]} |")
    conclusion = '点估计同时满足两条上限。' if limits['both_points_within_limits'] else '点估计未能同时满足两条上限。'
    lines += ['', conclusion+'两项区间分别计算，各自支持的判断见表中最后一列。',
              '', '差值按类内连续 40 题配对分块重采样 2,000 次，seed 17。相邻请求之间共享细库状态，'
              '这些区间描述当前类别顺序下的波动。这 1,600 题此前已作历史比较，本轮只对预先锁定的容量进行验证。',
              '', '表内数值载荷包含所用粗库和预分配细库。CPU 时间来自开发流固定五题、三轮重复计时，'
              '覆盖预测 ID 交付与 Token 维护。完整模型 decode 延迟、GPU 专家就绪率及预取收益本轮未测。',
              '', '[筛选与复核](screening.md) · [总体与首步](full1600/quality.csv) · '
              '[逐类](full1600/by_category.csv) · [逐层](full1600/by_layer.csv) · '
              '[配对区间](full1600/paired.json) · [逐请求逐层计数与指标](full1600/by_request_layer.csv.gz)', '']
    return '\n'.join(lines)


def run_report(root, execution, choice):
    root = Path(root)
    folder = root/'full1600'
    locked = read_json(root/'choice.json')
    if locked != choice:
        raise ValueError('Report choice differs from the published lock')
    old_report = completed_weight_report(reference.ROOT)
    if not old_report:
        raise ValueError('Original 50:50 baseline report unavailable')
    _, rows, _, _, original = reference.source()
    if read_json(reference.ROOT/'report.json')['binding'] != original:
        raise ValueError('Reference report belongs to a different original cohort')
    cohort, complete = _load(folder, rows, choice, original)
    methods = {'baseline':BASELINE, 'candidate':f"c{choice['coarse']}-f{choice['fine']}-lru-s1"}
    summary, categories, layers, paired = _summary(cohort, methods)
    with (root/'development/arms.csv').open() as handle:
        costs = {r['arm']:r for r in csv.DictReader(handle)}
    cost = {role:costs[method] for role,method in methods.items()}
    main = {r['role']:r for r in summary if (r['scope'],r['span'])==('main','layers2_26')}
    shift, = (r for r in paired if (r['scope'],r['span'])==('main','layers2_26'))
    limits = assess_limits(shift)
    write_csv(folder/'quality.csv', summary)
    write_csv(folder/'by_category.csv', categories)
    write_csv(folder/'by_layer.csv', layers)
    write_csv(folder/'by_request_layer.csv.gz', _by_request(cohort, methods))
    atomic_json(folder/'paired.json', paired)
    draft = root/'.summary.md.tmp'
    draft.write_text(_render(main, shift, cost, choice, limits), encoding='utf8')
    draft.replace(root/'summary.md')
    outputs = [folder/p for p in ('quality.csv','by_category.csv','by_layer.csv',
                                  'by_request_layer.csv.gz','paired.json')] + [root/'summary.md']
    receipt = dict(choice_sha256=sha_file(root/'choice.json'), worker_sha256=sha_file(folder/'worker_complete.json'),
                   source_sha256=sha_file(__file__), reference_report_sha256=old_report,
                   development_costs_sha256=sha_file(root/'development/arms.csv'),
                   stream_identity=complete['stream']['identity'], acceptance=limits,
                   files={str(p.relative_to(root)):sha_file(p) for p in outputs})
    atomic_json(folder/'report.json', receipt)
    return receipt
