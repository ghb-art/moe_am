"""Read the sealed 50:50 retrieval decisions and attribute each winner to its history source."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
from pathlib import Path
from statistics import fmean

from .common import atomic_json, read_json, sha_file
from .wildchat_weight_1600 import RESULTS, reference, source


SELECTION = RESULTS / 'deepseek_coarse1000_sampled_v1/selection/selection.json'
SOURCES = ('coarse', 'same_request', 'previous_same_category', 'previous_other_category', 'fallback')
RANGES = ('layer1', 'layers2_26')


@dataclass
class Counts:
    events: int = 0
    hits: int = 0
    complete: int = 0

    def add(self, hits):
        self.events += 1
        self.hits += hits
        self.complete += int(hits == 6)

    def metrics(self, denominator):
        return (denominator, self.events, self.hits, self.complete,
                self.events / denominator if denominator else None,
                self.hits / (6 * self.events) if self.events else None,
                self.complete / self.events if self.events else None)


METRICS = ('all_events_in_group', 'source_events', 'expert_hits', 'exact_sets',
           'source_share', 'conditional_recall_at_6', 'conditional_exact_match')


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def classify(e, row, start, residents, representatives):
    """start is the number of real decode tokens preceding the present request."""
    t = e['decode_step']
    cutoff = start + t
    checked(e['legal_publish_cutoff'] == cutoff, 'Incorrect history cutoff')
    source_name, candidate, seq = e['candidate_source'], e['candidate'], e['candidate_publish_seq']
    if source_name is None:
        checked(candidate is None and seq is None and e['fallback_reason'], 'Unexplained missing winner')
        return 'fallback', None
    checked(candidate is not None and e['fallback_reason'] is None and candidate['decode_step'] >= 1,
            'Illegal or uncommitted winner')
    rid, u = candidate['request_id'], candidate['decode_step']
    if source_name == 'coarse':
        rep = representatives.get((rid, u))
        checked(rep is not None and seq == 0 and rid != row['id']
                and candidate['category'] == rep['category']
                and candidate['document_group'] == rep['document_group'] != row['document_group'],
                'Unknown or non-independent coarse representative')
        return 'coarse', None
    checked(source_name == 'fine' and rid in residents, 'Future or unknown fine request')
    past_start, length, category, group = residents[rid]
    checked(u < length and candidate['category'] == category and candidate['document_group'] == group
            and seq == past_start + u + 1 and seq <= cutoff, 'Illegal fine coordinate or publish sequence')
    age = cutoff - (past_start + u)
    if rid == row['id']:
        checked(u < t, 'Current token leaked into history')
        return 'same_request', age
    checked(group != row['document_group'], 'Other request from same document group')
    return ('previous_same_category' if category == row['category'] else 'previous_other_category'), age


def age_bin(age):
    for boundary, label in ((1, '1'), (4, '2-4'), (16, '5-16'), (64, '17-64'),
                            (128, '65-128'), (256, '129-256')):
        if age <= boundary:
            return label
    return '257+'


def phase(step):
    if step <= 1:
        return str(step)
    if step < 8:
        return '2-7'
    if step < 32:
        return '8-31'
    return '32-63'


def source_rows(groups, source_names=SOURCES):
    for key, counts in sorted(groups.items()):
        n = sum(v.events for v in counts.values())
        for name in source_names:
            yield (*key, name, *counts.get(name, Counts()).metrics(n))


def write_csv(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def run(output_dir, guard):
    """Write small aggregated tables into output_dir. Call after the upstream report is sealed."""
    guard()
    _, rows, metadata_sha, commits, binding = source()
    checked(sha_file(SELECTION) == binding['coarse_selection_sha256'], 'Frozen selection changed')
    reps = {(r['request_id'], r['decode_step']): r for r in read_json(SELECTION)['representatives']}
    checked(len(reps) == 1000 and {r['selection_rank'] for r in reps.values()} == set(range(1000)),
            'Invalid coarse ranks or repeated coordinates')
    checked(not {r['document_group'] for r in reps.values()} & {r['document_group'] for r in rows}
            and not {k[0] for k in reps} & {r['id'] for r in rows}, 'Build/test overlap')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counters = lambda: defaultdict(Counts)
    groups = defaultdict(counters)
    layers = defaultdict(counters)
    rep_usage = Counter()
    rep_layers = Counter()
    rep_requests = Counter()
    transitions = Counter()
    hist = {}
    total_steps = 0
    balanced = defaultdict(lambda: defaultdict(list))
    path = out / 'sources_by_request.csv.gz'
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as file:
        by_req = csv.writer(file)
        by_req.writerow(('stream_index0', 'category', 'request_id', 'scope', 'layers', 'source', *METRICS))
        for index, row in enumerate(rows):
            guard()
            meta, events = reference(row, index, metadata_sha, commits)
            n, category = meta['decode_steps'], row['category']
            checked(meta['id'] == row['id'] and meta['document_group'] == row['document_group']
                    and meta['category'] == category and len(events) == n * 26, 'Request mismatch')
            hist[row['id']] = (total_steps, n, category, row['document_group'])
            request = {(s, r): counters() for s in ('main', 'first_decode') for r in RANGES}
            if index < 200:
                boundary = 'initial_category'
            else:
                offset = index % 200
                boundary = ('first' if offset == 0 else '2-5' if offset < 5
                            else '6-20' if offset < 20 else '21-200')
            seen_coarse = set()
            for e in events:
                l, t = e['target_layer'], e['decode_step']
                scope, span = e['scope'], 'layer1' if l == 1 else 'layers2_26'
                winner, age = classify(e, row, total_steps, hist, reps)
                hits = len(set(e['predicted_experts']) & set(e['native_selected_experts']))
                request[scope, span][winner].add(hits)
                layers[scope, l][winner].add(hits)
                for dimension, value in (('all', 'all'), ('category', category), ('decode_stage', phase(t)),
                                         ('category_block_request', boundary)):
                    groups[scope, span, dimension, value][winner].add(hits)
                if age is not None:
                    groups[scope, span, 'fine_age_in_decode_tokens', age_bin(age)][winner].add(hits)
                candidate = e['candidate']
                if winner == 'coarse':
                    rank = reps[candidate['request_id'], candidate['decode_step']]['selection_rank']
                    rep_usage[scope, span, rank] += 1
                    rep_layers[scope, l, rank] += 1
                    seen_coarse.add((scope, span, rank))
                if candidate is not None:
                    transitions[(scope, span, winner, candidate['category'], category)] += 1
            rep_requests.update(seen_coarse)
            for (scope, span), cc in request.items():
                den = sum(c.events for c in cc.values())
                checked(den == (int(n > 0) if scope == 'first_decode' else max(n - 1, 0))
                        * (1 if span == 'layer1' else 25), 'Missing events')
                for name in SOURCES:
                    c = cc.get(name, Counts())
                    by_req.writerow((index, category, row['id'], scope, span, name, *c.metrics(den)))
                    if den:
                        balanced[scope, span, name][category].append(
                            (c.events / den, c.hits / (6 * den), c.complete / den))
            total_steps += n
    write_csv(out / 'sources_by_group.csv', ('scope', 'layers', 'dimension', 'value', 'source', *METRICS),
              source_rows(groups))
    write_csv(out / 'sources_by_layer.csv', ('scope', 'layer', 'source', *METRICS), source_rows(layers))
    write_csv(out / 'source_target_categories.csv', ('scope', 'layers', 'source', 'source_category',
              'query_category', 'wins'), ((*key, value) for key, value in sorted(transitions.items())))
    rep_columns = ('rank', 'build_request_id', 'build_step', 'build_category', 'scope', 'layers',
                   'wins', 'distinct_query_requests')
    by_rank = sorted(reps.values(), key=lambda r: r['selection_rank'])
    write_csv(out / 'representative_use.csv', rep_columns,
              ((i, r['request_id'], r['decode_step'], r['category'], scope, span,
                rep_usage[scope, span, i], rep_requests[scope, span, i])
               for i, r in enumerate(by_rank) for scope in ('main', 'first_decode') for span in RANGES))
    layer_use = []
    for scope in ('main', 'first_decode'):
        for l in range(1, 27):
            wins = sorted((rep_layers[scope, l, i] for i in range(1000)), reverse=True)
            den = sum(wins)
            layer_use.append((scope, l, den, 1000 - wins.count(0), wins.count(0),
                              sum(wins[:100]) / den if den else None))
    write_csv(out / 'representative_concentration_by_layer.csv',
              ('scope', 'layer', 'coarse_wins', 'used', 'unused', 'top100_share_of_coarse_wins'),
              layer_use)
    macro = []
    for (scope, span, name), categories in sorted(balanced.items()):
        cols = [fmean(fmean(v[k] for v in requests) for requests in categories.values())
                for k in range(3)]
        macro.append((scope, span, name, sum(map(len, categories.values())), len(categories), *cols))
    write_csv(out / 'request_equal_sources.csv', ('scope', 'layers', 'source', 'valid_requests',
              'categories', 'source_share', 'contribution_to_observed_recall',
              'contribution_to_observed_exact_match'), macro)
    by_source = {r[2]: r[5:] for r in macro if r[:2] == ('main', 'layers2_26')}
    checked(abs(sum(m[0] for m in by_source.values()) - 1) < 1e-10, 'Unreconciled source shares')
    ranks = sorted((rep_usage['main', 'layers2_26', i] for i in range(1000)), reverse=True)
    coarse_wins = sum(ranks)
    head_share = sum(ranks[:100]) / coarse_wins if coarse_wins else None
    summary = {'requests':len(rows), 'decode_tokens': total_steps,
               'events': 26 * total_steps, 'coarse_wins_main_layers2_26': coarse_wins,
               'used_representatives':sum(x > 0 for x in ranks),
               'unused_representatives':ranks.count(0), 'top100_fraction_of_coarse_wins':head_share,
               'weights':'50:50', 'coarse_selection_sha256':binding['coarse_selection_sha256'],
               'order_sha256':binding['order_sha256'], 'reference_sha256':binding['reference_sha256']}
    labels = dict(coarse='固定粗库', same_request='本题较早 Token', previous_same_category='前序同类请求',
                  previous_other_category='前序其他类别请求', fallback='整体回退')
    lines = ['# 1,600 题实测检索来源', '',
             f"读回原 50:50 主流的 {total_steps:,} 个真实 decode Token，共 {26*total_steps:,} 个事件。"
             '下表使用第 2–26 层非首步，请求在类别内等权、八类等权。', '',
             '| 入选历史来源 | 占全部事件 |', '|---|---:|']
    for name in SOURCES:
        lines.append(f'| {labels[name]} | {by_source[name][0]:.3%} |')
    lines.extend(['', f"该范围中，1,000 条固定代表有 {summary['used_representatives']} 条获选，"
                  f"{ranks.count(0)} 条未获选。"
                  + (f"获选最多的 100 条占粗库全部获选次数的 {head_share:.2%}。" if head_share is not None else ''),
                  '', '明细表保留首步、第 1 层、各层、类别、生成阶段、转类后的请求位置及细库来源轨迹的年龄。'
                  '年龄按完整请求流中的真实 decode Token 计数，相邻 Token 的年龄是 1。'
                  '第一类单列，后续共有七次转类；年龄分箱的分母只包含该分箱内的细库获选事件。',
                  '', 'sources_by_group 和 sources_by_layer 的占比与条件准确率按事件计数。'
                  'request_equal_sources 按请求与类别等权，其中每一来源的贡献是实际获得的正确数占全部需求的比率，'
                  '各项可加回总体；逐来源准确率不能估计移除该库会损失多少。'
                  '代表零使用只描述该固定请求流中与细库竞争的结果。', ''])
    (out/'RESULTS.zh.md').write_text('\n'.join(lines), encoding='utf-8')
    guard()
    atomic_json(out/'attribution.json', summary)
    return summary
