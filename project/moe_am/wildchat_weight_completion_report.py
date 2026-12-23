"""Join the three new arms to the sealed pair on identical native requests."""
from __future__ import annotations

import csv
import gzip
from itertools import combinations
import os
from unittest.mock import patch

from . import paper1600_stream as stream, paper_wildchat_stats as stats
from . import wildchat_weight_1600 as old
from .common import atomic_json, read_json, sha_file
from .wildchat_weight_completion import ALL, BLOCK, NEW, ROOT, TOTAL, budget, inputs, name

SCOPES = ('main','first_decode')


def unpack_counts(recent, earlier, row, index):
    n = recent['decode_steps']
    old.require(type(n) is int and 0 <= n <= 64 and earlier['decode_steps']==n,
                'Both runs must have the same decode length')
    for item in (recent,earlier):
        old.require((item['request_id'],item['category']) == (row['id'],row['category']),
                    'Both runs must have the same original request')
    old.require(recent['native_labels_verified']==n*26
                and recent['original_50_reference_checked']==(index<2)
                and earlier['original_trace_reproduced'] and earlier['original_events_checked']==n*26,
                'Native verification coverage differs')
    earlier_counts = earlier['counts']
    data = recent['counts']
    old.require(set(data)=={str(k) for k in NEW} and len(earlier_counts)==2
                and all(len(data[str(k)])==2 for k in NEW),
                'Unexpected retrieval weights or phases')
    result = {k:dict(request_id=row['id'],category=row['category'],layers={}) for k in ALL}
    for s, scope in enumerate(SCOPES):
        denominator = max(0,n-1) if s==0 else int(n>0)
        old.require(len(earlier_counts[s])==26 and all(len(data[str(k)][s])==26 for k in NEW),
                    'Missing a physical layer')
        for li in range(26):
            a = earlier_counts[s][li]
            counts = {50:(a[0],a[1],a[3],a[5]),40:(a[0],a[2],a[4],a[6])}
            counts.update({k:tuple(data[str(k)][s][li]) for k in NEW})
            for weight,(events,hits,exact,fallback) in counts.items():
                old.require(events==denominator and all(type(x) is int for x in (events,hits,exact,fallback))
                            and 0 <= exact <= events and exact*6 <= hits <= exact*6+(events-exact)*5
                            and 0 <= fallback <= events, 'Invalid routing-quality counts')
                result[weight]['layers'].setdefault(str(li+1),{})[scope] = dict(
                    n=events, recall=hits/(6*events) if events else None, exact=exact/events if events else None,
                    fallback=fallback/events if events else None)
    return result


def read_cohort(rows, binding):
    finished = read_json(ROOT/'worker_complete.json')
    identity = stream._identity('local',rows,binding)
    pair_finished = read_json(old.ROOT/'worker_complete.json')
    old.require(finished['binding']==binding and finished['stream']['identity']==identity
                and finished['stream']['completed']==TOTAL and finished['stream']['blocks']==TOTAL//BLOCK
                and pair_finished['stream']['identity']==stream._identity('local',rows,binding['original']),
                'Both fully sealed streams must match their original scientific identities')
    cohort = {weight:[] for weight in ALL}
    for start in range(0,TOTAL,BLOCK):
        ending = start+BLOCK
        folders = [root/'stream'/f'block-{start:04d}-{ending:04d}' for root in (ROOT,old.ROOT)]
        for folder,digest in zip(folders,(identity,pair_finished['stream']['identity']),strict=True):
            old.require(stream._read_completed(folder,digest,start,rows[start:ending]) is not None,
                        f'Missing sealed block {folder.name}')
        for index in range(start,ending):
            a,b = (read_json(folder/'requests'/f'{index:04d}.json') for folder in folders)
            for weight,data in unpack_counts(a,b,rows[index],index).items():
                cohort[weight].append(data)
    for data in cohort.values():
        stats.require_full_cohort(data)
    return cohort


def write_csv(path, rows):
    rows = iter(rows)
    sample = next(rows)
    temp = path.with_name('.'+path.name+'.tmp')
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(temp,'wt',newline='',encoding='utf8') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(sample))
        writer.writeheader()
        writer.writerow(sample)
        writer.writerows(rows)
    temp.replace(path)


def summarize(cohort):
    summary, categories, layers, deltas = [],[],[],[]
    for scope in SCOPES:
        for span, physical in (('layers2_26',tuple(range(2,27))),('layers1_26',stats.LAYERS),('layer1',(1,))):
            with patch.object(stats,'LAYERS',physical):
                for weight,data in cohort.items():
                    record = stats.summarize(data,scope=scope)
                    n = [sum(r['layers'][str(l)][scope]['n'] for l in physical) for r in data]
                    summary.append(dict(method=name(weight),span=span,events=sum(n),
                                        valid_requests=sum(k>0 for k in n),**record['overall']))
                    categories.extend(dict(method=name(weight),scope=scope,span=span,**r)
                                      for r in record['by_category'])
                    if span=='layers1_26':
                        layers.extend(dict(method=name(weight),scope=scope,**r) for r in record['global_layers'])
                comparisons = [(50,k) for k in ALL if k!=50]
                if scope=='main' and span=='layers2_26':
                    comparisons.extend(combinations([k for k in ALL if k!=50],2))
                for a,b in comparisons:
                    diff = stats.paired_block_bootstrap(cohort[a], cohort[b], scope=scope, draws=2000,
                                                        seed=17,block_size=40)
                    deltas.append(dict(reference=name(a),method=name(b),scope=scope,span=span,**diff))
    return summary,categories,layers,deltas


def check_previous_summary(summary):
    with (old.ROOT/'quality.csv').open() as src:
        previous = {(r['method'],r['scope'],r['span']):r for r in csv.DictReader(src)}
    for row in summary:
        if row['method'] not in old.ARMS:
            continue
        expected = previous[row['method'],row['scope'],row['span']]
        old.require(all(row[k]==int(expected[k]) for k in ('events','valid_requests'))
                    and all(abs(row[k]-float(expected[k]))<1e-12 for k in stats.METRICS),
                    'Joint report does not reproduce the sealed two-weight results')


def rows_by_request(cohort):
    for weight,data in cohort.items():
        for row in data:
            for layer,phases in row['layers'].items():
                for phase,record in phases.items():
                    yield dict(method=name(weight),request_id=row['request_id'],category=row['category'],
                               scope=phase,layer=layer,**record)


def render(summary,deltas):
    main = [r for r in summary if r['scope']=='main' and r['span']=='layers2_26']
    lines = ['# WildChat 1,600 题五档检索权重','',
             '每档使用同一批题、原顺序和 1,000 条固定粗库，分别维护 LRU64。35:65、45:55、55:45 共用本轮原生生成。'
             '40:60 与 50:50 来自此前封存的结果，两轮逐事件使用相同的原生专家标签。','',
             '主表覆盖物理第 2–26 层，排除首个 decode。对层、请求和八类等权。','',
             '| attention:MoE | 有效请求 | 事件 | Recall@6 | 完整 Top-6 |',
             '|---|---:|---:|---:|---:|']
    for row in main:
        lines.append(f"| {row['method']} | {row['valid_requests']:,} | {row['events']:,} | "
                     f"{row['recall']:.4%} | {row['exact']:.4%} |")
    lines += ['','## 与 50:50 的差值','',
              '| 权重 | Recall 差值，百分点 [95% 区间] | 完整命中差值，百分点 [95% 区间] |',
              '|---|---:|---:|']
    for row in deltas:
        if (row['scope'],row['span'],row['reference'])!=('main','layers2_26','50:50'):
            continue
        cells = [row['method']]
        for k in ('recall','exact'):
            diff = row[k]
            lo,hi = diff['ci95']
            cells.append(f"{100*diff['difference']:+.4f} [{100*lo:+.4f}, {100*hi:+.4f}]")
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['','差值按每类连续 40 题分块，进行 2,000 次配对重采样。区间按每项比较单独计算。'
              '逐层、逐类、首步和第 1 层结果，以及主集全部两两差值见附表。','',
              '[逐类](by_category.csv) · [逐层](by_layer.csv) · [配对差值](paired.json)','']
    return '\n'.join(lines)


def report():
    old.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Report requires a CPU-only environment')
    _,rows,_,_,binding = inputs()
    old.require(read_json(ROOT/'config.json')==binding, 'Report binding differs')
    budget(16<<20)
    cohort = read_cohort(rows,binding)
    summary,categories,layers,deltas = summarize(cohort)
    check_previous_summary(summary)
    write_csv(ROOT/'quality.csv',summary)
    write_csv(ROOT/'by_category.csv',categories)
    write_csv(ROOT/'by_layer.csv',layers)
    write_csv(ROOT/'by_request_layer.csv.gz',rows_by_request(cohort))
    atomic_json(ROOT/'paired.json',deltas)
    (ROOT/'summary.md').write_text(render(summary,deltas),encoding='utf8')
    files = ('quality.csv','by_category.csv','by_layer.csv','by_request_layer.csv.gz','paired.json','summary.md')
    atomic_json(ROOT/'report.json',dict(binding=binding,files={n:sha_file(ROOT/n) for n in files}))
