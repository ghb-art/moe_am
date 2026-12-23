"""Summarize matched layer traffic, group positions and physical prefetch ranks."""

from collections import defaultdict
from random import Random
from statistics import fmean

from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file


def paired_interval(blocks, key):
    totals = [(sum(row[key] for row in block), len(block)) for block in blocks if block]
    rng = Random(17)
    samples = []
    for _ in range(2000):
        chosen = rng.choices(totals, k=len(totals))
        samples.append(sum(s for s, _ in chosen)/sum(n for _, n in chosen))
    samples.sort()
    return dict(mean=sum(s for s, _ in totals)/sum(n for _, n in totals),
                low=samples[49], high=samples[1949],
                positive=sum(row[key] > 0 for block in blocks for row in block))


def paired_row(rid, demand, reuse, focus, groups):
    identity = ('id', 'decode_steps', 'native_sha256', 'generated_ids', 'stop_reason', 'category')
    if demand['id'] != rid or any(demand[k] != reuse[k] for k in identity):
        raise ValueError('The 80-question comparison must pair identical native requests')
    steps = demand['decode_steps']
    dims = list(range(1, 27))
    for side in (demand, reuse):
        if any([e['layer'] for e in side[key]] != dims for key in ('layer_copies', 'transfer')):
            raise ValueError('The comparison requires all 26 routed layers')
    layers = {}
    for d, r, profile in zip(demand['layer_copies'], reuse['layer_copies'], reuse['transfer'], strict=True):
        layer = d['layer']
        if d['prefetch'] or r['prefetch'] != sum(x[0] for x in profile['ranks']):
            raise ValueError('Physical per-layer copies did not reconcile')
        layers[layer] = dict(lru=d['demand'], demand=r['demand'], prefetch=r['prefetch'],
            excess=r['demand']+r['prefetch']-d['demand'], ranks=profile['ranks'])
    if (sum(r['lru'] for r in layers.values()) != demand['total_copies']
            or sum(r['demand']+r['prefetch'] for r in layers.values()) != reuse['total_copies']):
        raise ValueError('Physical requests did not reconcile with layer counters')
    x = {l: r['excess']/steps for l, r in layers.items()}
    demand_ms = sum(t['demand_copy_ms'] for t in demand['transfer'])
    reuse_ms = sum(t['demand_copy_ms']+t['prefetch_copy_ms'] for t in reuse['transfer'])
    return dict(id=rid, category=demand['category'], steps=steps, layers=layers,
        lru=demand['total_copies'], demand=reuse['decode_demand_copies'], prefetch=reuse['decode_prefetch_copies'],
        total=reuse['total_copies'], excess=reuse['total_copies']-demand['total_copies'],
        excess_per_token=(reuse['total_copies']-demand['total_copies'])/steps,
        focus_minus_others=fmean(x[l] for l in focus)-fmean(x[l] for l in x if l > 1 and l not in focus),
        tail_minus_body=fmean(x[g[-1]]-fmean(x[l] for l in g[:-1]) for g in groups if len(g) > 1),
        lru_decode_ms_per_token=demand['decode_ms_per_token'], reuse_decode_ms_per_token=reuse['decode_ms_per_token'],
        lru_copy_elapsed_ms=demand_ms, reuse_copy_elapsed_ms=reuse_ms)


def report(root, cfg):
    proof = read_json(root/'measurement.json')
    ids, focus, groups = cfg['heldout_ids'], cfg['focus_layers'], cfg['groups']
    if (not proof['passed'] or proof['binding'] != digest(cfg) or proof['requests'] != 2*len(ids)):
        raise ValueError('The matched 80-question stream did not complete')
    checked_outputs(root, proof['files'])
    cases = {}
    for i, rid in enumerate(ids):
        arms = [read_json(root/'validation80'/method/f'{i:03d}.json') for method in ('demand', 'reuse')]
        cases[rid] = paired_row(rid, *arms, focus, groups)
    discovery = set(cfg['discovery_ids'])
    tails = {g[-1] for g in groups if len(g) > 1}
    summaries, layers, ranks, categories = {}, [], [], []
    for label, selected in (('all80', ids), ('outside_discovery72', [r for r in ids if r not in discovery])):
        subset = [cases[r] for r in selected]
        selected = set(selected)
        blocks = [[cases[r] for r in ep if r in selected] for ep in cfg['episodes']]
        by_layer = []
        for l in range(1, 27):
            part = [row['layers'][l] for row in subset]
            by_layer.append(dict(scope=label, layer=l, focus=l in focus, tail=l in tails,
                **{k: fmean(r[k] for r in part) for k in ('lru', 'demand', 'prefetch', 'excess')},
                excess_per_token=fmean(row['layers'][l]['excess']/row['steps'] for row in subset),
                positive=sum(p['excess'] > 0 for p in part), negative=sum(p['excess'] < 0 for p in part),
                equal=sum(p['excess'] == 0 for p in part)))
        order = sorted(by_layer, key=lambda r: (-r['excess_per_token'], r['layer']))
        for rank, row in enumerate(order, 1):
            row['position'] = rank
        layers.extend(by_layer)
        group_count = 0
        m = {r['layer']: r['excess_per_token'] for r in by_layer}
        for g in groups:
            if len(g) > 1:
                group_count += m[g[-1]] > fmean(m[l] for l in g[:-1])
        summary = dict(requests=len(subset), steps=sum(r['steps'] for r in subset),
            top5=[r['layer'] for r in order[:5]],
            focus_in_top5=len({r['layer'] for r in order[:5]}.intersection(focus)),
            tail_larger_groups=group_count,
            averages={k: fmean(r[k] for r in subset) for k in ('lru','demand','prefetch','total','excess',
                'excess_per_token','lru_decode_ms_per_token','reuse_decode_ms_per_token',
                'lru_copy_elapsed_ms','reuse_copy_elapsed_ms')},
            intervals={key: paired_interval(blocks,key) for key in ('excess','focus_minus_others','tail_minus_body')})
        for loc, locations in (('all', range(2,27)), ('tail', tails),
                               ('body', [l for g in groups if len(g)>1 for l in g[:-1]])):
            for j in range(6):
                copied, used = [sum(row['layers'][l]['ranks'][j][i] for row in subset for l in locations)
                                for i in range(2)]
                ranks.append(dict(scope=label, group_position=loc, rank=j+1, copies=copied, selected=used,
                                  selected_pct=100*used/copied if copied else None))
        category_rows = defaultdict(list)
        for r in subset:
            category_rows[r['category']].append(r)
        for name, rs in category_rows.items():
            categories.append(dict(scope=label, category=name, requests=len(rs),
                **{k:fmean(r[k] for r in rs) for k in ('excess','excess_per_token','focus_minus_others','tail_minus_body')}))
        summaries[label] = summary

    out = root/'report'
    out.mkdir(exist_ok=True)
    write_csv(out/'by_layer.csv', layers)
    write_csv(out/'by_rank.csv', ranks)
    write_csv(out/'by_category.csv', categories)
    write_csv(out/'by_request.csv', [{k:v for k,v in row.items() if k != 'layers'} for row in cases.values()])
    atomic_json(out/'metrics.json', dict(samples=summaries, focus_layers=focus, tail_layers=sorted(tails),
                peak_gpu_sample_bytes=proof['peak_sample_bytes'], worker_seconds=proof['seconds']))
    da = summaries['all80']
    lines = ['# 八组 Top-6 的额外搬运在 WildChat 80 题上的验证', '',
             f"八类各 10 题，按类别轮转，两组各跑一遍，共 160 次请求。每组 {da['steps']} 个实际 decode 步。",
             '两组使用相同的 895 个分层专家槽，流内跨请求保留缓存，各方法从空映射开始。生成、原生路由和停止原因逐题核验。',
             '对照为按需 LRU，预测组采用提前准备细库与同 Token Gate 投影复用。', '',
             '| 范围 | 按需 LRU 复制/题 | 预测组按需／预取/题 | 预测组总复制/题 | 多搬/题 | 多搬的题数 |',
             '|---|---:|---:|---:|---:|---:|']
    for label, summary in summaries.items():
        a = summary['averages']
        lines.append(f"| {label} | {a['lru']:.1f} | {a['demand']:.1f}／{a['prefetch']:.1f} | {a['total']:.1f} | {a['excess']:+.1f} | {summary['intervals']['excess']['positive']}/{summary['requests']} |")
    lines += ['', '| 范围 | 额外搬运最多的五层 | 和原五层重合 | 组尾净增大于组内其他层的组数 |',
              '|---|---|---:|---:|']
    for label, summary in summaries.items():
        top = '、'.join(map(str,summary['top5']))
        lines.append(f"| {label} | {top} | {summary['focus_in_top5']}/5 | {summary['tail_larger_groups']}/7 |")
    lines += ['', '排除探索阶段 8 题的 72 题是主要复核。层排序按每请求先除以真实 decode 步数，再按请求等权。', '']
    other = summaries['outside_discovery72']
    for key, title in (('focus_minus_others','原五层相对其他预测层'),('tail_minus_body','组尾相对同组其他层')):
        ci = other['intervals'][key]
        lines.append(f"{title}每层每 Token 的额外复制差值为 {ci['mean']:+.3f}，95% 区间 [{ci['low']:+.3f}, {ci['high']:+.3f}]，正差值 {ci['positive']}/{other['requests']} 题。")
    lines += ['', '| 实际发起的预取排名 | 物理复制数 | 被当步真实 Gate 选中 | 比例 |', '|---:|---:|---:|---:|']
    for r in ranks:
        if r['scope']=='all80' and r['group_position']=='all':
            shown = f"{r['selected_pct']:.2f}%" if r['selected_pct'] is not None else '未测'
            lines.append(f"| {r['rank']} | {r['copies']} | {r['selected']} | {shown} |")
    lines += ['', '排名表按真正提交的物理复制计数。它观测当步是否被选中。复制完成时点、后续命中和驱逐后的重载需逐副本诊断。',
              '置信区间按连续八题的暖缓存顺序块重采样 2,000 次，描述这批固定请求流的波动。', '']
    path = out/'summary.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return {str(p.relative_to(root)): sha_file(p) for p in out.iterdir() if p.is_file()}
