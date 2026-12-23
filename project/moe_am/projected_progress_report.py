"""Matched decode progress for demand LRU and the two projected-residual policies."""
import csv
import random
from operator import itemgetter
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

from .cache_followup_live import require, write_csv
from .common import atomic_json, read_json, sha_file
from .warm_block_layer_report import load, stages

NAMES = {'lru': '按需 LRU', 'new6544': '新版 6544', 'new6788': '新版 6788'}
PAIRS = (('new6544', 'lru'), ('new6788', 'lru'), ('new6788', 'new6544'))
GROUPS = [(i, min(i + 3, 26)) for i in range(2, 27, 4)]
CPU_PHASES = ('before_id_transfer', 'id_transfer_and_wait', 'id_to_list',
              'demand_key_preparation', 'demand_registration', 'dispatch_after_registration')
PHASES = {
    'attention': '层入口至 attention 输出', 'attention_to_gate': 'attention 输出至 Gate 入口',
    'gate': 'Gate 入口至输出', 'ids_handoff': 'Gate 输出至专家处理入口',
    'lease_prep': '登记后准备槽与复制', 'pre_routed': '准备结束至路由计算入口',
    'weight_dependency': '显式等专家权重', 'routed_remaining': '路由计算区间扣除显式等待',
    'post_routed': '路由计算结束至 FFN 输出', 'ffn_to_exit': 'FFN 输出至层退出',
    'dense_ffn': '第 0 层 dense FFN', 'outside_blocks': '层外及 Token 间',
}
REFERENCE = Path('/opt/moe/data/results/deepseek_wildchat_lru24g_paired_residual_6788_v1')


def historical():
    folder = REFERENCE / 'report'
    seal = read_json(REFERENCE / 'complete.json')
    require(seal['passed'] and sha_file(folder/'complete.json') == seal['report_sha256'],
            'Formal timing report identity changed')
    files = read_json(folder/'complete.json')['files']
    stored = {}
    for name in ('system.csv', 'paired.csv', 'by_request.csv', 'by_horizon.csv', 'by_rank.csv'):
        require(sha_file(folder/name) == files[name], f'Formal timing source changed: {name}')
        with (folder/name).open(newline='', encoding='utf8') as reader:
            stored[name] = list(csv.DictReader(reader))
    return stored


def request_summary(payload, item, method):
    """All additive metrics are averaged over this request's real decode steps first."""
    n = int(item['decode_steps'])
    require((payload['id'], payload['index'], payload['steps']) ==
            (item['id'], int(item['index']), n), 'Request identity mismatch')
    require(n == len(payload['tokens']) == len(payload['dispatch']) == len(payload['cpu_id_ns']),
            'Decode steps missing from trace')
    sums = defaultdict(Counter)
    total = Counter()
    for (begin, finish, layers), dispatch, host_times in zip(
            payload['tokens'], payload['dispatch'], payload['cpu_id_ns'], strict=True):
        require(len(layers) == len(dispatch) == 27 and len(host_times) == 26, 'Missing physical layer')
        views = []
        for layer, ((gpu, cpu, wait, demand, _), entry) in enumerate(zip(layers, dispatch, strict=True)):
            require(len(gpu) == len(cpu) == (10 if layer else 4) and gpu == sorted(gpu)
                    and begin[0] <= gpu[0] <= gpu[-1] <= finish[0], 'Broken model-stream boundary')
            pref, matched, offered, top6_hits, offered_hits, slack = entry
            require(0 <= matched <= pref and demand >= 0, 'Invalid transfer count')
            phases = stages(gpu, wait, layer)
            values = Counter({k+'_ms': v/1e6 for k, v in phases.items()})
            total.update(phases)
            values.update(demand=demand, prefetch=pref, matched_prefetch=matched,
                          total_copies=demand+pref, layer_ms=(gpu[-1]-gpu[0])/1e6)
            if layer:
                cpu_times = host_times[layer-1]
                require(len(cpu_times) == 6 and min(cpu_times) >= 0 and sum(cpu_times) == cpu[4]-cpu[3],
                        'CPU ID stages do not close')
                values.update({k+'_cpu_ms': v/1e6 for k,v in zip(CPU_PHASES, cpu_times, strict=True)})
            if offered is None:
                require(all(x is None for x in (top6_hits, offered_hits, slack)), 'Partial prediction data')
            else:
                require(method != 'lru' and layer >= 2 and 0 <= offered_hits <= min(offered, 6)
                        and 0 <= top6_hits <= 6 and slack is not None, 'Invalid prediction delivery record')
                values.update(deliveries=1, lead_sum_ms=slack/1e6, positive_lead=int(slack>0),
                              offered_hits=offered_hits, top6_hits=top6_hits, offered=offered)
            views.append(values)
            sums['layer', layer].update(values)
            sums['layer', layer].update(
                ffn_from_token_ms=(gpu[-2]-begin[0])/1e6,
                enter_to_ffn_ms=(gpu[-2]-gpu[0])/1e6)
        for i, (first,last) in enumerate(GROUPS, 1):
            entry = sums['group', i]
            for values in views[first:last+1]:
                entry.update(values)
            start, ffn = layers[first][0][0], layers[last][0][-2]
            entry.update(ffn_from_token_ms=(ffn-begin[0])/1e6, enter_to_ffn_ms=(ffn-start)/1e6)
    for field, column in [('demand','decode_demand_copies'), ('prefetch','decode_prefetch_copies')]:
        observed = sum(sums['layer', i][field] for i in range(27))
        require(observed == int(float(item[column])), f'Unreconciled {field} copies for {item["id"]}')
    if not n:
        return {}, {}
    tokens = payload['tokens']
    span = tokens[-1][1][0] - tokens[0][0][0]
    total['outside_blocks'] = span - sum(total.values())
    require(total['outside_blocks'] >= 0, 'Phase sums exceed model-stream duration')
    total['timeline_total'] = span
    return {key: {field:v/n for field,v in row.items()} for key,row in sums.items()}, {
        k: v/(n*1e6) for k,v in total.items()}


def same_no_demand(payloads):
    """Matched physical layer-steps where all arms needed no new demand copy or explicit wait."""
    samples = defaultdict(Counter)
    for group in zip(*(payloads[m]['tokens'] for m in NAMES), strict=True):
        for layer in range(1, 27):
            triples = [token[2][layer] for token in group]
            if any(row[2] or row[3] for row in triples):
                continue
            target = samples['resident_1' if layer == 1 else 'nonresident_2_26']
            target['events'] += 1
            for method, row in zip(NAMES, triples, strict=True):
                gpu = row[0]
                target[method] += (gpu[-2] - gpu[0]) / 1e6
    return samples


def by_request_mean(records):
    keys = set().union(*(r.keys() for r in records))
    return {k: fmean(r.get(k, 0.) for r in records) for k in sorted(keys)}


def request_draws(categories):
    """Precompute identical whole-request draws for every arm, layer, group and metric."""
    strata = defaultdict(list)
    for index, category in enumerate(categories):
        strata[category].append(index)
    require(len(strata) == 8, 'Stratified intervals require eight represented request categories')
    rng = random.Random(17)
    return [itemgetter(*(idx for pool in strata.values() for idx in rng.choices(pool, k=len(pool))))
            for _ in range(2000)]


def paired_range(differences, draws):
    sampled = sorted(fmean(draw(differences)) for draw in draws)
    def percentile(q):
        loc = (len(sampled)-1)*q
        i = int(loc)
        return sampled[i]+(loc-i)*(sampled[min(i+1,len(sampled)-1)]-sampled[i])
    return percentile(.025), percentile(.975)


def formal_horizons(stored):
    groups = {(r['method'],int(r['horizon'])):r for r in stored['by_horizon.csv']}
    lines=['', '在无逐层探针的正式对照中，按组内预测位置拆开 6788 减 6544 的实际复制。', '',
           '| 组内位置 | 名额变化 | 多预取的专家/题 | 多预取且同层步命中/题 | 多预取且同层步未命中/题 |',
           '|---:|---:|---:|---:|---:|']
    for position in range(1,5):
        a,b=(groups[m,position] for m in ('new6544','new6788'))
        copies,hits=(float(b[k])-float(a[k]) for k in
                     ('physical_prefetch_per_request','useful_prefetch_copies_per_request'))
        lines.append(f"| {position} | {a['top_k']} → {b['top_k']} | {copies:+.2f} | {hits:+.2f} | {copies-hits:+.2f} |")
    lines.append('')
    points=[]
    for r in stored['by_rank.csv']:
        if r['rank'] in ('7','8'):
            copies, hits=int(r['copies']), int(r['copies_matched'])
            points.append(f"第 {r['rank']} 名发起 {copies:,} 次复制，命中 {hits:,} 次（{hits/copies:.2%}）")
    lines.append('，'.join(points)+'。命中按同一 Token、同一物理层的真实 Top-6 计。')
    return lines


def number(value, precision=3):
    return '—' if value is None else f'{value:.{precision}f}'


def chart(path, layers, locals_):
    colors = {'lru':'#25374a', 'new6544':'#007c83', 'new6788':'#be522b'}
    width, height = 800, 610
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
           '<title>DeepSeek-V2-Lite 暖缓存 80 题，物理层进度</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="SimHei,Noto Sans CJK SC,sans-serif" fill="#25374a">']
    def text(x,y,value,size=12,align='start'):
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{align}">{escape(value)}</text>')
    text(60,27,'DeepSeek-V2-Lite · 同一 Token 内的模型流进度',19)
    for j, (m,label) in enumerate(NAMES.items()):
        x=85+211*j
        out.append(f'<path d="M{x} 50h26" stroke="{colors[m]}" stroke-width="3"/>')
        text(x+33,55,label,14)
    for row, (values, label) in enumerate(((layers,'Token 入口至本层 FFN 输出（ms）'),
                                          (locals_,'本层入口至本层 FFN 输出（ms）'))):
        top=101+258*row
        bottom=top+171
        maximum=max(max(values[m]) for m in NAMES)*1.06 or 1
        text(60,top-10,label,15)
        for step in range(5):
            y=bottom-step*171/4
            out.append(f'<path d="M78 {y:g}H770" stroke="#e4e7e9"/>')
            text(68,y+4,f'{maximum*step/4:.1f}',11,'end')
        for i in (0,2,6,10,14,18,22,26):
            x=78+i*692/26
            out.append(f'<path d="M{x:g} {top}V{bottom}" stroke="#e4e7e9" stroke-dasharray="3 4"/>')
            text(x,bottom+17,str(i),11,'middle')
        for m in NAMES:
            pts=' '.join(f'{78+i*692/26:.2f},{bottom-v*171/maximum:.2f}' for i,v in enumerate(values[m]))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[m]}" stroke-width="2.5"/>')
        text(429,bottom+38,'物理层',13,'middle')
    text(60,595,'各请求先按实际 decode 步平均，随后对请求等权；虚线标记各预测组的起始目标层。',12)
    out.extend(['</g>', '</svg>'])
    path.write_text('\n'.join(out),encoding='utf8')


def report(root, runs, cfg):
    root=Path(root)
    folder=root/'report'
    folder.mkdir(exist_ok=True, parents=True)
    stored=historical()
    baseline={m:[r for r in stored['by_request.csv'] if r['method']==m] for m in NAMES}
    require(set(runs)==set(NAMES) and all(len(runs[m][1])==80 for m in NAMES), 'Incomplete diagnostic arms')
    formal={r['method']:r for r in stored['system.csv']}
    per_request=[]
    summary=defaultdict(list)
    totals=defaultdict(list)
    trace_digests={}
    no_demand=defaultdict(list)
    n_steps=0
    for i in range(80):
        rid=runs['lru'][1][i]['id']
        n=int(runs['lru'][1][i]['decode_steps'])
        n_steps+=n
        current={}
        for method in NAMES:
            item=runs[method][1][i]
            reference=baseline[method][i]
            require(item['id']==reference['id']==rid and i==int(item['index'])==int(reference['index'])
                    and n==int(item['decode_steps'])==int(reference['decode_steps']),
                    'Methods must share the formal timing request order and generation lengths')
            relative=f'full/r0/{method}/timeline/{i:03d}.json.gz'
            file=root/relative
            trace_digests[relative]=sha_file(file)
            current[method]=load(file)
            values, phases=request_summary(current[method],item,method)
            for key, value in values.items():
                summary[method,*key].append(value)
            if n:
                totals[method].append(phases)
            per_request.append(dict(method=method,index=i,id=rid,category=item['category'],steps=n,
                                    model_stream_ms_token=phases.get('timeline_total'),
                                    explicit_wait_ms_token=phases.get('weight_dependency'),
                                    demand_copies=item['decode_demand_copies'],
                                    prefetch_copies=item['decode_prefetch_copies']))
        for key, values in same_no_demand(current).items():
            no_demand[key].append(values)
    require(n_steps>0, 'Missing all decode events')
    controls=[]
    for key in ('resident_1','nonresident_2_26'):
        samples=no_demand[key]
        avg={m:fmean(s[m]/s['events'] for s in samples) if samples else None for m in NAMES}
        controls.append(dict(scope=key,requests=len(samples),layer_steps=sum(s['events'] for s in samples),
                             **avg, **{m+'_minus_'+r:avg[m]-avg[r] if samples else None for m,r in PAIRS}))
    write_csv(folder/'matched_no_wait.csv', controls)
    write_csv(folder/'diagnostic_requests.csv',per_request)
    means={key:by_request_mean(arr) for key,arr in summary.items()}
    categories=[row['category'] for row in runs['lru'][1] if int(row['decode_steps']) > 0]
    draws=request_draws(categories)
    timing_intervals={}
    scopes={'layer':range(27), 'group':range(1,len(GROUPS)+1)}
    for scope, sequence in scopes.items():
        rows=[]
        pairs=[]
        fields=sorted(set().union(*(means[m,scope,i] for m in NAMES for i in sequence)))
        for i in sequence:
            lo,hi=(i,i) if scope=='layer' else GROUPS[i-1]
            meta={scope:i,'first_layer':lo,'last_layer':hi}
            for m in NAMES:
                d=means[m,scope,i]
                deliveries=d.get('deliveries',0)
                require(deliveries <= hi-lo+1+1e-9, 'Impossible average delivery count')
                rows.append(dict(**meta,method=m,
                    **{k:d.get(k) for k in fields},
                    positive_lead_fraction=d['positive_lead']/deliveries if deliveries else None,
                    mean_gate_lead_ms=d['lead_sum_ms']/deliveries if deliveries else None))
            for m, ref in PAIRS:
                left,right=means[m,scope,i],means[ref,scope,i]
                row=dict(**meta,candidate=m,reference=ref,
                         **{k:left[k]-right[k] if k in left and k in right else None for k in fields})
                for metric in ('enter_to_ffn_ms','ffn_from_token_ms'):
                    differences=[a[metric]-b[metric] for a,b in
                                 zip(summary[m,scope,i],summary[ref,scope,i],strict=True)]
                    require(len(differences)==len(categories), 'Missing paired request for clock interval')
                    low,high=paired_range(differences,draws)
                    row[metric+'_lower95'], row[metric+'_upper95']=low,high
                    timing_intervals[scope,i,m,ref,metric]=low,high
                pairs.append(row)
        write_csv(folder/f'by_{scope}.csv',rows)
        write_csv(folder/f'paired_{scope}.csv',pairs)
    avgs={m:by_request_mean(totals[m]) for m in NAMES}
    phases=[]
    for key,label in {**PHASES,'timeline_total':'模型流合计'}.items():
        vals={m:avgs[m].get(key,0.) for m in NAMES}
        phases.append(dict(phase=key,label=label,**vals,**{m+'_minus_'+r:vals[m]-vals[r] for m,r in PAIRS}))
    write_csv(folder/'phase_totals.csv',phases)
    lines=['# DeepSeek-V2-Lite 三种方法的逐层与逐组进度','',
           '正式时间沿用无逐层探针的 80 题三组对照。逐层诊断另跑同一暖缓存请求流，'
           f'各组实测 {n_steps:,} 个 decode Token。表中每题先平均其实际步数，再对题目等权。','',
           '| 方法 | 正式 decode ms/Token | 完整请求 s | 每题按需复制 | 每题预取复制 | 每题总复制 |',
           '|---|---:|---:|---:|---:|---:|']
    for m,label in NAMES.items():
        r=formal[m]
        lines.append(f"| {label} | {float(r['decode_ms_per_token']):.3f} | {float(r['request_ms'])/1000:.3f} | "
                     f"{float(r['decode_demand_copies']):.1f} | {float(r['decode_prefetch_copies']):.1f} | "
                     f"{float(r['decode_total_copies']):.1f} |")
    lines.extend(['','无探针的请求配对差值，正值表示耗时增加。区间按八类整题重采样 2,000 次，固定暖缓存顺序。','',
                  '| 方案减对照 | decode 差值 ms/Token | 95% 区间 |','|---|---:|---:|'])
    for row in stored['paired.csv']:
        if row['metric']=='decode_ms_per_token':
            lines.append(f"| {NAMES[row['candidate']]} 减 {NAMES[row['baseline']]} | "
                         f"{float(row['difference']):+.3f} | [{float(row['lower95']):+.3f}, {float(row['upper95']):+.3f}] |")
    lines.extend(formal_horizons(stored))
    lines.extend(['', '## 每组走到哪里用了多久','',
                  '每格按“组入口至组末 FFN / 同一 Token 入口至组末 FFN”列出毫秒数。第 0 层为 dense，第 1 层专家全驻留。'
                  '第 26 层独立成组，和前六组的层数不同。组内差反映本组耗时变化，累计差还包括之前各层和层间间隙。'
                  '两种差值均在八类内配对重采样整题（seed 17，2,000 次，95% 百分位区间）。'
                  '区间描述本机固定暖缓存顺序，未作多重比较校正；跨零的小差值保留为不确定。','',
                  '| 物理层 | 按需 LRU | 新版 6544 | 新版 6788 | 6788 减 6544 组内 ms [95% 区间] |',
                  '|---|---:|---:|---:|---:|'])
    for scope, i in [('layer',0),('layer',1)]+[('group',i) for i in scopes['group']]:
        lo,hi=(i,i) if scope=='layer' else GROUPS[i-1]
        d={m:means[m,scope,i] for m in NAMES}
        cells=' | '.join(f"{v['enter_to_ffn_ms']:.2f} / {v['ffn_from_token_ms']:.2f}" for v in d.values())
        label=str(lo) if lo==hi else f'{lo}–{hi}'
        low,high=timing_intervals[scope,i,'new6788','new6544','enter_to_ffn_ms']
        lines.append(f"| {label} | {cells} | {d['new6788']['enter_to_ffn_ms']-d['new6544']['enter_to_ffn_ms']:+.2f} "
                     f"[{low:+.2f}, {high:+.2f}] |")
    lines.extend(['','[各物理层与两种时间尺度](progress.svg) · [逐层数据](by_layer.csv) · [逐组数据](by_group.csv)','',
                  '## 模型流时间分解','',
                  '| 区间（ms/Token） | LRU | 6544 | 6788 | 6544 减 LRU | 6788 减 6544 |',
                  '|---|---:|---:|---:|---:|'])
    for p in phases:
        lines.append(f"| {p['label']} | {p['lru']:.2f} | {p['new6544']:.2f} | {p['new6788']:.2f} | "
                     f"{p['new6544_minus_lru']:+.2f} | {p['new6788_minus_new6544']:+.2f} |")
    lines.extend(['','## 三组都没有按需复制或显式等待时','',
                  '同题、同 Token、同物理层，三组均没有新发按需复制且显式权重等待为零。'
                  '每题对满足条件的层步求平均，再对有样本的题等权。后台仍可有传输或预测活动。','',
                  '| 物理层 | 题数 | 层步数 | LRU 层入口至 FFN ms | 6544 ms | 6788 ms | 6544 减 LRU ms | 6788 减 6544 ms |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in controls:
        cells=' | '.join(number(row[k]) for k in ('lru','new6544','new6788','new6544_minus_lru','new6788_minus_new6544'))
        lines.append(f"| {'1，全驻留' if row['scope']=='resident_1' else '2–26'} | {row['requests']} | {row['layer_steps']:,} | {cells} |")
    lines.extend(['','## 放宽远层名额的代价','',
                  '6788 相对 6544 的配对差值。复制按真实 H2D 提交计，同层步未命中指搬来的专家没有出现在该 Token、该层的真实 Top-6。', '',
                  '| 目标组 | 按需复制差/Token | 预取复制差/Token | 同层步未命中复制差/Token | 显式权重等待差 ms/Token |',
                  '|---|---:|---:|---:|---:|'])
    for i,(lo,hi) in enumerate(GROUPS,1):
        a,b=means['new6544','group',i],means['new6788','group',i]
        def delta(k):
            return b.get(k,0.)-a.get(k,0.)
        lines.append(f"| {lo}–{hi} | {delta('demand'):+.3f} | {delta('prefetch'):+.3f} | "
                     f"{delta('prefetch')-delta('matched_prefetch'):+.3f} | {delta('weight_dependency_ms'):+.3f} |")
    lines.extend(['','## 优先检查的区间',''])
    for m,r in (PAIRS[0], PAIRS[2]):
        key=m+'_minus_'+r
        largest=max(phases[:-1], key=lambda v:v[key])
        group=max(scopes['group'], key=lambda i:means[m,'group',i]['enter_to_ffn_ms']-means[r,'group',i]['enter_to_ffn_ms'])
        lo,hi=GROUPS[group-1]
        v=means[m,'group',group]['enter_to_ffn_ms']-means[r,'group',group]['enter_to_ffn_ms']
        low,high=timing_intervals['group',group,m,r,'enter_to_ffn_ms']
        certainty='，区间跨零，优先级仍不确定' if low<=0<=high else ''
        lines.append(f"- {NAMES[m]}相对{NAMES[r]}，模型流差值最大的区间为{largest['label']}（{largest[key]:+.2f} ms/Token）；"
                     f"组内点估计差值最大的目标组是第 {lo}–{hi} 层（{v:+.2f} ms，95% 区间 [{low:+.2f}, {high:+.2f}]{certainty}）。")
    def sum_group(m, k):
        return sum(means[m,'group',i].get(k,0.) for i in scopes['group'])
    for m in ('new6544','new6788'):
        pref=sum_group(m,'prefetch')
        matched=sum_group(m,'matched_prefetch')
        lines.append(f"- {NAMES[m]} 每 Token 实际预取 {pref:.2f} 个专家，其中 {matched:.2f} 个被同一层步原生 Gate 选中，"
                     f"{pref-matched:.2f} 个未被该层步选中。暖缓存允许后续 Token 再次使用这些副本。")
    lines.extend(['','候选扩至 6788 后，可先检查增加复制却没有相应减少显式等待的组，'
                  '在这些组单独收窄远端候选，再以无逐层探针的 decode 墙钟复核。对正差值最大的模型流区间，'
                  '可用单独的短程 kernel/CPU 时间线区分计算、发射间隙和线程协调。单看区间差值无法把整段归因给某个算子。','',
                  '原生 ID 的六段 CPU 时间保存在逐层、逐组表的 *_cpu_ms 字段，和模型流区间有重叠。'
                  'gate 提前量来自同一 CPU 单调时钟，以目标 Gate 入口减预测 ID 就绪。实际搬运完成率需要复制完成事件。','',
                  '[逐层配对](paired_layer.csv) · [逐组配对](paired_group.csv) · [区间差值](phase_totals.csv) · '
                  f'[无探针正式对照]({REFERENCE}/report/summary.md)',''])
    chart(folder/'progress.svg',
          {m:[means[m,'layer',i]['ffn_from_token_ms'] for i in range(27)] for m in NAMES},
          {m:[means[m,'layer',i]['enter_to_ffn_ms'] for i in range(27)] for m in NAMES})
    (folder/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    outputs=('summary.md','progress.svg','by_layer.csv','by_group.csv','paired_layer.csv','paired_group.csv',
             'phase_totals.csv','diagnostic_requests.csv','matched_no_wait.csv')
    proof=folder/'complete.json'
    atomic_json(proof,dict(passed=True, requests=80, steps_per_arm=n_steps, arms=list(NAMES),
                           bootstrap=dict(unit='request', strata='category',seed=17,draws=2000,
                                          percentiles=[.025,.975],multiple_testing_adjustment=None),
                           warm_formal_report_sha256=sha_file(REFERENCE/'report/complete.json'),
                           files={name:sha_file(folder/name) for name in outputs}, trace_files=trace_digests))
    return proof
