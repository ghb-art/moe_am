"""Summarize only the complete, externally released and verified Q7 GPU streams."""
from collections import Counter
import csv
from pathlib import Path
from statistics import fmean, median
import shutil
import zlib

from . import q7_launch as ctl
from .common import atomic_json, read_json, now, sha_file
from .q7_policy import FIELDS, ROW

ROOT=ctl.ROOT
LABELS={'off':'validation80','A':'ReTrace w/o Admission','B':'ReTrace'}
COLUMNS=('index','id','category','decode_steps','stop_reason','input_to_last_ms','generate_to_last_ms',
         'ttft_ms','tpot_ms','decode_ms','prefill_ms','request_ms','drain_ms','prefill_demand_copies',
         'decode_demand_copies','decode_prefetch_copies','probability_evictions','coarse_matches',
         'fine_matches','native_sha256','prompt_routes_sha256','forecast_sha256')


def csv_file(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def pct(n,d):
    return 100*n/d if d else None


def ratios(counter):
    c={k:counter[k] for k in FIELDS}
    decisions=c['passed']+c['rejected']
    samples=decisions-c['no_sample']
    assert decisions+c['undecided']==c['valid'] and c['started']==c['passed']
    assert 0<=c['short']<=samples and 0<=c['invalid']<=c['started']
    c.update(decisions=decisions,with_window=samples,
             already_mapped=c['ingested']-c['valid'],late_or_not_ingested=c['predicted']-c['ingested'],
             pass_pct=pct(c['passed'],decisions),pass_with_window_pct=pct(c['passed']-c['no_sample'],samples),
             started_per_valid_pct=pct(c['started'],c['valid']),
             short_per_window_pct=pct(c['short'],samples),short_per_decision_pct=pct(c['short'],decisions),
             conditional_hit_pct=pct(c['hits'],c['valid']),invalid_pct=pct(c['invalid'],c['started']))
    return c


def collect(arm,result):
    rows,_,proof=result
    base=Path(proof['attempt'])
    totals=Counter()
    layers=[Counter() for i in range(26)]
    ranks=[Counter() for i in range(6)]
    detail=[[Counter() for j in range(6)] for i in range(26)]
    req=[]
    extras=[Counter() for i in range(6)]
    for x in rows:
        sub=Counter()
        for d in x['q7']['by_layer_rank']:
            i,j=d['layer']-1,d['rank']-1
            c={k:d[k] for k in FIELDS}
            for acc in (sub,totals,layers[i],ranks[j],detail[i][j]):
                acc.update(c)
        assert sub['started']==x['decode_prefetch_copies']
        req.append(dict(arm=arm,**{k:x[k] for k in COLUMNS},**ratios(sub)))
        events=zlib.decompress((base/'events'/f"{x['index']:04d}.z").read_bytes())
        for row in ROW.iter_unpack(events):
            missing,started,rejected=row[2:5]
            if missing<=0:
                continue
            for j,expert in enumerate(row[5:11]):
                bit=1<<j
                if not missing&bit:
                    continue
                hit=int(expert in row[11:17])
                if rejected&bit:
                    extras[j]['rejected_hits']+=hit
                if row[17+j]>=0 and row[17+j]<200000:
                    extras[j]['short_hits']+=hit
                if not (started|rejected)&bit:
                    extras[j]['undecided_hits']+=hit
    r=ratios(totals)
    summaries=[]
    for j,sub in enumerate(ranks):
        extra={k:extras[j][k] for k in ('rejected_hits','short_hits','undecided_hits')}
        assert sub['hits']==sub['started']-sub['invalid']+extra['rejected_hits']+extra['undecided_hits']
        if arm == 'B' and not 0 <= extra['rejected_hits']-extra['short_hits'] <= sub['rejected']-sub['short']:
            raise ValueError('Rejected candidates inconsistent with short-window decisions')
        extra.update(short_hit_pct=pct(extra['short_hits'],sub['short']),
                     short_per_rejection_pct=pct(sub['short'],sub['rejected']) if arm=='B' else None,
                     rejected_with_sufficient_window=sub['rejected']-sub['short'] if arm=='B' else 0)
        summaries.append(dict(arm=arm,rank=j+1,**ratios(sub),**extra))
    by_layer=[dict(arm=arm,layer=i+1,**ratios(sub)) for i,sub in enumerate(layers)]
    by_both=[dict(arm=arm,layer=i+1,rank=j+1,**ratios(sub)) for i,values in enumerate(detail) for j,sub in enumerate(values)]
    def avg(key):
        return fmean(x[key] for x in rows if x[key] is not None)
    steps=sum(x['decode_steps'] for x in rows)
    row=dict(arm=arm,method=LABELS[arm],requests=len(rows),decode_steps=steps,
             mean_request_s=avg('input_to_last_ms')/1000,decode_ms_per_token=avg('tpot_ms'),
             prefetch_per_request=avg('decode_prefetch_copies'),invalid_per_request=r['invalid']/len(rows),
             valid_prefetch_per_request=(r['started']-r['invalid'])/len(rows),
             demand_per_request=avg('decode_demand_copies'),prompt_copies_per_request=avg('prefill_demand_copies'),
             total_decode_copies_per_request=avg('decode_demand_copies')+avg('decode_prefetch_copies'),
             mean_generate_to_last_ms=avg('generate_to_last_ms'),mean_ttft_ms=avg('ttft_ms'),
             mean_decode_forward_ms_per_token=fmean(x['decode_ms']/x['decode_steps'] for x in rows if x['decode_steps']),
             mean_generate_sync_ms=avg('request_ms'),mean_tail_ms=avg('drain_ms'),
             token_weighted_tpot_ms=sum(x['token_span_ns'] for x in rows)/steps/1e6,
             peak_sample_bytes=proof['peak_sample_bytes'],max_candidates=steps*156,**r)
    return row,summaries,by_layer,by_both,req


def display(p):
    return f'{p:.2f}%' if p is not None else '无样本'


def reduce_pct(a,b):
    return 100*(a-b)/a


def pair_data(a,b):
    return [dict(index=x['index'],id=x['id'],category=x['category'],steps=x['decode_steps'],
                 A_ms=x['input_to_last_ms'],B_ms=y['input_to_last_ms'],
                 saved_ms=x['input_to_last_ms']-y['input_to_last_ms'],
                 A_input_setup_ms=x['input_to_last_ms']-x['generate_to_last_ms'],
                 B_input_setup_ms=y['input_to_last_ms']-y['generate_to_last_ms'],
                 A_ttft_ms=x['ttft_ms'],B_ttft_ms=y['ttft_ms'],
                 A_token_span_ms=x['generate_to_last_ms']-x['ttft_ms'],
                 B_token_span_ms=y['generate_to_last_ms']-y['ttft_ms'],
                 A_tpot_ms=x['tpot_ms'],B_tpot_ms=y['tpot_ms'],
                 A_prefetch=x['started'],B_prefetch=y['started'],A_invalid=x['invalid'],B_invalid=y['invalid'],
                 A_demand=x['decode_demand_copies'],B_demand=y['decode_demand_copies'])
            for x,y in zip(a,b,strict=True)]


def provenance(results):
    """Keep the actual, released worker receipts separate from any discarded attempts."""
    streams = {}
    for phase, arm in ctl.PHASES:
        accepted = Path(results[arm][2]['attempt'])
        other = {d.name:len(list((d/'requests').glob('*.json')))
                 for d in sorted(accepted.parent.iterdir()) if d.is_dir() and d != accepted}
        owner = read_json(ROOT / 'owners' / f'prefill-{phase}-{arm}.json')
        guard = Path(owner['attempt'])
        for name in ('terminal', 'release'):
            if sha_file(guard / f'{name}.json') != owner[name + '_sha256']:
                raise ValueError(f'Guard evidence differs for {arm}')
        runs = {}
        for path in sorted(guard.parent.glob(f'ecf-prefill-{phase}-{arm.lower()}_*')):
            if not (path/'complete.json').exists():
                continue
            runs[path.name] = dict(selected=path == guard, final=read_json(path/'complete.json'),
                                  terminal=read_json(path/'terminal.json') if (path/'terminal.json').exists() else None,
                                  release=read_json(path/'release.json') if (path/'release.json').exists() else None)
        streams[arm] = dict(accepted=accepted.name, discarded_request_counts=other, guarded_runs=runs)
        streams[arm]['user_paused'] = [k for k in other if (accepted.parent/k/'user_pause.json').is_file()]
    return streams


def paired_copies(results, a, b):
    """Join actual submissions by request, step, layer and expert using the verified equal ranks."""
    roots = [Path(results[arm][2]['attempt'])/'events' for arm in ('A','B')]
    totals = [Counter() for _ in range(6)]
    for i in range(80):
        streams = [ROW.iter_unpack(zlib.decompress((root/f'{i:04d}.z').read_bytes())) for root in roots]
        for x,y in zip(*streams,strict=True):
            if x[5:17] != y[5:17]:
                raise ValueError('Prediction or native routing changed across the paired traces')
            for r in range(6):
                bit = 1 << r
                left, right = bool(x[3]&bit), bool(y[3]&bit)
                if not (left or right):
                    continue
                c = totals[r]
                hit = x[5+r] in x[11:17]
                where = 'both' if left and right else ('only_A' if left else 'only_B')
                c[where] += 1
                c[where+'_selected'] += hit
                if left and not right:
                    if y[4]&bit:
                        reason = 'short' if y[17+r] < 200000 else 'score'
                    elif y[2] < 0:
                        reason = 'not_ingested'
                    elif not y[2]&bit:
                        reason = 'already_mapped'
                    else:
                        reason = 'no_decision'
                    c['only_A_B_'+reason] += 1
                    c['only_A_B_'+reason+'_selected'] += hit
    counts = ['both','only_A','only_B'] + ['only_A_B_'+x for x in
              ('short','score','not_ingested','already_mapped','no_decision')]
    fields = [k+suffix for k in counts for suffix in ('','_selected')]
    total = sum(totals,Counter())
    for point in (a,b):
        key = 'only_'+point['arm']
        if (point['started'] != total['both']+total[key] or
            point['started']-point['invalid'] != total['both_selected']+total[key+'_selected']):
            raise ValueError('Paired submissions do not reconcile with physical copies')
    if total['only_A'] != sum(total[k] for k in counts[3:]):
        raise ValueError('Incomplete B disposition for unmatched A copies')
    return [dict(rank=i+1,**{k:t[k] for k in fields}) for i,t in enumerate(totals)], total


def delivery_checks(results):
    """Use the release-bound event files, with no probes on the inference path."""
    checks = []
    for arm in ('A','B'):
        rows,_,proof = results[arm]
        base=Path(proof['attempt'])/'events'
        for r in rows:
            raw=zlib.decompress((base/f"{r['index']:04d}.z").read_bytes())
            count=missing=after_ids=no_offer=0
            longest=consecutive=max_delay=0
            for record in ROW.iter_unpack(raw):
                ready,ids,mask=record[:3]
                count+=1
                no_offer+=mask==-2
                missing+=mask==-1
                after_ids+=ready>ids
                consecutive=consecutive+1 if mask==-1 else 0
                longest=max(longest,consecutive)
                max_delay=max(max_delay,ready-ids)
            checks.append(dict(arm=arm,index=r['index'],id=r['id'],layer_steps=count,
                               no_forecast=no_offer,not_ingested=missing,
                               delivery_after_real_ids=after_ids,
                               longest_consecutive_not_ingested=longest,
                               max_lag_after_real_ids_ms=max_delay/1e6,
                               drain_ms=r['drain_ms'],request_to_last_ms=r['input_to_last_ms']))
    return checks



def narrative(summary,priors,rr,ll,pairs,verified):
    a,b=summary
    ra,rb=rr['A'],rr['B']
    change=reduce_pct(a['mean_request_s'],b['mean_request_s'])
    saved=(a['mean_request_s']-b['mean_request_s'])*1000
    faster=sum(t['saved_ms']>0 for t in pairs)
    move='缩短' if change>0 else ('增加' if change<0 else '变化')
    lines=['# 问题 7　全层动态预取准入的校准与消融','']
    add=lines.append
    add('## 独立 80 题实测')
    add('')
    add(f"开启准入后，平均完整请求时延从 {a['mean_request_s']:.5f} 秒变为 {b['mean_request_s']:.5f} 秒，"
        f"按 (A−B)/A 计算降幅为 **{change:+.3f}%**。每题平均{move} {abs(saved):.3f} ms。"
        f"在 {faster}/80 道题上 B 更快，逐题 A−B 的中位数为 {median(x['saved_ms'] for x in pairs):+.3f} ms。")
    add('')
    add('| 配置 | 平均请求时延 s/题 ↓ | Decode ms/Token ↓ | 实际预取/题 | 无效预取/题 | 按需复制/题 | 请求时延降幅 |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for x in summary:
        reduction='参照' if x['arm']=='A' else f'{change:+.3f}%'
        add(f"| {x['arm']}　{x['method']} | {x['mean_request_s']:.5f} | {x['decode_ms_per_token']:.3f} | "
            f"{x['prefetch_per_request']:.2f} | {x['invalid_per_request']:.2f} | {x['demand_per_request']:.2f} | {reduction} |")
    add('')
    add(f"实际预取中，同一步、同层真实选中的预取由 {a['valid_prefetch_per_request']:.2f} 变为 {b['valid_prefetch_per_request']:.2f} 笔/题，"
        f"无效预取比例由 {display(a['invalid_pct'])} 变为 {display(b['invalid_pct'])}。"
        f"Decode 按需与预取合计由 {a['total_decode_copies_per_request']:.2f} 变为 {b['total_decode_copies_per_request']:.2f} 笔/题。"
        "真实选中只表示对应需求存在，无法据此确定复制是否在 Gate 前完成或究竟节省多少等待。")
    add('')
    add('实验沿用正式 TokenClock。主时延起于处理请求输入前，止于 CPU 取得最后一个生成 Token，包含输入准备、Prefill 和 Decode。'
        'Decode 使用 CPU 首末 Token 间隔除以实际解码步数，再在有解码步的请求间等权平均。'
        '不计模型初始化、预热、末 Token 之后的排空、计数器刷新、写盘或校验。')
    add('')
    add(f"从正式 generate 入口到 CPU 取得末 Token 的时间，A 为 {a['mean_generate_to_last_ms']:.3f} ms，B 为 {b['mean_generate_to_last_ms']:.3f} ms。"
        f"对应 TTFT 为 {a['mean_ttft_ms']:.3f} 和 {b['mean_ttft_ms']:.3f} ms。"
        f"若仅按正式引擎记录的 Decode 前向时间除以解码步数，两组分别为 {a['mean_decode_forward_ms_per_token']:.3f} 和 {b['mean_decode_forward_ms_per_token']:.3f} ms/Token。"
        '逐题的同步返回时间、尾排空等附加口径见 requests.csv。正式轮未启用权重等待探针，无可直接报告的关键路径等待时长。')
    add('')
    parts = [fmean(t['A_'+k]-t['B_'+k] for t in pairs) for k in ('input_setup_ms','ttft_ms','token_span_ms')]
    if abs(sum(parts)-saved) > 1e-6:
        raise ValueError('The paired endpoints do not add up')
    add(f"按 A−B 对账，每题输入准备差 {parts[0]:+.3f} ms，生成入口至首 Token 差 {parts[1]:+.3f} ms，"
        f"首 Token 至末 Token 差 {parts[2]:+.3f} ms。三段相加等于完整请求时延差。"
        "这些时间差包含运行波动，无法逐项归因给准入判断或复制等待。")
    add('')
    add('## 六个排名的先验与判定')
    add('')
    add('validation80 关闭额外准入并保留常规预取，仅跑一遍，六个原始排名同时采样。H 为被真实 Gate 选中的缺失候选数，N 为接收预测时的全部缺失候选数，p₀ 为 H/N。')
    off=verified['calibration']['totals']
    add(f"本次校准共有 {off['valid']:,} 笔有效缺失，其中 {off['hits']:,} 笔后来入选，实际预取 {off['started']:,} 笔。全部 {off['valid']-off['started']:,} 笔未提交观测也参与估计。")
    add('')
    add('| 原始排名 | H | N | p₀ | A 放行率 | B 放行率 | A 实际预取 | B 实际预取 | B 窗口不足 0.20 ms / 有窗口判定 |')
    add('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for p,x,y in zip(priors,ra,rb,strict=True):
        add(f"| {p['rank']} | {p['H']:,} | {p['N']:,} | {p['p0']:.6f} | {display(x['pass_pct'])} | {display(y['pass_pct'])} | "
            f"{x['started']:,} | {y['started']:,} | {y['short']:,} / {y['with_window']:,}（{display(y['short_per_window_pct'])}） |")
    add('')
    add('对比中每个完整预测形成 6 个候选，全部 26 层每步最多 156 个。初次接收时，已驻留或在途的候选均不记入缺失样本。'
        '同一请求、步、层、专家只记录一次。放行率以最终获得判定的缺失候选为分母，包含无窗口放行。'
        '调度器先处理真实需求、检查在途复制和截止位置，只有走到提交检查的候选才有终局判定。'
        '资源忙的重试不重复统计，已过期或未等到机会的候选单列。')
    add('')
    add('| 阶段 | 预测候选 | 有效缺失 N | 未获最终判定 | 无窗口放行 | 实际提交 | 拒绝 | 有窗口判定 | 窗口不足 0.20 ms |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name,rows in rr.items():
        t=ratios(Counter({k:sum(r[k] for r in rows) for k in FIELDS}))
        add(f"| {name} | {t['predicted']:,} | {t['valid']:,} | {t['undecided']:,} | {t['no_sample']:,} | "
            f"{t['started']:,} | {t['rejected']:,} | {t['with_window']:,} | {t['short']:,}（{display(t['short_per_window_pct'])}） |")
    add('')
    short=sum(x['short'] for x in rb[:3])
    judged=sum(x['with_window'] for x in rb[:3])
    add(f"B 中有 {b['short']:,} 个候选因剩余窗口小于 0.20 ms，即使概率等于 1 也不能通过，"
        f"占有窗口判定的 {display(b['short_per_window_pct'])}，占含冷启动的全部终局判定的 {display(b['short_per_decision_pct'])}。"
        f"排名前 3 位中为 {short:,}/{judged:,}（{display(pct(short,judged))}），"
        f"其中 {sum(x['short_hits'] for x in rb[:3]):,} 个被真实 Gate 选中。"
        f"另有 {b['rejected']-b['short']:,} 个候选剩余时间不少于 0.20 ms，但概率与可隐藏时间的乘积仍低于阈值。")
    add('')
    add(f"按拒绝次数统计，短窗口占 {display(pct(b['short'],b['rejected']))}。"
        f"短窗口候选中有 {sum(x['short_hits'] for x in rb):,} 个随后被真实 Gate 选中。"
        "这里的窗口是基于过去三个位置估算的剩余时间，允许为零。"
        "候选被拒后，通道可能继续检查下一名，因此 A 和 B 获得判定的候选数可以不同。"
        "本次仅有开关对照，不能把两组的差异单独归因于先验、平滑或窗口估计。")
    add('')
    add(f"全部拒绝中，{sum(x['rejected_hits'] for x in rb):,} 个专家随后被真实 Gate 选中。"
        f"这些记录包括第 1 名的 {rb[0]['rejected_hits']:,} 个。"
        "两组的缓存状态会随策略演化，不能把这些命中直接换算为相较 A 新增的按需加载。"
        "按全部有效缺失计，短窗口拒绝的可观测占比为 "
        f"{display(pct(b['short'],b['valid']))}。未取得提交机会的候选没有提交时刻，无法判断其当时的剩余时间。")
    add('')
    for k in ('off','A','B'):
        absent=[str(x['layer']) for x in ll[k] if not x['with_window']]
        if absent:
            for s in absent:
                x=ll[k][int(s)-1]
                why=('未接收到有效预测' if not x['ingested'] else '接收时均已映射' if not x['valid'] else
                     '没有进入提交判定的候选' if not x['decisions'] else '提交判定均未取得有效历史窗口')
                add(f'{k} 的第 {s} 层没有可计分的时间样本，原因为{why}。')
        else:
            add(f"{k} 的 26 层均有可判断样本，按层、按原始排名的计数见 layer_rank.csv。")
        add('')
    return lines



def report():
    from .q7_verify import verify
    if (ROOT/'complete.json').is_file():
        ctl.sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
        return
    results={arm:ctl.accepted(phase,arm) for phase,arm in ctl.PHASES}
    if not all(results.values()):
        raise ValueError('Waiting for three complete released attempts')
    verified=verify(ROOT)
    if not verified['passed']:
        raise ValueError('Independent verification failed')
    out=ROOT/'report'
    out.mkdir(exist_ok=True)
    atomic_json(out/'verification.json',verified)
    audit=provenance(results)
    atomic_json(out/'attempts.json',audit)
    priors=read_json(ROOT/'prior.json')['ranks']
    csv_file(out/'priors.csv',priors)
    summaries,rr,ll,lr,requests={}, {}, {}, {}, {}
    for arm,res in results.items():
        summaries[arm],rr[arm],ll[arm],lr[arm],requests[arm]=collect(arm,res)
    pairs=pair_data(requests['A'],requests['B'])
    a,b=summaries['A'],summaries['B']
    change=reduce_pct(a['mean_request_s'],b['mean_request_s'])
    a['latency_reduction_pct']=0.
    b['latency_reduction_pct']=change
    csv_file(out/'summary.csv',[a,b])
    csv_file(out/'paired_requests.csv',pairs)
    counterparts,t=paired_copies(results,a,b)
    csv_file(out/'paired_copies.csv',counterparts)
    deliveries=delivery_checks(results)
    csv_file(out/'delivery_checks.csv',deliveries)
    for name,tab in [('rank',rr), ('layer',ll), ('layer_rank',lr), ('requests',requests)]:
        csv_file(out/(name+'.csv'),[r for rows in tab.values() for r in rows])
    lines=narrative([a,b],priors,rr,ll,pairs,verified)
    add=lines.append
    add('## 同一专家的实际搬运对照')
    add('')
    add(f"按请求、解码步、物理层和专家 ID 配对，两组都提前搬运 {t['both']:,} 笔。"
        f"只有 A 搬运 {t['only_A']:,} 笔，其中 {t['only_A_selected']:,} 笔随后被真实选中。"
        f"只有 B 搬运 {t['only_B']:,} 笔，其中 {t['only_B_selected']:,} 笔随后被真实选中。")
    add('')
    add(f"仅 A 搬运的记录中，B 因短窗口拒绝 {t['only_A_B_short']:,} 笔，"
        f"其中 {t['only_A_B_short_selected']:,} 笔被真实选中。另有 {t['only_A_B_score']:,} 笔因其余得分判定被拒，"
        f"{t['only_A_B_already_mapped']:,} 笔已驻留或在途，{t['only_A_B_not_ingested']:,} 笔未及时接收，"
        f"{t['only_A_B_no_decision']:,} 笔缺失但未取得最终判定。"
        "这些差异描述两轮实际调度，未固定每次提交机会或每一步缓存状态。分排名见 paired_copies.csv。")
    add('')
    add('## 预测交付与计时核查')
    add('')
    for k in ('A','B'):
        d=[r for r in deliveries if r['arm']==k]
        first=d[0]
        add(f"{k} 组有 {sum(r['not_ingested'] for r in d):,} 个层步的预测未能在有效期内被接收，"
            f"其中第 1 题占 {first['not_ingested']:,} 个，其余 79 题共 {sum(r['not_ingested'] for r in d[1:]):,} 个。"
            f"第 1 题有 {first['delivery_after_real_ids']:,} 个层步的预测交付晚于 CPU 收到真实 ID，"
            f"最长连续未接收 {first['longest_consecutive_not_ingested']:,} 个层步。"
            f"末 Token 返回后的排空为 {first['drain_ms']:.3f} ms。")
        add('')
    add(f"两组使用相同的计时端点，主结果完整保留第 1 题。该题对 80 题均值差 A−B 的贡献为 "
        f"{pairs[0]['saved_ms']/len(pairs):+.3f} ms/题，其余 79 题合计贡献 {sum(p['saved_ms'] for p in pairs[1:])/len(pairs):+.3f} ms/题。"
        "未及时接收的预测不产生缺失观测或拒绝记录。事件时间戳只能证实交付延迟，无法确定预测线程在此期间的具体耗时原因。"
        "逐请求检查见 delivery_checks.csv。")
    add('')
    iso=read_json(ROOT/'inputs/isolation.json')
    add('## 数据、配置及一致性')
    add('')
    add(f"开发集按 validation80 的原始顺序执行。它与 repeat80、历史 WildChat 1,600 题、800 题建库集在请求 ID、来源组、轮次标识、规范化文本和近重复检查中均无交集。"
        f"既往冻结的 80 题流参与过方法比较，本次在查看结果前按种子 17 从未使用的本地 WildChat 候选中抽取评测集。"
        f"已排除 {iso['unique_historical_ids']:,} 条历史使用请求及有记录的拒绝样本。与合计 {iso['evaluation80_vs_all_excluded']['excluded_unique_groups']:,} 个排除组核对，未发现来源重合或近重复。评测集八类各 10 题，类别轮转，"
        "开发集的输出只用于冻结排名先验。请求、核验依据与复核意见见 inputs 目录。")
    add('')
    add('使用单卡 NVIDIA L20、DeepSeek-V2-Lite Base（604d5664dddd88a0433dbae533b7fe9472482de0），BF16，batch 1，'
        '原始英文输入不加模板，最多 512 个输入 Token，不截断。贪心生成最多 65 个新 Token，遇到 EOS 停止。'
        '13 GB 显存采样预算，428 个专家槽，物理层 1–12 每层 17 槽、13–26 每层 16 槽。'
        '以相对 Gate 得分在离线 384 条与在线 LRU64 条轨迹中检索组内共享的 Top-1，修正系数为 1。'
        '固定组为 1–3、4–6、7–9、10–12、13–15、16–18、19–22、23–26，分别在前一物理层触发。')
    add('')
    add('两组均使用 B 预填充，按真实需求保护、驻留优先、滚动提交上限 3。Decode 保持概率除以剩余层数的调度优先级，'
        '预取换出保留完整预测 Top-6，按需加载保护真实选择并执行分层 LRU。Gate 启动时停止提交该层新预取。'
        '已启动的复制允许结束，真实缺失优先并复用在途副本。一次实际搬运只计一次成功提交，未入选相应请求、步、物理层真实 Top-6 即记为本次无效。')
    add('')
    add('三条流分别初始化，使用流内第 1、41 题各最多 8 步预热，清空专家缓存、重建在线库和统计，再按清单连续测量。'
        '各自保留跨请求专家驻留与在线历史，仅使用已经结束的请求更新概率。校准阶段不向评测传递任何运行状态。')
    add('')
    for arm,info in audit.items():
        discarded=info['discarded_request_counts']
        if discarded:
            add(f"{LABELS[arm]} 另有 {len(discarded)} 次未纳入统计的启动尝试，共写出 {sum(discarded.values())} 条未采用的正式记录。"
                "仅使用同一次启动中连续完成的 80 题，未拼接不同尝试的计时。平台释放记录见 attempts.json。")
            add('')
        for nonce in info['user_paused']:
            add(f"{arm} 组此前在第 {discarded[nonce]} 题后人工暂停。恢复时重新预热并重置状态，从第 1 题开始测量。"
                "暂停前的记录仅归档备查。两组先后执行，时间间隔和运行环境波动可能影响这次比较。")
            add('')
    add(f"两组的输入、生成序列、长度、停止原因、Prefill 和 Decode 真实路由及预测排名逐请求核对一致。"
        f"两组各经历 {a['decode_steps']:,} 个 Decode 步。"
        f"实测显存采样峰值为 A {a['peak_sample_bytes']/1e9:.3f} GB，B {b['peak_sample_bytes']/1e9:.3f} GB，"
        "采样结果不等同于任意时刻的瞬时上界。各请求的事件文件与物理预取计数逐笔核对，详细校验见 verification.json。")
    add('')
    add('## 可用于第四章的机制描述')
    add('')
    add('ReTrace 对各目标层的完整预测 Top-6 进行逐候选动态准入。调度器首次接收仍然有效的预测时，仅对尚未驻留且未在途的专家记一次观测，并保留其原始排名。真实路由返回后，按同一请求、解码步、目标层和专家对观测标注命中情况，包括未提交的候选。根据独立开发集估计各排名的冷启动先验 $p_0(r)=H_r/N_r$。请求结束时批量更新累计计数，依次计算层级概率 $P_{\\ell,r}=(H_{\\ell,r}+32p_0(r))/(N_{\\ell,r}+32)$ 和专家级概率 $P_{\\ell,e,r}=(H_{\\ell,e,r}+16P_{\\ell,r})/(N_{\\ell,e,r}+16)$。')
    add('')
    add('系统取当前请求前 3 个相邻解码步内该层预测交付至 CPU 取得真实专家编号的有效时间差中位数，扣除本次预测交付后的已用时间，并将负值置零，得到剩余窗口 $R_\\ell$。无有效样本时跳过收益门槛。有样本时，若 $P_{\\ell,e,r}\\min(R_\\ell,0.70\\,\\mathrm{ms})\\ge 0.20\\,\\mathrm{ms}$，则继续尝试分配受保护的缓存槽并提交预取。该分数衡量预计可隐藏的搬运时间，未对实际关键路径等待进行直接测量。准入不改变预测集合、缓存保护范围、真实路由和按需加载。')
    add('')
    add('## 可用于第五章的实验描述')
    add('')
    add(f"在单卡 L20 和 13 GB 显存预算下，以 DeepSeek-V2-Lite 为测试模型，先利用独立的 80 条开发请求一次性校准六个排名的先验，再在另一组 80 条 WildChat 请求上关闭和开启动态准入。两组使用相同的分组预测、预填充、候选范围与专家缓存。开启准入后，平均完整请求时延由 {a['mean_request_s']:.5f} s 变为 {b['mean_request_s']:.5f} s，{('下降' if change>0 else '上升')}{abs(change):.3f}%。平均每请求实际预取由 {a['prefetch_per_request']:.2f} 次变为 {b['prefetch_per_request']:.2f} 次，无效预取由 {a['invalid_per_request']:.2f} 次变为 {b['invalid_per_request']:.2f} 次。两组生成结果与原生路由一致。每组仅运行相同请求流一轮，结果仅描述本机、该顺序及缓存状态下的观测。")
    add('')
    add('## 复核与复现')
    add('')
    add('实际后台运行命令保存在 REPRODUCE.txt。代码存放在 code 下，原始配置分别位于 calibration/off、eval/A、eval/B。'
        '版本以各配置的 queue_sources、reference_files 内容摘要和 native.json 中的编译产物 SHA-256 标识。'
        '逐请求 JSON 包含真实路由指纹、生成 ID 和分层分排名统计。events 目录中的 zlib 文件按解码步和物理层排列，格式见 q7_policy.ROW。'
        '保留原始计数便于检查百分比分母。无窗口放行和不足阈值的计数互斥。')
    add('')
    add('核验通过后，重复执行入口只检查已封存数据。重新测量应在独立空目录内运行，准备本地模型、原始轨迹、固定镜像及正式 B 版本依赖。')
    add('在交付目录执行 `python3 -B code/q7_verify.py .` 即可用标准库离线复核三条流。'
        '每个判定保存了提交锁内计算的剩余时间。复核会重建历史窗口、检查剩余时间上下界和判定，未另采集入锁时间戳。')
    add('')
    add('\x60\x60\x60bash\npython3 -B -m unittest discover -s tests -p test_q7_policy.py -v\npython3 -B -m moe_am.q7_launch launch\npython3 -B -m moe_am.q7_launch status\n\x60\x60\x60')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    code=ROOT/'code'
    for path in (Path(__file__), Path(__file__).with_name('q7_verify.py'), Path(__file__).parents[1]/'tests/test_q7_policy.py'):
        shutil.copyfile(path,code/path.name)
    files={str(p.relative_to(ROOT)):sha_file(p) for p in sorted(ROOT.rglob('*'))
           if p.is_file() and p.name not in {'complete.json','status.json'}}
    atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),files=files,prior=priors,
                results=[a,b],requests=240,independent_evaluation=True,storage=ctl.budget()))
    ctl.progress('complete',calibration=80,comparison=160,latency_reduction_pct=change)

