"""Postprocessing for the rank-six-only Q7 follow-up. No probes in the engine."""
from collections import Counter
from pathlib import Path
import shutil
from statistics import fmean, median
import zlib

from . import q7_rank6 as ctl, q7_report as q
from .common import atomic_json, read_json, now, sha_file
from .deepseek_grouped_13g import rebind
from .q7_r6_verify import verify

ROOT, ORIGINAL = ctl.ROOT, ctl.old.ROOT
LABELS = {'A':'关闭额外准入','B':'第 1–6 名动态准入','C':'仅第 6 名动态准入'}
collect = rebind(q.collect, LABELS=LABELS)
check, csv_file = ctl.check, q.csv_file


def breakdown(arm, data):
    s,rank,layer,cross,requests = collect(arm,data)
    for r in rank:
        enabled = arm=='B' or (arm=='C' and r['rank']==6)
        if not enabled:
            check(r['rejected']==0,'Rejected a bypassed rank')
        else:
            check(0<=r['rejected_hits']-r['short_hits']<=r['rejected']-r['short'],
                  'Invalid short-window totals')
        r.update(dynamic=int(enabled),short_rejections=r['short'] if enabled else 0,
                 short_per_rejection_pct=q.pct(r['short'],r['rejected']) if enabled else None,
                 rejected_with_sufficient_window=r['rejected']-r['short'] if enabled else 0)
    for c in cross:
        c['dynamic']=int(arm=='B' or (arm=='C' and c['rank']==6))
        c['short_rejections']=c['short']*c['dynamic']
    for c in layer:
        tail=cross[6*c['layer']-1]
        c.update(sixth_timed=tail['with_window'],sixth_started=tail['started'],
                 sixth_rejected=tail['rejected'],sixth_short_rejections=tail['short_rejections'])
    s.update(requests=80,short_rejections=sum(r['short_rejections'] for r in rank),
             rejected_hits=sum(r['rejected_hits'] for r in rank),rank6_rejected=rank[-1]['rejected'],
             rank6_rejected_hits=rank[-1]['rejected_hits'],rank6_started=rank[-1]['started'],
             rank6_invalid=rank[-1]['invalid'],not_ingested_layers=s['late_or_not_ingested']//6)
    return s,rank,layer,cross,requests


def pairs(baseline,control,target):
    pairs=[]
    for b,c in zip(control,target,strict=True):
        for k in ('id','index','category','decode_steps','stop_reason','native_sha256',
                  'forecast_sha256','prompt_routes_sha256'):
            check(b[k]==c[k],f'Unmatched {baseline} vs C, {k}')
        record=dict(baseline=baseline,index=b['index'],id=b['id'],category=b['category'],
                    steps=b['decode_steps'])
        for k in ('input_to_last_ms','generate_to_last_ms','ttft_ms','tpot_ms','drain_ms',
                  'started','invalid','decode_demand_copies','rejected','late_or_not_ingested'):
            record['ref_'+k]=b[k]
            record['C_'+k]=c[k]
            record['C_minus_ref_'+k]=c[k]-b[k]
        record['input_delta_ms']=record['C_minus_ref_input_to_last_ms']-record['C_minus_ref_generate_to_last_ms']
        record['decode_delta_ms']=record['C_minus_ref_generate_to_last_ms']-record['C_minus_ref_ttft_ms']
        pairs.append(record)
    return pairs


def changes(baseline, pairs, ref, c):
    delta=[row['C_minus_ref_input_to_last_ms'] for row in pairs]
    win=sum(x<0 for x in delta)
    return dict(baseline=baseline,target='C',wins=win,requests=len(delta),
                speedup_request_pct=q.reduce_pct(ref['mean_request_s'],c['mean_request_s']),
                speedup_tpot_pct=q.reduce_pct(ref['decode_ms_per_token'],c['decode_ms_per_token']),
                mean_delta_ms=fmean(delta),median_delta_ms=median(delta),
                mean_input_delta_ms=fmean(x['input_delta_ms'] for x in pairs),
                mean_ttft_delta_ms=fmean(x['C_minus_ref_ttft_ms'] for x in pairs),
                mean_decode_delta_ms=fmean(x['decode_delta_ms'] for x in pairs),
                first_request_contribution_ms=delta[0]/len(delta),
                rest_contribution_ms=sum(delta[1:])/len(delta),
                delta_tpot=c['decode_ms_per_token']-ref['decode_ms_per_token'],
                delta_started=c['prefetch_per_request']-ref['prefetch_per_request'],
                delta_invalid=c['invalid_per_request']-ref['invalid_per_request'],
                delta_correct=c['valid_prefetch_per_request']-ref['valid_prefetch_per_request'],
                delta_demand=c['demand_per_request']-ref['demand_per_request'],
                delta_all_copies=c['total_decode_copies_per_request']-ref['total_decode_copies_per_request'])


def physical(results, by_rank):
    # The equality check on the original ranks makes each bit a unique
    # (request, step, layer, expert) identity, including when the key was resident.
    folders={k:Path(data[2]['attempt'])/'events' for k,data in results.items()}
    joined={(k,r):Counter() for k in 'AB' for r in range(1,7)}
    for i in range(80):
        rows=[q.ROW.iter_unpack(zlib.decompress((folders[k]/f'{i:04d}.z').read_bytes())) for k in 'ABC']
        for a,b,c in zip(*rows,strict=True):
            check(a[5:17]==b[5:17]==c[5:17],'Changed ranked forecast or true expert')
            for baseline,other in (('A',a),('B',b)):
                for r in range(1,7):
                    bit=1<<(r-1)
                    hit=c[4+r] in c[11:17]
                    if not (other[3]|c[3]|c[4]) & bit:
                        continue
                    acc=joined[baseline,r]
                    if (other[3]&c[3]) & bit:
                        state='both'
                    elif other[3]&bit:
                        state='ref_only'
                    elif c[3]&bit:
                        state='C_only'
                    else:
                        continue
                    acc[state]+=1
                    acc[state+'_hit']+=hit
                    if state=='ref_only' and c[4]&bit:
                        acc['ref_sent_C_rejected']+=1
                        acc['ref_sent_C_rejected_hit']+=hit
    output=[]
    for (k,r),counts in joined.items():
        for label,group in [('ref_only',k),('C_only','C')]:
            row=by_rank[group][r-1]
            check(row['started']==counts['both']+counts[label]
                  and row['started']-row['invalid']==counts['both_hit']+counts[label+'_hit'],
                  'Unreconciled physical copies')
        keys=('both','ref_only','C_only','ref_sent_C_rejected')
        output.append(dict(baseline=k,rank=r,**{n+s:counts[n+s] for n in keys for s in ('','_hit')}))
    return output


def render(summary,rank,stats,physical_rows,audit,prior):
    c=summary['C']
    tail=rank['C'][-1]
    ac,bc=stats
    show=q.display
    lines=['# DeepSeek 全层第 6 名动态准入对照','',
           '本次只新增 C 组，复用问题 7 已封存的 A、B 两组。三组均在同一批 WildChat 80 题上各执行一轮。'
           '这批请求已用于前一轮策略比较，本次属于后续探索。','',
           '| 配置 | 请求秒/题 ↓ | TPOT ms/Token ↓ | 预取/题 | 无效预取/题 | 真实选中的预取/题 | 按需复制/题 | 总复制/题 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,x in summary.items():
        lines.append(f"| {k} {LABELS[k]} | {x['mean_request_s']:.5f} | {x['decode_ms_per_token']:.3f} | "
                     f"{x['prefetch_per_request']:.3f} | {x['invalid_per_request']:.3f} | {x['valid_prefetch_per_request']:.3f} | "
                     f"{x['demand_per_request']:.3f} | {x['total_decode_copies_per_request']:.3f} |")
    lines+=['','## 配对结果','',
             '降幅采用（参照组−C）/参照组，正值表示 C 更快。下表的时间差采用 C−参照组。','',
             '| 参照 | 请求时延降幅 | TPOT 降幅 | 平均时差 ms/题 | 中位时差 ms/题 | C 更快的题数 |',
             '|---|---:|---:|---:|---:|---:|']
    for d in stats:
        lines.append(f"| {d['baseline']} | {d['speedup_request_pct']:+.3f}% | {d['speedup_tpot_pct']:+.3f}% | "
                     f"{d['mean_delta_ms']:+.3f} | {d['median_delta_ms']:+.3f} | {d['wins']}/80 |")
    lines+=['',f"以关闭额外准入的 A 为主对照，C 的平均时差中输入准备占 {ac['mean_input_delta_ms']:+.3f} ms，"
            f"生成入口到首 Token 占 {ac['mean_ttft_delta_ms']:+.3f} ms，后续解码占 {ac['mean_decode_delta_ms']:+.3f} ms。"
            f"每题实际预取变化 {ac['delta_started']:+.3f} 次，其中真实选中 {ac['delta_correct']:+.3f} 次、无效 {ac['delta_invalid']:+.3f} 次，"
            f"按需复制变化 {ac['delta_demand']:+.3f} 次。",'',
            '## 第 6 名是否被正确筛选','',
            f"本次第 6 名在全部 26 层使用开发集冻结的先验 {prior['H']:,}/{prior['N']:,} = {prior['p0']:.6f}。"
            "第 1 至第 5 名均跳过额外收益判定，保留常规调度与轻量计数。每层都从完整 Top-6 中识别原始第 6 名，"
            "已驻留、在途或过期的候选不补位。所有预测专家均保留原有缓存保护。",'',
            '| 组别 | 第 6 名有效缺失 | 未获最终判定 | 无窗口放行 | 通过 | 拒绝 | 拒绝后被真实选中 | 第 6 名无效预取 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for k,records in rank.items():
        r=records[-1]
        lines.append(f"| {k} | {r['valid']:,} | {r['undecided']:,} | {r['no_sample']:,} | {r['passed']:,} | "
                     f"{r['rejected']:,} | {r['rejected_hits']:,} | {r['invalid']:,} |")
    absent=audit['C']['rank6_no_timed_decision_layers']
    lines+=['',('26 层的第 6 名都有可用窗口样本。' if not absent else f'以下层没有第 6 名可用窗口判定样本 {absent}。'),
            f"第 1–5 名合计被额外拒绝 {sum(x['rejected'] for x in rank['C'][:5])} 次。"
            f"第 6 名获得最终判定 {tail['decisions']:,} 次，含无样本放行的通过率为 {show(tail['pass_pct'])}。"
            f"有窗口的 {tail['with_window']:,} 次判定中，{tail['short']:,} 次因估计剩余窗口不足 0.20 ms 无法通过"
            f"（{show(tail['short_per_window_pct'])}）。其他得分不足的拒绝共 {tail['rejected_with_sufficient_window']:,} 次。",
            '','## 同一候选的实际搬运差异','']
    for k in ('A','B'):
        t=next(x for x in physical_rows if x['baseline']==k and x['rank']==6)
        lines+=[f"与 {k} 配对，{k} 已经搬运且 C 明确拒绝的第 6 名共 {t['ref_sent_C_rejected']:,} 笔，"
                f"其中 {t['ref_sent_C_rejected_hit']:,} 笔被同一步、同层的真实 Gate 选中。"
                f"仅 {k} 搬运的第 6 名共 {t['ref_only']:,} 笔，仅 C 搬运 {t['C_only']:,} 笔。",'']
    lines+=['准入拒绝次数不能直接换算为减少的物理复制次数。两轮调度机会、缓存状态和后续候选的选择都可以不同。'
            '分排名的配对数据见 paired_copies.csv。','','## 设置、计时和核验','',
            '单卡 NVIDIA L20，DeepSeek-V2-Lite Base BF16，13 GB 显存采样预算，428 个分层槽。'
            '使用 B 预填充与固定八组，组尾也保留 Top-6。离线轨迹 384 条、在线 LRU 64 条，相对 Gate 得分检索组内共享 Top-1，修正系数 1。'
            '逐题贪心生成，最多 65 个新 Token，保留自然停止。延续两题预热后清空实验状态、流内跨请求复用的设置。','',
            '仅统计有效预测第一次被调度器接收时的缺失专家，真实分数排名保持不变。按请求结束批量更新各层与各专家的分排名命中计数。'
            '层级和专家级先验强度分别为 32、16。窗口取当前请求紧邻前 3 步各层有效交付间隔的中位数，再扣除当前已用时间，负值置零。'
            '无有效窗口时直接进入常规检查。有窗口时只在原始排名第 6 且处于缺失状态时检验 P × min(R, 0.70 ms) ≥ 0.20 ms。'
            '真实 Gate 启动时截止，实际复制只计提交成功的整专家权重，真实缺失优先。','',
            f"三组各有 {c['decode_steps']:,} 个解码步、{c['predicted']:,} 个预测候选。逐题输入、生成 Token、停止原因、"
            f"预填充及解码原生路由、预测完整排序和预热审计均一致。C 的显存采样峰值为 {c['peak_sample_bytes']/1e9:.3f} GB。"
            '无需重跑校准或原始对照，未调整模型、缓存或先验参数。','',
            '平均请求时延从处理输入开始，到 CPU 获得最后一个生成 Token 截止。TPOT 取每题首末 Token 时间差除以解码步数，再按请求平均。'
            '未计入末 Token 后的排空和写盘。无效预取指同一请求、步、层中未被真实 Gate 选中的物理预取。'
            '未额外采集关键路径等待，无法将时差单独归因于传输或线程开销。','',
            f"A、B、C 各有 {summary['A']['not_ingested_layers']}、{summary['B']['not_ingested_layers']}、{c['not_ingested_layers']} 个层步未及时接收预测。"
            f"原 B 组首题存在交付延迟，保留此题。它对 C−B 均值差的贡献为 {bc['first_request_contribution_ms']:+.3f} ms/题，"
            f"其余 79 题合计贡献 {bc['rest_contribution_ms']:+.3f} ms/题。"
            "不同时间执行的单轮结果会受到运行环境和调度波动影响，仅用于该请求流的观察。",'',
            '## 复核','',
            '在交付目录运行以下命令可独立校验 C 的逐候选记录和 A、B 的封存摘要。原项目中的实验入口见 REPRODUCE.txt。','',
            '~~~bash','python3 -B code/q7_r6_verify.py . reference','~~~','']
    return '\n'.join(lines)


def report():
    if (ROOT/'complete.json').is_file():
        ctl.sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
        return
    cfg=ctl.audit()
    check(read_json(ctl.FOLDER/'config.json')==cfg,'Configuration changed')
    results={k:ctl.old.accepted('eval',k) for k in ('A','B')}
    results['C']=ctl.accepted('eval','C')
    check(all(results.values()),'All released measurements are required')
    out=ROOT/'report'
    out.mkdir(exist_ok=True)
    ref=ROOT/'reference'
    for p in ('complete.json','report/verification.json','inputs/isolation.json','inputs/evaluation80.jsonl',
              'prior.json','eval/A/config.json','eval/B/config.json','eval/A/measurement.json','eval/B/measurement.json',
              'report/summary.csv','report/rank.csv'):
        ctl.copy_once(ORIGINAL/p,ref/p)
    for p in (Path(__file__),Path(__file__).with_name('q7_r6_verify.py'),
              ctl.SOURCE.parents[1]/'tests/test_q7_rank6.py'):
        shutil.copyfile(p,ROOT/'code'/p.name)
    audit=verify(ROOT,ref)
    check(audit['passed'],'Independent verification')
    atomic_json(out/'verification.json',audit)
    summary,rank,layer,cross,requests=({}, {}, {}, {}, {})
    for k,data in results.items():
        summary[k],rank[k],layer[k],cross[k],requests[k]=breakdown(k,data)
    check(all(summary[k]['predicted']==summary[k]['max_candidates'] for k in summary),
          'Unexpected incomplete predictions')
    check(summary['C']['rejected']==rank['C'][5]['rejected'],'A rejection outside rank 6')
    for name,d in [('rank',rank),('layer',layer),('layer_rank',cross),('requests',requests)]:
        csv_file(out/(name+'.csv'),[v for chunk in d.values() for v in chunk])
    csv_file(out/'summary.csv',list(summary.values()))
    pp={k:pairs(k,requests[k],requests['C']) for k in ('A','B')}
    stats=[changes(k,rows,summary[k],summary['C']) for k,rows in pp.items()]
    csv_file(out/'paired_requests.csv',pp['A']+pp['B'])
    csv_file(out/'changes.csv',stats)
    by_copy=physical(results,rank)
    csv_file(out/'paired_copies.csv',by_copy)
    proof=read_json(ROOT/'owners/prefill-eval-C.json')
    guard=Path(proof['attempt'])
    for name in ('release','terminal'):
        p=guard/(name+'.json')
        check(sha_file(p)==proof[name+'_sha256'],'Guard evidence changed')
        ctl.copy_once(p,out/p.name)
    prior=read_json(ROOT/'prior.json')['ranks'][5]
    (out/'REPORT.md').write_text(render(summary,rank,stats,by_copy,audit,prior),encoding='utf-8')
    files={str(p.relative_to(ROOT)):sha_file(p) for p in sorted(ROOT.rglob('*'))
           if p.is_file() and p not in (ROOT/'complete.json',ROOT/'status.json')}
    atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),files=files,new_requests=80,
                reused_requests=160,arms=summary,comparison=stats,storage=ctl.budget()))
    ctl.progress('complete',completed=80,reference='A',request_reduction_pct=stats[0]['speedup_request_pct'])
