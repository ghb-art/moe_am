"""Offline paired analysis of the Q7 ranks 5/6 stream and the three sealed controls."""
from collections import Counter
from pathlib import Path
from statistics import fmean, median
import zlib

from . import q7_rank56 as ctl, q7_report as q
from .common import atomic_json, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .q7_r56_verify import verify

ROOT = ctl.ROOT
ORIGINAL = ctl.old.ROOT
SIXTH = ORIGINAL.with_name('deepseek_retrace_q7_rank6_v1')
LABELS = {'A':'关闭额外准入', 'B':'第 1–6 名独立准入', 'C':'仅第 6 名准入', 'D':'第 5、6 名准入，第 5 名拒绝则跳过第 6 名'}
collect = rebind(q.collect, LABELS=LABELS)
check = ctl.check


def receipts(data, i):
    p = Path(data[2]['attempt'])/'events'/f'{i:04d}.z'
    check(sha_file(p)==data[0][i]['receipt_sha256'], 'Receipt digest mismatch')
    return q.ROW.iter_unpack(zlib.decompress(p.read_bytes()))


def compare_events(results):
    """Match physical copies and recover automatic exclusions separately from scored rejections."""
    counts = {(arm,r):Counter() for arm in 'ABC' for r in (5,6)}
    cascade = Counter()
    by_layer, by_request = [Counter() for _ in range(26)], [Counter() for _ in range(80)]
    timing = {key:Counter() for key in results}
    for i in range(80):
        last = {}
        for pos,events in enumerate(zip(*(receipts(v,i) for v in results.values()),strict=True)):
            d = events[-1]
            check(all(x[5:17]==d[5:17] for x in events),'Ranked list or native experts differ')
            layer = pos%26
            if layer==0 and pos:
                for key,x in zip(results,events,strict=True):
                    timing[key]['transitions'] += 1
                    timing[key]['over10ms'] += x[1]-last[key]>10000000
            if layer==25:
                last={key:x[1] for key,x in zip(results,events,strict=True)}
            skipped=bool(d[4]&16 and d[2]&32)
            if skipped:
                check(not (d[3]|d[4])&32 and d[22]==-1,'Wrong implicit rejection')
                for counter in (cascade,by_layer[layer],by_request[i]):
                    counter['count']+=1
                    counter['hits']+=d[10] in d[11:17]
                    counter['short_fifth']+=d[21]<200000
            for key,x in zip('ABC',events[:-1],strict=True):
                for r in (5,6):
                    bit=1<<(r-1)
                    if not (d[3]|x[3])&bit:
                        continue
                    hit=d[4+r] in d[11:17]
                    c=counts[key,r]
                    state='both' if d[3]&x[3]&bit else 'D_only' if d[3]&bit else 'ref_only'
                    c[state]+=1
                    c[state+'_hit']+=hit
                    if state=='ref_only' and (d[4]&bit or (skipped and r==6)):
                        reject='direct' if d[4]&bit else 'cascade'
                        c[reject]+=1
                        c[reject+'_hit']+=hit
    columns=('both','D_only','ref_only','direct','cascade')
    copies=[dict(baseline=k,rank=r,**{n+s:c[n+s] for n in columns for s in ('','_hit')})
            for (k,r),c in counts.items()]
    return cascade,by_layer,by_request,copies,timing


def add_counts(row, cascade):
    row.update(cascade_count=cascade['count'],cascade_hits=cascade['hits'],
               cascade_short_fifth=cascade['short_fifth'],
               other_undecided=row['undecided']-cascade['count'],
               total_excluded=row['rejected']+cascade['count'])
    check(row['other_undecided']>=0 and
          row['valid']==row['started']+row['other_undecided']+row['total_excluded'],'Admission balance')


def tables(results,audit):
    cascade,per_layer,per_request,copies,timing=compare_events(results)
    check(cascade['count']==audit['cascade_count'] and cascade['hits']==audit['cascade_hits'],
          'Automatic exclusions do not reconcile')
    groups={}
    for key,data in results.items():
        s,ranks,layers,detail,req=collect(key,data)
        groups[key]=(s,ranks,layers,detail,req)
        add_counts(s,cascade if key=='D' else Counter())
        s['over10ms_transitions']=timing[key]['over10ms']
        s['transitions']=timing[key]['transitions']
        s['not_ingested_layers']=s['late_or_not_ingested']//6
        check(s['max_candidates']==s['predicted'],'Missing prediction')
        for row in ranks+detail:
            r=row['rank']
            active=key=='B' or key=='C' and r==6 or key=='D' and r>=5
            row['dynamic']=int(active)
            row['short_rejections']=row['short'] if active else 0
            check(active or not row['rejected'],'Rejection outside configured ranks')
            if 'rejected_hits' in row:
                row['short_per_rejection_pct']=q.pct(row['short_rejections'],row['rejected'])
                row['rejected_with_sufficient_window']=row['rejected']-row['short_rejections']
            add_counts(row,(per_layer[row['layer']-1] if 'layer' in row else cascade)
                       if key=='D' and r==6 else Counter())
        for row in layers:
            add_counts(row,per_layer[row['layer']-1] if key=='D' else Counter())
        for row in req:
            add_counts(row,per_request[row['index']] if key=='D' else Counter())
        s['scored_decisions']=sum(r['with_window'] for r in ranks if r['dynamic'])
        s['direct_rejection_hits']=sum(r['rejected_hits'] for r in ranks)
    for line in copies:
        for arm,label in [(line['baseline'],'ref_only'),('D','D_only')]:
            r=groups[arm][1][line['rank']-1]
            check(r['started']==line['both']+line[label] and
                  r['started']-r['invalid']==line['both_hit']+line[label+'_hit'],'Physical copy mismatch')
    return groups,copies


def paired(groups):
    new=groups['D']
    pairs,changes=[],[]
    for k in 'ABC':
        ref=groups[k]
        rows=[]
        for a,d in zip(ref[-1],new[-1],strict=True):
            check(all(a[t]==d[t] for t in ('id','category','index','native_sha256','forecast_sha256',
                   'prompt_routes_sha256','stop_reason','decode_steps')),'Unpaired stream')
            row=dict(baseline=k,id=a['id'],index=a['index'],category=a['category'])
            for name in ('input_to_last_ms','tpot_ms','ttft_ms','started','invalid','decode_demand_copies',
                         'rejected','cascade_count','cascade_hits'):
                row['ref_'+name]=a[name]
                row['D_'+name]=d[name]
                row['diff_'+name]=d[name]-a[name]
            rows.append(row)
        pairs.extend(rows)
        req=[x['diff_input_to_last_ms'] for x in rows]
        tpot=[x['diff_tpot_ms'] for x in rows]
        changes.append(dict(baseline=k,request_reduction_pct=q.reduce_pct(ref[0]['mean_request_s'],new[0]['mean_request_s']),
             tpot_reduction_pct=q.reduce_pct(ref[0]['decode_ms_per_token'],new[0]['decode_ms_per_token']),
             mean_request_change_ms=fmean(req),median_request_change_ms=median(req),wins=sum(x<0 for x in req),
             mean_tpot_change=fmean(tpot),median_tpot_change=median(tpot),decode_wins=sum(x<0 for x in tpot)))
    return pairs,changes


def render(groups,copies,changes,audit):
    d,ranks,*_=groups['D']
    lines=['# DeepSeek 第 5、6 名动态准入对照','',
       '本轮仅运行 D，复用 A、B、C 的封存结果。四组分别在相同顺序的 WildChat 80 题上连续运行一轮。'
       '这批请求已用于前序比较，以下结果仅描述该请求流。','',
       '| 策略 | 完整请求 s/题 ↓ | TPOT ms/Token ↓ | 预取/题 | 无效预取/题 | 真实选中的预取/题 | 按需搬运/题 | 总搬运/题 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,(s,*_) in groups.items():
        lines.append(f"| {k} {LABELS[k]} | {s['mean_request_s']:.5f} | {s['decode_ms_per_token']:.3f} | "
                     f"{s['prefetch_per_request']:.2f} | {s['invalid_per_request']:.2f} | "
                     f"{s['valid_prefetch_per_request']:.2f} | {s['demand_per_request']:.2f} | "
                     f"{s['total_decode_copies_per_request']:.2f} |")
    lines+=['','## 逐题配对','',
       '降幅采用（参照值−D）/参照值，正值表示 D 更快。时间差采用 D 减参照。所有题均保留。','',
       '| 参照 | 请求降幅 | TPOT 降幅 | 平均请求差 ms | 请求差中位数 ms | D 请求更快 | D 解码更快 |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for c in changes:
        lines.append(f"| {c['baseline']} | {c['request_reduction_pct']:+.3f}% | {c['tpot_reduction_pct']:+.3f}% | "
                     f"{c['mean_request_change_ms']:+.3f} | {c['median_request_change_ms']:+.3f} | "
                     f"{c['wins']}/80 | {c['decode_wins']}/80 |")
    lines+=['','## D 组的候选去向','',
        '每个目标层保留完整 Top-6 及缓存保护。前四名只经过常规检查，第 5、6 名按原预测排名分别判断。'
        '第 5 名被明确拒绝且第 6 名也缺失时，移除同一步同层的第 6 名。第 5 名已在缓存、在途或已通过时，第 6 名仍可独立判断。'
        '通道忙时保留重试机会，真实 Gate 启动即截止，真实按需加载优先。','',
        '| 原排名 | 初始缺失 | 实际提交 | 其中无窗口放行 | 直接拒绝 | 其中真实选中 | 连带跳过 | 其他未决 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in ranks:
        lines.append(f"| {r['rank']} | {r['valid']:,} | {r['started']:,} | {r['no_sample']:,} | {r['rejected']:,} | "
                     f"{r['rejected_hits']:,} | {r['cascade_count']:,} | {r['other_undecided']:,} |")
    lines+=['',f"第 6 名被连带跳过 {d['cascade_count']:,} 次，其中 {d['cascade_hits']:,} 次随后被真实 Gate 选中。"
        f"连带跳过中有 {d['cascade_short_fifth']:,} 次在判断第 5 名时估计余量已不足 0.20 ms。"
        "跳过后仍保留该专家的缺失观测和真实命中标签。没有额外运行一组第 5、6 名各自独立准入的对照，无法单独估算连带跳过的净提速。",
        '','逐候选记录中的 rejected 只计直接拒绝。原始 undecided 包含连带跳过，表中 other_undecided 已扣除这部分。'
        '连带跳过与直接拒绝都不计入已提交搬运次数。实际无效预取仅包含已提交而同一步同层真实 Gate 未选中的专家。','']
    for r in (5,6):
        absent=audit[f'rank{r}_no_timed_decision_layers']
        lines.append(f"第 {r} 名有 {26-len(absent)} 层获得带时间窗口的实际判断。" +
                     (f"缺少此类判断的层为 {absent}。" if absent else ''))
    lines+=['','## 条件与核验','',
        'DeepSeek-V2-Lite BF16，单卡 L20，13 GB 采样预算，428 个分层槽，B 预填充，固定八组。'
        '384 条离线轨迹和 64 条在线 LRU 轨迹，组首相对 Gate 得分检索，组内共享 Top-1，残差修正系数为 1。'
        '批大小 1，贪心生成至多 65 个新 Token，自然 EOS 停止。预热后清空实验状态，同一轮内跨请求保持专家缓存、轨迹库及命中统计。',
        '', '沿用独立开发集冻结先验，层级平滑强度 32、专家级 16，按请求结束更新。窗口以本请求紧邻前 3 步的有效交付时间差中位数估计。'
        '无样本时放行，有样本时需满足 P × min(R, 0.70 ms) ≥ 0.20 ms。每个请求开始清空时间窗口。', '',
        f"共检查 D 的 {d['decode_steps']:,} 个解码步、{d['predicted']:,} 个预测候选和 26 层的物理复制。"
        f"生成 Token 序列、停止原因、原生路由及预测排序均与对照一致。D 显存采样峰值为 {d['peak_sample_bytes']/1e9:.3f} GB。",
        '', '完整时延从开始处理输入至 CPU 收到最后一个生成 Token，含预填充和解码。TPOT 为首末 Token 时间差除以实际解码步数后按请求平均。'
        '末 Token 后的排空、计数刷新及写盘不计入。每题复制量采用解码阶段口径。','',
        '从一个 Token 第 26 层真实 ID 到下一 Token 第 1 层真实 ID，间隔超过 10 ms 的次数为 '
        + '、'.join(f"{k} 组 {s['over10ms_transitions']}/{s['transitions']}" for k,(s,*_) in groups.items())+'。'
        '该区间含模型计算和调度。各轮运行时间不同，不能将全部时差归因于准入计算或专家等待。','',
        '逐题差异见 paired_requests.csv，按同题、同一步、同一层和同一专家核对的物理复制见 paired_copies.csv。'
        '在归档根目录运行以下命令可复核真实请求及准入记录。','',
        '~~~bash','python3 -B code/q7_r56_verify.py . reference','~~~','']
    return '\n'.join(lines)


def references():
    c=read_json(SIXTH/'report/verification.json')
    check(c['passed'] and c['original_seal_sha256']==sha_file(ORIGINAL/'complete.json'),
          'C not matched with original Q7 baseline')
    results={k:ctl.old.accepted('eval',k) for k in ('A','B')}
    results['C']=rebind(ctl.old.accepted,ROOT=SIXTH)('eval','C')
    check(all(results.values()),'Released comparison missing')
    return results


def report():
    if (ROOT/'complete.json').exists():
        ctl.sb.prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
        return
    check(ctl.audit()==read_json(ctl.FOLDER/'config.json'),'D configuration drifted')
    results=references()
    results['D']=ctl.accepted('eval','D')
    check(results['D'],'Unreleased D')
    out,ref=ROOT/'report',ROOT/'reference'
    out.mkdir(exist_ok=True)
    for p in ('complete.json','report/verification.json','inputs/isolation.json','inputs/evaluation80.jsonl',
              'prior.json','eval/A/config.json','eval/B/config.json','eval/A/measurement.json','eval/B/measurement.json',
              'report/summary.csv','report/rank.csv'):
        ctl.copy_once(ORIGINAL/p,ref/p)
    for p in ('complete.json','report/verification.json','eval/C/config.json','eval/C/measurement.json'):
        ctl.copy_once(SIXTH/p,ref/'rank6'/p)
    for path in (Path(__file__),ctl.SOURCE.with_name('q7_r56_verify.py'),ctl.SOURCE.with_name('q7_r6_verify.py'),
                 ctl.SOURCE.parents[1]/'tests/test_q7_rank56.py'):
        ctl.copy_once(path,ROOT/'code'/path.name)
    audit=verify(ROOT,ref)
    check(audit['passed'],'Independent D audit')
    c=read_json(SIXTH/'report/verification.json')['C']
    check(all(audit['D'][name]==c[name] for name in ('paired_sha256','warmup_sha256')),
          'D or warmup changed versus C')
    atomic_json(out/'verification.json',audit)
    groups,copies=tables(results,audit['D'])
    pairs,changes=paired(groups)
    q.csv_file(out/'summary.csv',[g[0] for g in groups.values()])
    for i,name in enumerate(('rank','layer','layer_rank','requests'),1):
        q.csv_file(out/(name+'.csv'),[row for g in groups.values() for row in g[i]])
    q.csv_file(out/'paired_requests.csv',pairs)
    q.csv_file(out/'changes.csv',changes)
    q.csv_file(out/'paired_copies.csv',copies)
    owner=read_json(ROOT/'owners/prefill-eval-D.json')
    for name in ('release','terminal'):
        path=Path(owner['attempt'])/(name+'.json')
        check(sha_file(path)==owner[name+'_sha256'],'GPU release evidence changed')
        ctl.copy_once(path,out/path.name)
    (out/'REPORT.md').write_text(render(groups,copies,changes,audit['D']),encoding='utf-8')
    files={str(p.relative_to(ROOT)):sha_file(p) for p in sorted(ROOT.rglob('*'))
           if p.is_file() and p not in (ROOT/'complete.json',ROOT/'status.json')}
    atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),files=files,new_requests=80,
          reused_requests=240,arms={k:v[0] for k,v in groups.items()},comparison=changes,storage=ctl.budget()))
    ctl.progress('complete',completed=80,reference='A',request_reduction_pct=changes[0]['request_reduction_pct'])
