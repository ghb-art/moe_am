"""Same-round timing and separate readiness report; old timings not pooled."""
from collections import Counter
from pathlib import Path
import statistics
from .common import atomic_json,read_json,sha_file,now
from .prefetch_one import ROOT,ARMS


def report():
    from . import cache_ablation_report as old
    saved=old.ARMS,old.CONTRASTS
    old.ARMS=ARMS
    old.CONTRASTS=(('original_minus_demand',{'lru_prefetch':1,'lru_demand':-1}),
        ('limited_minus_demand',{'limited_prefetch':1,'lru_demand':-1}),
        ('limited_minus_original',{'limited_prefetch':1,'lru_prefetch':-1}))
    evidence={};rows=[];layer_rows=[];signatures={};native={};diagnostic=[];memory=[]
    try:
        _,requests,references=old._references(ROOT,evidence)
        for phase,expected in (('timing',45),('diagnostic',30)):
            trials,proof=old._sealed_trials(ROOT/phase,'pilot',evidence)
            if len(trials)!=expected:raise RuntimeError('Missing complete timing or diagnostic panel')
            for raw,detail,path in trials:
                row,layers,truth,signature=old.flatten_trial(raw,detail)
                rid=raw['request_id']
                if raw['generated_token_ids']!=requests[rid]['generated_token_ids']or raw['stop_reason']!=requests[rid]['stop_reason']:
                    raise RuntimeError('Original generation or stop reason changed')
                real=(raw['generated_token_ids'],raw['stop_reason'],raw['native_expert_sha256'],truth)
                if rid in native and native[rid]!=real:raise RuntimeError('Native computation changed between arms')
                native[rid]=real
                if signature:
                    if signature!=references[rid]:raise RuntimeError('Original predictor candidate or IDs changed')
                    if rid in signatures and signatures[rid]!=signature:raise RuntimeError('Predictor differs across arms')
                    signatures[rid]=signature
                copy_counts=Counter((t['step'],t['layer'])for t in detail['transfers']if t['phase']=='decode'and t['kind']=='prefetch')
                if raw['arm']=='limited_prefetch'and any(n>1 for n in copy_counts.values()):raise RuntimeError('One-copy policy violated')
                if phase=='timing':
                    if 'readiness'in raw:raise RuntimeError('Readiness probe leaked into primary timing')
                    rows.append(row);layer_rows.extend(layers);memory.append(old.memory_observations(raw))
                else:
                    o=raw['readiness'];physical={(t['step'],t['layer'],t['expert'])for t in detail['transfers']if t['phase']=='decode'and t['kind']=='prefetch'}
                    if len(physical)!=o['total']or physical!={(e['step'],e['layer'],e['expert'])for e in o['events']}:raise RuntimeError('All-copy readiness denominator mismatch')
                    if o['ready']+o['not_ready']!=o['total']or len(o['checkpoints'])!=1600:raise RuntimeError('Incomplete diagnostic checkpoints')
                    diagnostic.append(dict(arm=raw['arm'],request_id=rid,round=raw['round'],copies=o['total'],
                        ready=o['ready'],not_ready=o['not_ready'],ready_fraction=o['ready']/o['total']if o['total']else None,
                        maximum_snapshot_us=max((v['finished_ns']-v['started_ns'])/1000 for v in o['checkpoints'])))
        per_request,summary,paired=old.aggregate_trials(rows)
    finally:old.ARMS,old.CONTRASTS=saved
    diag_summary=[]
    for arm in ARMS[1:]:
        subset=[x for x in diagnostic if x['arm']==arm]
        if {(r['request_id'],r['round'])for r in subset}!={(rid,n)for rid in requests for n in range(3)}:raise RuntimeError('Incomplete readiness panel')
        averages={k:statistics.mean(r[k]for r in subset)for k in ('copies','ready','not_ready','ready_fraction')}
        diag_summary.append(dict(arm=arm,**averages,copy_weighted_ready_fraction=averages['ready']/averages['copies']))
    primary=next(x for x in paired if x['contrast']=='limited_minus_demand'and x['metric']=='decode_ms_per_token')
    selection='limited_prefetch'if primary['delta']<0 and primary['ci95_high']<0 else'lru_demand'
    out=ROOT/'report';out.mkdir(exist_ok=True)
    for name,data in (('timing_by_trial.csv',rows),('timing_by_request.csv',per_request),('timing_summary.csv',summary),
            ('paired_contrasts.csv',paired),('copies_by_layer.csv',layer_rows),('memory.csv',memory),
            ('readiness_by_request_round.csv',diagnostic),('readiness_summary.csv',diag_summary)):
        old._write_csv(out/name,data)
    atomic_json(out/'decision.json',dict(default=selection,primary_decode_comparison=primary,
        rule='Keep limited prefetch only with lower paired mean decode and95%request-bootstrap upper bound below0',
        scope='Exploratory fixed5requests; same-round timings only; readiness from separate diagnostic runs'))
    checks=read_json(ROOT/'precheck/complete.json');before=checks['inventories']
    baseline=checks['historical_idle_reference']['gpu_ms']['p50'];h=checks['headroom']['False']
    lines=['固定5题×3轮，三组同轮正式计时；就绪探针在独立诊断轮运行。策略仅改变每Token/目标层最多预取1个缺失专家。',
        '沿用原专家ID升序优先级，先跳过已驻留/在途；预测仍输出同一Top-6，模型始终使用原生真实路由。槽数、历史、精度、触发点和需求优先规则相同。','',
        f'前置对账：原计时批次{before[0]["total_copies"]}次、独立诊断批次{before[1]["total_copies"]}次，净差{checks["net_difference"]}次。两批运行身份/实际时间/原始文件SHA不同，并非同批漏计；逐复制ID清单已保存。未启动意图{checks["never_started_intentions_separate"]}条单列。',
        f'未完成项提交余量P50={h["p50"]:.4f}ms；历史同载荷pinned空载GPU参考P50={baseline:.4f}ms，{1-h["fraction_below_historical_idle_GPU_p50"]:.2%}未完成项余量不低于该参考。参考与真实两张量布局不同，不能将其当严格可完成阈值；缺实际DMA起点，未拆分排队和传输竞争。','',
        '| 方法 | 完整请求ms | decode ms/Token | 按需复制 | 预取复制 | 总复制 |','|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f'| {r["arm"]} | {r["request_ms"]:.3f} | {r["decode_ms_per_token"]:.3f} | {r["decode_physical_demand_transfers"]:.1f} | {r["decode_physical_prefetch_transfers"]:.1f} | {r["decode_physical_transfers"]:.1f} |')
    lines+=['','就绪诊断独立运行，以下绝对次数是诊断轮均值，不能与正式计时轮复制次数混算。','',
        '| 方法 | 实际预取/请求 | 已就绪/请求 | 未就绪/请求 | 请求等权就绪率 |','|---|---:|---:|---:|---:|']
    for r in diag_summary:lines.append(f'| {r["arm"]} | {r["copies"]:.1f} | {r["ready"]:.1f} | {r["not_ready"]:.1f} | {r["ready_fraction"]:.2%} |')
    lines+=['','配对decode差值及95%请求bootstrap区间（ms/Token）：']
    for r in paired:
        if r['metric']=='decode_ms_per_token':lines.append(f'- {r["contrast"]}: {r["delta"]:+.4f} [{r["ci95_low"]:+.4f}, {r["ci95_high"]:+.4f}]')
    lines+=['',f'默认保留：{selection}。判据以真实完整decode对LRU的改善为主，不以就绪率单独选策略。',
        '先请求内平均3轮，再5题等权，2000次整请求配对bootstrap/seed17；只描述本机固定五题。所有组原生生成/停止/专家集合一致，预测候选/回退/Top-6对齐原CPU参考。',
        'Pure LRU保留共同预测资源但不运行预测器。内存同时记录进程RSS/PSS与cgroup计费，峰值为worker累计；13GB是采样目标，不是瞬时硬隔离。',
        '复制流Event区间可能包含提交间隙，不能当纯DMA；未测精确GPU停顿。原旧报告不覆盖，本轮全部时延来自新测。',
        '复现：python3 -m moe_am.prefetch_one run']
    (out/'summary.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    result=dict(passed=True,at=now(),timing_trials=45,diagnostic_trials=30,selected_default=selection,
        inputs=evidence,outputs={p.name:sha_file(p)for p in out.iterdir()if p.name!='complete.json'})
    atomic_json(out/'complete.json',result);return result
