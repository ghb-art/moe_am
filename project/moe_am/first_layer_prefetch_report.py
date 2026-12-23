"""Same-round first-layer extension quality, latency and physical loading."""
import csv,gzip,json,statistics
from .common import atomic_json,sha_file,read_json
from .speculating_report import paired,write


def quantile(xs, p):
    xs=sorted(xs);return xs[min(len(xs)-1,int(p*(len(xs)-1)))] if xs else None


def report():
    from .first_layer_prefetch import ROOT,PARENT,ARMS
    paths=sorted((ROOT/'timing').glob('*.json.gz'))
    if len(paths)!=45:raise ValueError('Expected45 actual formal requests')
    rows=[];l1rows=[]
    for path in paths:
        with gzip.open(path,'rt') as f:r=json.load(f)
        transfers=[x for x in r['transfers'] if x['phase']=='decode']
        p=r['prediction_events'];first=[x for x in p if x['layer']==1]
        elapsed=[(x['cpu_result_ready_ns']-x['enqueued_ns'])/1000 for x in first]
        first_demand=[x for x in r['demand_events'] if x['phase']=='decode' and x['layer']==1]
        row=dict(id=r['id'],method=r['method'],round=r['round'],request_ms=r['request_ms'],
            prefill_ms=r['prefill_ms'],decode_ms_per_token=r['decode_ms']/r['decode_steps'],tail_ms=r['tail_drain_ms'],
            decode_steps=r['decode_steps'],copies=len(transfers),demand=sum(x['kind']=='demand' for x in transfers),
            prefetch=sum(x['kind']=='prefetch' for x in transfers),
            layer1_demand=sum(x['layer']==1 and x['kind']=='demand' for x in transfers),
            layer1_prefetch=sum(x['layer']==1 and x['kind']=='prefetch' for x in transfers),
            layer1_ready=sum(x['state_before_acquire']=='ready' for x in first_demand),
            layer1_inflight=sum(x['state_before_acquire']=='inflight' for x in first_demand),
            layer1_cpu_ready_us=statistics.mean(elapsed) if elapsed else None)
        rows.append(row)
        for x in first:
            gate=next(e for e in r['gate_events'] if (e['step'],e['target'])==(x['step'],1))
            l1rows.append(dict(id=r['id'],round=r['round'],step=x['step'],
                cpu_ready_us=(x['cpu_result_ready_ns']-x['enqueued_ns'])/1000,
                queue_us=x['queue_wait_ns']/1000,first_gate_entry_closed=gate['deadline_passed'],
                prefetch_started=sum(a=='started' for a in gate['actions'].values()),
                late_ids=sum(a=='late_prediction' for a in gate['actions'].values())))
    metrics=[k for k in rows[0] if k not in ('id','method','round')];by=[]
    for method in ARMS:
        for rid in sorted({r['id'] for r in rows}):
            rr=[r for r in rows if r['id']==rid and r['method']==method]
            if len(rr)!=3:raise ValueError('Missing same-round request repeats')
            by.append(dict(id=rid,method=method,**{k:None if rr[0][k] is None else statistics.mean(r[k] for r in rr) for k in metrics}))
    summary=[dict(method=m,**{k:None if next(r for r in by if r['method']==m)[k] is None else statistics.mean(r[k] for r in by if r['method']==m) for k in metrics}) for m in ARMS]
    pairs=[paired(by,a,b,k) for a,b in [('local_1_26','local_2_26'),('local_1_26','lru'),('local_2_26','lru')]
           for k in ('request_ms','decode_ms_per_token','copies','layer1_demand')]
    accuracy=list(csv.DictReader((ROOT/'accuracy/by_request.csv').open()))
    for r in accuracy:r.update(recall=float(r['recall']),exact=float(r['exact']))
    first_quality={s:{k:statistics.mean(r[k] for r in accuracy if r['scope']==s) for k in ('recall','exact')} for s in ('main','cold')}
    # Unchanged layers2..26 use already verified CPU results; never label them newly measured.
    old=read_json(PARENT/'accuracy/complete.json')
    common=next(r for r in old['summary'] if r['method']=='our_local_reused' and r['scope']=='main')
    combined={k:(common[k]*25+first_quality['main'][k])/26 for k in ('recall','exact')}
    out=ROOT/'report';out.mkdir(exist_ok=True)
    for name,data in [('trials',rows),('by_request',by),('summary',summary),('paired',pairs),('layer1_delivery',l1rows)]:write(out/(name+'.csv'),data)
    text=['# 第1层a0/e预测预取实测','',
        '保持原CPU联合检索/gamma-only/256分层LRU/13GB采样目标，增加首层a0与当前Token embedding查询，配对取dense m0和a1；每目标只预测一次。',
        '2–26层原数学与历史规则直接委托旧实现；所有正式请求逐事件核对旧候选、回退与Top-6。首层CPU实现用独立Python穷举、BF16状态和Gate校验。','',
        f'50题首层主集3150事件：Recall@6={first_quality["main"]["recall"]:.4%}，完整集合命中={first_quality["main"]["exact"]:.4%}。',
        f'首decode50事件单列：Recall={first_quality["cold"]["recall"]:.4%}，完整集合命中={first_quality["cold"]["exact"]:.4%}。',
        f'共同2–26层复用已封存CPU参考：Recall={common["recall"]:.4%}；按层等权扩展1–26层为{combined["recall"]:.4%}，完整命中{combined["exact"]:.4%}。该合成均值含复用结果，不称为重新运行全部50题26层。','',
        '同一worker、固定5题、每方法3轮，方法顺序seed17循环轮换；三组均保留共同额外首层索引及pinned缓冲，CPU单worker/单线程数学，真实前向原生BF16、greedy、自然EOS。','',
        '| 方法 | 请求ms | decode ms/Token | 总decode复制 | 第1层需求复制 | 第1层预取复制 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary:text.append('| '+r['method']+' | '+' | '.join(f'{r[k]:.3f}' for k in ('request_ms','decode_ms_per_token','copies','layer1_demand','layer1_prefetch'))+' |')
    text+=['','差值先请求内平均3轮，再5请求等权，2000次seed17请求级配对bootstrap：','',
           '| A−B | 指标 | 差值 | 95%区间 |','|---|---|---:|---|']
    for p in pairs:
        if p['metric'] in ('request_ms','decode_ms_per_token'):text.append(f'| {p["a"]}−{p["b"]} | {p["metric"]} | {p["difference"]:.3f} | [{p["low"]:.3f},{p["high"]:.3f}] |')
    lat=[x['cpu_ready_us'] for x in l1rows]
    text+=['',f'首层从合法输入提交至CPU ID可用，正式事件mean={statistics.mean(lat):.3f}μs，P50={quantile(lat,.5):.3f}，P95={quantile(lat,.95):.3f}。包含D2H、排队和完整CPU预测；不是单独检索算子时间。',
        '额外首层pinned输入786432字节，每Token多传真实e/a0/z0三向量；GPU仍用旧77行容量，实际写入53→56行。没有增专家槽、没有复制原2–26层全库。具体索引和CPU/GPU内存见setup.json与memory.json。',
        'Gate入口通知保持原实现的保守截止，不声称是Gate完成统一快照；ready/inflight为各专家acquire时状态。预取复制包含可能错误或未及时的复制，不等于命中数。',
        '所有新原生生成Token、停止原因与真实路由须匹配旧参考。测试中hook/state校验与正式性能分离；不把回放成本称为真实decode开销。',
        '复现：python3 -m moe_am.first_layer_prefetch run。旧代码和结果保持只读；平台GPU优先、60秒空闲、单实验GPU进程及原资源/I/O限制。']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,formal=45,summary=summary,paired=pairs,first_layer_quality=first_quality,
        combined_reuse_quality=combined,first_cpu_latency_us=dict(mean=statistics.mean(lat),p50=quantile(lat,.5),p95=quantile(lat,.95)),
        inputs={str(p):sha_file(p) for p in paths},outputs={str(p):sha_file(p) for p in out.glob('*.csv')},report_sha256=sha_file(ROOT/'RESULTS.md'))
    atomic_json(out/'complete.json',result);return result
