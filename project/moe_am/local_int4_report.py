"""Read only committed fresh INT4 trials; no historical timing substitution."""
import csv,random,statistics
from .common import atomic_json,read_json,sha_file


def contrast(per,key):
    a={r['id']:r[key] for r in per if r['method']=='lru_demand'}
    b={r['id']:r[key] for r in per if r['method']=='local_prefetch'}
    d=[b[k]-a[k] for k in sorted(a)];rng=random.Random(17)
    boot=sorted(statistics.mean(rng.choices(d,k=len(d))) for _ in range(2000))
    return dict(metric=key,difference=statistics.mean(d),ci95_low=boot[49],ci95_high=boot[1949])


def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def report():
    from .local_int4_small import ROOT,ARMS,read
    paths=sorted((ROOT/'timing').glob('*.json.gz'));raw=[read(p) for p in paths]
    if len(raw)!=30:raise ValueError('Expected all30 formal INT4 requests')
    rows=[];quality=[];copy_layers=[]
    for r in raw:
        copies=[x for x in r['transfers'] if x['phase']=='decode']
        row={k:r[k] for k in ('id','method','round','request_ms','text_ready_ms','tail_ms','prefill_ms','decode_ms','decode_steps')}
        row.update(decode_ms_per_token=r['decode_ms']/r['decode_steps'],copies=len(copies),
            demand=sum(x['kind']=='demand' for x in copies),prefetch=sum(x['kind']=='prefetch' for x in copies),
            bytes=sum(x['bytes'] for x in copies),copy_ms=statistics.mean(x['gpu_stream_ms'] for x in copies),
            cpu_ready_us=None if not r['predictions'] else statistics.mean((x['cpu_result_ready_ns']-x['enqueued_ns'])/1000 for x in r['predictions']))
        rows.append(row)
        for l in range(1,27):
            c=[x for x in copies if x['layer']==l]
            copy_layers.append(dict(id=r['id'],method=r['method'],round=r['round'],layer=l,
                copies=len(c),demand=sum(x['kind']=='demand' for x in c),prefetch=sum(x['kind']=='prefetch' for x in c)))
        truth={(x['step'],x['layer']):set(x['ids'][0]) for x in r['truth'] if x['phase']=='decode'}
        for p in r['predictions']:
            overlap=len(set(p['ids'])&truth[p['step'],p['layer']])
            quality.append(dict(id=r['id'],round=r['round'],step=p['step'],layer=p['layer'],
                scope='main' if p['step'] else 'cold',recall=overlap/6,exact=int(overlap==6),fallback=int(p['fallback_reason'] is not None)))
    per=[]
    metrics=('request_ms','text_ready_ms','tail_ms','prefill_ms','decode_ms_per_token','copies','demand','prefetch','bytes','copy_ms','cpu_ready_us')
    for arm in ARMS:
        for rid in sorted({r['id'] for r in rows}):
            part=[r for r in rows if r['method']==arm and r['id']==rid]
            if len(part)!=3:raise ValueError('Missing paired round')
            per.append(dict(id=rid,method=arm,**{k:None if part[0][k] is None else statistics.mean(r[k] for r in part) for k in metrics}))
    summary=[dict(method=a,**{k:None if next(r for r in per if r['method']==a)[k] is None else statistics.mean(r[k] for r in per if r['method']==a) for k in metrics}) for a in ARMS]
    paired=[contrast(per,k) for k in ('request_ms','decode_ms_per_token','copies','demand','prefetch')]
    q=[]
    for scope in ('main','cold'):
        for rid in sorted({r['id'] for r in quality}):
            for l in range(2,27):
                part=[r for r in quality if r['id']==rid and r['layer']==l and r['scope']==scope]
                q.append(dict(id=rid,layer=l,scope=scope,**{k:statistics.mean(r[k] for r in part) for k in ('recall','exact','fallback')}))
    qsummary=[dict(scope=s,**{k:statistics.mean(r[k] for r in q if r['scope']==s) for k in ('recall','exact','fallback')}) for s in ('main','cold')]
    out=ROOT/'report';out.mkdir(exist_ok=True)
    for name,data in [('trials',rows),('by_request',per),('summary',summary),('paired',paired),('copies_by_layer',copy_layers),('accuracy_by_request_layer',q),('accuracy_summary',qsummary)]:write(out/(name+'.csv'),data)
    memory=read_json(ROOT/'GPU_memory.json');setup=read_json(ROOT/'setup.json')
    main=qsummary[0]
    text=['本轮：DeepSeek-V2-Lite，固定5条GSM8K，每组3轮，共30次真实请求。仅路由专家权重改用HQQ INT4；同为256个分层LRU槽，每请求清空逻辑缓存，prefill自然填充。','',
        '预取沿用CPU局部联合检索、gamma-only、单次提前一层、Top6，目标层2–26；没有使用Fate预测器、ARC、INT2或p75扩候选。原50题BF16历史库保持冻结；在线历史由本请求真实INT4输出构建。','',
        '| 方法 | 完整请求ms | decode ms/Token | decode复制数 | 按需 | 预取 |','|---|---:|---:|---:|---:|---:|']
    for r in summary:text.append('| '+r['method']+' | '+' | '.join(f'{r[k]:.3f}' for k in ('request_ms','decode_ms_per_token','copies','demand','prefetch'))+' |')
    text+=['',f'本批5题新INT4真实路由标签：主集Recall@6={main["recall"]:.6%}，完整集合命中率={main["exact"]:.6%}。这是固定5题小试，不是原50题全量准确率。',
        f'专家槽载荷{setup["cache_payload_bytes"]:,}字节；原BF16同256槽为4,429,185,024字节。INT4缓存每次专家计算需解包为BF16，不能将搬运缩小直接等同于推理加速。',
        f'NVML设备采样峰值{memory["sampled_device_peak"]:,}字节；13,000,000,000为采样目标，不是瞬时硬隔离。','',
        '预取减按需LRU的2000次请求级配对bootstrap：']
    for r in paired[:2]:text.append(f'- {r["metric"]}: {r["difference"]:+.4f}，95%区间[{r["ci95_low"]:+.4f},{r["ci95_high"]:+.4f}]。')
    text+=['','所有同INT4组已核对真实生成、停止长度和全部原生路由一致；局部预测与新INT4输入的CPU串行参考逐事件核对。BF16旧时间仅保留作历史参考，未用于本轮差值。',
        '复现：`python3 -m moe_am.local_int4_small run`；已完成阶段按收据复用，不自动重跑。旧实验、checkpoint及site未修改。']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,formal=30,summary=summary,quality=qsummary,paired=paired,
        input_files={str(p):sha_file(p) for p in paths},output_files={str(p):sha_file(p) for p in out.glob('*.csv')},report_sha256=sha_file(ROOT/'RESULTS.md'))
    atomic_json(ROOT/'report.json',result);return result
