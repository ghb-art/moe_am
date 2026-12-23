"""Actual full-component paper adaptation: same-round count/time/quality tables."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,statistics
from .common import atomic_json,sha_file,read_json,now


def report(root):
    from .cache_ablation_report import _write_csv,paired_contrast
    seal=read_json(root/'measure_complete.json');rows=[];quality=[];generations={};bindings={}
    for record in seal['trials']:
        p=Path(record['path'])
        if sha_file(p)!=record['sha256']:raise ValueError('Measured request changed')
        bindings[str(p)]=record['sha256']
        with gzip.open(p,'rt') as f:r=json.load(f)
        method=r['method'];d=r['decode_steps'];copies=[x for x in r['transfers'] if x['phase']=='decode']
        demand=[x for x in r['computations'] if x['phase']=='decode']
        if len(demand)!=156*d:raise ValueError('Actual native decode experts missing')
        if method=='lod' and len(copies)!=156*d:raise ValueError('LoD unexpectedly reused expert weights')
        if any(x['bits']!=4 for x in copies):raise ValueError('Decode used INT2')
        ready=[x for x in r['predictions'] if x['phase']=='decode']
        cpu=[(x['consumer_ready_ns']-x['enqueued_ns'])/1000 for x in ready]
        row=dict(method=method,arm=method,request_id=r['id'],round=r['round'],decode_steps=d,
            request_ms=r['request_ms'],prefill_ms=r['prefill_ms'],decode_ms_per_token=r['decode_ms']/d if d else None,
            tail_ms=r['tail_ms'],cpu_ready_us=statistics.mean(cpu) if cpu else None,
            decode_copies=len(copies),demand_copies=sum(x['kind']=='demand' for x in copies),prefetch_copies=sum(x['kind']=='prefetch' for x in copies),
            decode_copy_bytes=sum(x['bytes'] for x in copies),ready_accesses=sum(x['state']=='ready' for x in demand),
            demand_acquire_ms=sum(x['acquire_ns'] for x in demand)/1e6,prefill_int2_copies=sum(x['phase']=='prefill' and x['bits']==2 for x in r['transfers']),
            gpu_peak_allocated=r['gpu_peak_allocated'],gpu_peak_reserved=r['gpu_peak_reserved'],queue_peak=r['queue_peak'])
        rows.append(row)
        generation=r['generated_token_ids'],r['stop_reason']
        k=(r['id'],'q4_identical_math') if method in ('lod','lru') else (r['id'],'fate',r['round'])
        if k in generations and generations[k]!=generation:raise ValueError('LoD and LRU quantized computation differ')
        generations[k]=generation
        actual={(x['step'],x['layer']):set(x['ids'][0]) for x in r['truth'] if x['phase']=='decode'}
        for pred in ready:
            true=actual[pred['step'],pred['target']]
            for scope in ('main' if pred['step'] else 'cold',):
                quality.append(dict(method=method,request_id=r['id'],round=r['round'],scope=scope,layer=pred['target'],step=pred['step'],
                    top6_recall=len(true&set(pred['top6']))/6,p75_recall=len(true&set(pred['p75_ids']))/6,
                    planned_recall=len(true&set(pred['planned_ids']))/6,p75_count=len(pred['p75_ids']),planned_count=len(pred['planned_ids']),
                    late=pred['late_at_delivery']))
    if len(rows)!=45 or len({(r['method'],r['request_id'],r['round']) for r in rows})!=45:raise ValueError('Need45 formal requests')
    metrics=[k for k in rows[0] if k not in ('method','arm','request_id','round')]
    per=[]
    for method in ('lod','lru','fate'):
        for rid in sorted({r['request_id'] for r in rows}):
            part=[r for r in rows if r['method']==method and r['request_id']==rid]
            entry=dict(arm=method,method=method,request_id=rid)
            for k in metrics:entry[k]=statistics.mean(r[k] for r in part) if all(r[k] is not None for r in part) else None
            per.append(entry)
    summary=[]
    for m in ('lod','lru','fate'):
        part=[r for r in per if r['method']==m];entry=dict(method=m)
        for k in metrics:entry[k]=statistics.mean(r[k] for r in part) if all(r[k] is not None for r in part) else None
        summary.append(entry)
    pairs=[]
    for baseline in ('lod','lru'):
        for metric in ('request_ms','decode_ms_per_token','decode_copies','demand_copies'):
            pairs.append(dict(baseline=baseline,metric=metric,**paired_contrast(per,{'fate':1,baseline:-1},metric)))
    by_layer=[]
    for layer in sorted({x['layer'] for x in quality}):
        part=[x for x in quality if x['layer']==layer and x['scope']=='main']
        per_req=[{k:statistics.mean(x[k] for x in part if x['request_id']==rid) for k in ('top6_recall','p75_recall','planned_recall','late')}
            for rid in sorted({x['request_id'] for x in part})]
        by_layer.append(dict(layer=layer,**{k:statistics.mean(x[k] for x in per_req) for k in per_req[0]}))
    out=root/'report';out.mkdir(exist_ok=True)
    for name,data in (('requests',rows),('by_request',per),('summary',summary),('paired',pairs),('quality_events',quality),('quality_layers',by_layer)):
        _write_csv(out/(name+'.csv'),data)
    setup=read_json(root/'setup.json');budget=read_json(root/'calibration_budget.json');cal=read_json(root/'calibration_quality.json')
    text=['本轮使用DeepSeek-V2-Lite与同一5条GSM8K、3轮，共45次真实请求。三个方法均实测；旧BF16时间未混入。','',
        '完整Fate适配包含：CPU异步下一层Gate；严格75分位候选；本机离线时间预算n；HQQ INT4专家缓存；prefill低负载INT2；分层ARC；前4个MoE层优先完整缓存；块内跨请求缓存保留；prefill就绪专家优先计算。',
        '原论文模型为DeepSeekMoE16B，本机固定DeepSeek-V2-Lite和L20、13e9显存采样目标；这属于算法全组件适配，硬件/模型/提示长度与论文原评测不同。',
        f'实际可缓存{setup["slots"]}个INT4专家；离线n={budget["prefetch_n"]}；MMLU-dev32校准所选INT2 Token工作量比例p={cal["selected_int2_rate"]}。'
        '75分位覆盖与时间预算后覆盖分别报告，不能把扩大候选后的覆盖率叫作固定Top6准确率。','',
        '| 方法 | 完整请求ms | decode ms/Token | decode总复制 | 按需复制 | 预取复制 | CPU-ready μs |','|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        text.append('| '+r['method']+' | '+' | '.join('NA' if r[k] is None else f'{r[k]:.3f}' for k in ('request_ms','decode_ms_per_token','decode_copies','demand_copies','prefetch_copies','cpu_ready_us'))+' |')
    text+=['','LoD不保留专家权重；LRU使用同量化位宽与同字节容量、层间均分；Fate使用浅层优先ARC及混合prefill。每轮方法块顺序轮换，块内5请求保持热缓存；新块初始化和8decode预热在计时外，均记录。',
        '全组真实Gate保持原生，计算的是同一checkpoint量化后的真实专家，而不是用预测ID替代实际路由。'
        '量化、prefill专家加法顺序变化可能导致Fate与BF16/INT4基线的生成不同；不能继续沿用旧BF16专家标签。LoD与LRU的同INT4数学路径已核对生成一致。',
        '按每请求先平均3轮，再5请求等权。2000次请求配对bootstrap仅描述本机这5题。自然EOS导致的长度差异单列decode_steps，完整请求不能脱离长度解释。',
        'MMLU校准只用32题，1个百分点条件为样本观测门槛，不能宣称总体任务质量损失不超过1%。没有用5条计时题选择量化比例。',
        'HQQ optimize=True实现与固定Fate公开代码的min/max量化不同，按论文采用官方HQQ；公开源码中的CPU实际在GPU、INT2默认加载、ARC更新和跨流依赖问题已修正。'
        'p75∩预算是本轮将§4.2与§4.3同时落实的明确实现，原公开代码仅使用预算TopN。',
        'GPU数据包含真实INT4/INT2打包与元数据、快照、KV与反量化临时空间；13GB为采样目标而非瞬时硬隔离。解量化、输入D2H、专家H2D、CPU排队和尾部排空全部计入。',
        '复现：`python3 -m moe_am.fate_paper run`。site及旧源码、权重文件、旧报告均不修改。']
    (root/'RESULTS.md').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,at=now(),trials=45,inputs=bindings,report_sha256=sha_file(root/'RESULTS.md'),outputs={p.name:sha_file(p) for p in out.iterdir() if p.name!='complete.json'})
    atomic_json(out/'complete.json',result);return result
