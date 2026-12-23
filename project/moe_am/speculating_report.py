"""Reports adapted paper components, same-round comparison and scope limits."""
from pathlib import Path
import csv,gzip,json,random,statistics
from .common import atomic_json,read_json,sha_file


def write(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def paired(rows,a,b,key):
    left={r['id']:r[key] for r in rows if r['method']==a and r[key] is not None}
    right={r['id']:r[key] for r in rows if r['method']==b and r[key] is not None}
    ids=sorted(set(left)&set(right));delta=[left[i]-right[i] for i in ids];rng=random.Random(17)
    if not delta:return dict(a=a,b=b,metric=key,n=0,difference=None,low=None,high=None)
    bootstrap=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(2000))
    return dict(a=a,b=b,metric=key,n=len(ids),difference=statistics.mean(delta),low=bootstrap[49],high=bootstrap[1949])


def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out


def overlap(a,b):
    a,b=union(a),union(b);i=j=0;total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total


def report():
    from .speculating_experts import ROOT,ARMS,read
    out=ROOT/'report';out.mkdir(exist_ok=True)
    raw=[read(p) for p in sorted((ROOT/'timing').glob('*.json.gz'))]
    if len(raw)!=105:raise ValueError('Missing formal request trials')
    rows=[]
    for r in raw:
        c=[x for x in r['transfers'] if x['phase']=='decode']
        pp=r['predictions'];latencies=[(p.get('prediction_ns',(p.get('cpu_result_ready_ns',0)-p.get('enqueued_ns',0))))/1000 for p in pp]
        rows.append(dict(id=r['id'],method=r['method'],round=r['round'],decode_steps=r['decode_steps'],
            request_ms=r['request_ms'],prefill_ms=r['prefill_ms'],tail_ms=r['tail_ms'],
            decode_ms_per_token=None if not r['decode_steps'] else r['decode_ms']/r['decode_steps'],
            copies=len(c),demand=sum(x['kind']=='demand' for x in c),prefetch=sum(x['kind']=='prefetch' for x in c),
            bytes=sum(x['bytes'] for x in c),cpu_ready_us=None if not latencies else statistics.mean(latencies),
            GPU_allocated=r['gpu_allocated'],GPU_reserved=r['gpu_reserved'],GPU_peak=r['gpu_peak_allocated']))
    metrics=[k for k in rows[0] if k not in ('id','method','round')];per=[]
    for method in ARMS:
        for rid in sorted({r['id'] for r in rows}):
            p=[r for r in rows if r['method']==method and r['id']==rid]
            if len(p)!=3:raise ValueError('Missing repeat')
            per.append(dict(id=rid,method=method,**{k:None if p[0][k] is None else statistics.mean(x[k] for x in p) for k in metrics}))
    summary=[dict(method=m,**{k:None if next(x for x in per if x['method']==m)[k] is None else statistics.mean(x[k] for x in per if x['method']==m) for k in metrics}) for m in ARMS]
    pairs=[paired(per,a,b,k) for a,b in [('our_local','lru_demand'),('router_hint','lru_demand'),
        ('router_spec','paper_demand'),('estimator_spec','paper_demand'),('hybrid_spec','paper_demand'),
        ('router_spec','lru_demand'),('router_spec','our_local')] for k in ('request_ms','decode_ms_per_token','copies')]
    quality=[read_json(p) for p in sorted((ROOT/'quality').glob('*.json'))]
    qsummary=[dict(method=m,requests=len([r for r in quality if r['method']==m]),correct=sum(r['correct'] for r in quality if r['method']==m),
        accuracy=statistics.mean(r['correct'] for r in quality if r['method']==m)) for m in ('paper_demand','router_spec','estimator_spec','hybrid_spec')]
    accuracy=read_json(ROOT/'accuracy/complete.json')
    with (ROOT/'accuracy/by_request.csv').open() as f:
        accuracy_requests=[dict(r,recall=float(r['recall']),exact=float(r['exact'])) for r in csv.DictReader(f)]
    apairs=[paired([r for r in accuracy_requests if r['scope']=='main'],a,b,k)
        for a,b in [('router_default','source_norm'),('estimator','router_default'),('hybrid','router_default'),('router_default','our_local_reused')]
        for k in ('recall','exact')]
    contexts=[]
    for p in sorted((ROOT/'contexts').glob('*.json.gz')):
        r=read(p);contexts.append(dict(length=r['context_length'],trial=r['trial'],generation=r['generation'],method=r['method'],
            decode_steps=r['decode_steps'],TPOT=None if not r['decode_steps'] else r['decode_ms']/r['decode_steps'],request_ms=r['request_ms']))
    profiler=[]
    for path in sorted((ROOT/'profile').glob('*.json.gz')):
        with gzip.open(path,'rt') as f:trace=json.load(f)
        kernels=[];copies=[]
        for e in trace.get('traceEvents',[]):
            if e.get('ph')!='X' or not isinstance(e.get('dur'),(float,int)):continue
            interval=e.get('ts',0),e.get('ts',0)+e['dur'];cat=e.get('cat','');name=e.get('name','')
            if cat=='kernel':kernels.append(interval)
            if 'Memcpy HtoD' in name or cat=='gpu_memcpy' and ('HtoD' in name or 'H2D' in name):copies.append(interval)
        ku,cu=union(kernels),union(copies);kt=sum(b-a for a,b in ku);ct=sum(b-a for a,b in cu);joint=overlap(ku,cu)
        profiler.append(dict(method=path.name.split('.')[0],GPU_kernel_union_us=kt,H2D_union_us=ct,
            overlap_us=joint,H2D_overlap_fraction=None if not ct else joint/ct,
            kernel_events=len(kernels),H2D_events=len(copies),scope='separate8decode diagnostic includes prefill; not formal timing decomposition'))
    for name,data in [('requests',rows),('by_request',per),('summary',summary),('paired',pairs),('quality_examples',quality),('auxiliary_quality',qsummary),('routing_accuracy',accuracy['summary']),('routing_paired',apairs),('contexts',contexts),('profile_overlap',profiler)]:write(out/(name+'.csv'),data)
    # SVG only, per the user's persistent drawing preference.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (ROOT/'accuracy/by_request_layer.csv').open() as f:layerrows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(9,4))
    for method in ('source_norm','router_default','estimator','hybrid','our_local_reused'):
        values=[statistics.mean(float(r['recall']) for r in layerrows if r['method']==method and r['scope']=='main' and int(r['layer'])==l) for l in range(2,27)]
        ax.plot(range(2,27),values,label=method)
    ax.set(xlabel='Physical target layer',ylabel='Recall@6',ylim=(0,1),title='DeepSeek-V2-Lite / GSM8K50 / native trajectories');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'routing_by_layer.svg');plt.close(fig)
    setup=read_json(ROOT/'calibration/complete.json');training=read_json(ROOT/'calibration/training.json');capacity=read_json(ROOT/'context_precheck.json')
    text=['本轮为Speculating Experts在现有DeepSeek-V2-Lite/L20/13 GB采样目标上的组件适配，论文与代码固定版本已保存。原论文并未评估DeepSeek，且其主要比较对象没有本项目的长期LRU复用。','',
        '共同设置：BF16专家与计算、原生attention/共享分支/RMSNorm/Gate、greedy、batch1、相同5题/3轮、固定256槽物理arena。我们的局部方法保留CPU联合检索和原50题留一历史。论文组借用arena的前128槽形成2x64专家行缓冲，每层仅传输选中行、无跨层LRU复用。不要将不同有效缓存策略的差值叫作单独预测器收益。','',
        '| 方法 | 完整请求ms | decode ms/Token | 实际decode数 | decode复制/请求 |','|---|---:|---:|---:|---:|']
    for r in summary:text.append('| '+r['method']+' | '+' | '.join('NA' if r[k] is None else f'{r[k]:.3f}' for k in ('request_ms','decode_ms_per_token','decode_steps','copies'))+' |')
    text+=['','router_hint保持真实Gate，预测只预取；router_spec、estimator_spec、hybrid_spec执行前层预测的专家ID和混合权重，prefill和decode都适用，不补取原生Gate专家。真实模型生成允许改变；不能用生成一致作为推测执行的验收要求，也不能只拿请求变短当作加速。按实际decode数单列TPOT。','',
        '50题原生真实轨迹上的路由准确率（主集排除首decode，首步另表）：','',
        '| 方法 | Recall@6 | 完整集合命中率 |','|---|---:|---:|']
    for r in accuracy['summary']:
        if r['scope']=='main':text.append(f'| {r["method"]} | {r["recall"]:.4%} | {r["exact"]:.4%} |')
    text+=['','这张表是teacher-forced原生轨迹，不是自由推测生成中的真实专家命中率或任务准确率。我们的结果复用原CPU l1k6逐事件输出，其他方法在相同目标事件上计算。','',
        f'默认向量来自64条独立WildChat，共{setup["train_unique_tokens"]}个真实decode Token；另16条仅验证。训练估计器为{training["parameter_count"]:,}参数、20轮KL蒸馏，唯一训练Token仍仅{training["unique_train_tokens"]}，反复训练不能记为更多唯一Token。它是本地小规模试点，远小于论文4–5M训练Token；作者分支未发布训练脚本/模型权重，所缺超参数已在配置中明确设定，不能称原规模复现。Hybrid预先固定目标2/3层，无GSM结果选层。',
        '默认向量按专家被原生路由选中时的未加权输出计算，FP64求和、FP32保存；按当前使用的源专家权重组合。共享专家保留在真实计算，近似默认向量只覆盖路由专家，这项DeepSeek架构差异已单列。遵循DeepSeek原生Top6不重归一化，而原Qwen设置会归一化TopK。','',
        '辅助任务质量：复用原32条MMLU-dev，未用于本轮选参；不是论文六个原任务基准的完整复跑。','',
        '| 方法 | 正确/32 | 准确率 |','|---|---:|---:|']
    for r in qsummary:text.append(f'| {r["method"]} | {r["correct"]}/{r["requests"]} | {r["accuracy"]:.2%} |')
    text+=['','上下文长度预检与实际运行：']
    for c in capacity['points']:text.append(f'- {c["length"]} Token：'+('已运行3次生成x3轮，两组同轮对照。' if c['admitted'] else f'容量预检未通过，估计峰值{c["estimated_peak"]:,}字节，未启动该点。'))
    text+=['','性能与copy/compute重叠来自独立profiler：profile_overlap.csv按实际GPU kernel区间并集与H2D区间求交，不将CPU墙钟差当纯DMA时间。诊断包含prefill，不混入正式请求统计。',
        '论文使用YALIS、FlashAttention、编译/CUDA Graph及其他模型/硬件。本机保留已验证Transformers/eager与原C++专家提交，未更换模型、随机专家、软件版本或移除共享分支；因此测得的是此适配的端到端效果，不声称复现论文14%数值。',
        '复现：python3 -m moe_am.speculating_experts run。旧结果保持只读，所有新阶段按完整请求提交/恢复，平台需要GPU时仅退出本实验。图仅SVG。']
    (ROOT/'RESULTS.md').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,formal=105,summary=summary,paired=pairs,quality=qsummary,
        routing_accuracy=accuracy['summary'],profile=profiler,context_trials=len(contexts),
        outputs={str(p):sha_file(p) for p in out.glob('*')},report_sha256=sha_file(ROOT/'RESULTS.md'))
    atomic_json(out/'complete.json',result);return result
