"""Only new, matched live measurements; Fate prediction core, not full system."""
import gzip
import json
import statistics
from collections import defaultdict
from .common import atomic_json, read_json, sha_file, now
from .fate_small import ROOT, ARMS

CONTRASTS=(('local_minus_lru',{'local_prefetch':1,'lru_demand':-1}),
           ('fate_minus_lru',{'fate_prefetch':1,'lru_demand':-1}),
           ('fate_minus_local',{'fate_prefetch':1,'local_prefetch':-1}))


def report():
    from . import cache_ablation_report as old
    saved=old.ARMS,old.CONTRASTS;old.ARMS,old.CONTRASTS=ARMS,CONTRASTS
    evidence,rows,layers,memory,native,signatures={},[],[],[],{},{}
    checks=defaultdict(int);quality=[]
    try:
        _,requests,local_refs=old._references(ROOT,evidence)
        fate_refs={}
        for rid in requests:
            p=ROOT/'timing/fate_reference'/(rid.split(':')[-1]+'.jsonl.gz')
            old._bind(p,evidence)
            with gzip.open(p,'rt') as f:part=[json.loads(x) for x in f]
            fate_refs[rid]={(r['decode_step'],r['target_layer']):(None,None,tuple(sorted(r['predicted_experts']))) for r in part}
        trials,_=old._sealed_trials(ROOT/'timing','pilot',evidence)
        if len(trials)!=45:raise ValueError('Need 45 new formal requests')
        for raw,detail,_ in trials:
            row,part,truth,signature=old.flatten_trial(raw,detail)
            rid,arm=raw['request_id'],raw['arm']
            real=raw['generated_token_ids'],raw['stop_reason'],raw['native_expert_sha256'],truth
            if real[:2]!=(requests[rid]['generated_token_ids'],requests[rid]['stop_reason']):raise ValueError('Native generation changed')
            if rid in native and native[rid]!=real:raise ValueError('Native route changed between arms')
            native[rid]=real
            if signature:
                expected=fate_refs[rid] if arm=='fate_prefetch' else local_refs[rid]
                if signature!=expected:raise ValueError('CPU reference or prediction changed')
                key=arm,rid
                if key in signatures and signatures[key]!=signature:raise ValueError('Prediction differs across repeats')
                if key not in signatures:
                    for l in range(2,27):
                        for scope,steps in (('main',range(1,64)),('cold',range(1))):
                            overlaps=[len(set(signature[t,l][2])&truth[t,l]) for t in steps]
                            quality.append(dict(arm=arm,request_id=rid,layer=l,scope=scope,
                                recall=statistics.mean(x/6 for x in overlaps),exact=statistics.mean(x==6 for x in overlaps),events=len(overlaps)))
                signatures[key]=signature;checks[arm]+=len(signature)
            rows.append(row);layers.extend(part);memory.append(old.memory_observations(raw))
        per_request,summary,paired=old.aggregate_trials(rows)
    finally:old.ARMS,old.CONTRASTS=saved
    by_request=[]
    for arm in ('local_prefetch','fate_prefetch'):
        for rid in requests:
            for scope in ('main','cold'):
                p=[r for r in quality if r['arm']==arm and r['request_id']==rid and r['scope']==scope]
                by_request.append(dict(arm=arm,request_id=rid,scope=scope,recall=statistics.mean(r['recall'] for r in p),
                    exact=statistics.mean(r['exact'] for r in p)))
    quality_summary=[]
    for arm in ('local_prefetch','fate_prefetch'):
        for scope in ('main','cold'):
            p=[r for r in by_request if r['arm']==arm and r['scope']==scope]
            quality_summary.append(dict(arm=arm,scope=scope,requests=len(p),recall=statistics.mean(r['recall'] for r in p),
                exact=statistics.mean(r['exact'] for r in p)))
    qpaired=[]
    for scope in ('main','cold'):
        p=[r for r in by_request if r['scope']==scope]
        for metric in ('recall','exact'):
            qpaired.append(dict(scope=scope,metric=metric,**old.paired_contrast(p,{'fate_prefetch':1,'local_prefetch':-1},metric)))
    out=ROOT/'report';out.mkdir(exist_ok=True)
    for name,part in (('timing_by_trial',rows),('timing_by_request',per_request),('timing_summary',summary),
                      ('paired_contrasts',paired),('copies_by_layer',layers),('memory',memory),
                      ('accuracy_by_request_layer',quality),('accuracy_by_request',by_request),
                      ('accuracy_summary',quality_summary),('accuracy_paired',qpaired)):
        old._write_csv(out/(name+'.csv'),part)
    labels={'lru_demand':'分层LRU按需','local_prefetch':'局部联合检索＋预取','fate_prefetch':'Fate CPU核心＋预取'}
    lines=['本轮固定5条旧GSM8K，每方法3轮，共45次真实请求。所有性能数字为本轮实测，旧耗时未混入。','',
        '只隔离Fate预测核心：源层真实RMSNorm输出，经异步D2H交给单CPU worker，直接执行下一层FP32 Gate、softmax及Top-6。'
        '无历史检索、目标RMSNorm或gamma。Local保留原50题留一历史和单次提前一层联合检索。','',
        '三组均为BF16原生DeepSeek-V2-Lite、256分层LRU槽、pinned CPU专家、冷逻辑缓存与需求优先。'
        'Fate从E1触发，Local从E0触发，源时点差异属于被测方法。每目标只预测一次，CPU收到ID为预测结束。','',
        '| 方法 | 完整请求ms | decode ms/Token | CPU-ready预测均值μs | CPU worker均值μs | 按需复制 | 预取复制 | 总复制 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        fields=('request_ms','decode_ms_per_token','cpu_ready_latency_us','cpu_worker_through_ready_us',
                'decode_physical_demand_transfers','decode_physical_prefetch_transfers','decode_physical_transfers')
        lines.append('| '+labels[r['arm']]+' | '+' | '.join('未测' if r.get(k) is None else f'{r[k]:.3f}' for k in fields)+' |')
    lines+=['','| 方法 | 主集Recall@6 | 主集完整命中率 |','|---|---:|---:|']
    for r in quality_summary:
        if r['scope']=='main':lines.append(f"| {labels[r['arm']]} | {r['recall']:.4%} | {r['exact']:.4%} |")
    lines+=['','| 时延配对差值 | 指标 | 差值 | 请求级95%区间 |','|---|---|---:|---|']
    for r in paired:
        if r['metric'] in ('request_ms','decode_ms_per_token'):
            lines.append(f"| {r['contrast']} | {r['metric']} | {r['delta']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] |")
    lines+=['',f'45次生成Token、停止原因和真实专家选择一致；Local核对原CPU参考{checks["local_prefetch"]}事件，'
        f'Fate核对本轮真实源Norm输入参考{checks["fate_prefetch"]}事件。6次真实smoke及3次8decode预热独立于正式计时。',
        '准确率仅为本轮固定5题，主集排除decode0；重复运行不增加独立请求数。先题内平均3轮，再5题等权；'
        '2000次请求配对bootstrap/seed17，仅描述本机这五题。',
        'CPU-ready时延包含D2H和排队；worker时延包含D2H等待、CPU计算及ID交付。完整请求含尾部排空。'
        'copy流Event和acquire墙钟不能直接相加解释全部因果开销。输入分别为Fate25向量/Token、Local53向量/Token，实际协议计数已保存。',
        '这是Fate预测核心的固定Top-6/BF16适配，不是完整论文复现：未引入ARC、浅层偏置配额、INT2/4、按时间预算选择Top-N、跨请求热缓存。'
        '三组保留相同公共50题历史和额外Fate输入槽，按需组不执行预测；不是最小内存部署对比。'
        '额外Fate GPU与pinned槽各6,553,600字节，Gate借用原CPU FP32权重，无新增权重副本。',
        '13 GB为显存采样目标，非瞬时硬隔离。CPU RSS/PSS与cgroup分别记录，不混用。'
        '无新策略自动启用，默认保留分层LRU；site及旧结果未修改。',
        '复现：`python3 -m moe_am.fate_small run`；已封存请求按收据复用。来源与适配差异见'
        '`/opt/moe/project/docs/fate_reproduction_review_20261111/REVIEW.md`。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    result=dict(passed=True,at=now(),trials=45,prediction_checks=dict(checks),native_equality=True,inputs=evidence,
                outputs={p.name:sha_file(p) for p in out.iterdir() if p.name!='complete.json'},report_sha256=sha_file(ROOT/'RESULTS.md'))
    atomic_json(out/'complete.json',result);return result
