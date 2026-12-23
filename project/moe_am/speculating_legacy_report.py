"""Retained optimized controls are the primary comparison with our system."""
import statistics
from .common import atomic_json,read_json,sha_file
from .speculating_report import paired,write


def report():
    from .speculating_experts import ROOT,read
    root=ROOT/'optimized_controls';paths=sorted((root/'timing').glob('*.json.gz'))
    if len(paths)!=45:raise ValueError('Expected45 retained-control requests')
    rows=[]
    for path in paths:
        r=read(path);copies=[t for t in r['transfers'] if t['phase']=='decode']
        rows.append(dict(id=r['id'],method=r['method'],round=r['round'],request_ms=r['request_ms'],
            decode_ms_per_token=None if not r['decode_steps'] else r['decode_ms']/r['decode_steps'],
            decode_steps=r['decode_steps'],copies=len(copies),demand=sum(x['kind']=='demand' for x in copies),
            prefetch=sum(x['kind']=='prefetch' for x in copies)))
    per=[];metrics=('request_ms','decode_ms_per_token','decode_steps','copies','demand','prefetch')
    for m in ('optimized_lru','optimized_local','router_spec'):
        for rid in sorted({r['id'] for r in rows}):
            pp=[r for r in rows if r['method']==m and r['id']==rid]
            if len(pp)!=3:raise ValueError('Missing repeat')
            per.append(dict(id=rid,method=m,**{k:None if pp[0][k] is None else statistics.mean(p[k] for p in pp) for k in metrics}))
    summary=[dict(method=m,**{k:None if next(r for r in per if r['method']==m)[k] is None else statistics.mean(r[k] for r in per if r['method']==m) for k in metrics}) for m in ('optimized_lru','optimized_local','router_spec')]
    pairs=[paired(per,a,b,k) for a,b in [('optimized_local','optimized_lru'),('router_spec','optimized_lru'),('router_spec','optimized_local')] for k in ('request_ms','decode_ms_per_token','copies')]
    out=root/'report';out.mkdir(exist_ok=True)
    for name,data in [('trials',rows),('by_request',per),('summary',summary),('paired',pairs)]:write(out/(name+'.csv'),data)
    text=['这张表是与我们现有优化实现的主要性能对照。同一worker、同一5题、每方法3轮；LRU和局部预取直接调用原来的GPU事件交接、排序LRU、完成事件复用和C++专家提交路径。没有把简化版LRU当作既有最佳基线。','',
        '| 方法 | 完整请求ms | decode ms/Token | 实际decode数 | decode复制 |','|---|---:|---:|---:|---:|']
    for r in summary:text.append('| '+r['method']+' | '+' | '.join('NA' if r[k] is None else f'{r[k]:.3f}' for k in ('request_ms','decode_ms_per_token','decode_steps','copies'))+' |')
    text+=['','router_spec是论文双缓冲推测执行；其真实专家选择和生成允许改变。LRU与局部方法保持原生生成及路由。它们的有效权重缓存策略不同，因此该表衡量完整系统适配，不能将差异只归因于路由预测器。',
        '主实验七组保留为机制对照；其中通用LRU封装会在CPU等待H2D完成，而旧优化实现将依赖交给GPU流，两者不能混用。主实验论文式按需与论文推测执行仍使用同一双缓冲实现，可进行自身对照。','',
        '局部预取保留全部原始预测规则、留一历史库和在线截止；逐事件校验由原冻结实现执行。新GPU位宽为论文BF16，无INT4解包。','',
        '复现：python3 -m moe_am.speculating_legacy_controls run。源代码未覆盖任何旧实验。']
    (root/'RESULTS.md').write_text('\n'.join(text)+'\n')
    result=dict(passed=True,trials=45,summary=summary,paired=pairs,
        inputs={str(p):sha_file(p) for p in paths},outputs={str(p):sha_file(p) for p in out.glob('*.csv')},report_sha256=sha_file(root/'RESULTS.md'))
    atomic_json(root/'report.json',result);return result
