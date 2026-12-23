"""Request/layer-equal paired summaries from sealed prediction events only."""
from __future__ import annotations
from collections import defaultdict
import csv
import gzip
import json
import random
import statistics as st
from .common import atomic_json,now,read_json,sha_file
from .local_split_prediction import ROOT,complete,verify

def csv_write(path,rows):
    if not rows:raise ValueError('Empty report table')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bootstrap(values,draws=2000):
    from .gamma_async_report import quantile
    if len(set(values))==1:return values[0],values[0]
    rng=random.Random(17);samples=[st.mean(rng.choices(values,k=len(values))) for _ in range(draws)]
    return quantile(samples,.025),quantile(samples,.975)

def report():
    c=verify();stage=complete('accuracy')
    if stage is None:raise ValueError('Full fifty-request accuracy required')
    buckets=defaultdict(lambda:[0.,0.,0.,0.,0.,0.,0.,0.]);source={};event_count=defaultdict(int)
    for request in stage['requests_receipts'] if 'requests_receipts' in stage else read_json(ROOT/stage['attempt']/'summary.json')['requests_receipts']:
        rid=request['request_id'];folder=ROOT/'accuracy/requests'/__import__('moe_am.common',fromlist=['digest']).digest(rid)[:24]
        for mode in ('joint','split'):
            path=folder/(mode+'.events.jsonl.gz');source[str(path)]=sha_file(path)
            with gzip.open(path,'rt') as f:
                for line in f:
                    e=json.loads(line);key=(mode,rid,e['target_layer'],e['scope']);b=buckets[key]
                    b[0]+=e['recall_at_6'];b[1]+=int(e['exact_set']);b[2]+=e['attention']['fallback_reason'] is not None
                    b[3]+=e['ffn']['fallback_reason'] is not None;b[4]+=e['global_fallback_reason'] is not None
                    b[5]+=e['same_history_row'] is False;b[6]+=e['same_history_row'] is not None;b[7]+=1
                    event_count[mode]+=1
    rows=[];by_req=defaultdict(list);by_layer=defaultdict(list)
    for (mode,rid,l,scope),b in sorted(buckets.items()):
        n=b[7];row={'method':mode,'request_id':rid,'target_layer':l,'scope':scope,'events':int(n),
            'recall_at_6':b[0]/n,'exact_set':b[1]/n,'attention_fallback_rate':b[2]/n,'ffn_fallback_rate':b[3]/n,
            'global_fallback_rate':b[4]/n,'different_rows_rate_among_both_success':b[5]/b[6] if b[6] else None}
        rows.append(row);by_req[mode,rid,scope].append(row);by_layer[mode,l,scope].append(row)
    if any(event_count[m]!=83200 for m in ('joint','split')):raise ValueError('Expected 50 * 64 * 26 prediction events per method')
    metrics=('recall_at_6','exact_set','attention_fallback_rate','ffn_fallback_rate','global_fallback_rate')
    layer_rows=[]
    for (mode,l,scope),vals in sorted(by_layer.items()):
        if len(vals)!=50:raise ValueError('Missing per-layer request')
        layer_rows.append({'method':mode,'target_layer':l,'scope':scope,'requests':len(vals),
            'events':sum(x['events'] for x in vals),**{k:st.mean(x[k] for x in vals) for k in metrics}})
    request_rows=[];lookup={}
    ranges={'layer1':[1],'common_2_26':list(range(2,27)),'all_1_26':list(range(1,27)),
            'observation_2':[2],'observation_12':[12],'observation_25':[25]}
    for (mode,rid,scope),vals in sorted(by_req.items()):
        for name,layers in ranges.items():
            chosen=[x for x in vals if x['target_layer'] in layers]
            if len(chosen)!=len(layers):raise ValueError('Incomplete layer scope')
            r={'method':mode,'request_id':rid,'scope':scope,'layer_range':name,'layers':len(layers),
                'events':sum(x['events'] for x in chosen),**{k:st.mean(x[k] for x in chosen) for k in metrics}}
            request_rows.append(r);lookup[mode,rid,scope,name]=r
    summaries=[];paired=[];paired_layers=[];ids=sorted({k[1] for k in by_req})
    for scope in ('main','cold_start'):
        for name in ranges:
            for mode in ('joint','split'):
                vals=[lookup[mode,r,scope,name] for r in ids]
                summaries.append({'method':mode,'scope':scope,'layer_range':name,'requests':50,
                    'events':sum(x['events'] for x in vals),**{k:st.mean(x[k] for x in vals) for k in metrics}})
            for metric in metrics:
                diffs=[lookup['split',r,scope,name][metric]-lookup['joint',r,scope,name][metric] for r in ids]
                lo,hi=bootstrap(diffs)
                paired.append({'scope':scope,'layer_range':name,'metric':metric,'split_minus_joint':st.mean(diffs),
                    'ci95_low':lo,'ci95_high':hi,'bootstrap_requests':50,'bootstrap_draws':2000})
        for l in range(1,27):
            for metric in metrics:
                diffs=[]
                for rid in ids:
                    a=next(x for x in by_req['joint',rid,scope] if x['target_layer']==l)
                    b=next(x for x in by_req['split',rid,scope] if x['target_layer']==l)
                    diffs.append(b[metric]-a[metric])
                lo,hi=bootstrap(diffs)
                paired_layers.append({'scope':scope,'target_layer':l,'metric':metric,'split_minus_joint':st.mean(diffs),
                    'ci95_low':lo,'ci95_high':hi,'bootstrap_requests':50,'bootstrap_draws':2000})
    out=ROOT/'report';out.mkdir(exist_ok=True);outputs=[]
    for name,data in (('accuracy_by_request_layer.csv',rows),('accuracy_by_request.csv',request_rows),
                      ('accuracy_by_layer.csv',layer_rows),('summary.csv',summaries),('paired_differences.csv',paired),
                      ('paired_by_layer.csv',paired_layers)):
        p=out/name;csv_write(p,data);outputs.append(p)
    text=['# 局部跨层预测：首层扩展与分支独立检索','',
        '50条已有 GSM8K 真实轨迹；gamma-only；目标层1–26。旧联合方法的2–26层已逐事件复现。首层使用a0和当前Token embedding，两个方法都采用相同首层输入；该层属于新增扩展。',
        '独立法用a路取未来a、FFN/embedding路取未来FFN，允许不同历史行。失败分支置零，成功分支保留。模型真实前向不受预测影响。','',
        '|层范围（主集）|联合 Recall@6|独立 Recall@6|差值及95%区间（百分点）|联合完整命中|独立完整命中|',
        '|---|---:|---:|---|---:|---:|']
    for name in ranges:
        a=next(x for x in summaries if x['method']=='joint' and x['scope']=='main' and x['layer_range']==name)
        b=next(x for x in summaries if x['method']=='split' and x['scope']=='main' and x['layer_range']==name)
        d=next(x for x in paired if x['scope']=='main' and x['layer_range']==name and x['metric']=='recall_at_6')
        text.append(f"|{name}|{a['recall_at_6']*100:.4f}%|{b['recall_at_6']*100:.4f}%|{d['split_minus_joint']*100:+.4f} [{d['ci95_low']*100:+.4f},{d['ci95_high']*100:+.4f}]|{a['exact_set']*100:.4f}%|{b['exact_set']*100:.4f}%|")
    text+=['','物理层从0开始；第0层为dense，不作为路由准确率目标。主集排除首decode，各方法81,900事件；首步1,300事件单列。先请求内逐层平均，再请求等权，50请求2000次配对bootstrap。',
        '第2、12、25层是评分展示点，不改变提前触发时点；1–26层完整曲线保留在CSV。历史库留一且相互重叠，区间仅描述这批数据，不宣称新增独立泛化证据。',
        '本轮没有性能、GC对照、异步预测或预取实验；不引用旧耗时作为新测量。新增首层索引字节及共用索引证明见各GPU阶段index_memory.json。',
        '首层embedding是静态Token表示，同词Token可产生同分；按固定请求ID/位置选行，不利用真值打破并列。旧源码、模型、轨迹与结果保持只读。']
    p=out/'summary.md';p.write_text('\n'.join(text)+'\n');outputs.append(p)
    p=out/'source_inputs.json';atomic_json(p,{'identity':c['identity'],'source_sha256':sha_file(__file__),'inputs':source,'completed_at':now()});outputs.append(p)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for axis,metric,label in ((axes[0],'recall_at_6','Recall@6 (%)'),(axes[1],'exact_set','Exact Top-6 set (%)')):
        for mode,color in (('joint','#3565ad'),('split','#d4652a')):
            vals=sorted([x for x in layer_rows if x['method']==mode and x['scope']=='main'],key=lambda x:x['target_layer'])
            axis.plot([x['target_layer'] for x in vals],[x[metric]*100 for x in vals],'-o',ms=3,color=color,label=mode)
            for x in vals:
                if x['target_layer'] in (2,12,25):axis.plot(x['target_layer'],x[metric]*100,'o',ms=7,mfc='white',mec=color)
        for x in (2,12,25):axis.axvline(x,color='gray',ls=':',lw=.8)
        axis.set_ylabel(label);axis.grid(alpha=.2);axis.legend()
    axes[1].set_xlabel('Physical target layer (0-based)');axes[1].set_xticks(list(range(1,27)))
    fig.suptitle('GSM8K / 50 requests / gamma-only / decode step >= 1\nLayer 1 uses embedding + a0; highlighted layers: 2, 12, 25')
    fig.tight_layout()
    for suffix in ('png','pdf'):
        p=out/('accuracy_by_layer.'+suffix);fig.savefig(p,dpi=160);outputs.append(p)
    plt.close(fig)
    return outputs
