"""Request-equal report for sealed DALI accuracy events."""
from __future__ import annotations
from collections import defaultdict
import csv
import gzip
import json
import random
import statistics

from .common import atomic_json,now,sha_file
from .dali_accuracy import ROOT,PREVIOUS,complete,verify

METHODS=('zero','fixed','online')
METRICS=('recall_at_6','exact_set','cosine','relative_l2')
RANGES={'layer1':[1],'common_2_26':list(range(2,27)),'all_1_26':list(range(1,27)),
        'observation_2':[2],'observation_12':[12],'observation_25':[25]}
PAIRS=(('fixed','zero'),('online','zero'),('online','fixed'))


def csv_write(path,rows):
    if not rows:raise ValueError('No report rows')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def bootstrap(values):
    rng=random.Random(17);samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000))
    def quant(q):
        x=q*(len(samples)-1);i=int(x);a=x-i
        return samples[i]*(1-a)+samples[min(i+1,len(samples)-1)]*a
    return quant(.025),quant(.975)


def report():
    c=verify();stage=complete('accuracy')
    if stage is None:raise ValueError('Complete accuracy stage required')
    buckets=defaultdict(lambda:{'n':0,**{k:0. for k in METRICS}});inputs={};seen=set()
    paths=sorted((ROOT/'accuracy/requests').glob('*/events.jsonl.gz'))
    if len(paths)!=50:raise ValueError('Fifty sealed requests required')
    for p in paths:
        inputs[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:
            for line in f:
                e=json.loads(line);rid=e['request_id'];l=e['target_layer'];scope=e['scope']
                key=(rid,e['decode_step'],l)
                if key in seen:raise ValueError('Duplicate event')
                seen.add(key)
                if set(e['methods'])!=set(METHODS):raise ValueError('Missing method')
                for method in METHODS:
                    b=buckets[method,rid,l,scope];b['n']+=1
                    for metric in METRICS:b[metric]+=float(e['methods'][method][metric])
    if len(seen)!=83200:raise ValueError('Expected 50*64*26 events')
    req_layer=[];by_key={};rids=sorted({x[1] for x in buckets})
    if len(rids)!=50:raise ValueError('Request identities incomplete')
    for (method,rid,l,scope),b in sorted(buckets.items()):
        expected=1 if scope=='cold_start' else 63
        if b['n']!=expected:raise ValueError('Unexpected decode scope count')
        row={'method':method,'request_id':rid,'target_layer':l,'scope':scope,'events':b['n'],
             **{k:b[k]/b['n'] for k in METRICS}}
        req_layer.append(row);by_key[method,rid,l,scope]=row
    layer_rows=[];request_rows=[];summary=[];paired=[];paired_layer=[]
    for method in METHODS:
        for scope in ('main','cold_start'):
            for l in range(1,27):
                rows=[by_key[method,rid,l,scope] for rid in rids]
                layer_rows.append({'method':method,'scope':scope,'target_layer':l,'requests':50,
                    'events':sum(x['events'] for x in rows),**{k:statistics.mean(x[k] for x in rows) for k in METRICS}})
            for label,layers in RANGES.items():
                for rid in rids:
                    rows=[by_key[method,rid,l,scope] for l in layers]
                    request_rows.append({'method':method,'request_id':rid,'scope':scope,'layer_range':label,
                        'events':sum(x['events'] for x in rows),**{k:statistics.mean(x[k] for x in rows) for k in METRICS}})
    req={(x['method'],x['request_id'],x['scope'],x['layer_range']):x for x in request_rows}
    for scope in ('main','cold_start'):
        for label in RANGES:
            for method in METHODS:
                vals=[req[method,rid,scope,label] for rid in rids]
                summary.append({'method':method,'scope':scope,'layer_range':label,'requests':50,
                    'events':sum(x['events'] for x in vals),**{k:statistics.mean(x[k] for x in vals) for k in METRICS}})
            for a,b in PAIRS:
                for metric in METRICS:
                    differences=[req[a,rid,scope,label][metric]-req[b,rid,scope,label][metric] for rid in rids]
                    lo,hi=bootstrap(differences)
                    paired.append({'scope':scope,'layer_range':label,'comparison':a+'_minus_'+b,'metric':metric,
                        'difference':statistics.mean(differences),'ci95_low':lo,'ci95_high':hi,'draws':2000,'requests':50})
        for l in range(1,27):
            for a,b in PAIRS:
                for metric in METRICS:
                    differences=[by_key[a,rid,l,scope][metric]-by_key[b,rid,l,scope][metric] for rid in rids]
                    lo,hi=bootstrap(differences)
                    paired_layer.append({'scope':scope,'target_layer':l,'comparison':a+'_minus_'+b,'metric':metric,
                        'difference':statistics.mean(differences),'ci95_low':lo,'ci95_high':hi,'draws':2000,'requests':50})
    out=ROOT/'report';out.mkdir(exist_ok=True);outputs=[]
    for name,data in (('accuracy_by_request_layer.csv',req_layer),('accuracy_by_request.csv',request_rows),
                      ('accuracy_by_layer.csv',layer_rows),('summary.csv',summary),
                      ('paired_differences.csv',paired),('paired_by_layer.csv',paired_layer)):
        p=out/name;csv_write(p,data);outputs.append(p)
    old_path=PREVIOUS/'report/summary.csv'
    with old_path.open() as f:old=list(csv.DictReader(f))
    old=[x for x in old if x['scope']=='main']
    p=out/'legacy_gamma_only_reference.csv';csv_write(p,old);outputs.append(p)
    lines=['# DALI Gate输入平均残差：GSM8K准确率','',
        'DeepSeek-V2-Lite Base；50条真实decode轨迹；原生BF16归一化后输入目标原生Gate。',
        '固定版使用排除当前请求及同源组的离线GSM8K历史，在线版额外使用本请求已经完整提交且u>=1的Token。',
        '源层0是dense，目标层1为单列扩展；主结果目标层2–26。主集排除首decode。','',
        '|范围|方法|Recall@6|完整命中|输入余弦|相对L2误差|',
        '|---|---|---:|---:|---:|---:|']
    for label in RANGES:
        for method in METHODS:
            x=next(z for z in summary if z['scope']=='main' and z['layer_range']==label and z['method']==method)
            lines.append(f"|{label}|{method}|{100*x['recall_at_6']:.4f}%|{100*x['exact_set']:.4f}%|{x['cosine']:.5f}|{x['relative_l2']:.5f}|")
    lines+=['','两种校正与零校正、在线与固定的请求级配对差值及2000次bootstrap区间见 paired_differences.csv。',
        '已有联合和独立检索gamma-only结果保存在 legacy_gamma_only_reference.csv；其路由口径不同，不能将跨方法差异直接归因于残差策略。',
        '论文使用独立WikiText校准，原文高负载预取指标基于工作量；本轮使用GSM8K留组外历史和单Token Top-6，在线均值及首层为扩展，不能称为论文完整复现。',
        '当前历史库彼此重叠，区间只描述本批数据；未测试预取、任务答案、延迟或吞吐。',
        '论文：https://arxiv.org/html/2602.03495v1#S4.SS2']
    p=out/'summary.md';p.write_text('\n'.join(lines)+'\n');outputs.append(p)
    p=out/'source_inputs.json';atomic_json(p,{'identity':c['identity'],'source_sha256':sha_file(__file__),
        'accuracy_events':inputs,'legacy_summary_sha256':sha_file(old_path),'completed_at':now()});outputs.append(p)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for ax,metric,title in ((axes[0],'recall_at_6','Recall@6 (%)'),(axes[1],'exact_set','Exact Top-6 set (%)')):
        for method,color in (('zero','#777777'),('fixed','#3068ad'),('online','#d36225')):
            r=sorted((x for x in layer_rows if x['method']==method and x['scope']=='main'),key=lambda x:x['target_layer'])
            ax.plot([x['target_layer'] for x in r],[100*x[metric] for x in r],'-o',ms=2.5,color=color,label=method)
        for l in (2,12,25):ax.axvline(l,color='gray',ls=':',lw=.8)
        ax.set_ylabel(title);ax.grid(alpha=.2);ax.legend()
    axes[1].set_xlabel('Physical target layer (0-based)');axes[1].set_xticks(range(1,27))
    fig.suptitle('DeepSeek-V2-Lite Base / GSM8K 50 / DALI gate-input residual\nLayer 1: dense-source extension; main: steps >= 1')
    fig.tight_layout()
    for suffix in ('png','pdf'):
        p=out/('accuracy_by_layer.'+suffix);fig.savefig(p,dpi=160);outputs.append(p)
    plt.close(fig);return outputs
