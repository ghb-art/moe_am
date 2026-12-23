"""Paired quality, CPU replay and actual packed-storage reporting."""
from pathlib import Path
import statistics
import random
import json
import numpy as np
from .common import read_json,atomic_json,sha_file,now


def ci(values):
    values=list(values);rng=random.Random(17)
    means=sorted(statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(2000))
    return [means[49],means[1949]]


def report(root):
    from . import history_bitwidth as main
    from .cpu_overlap_report import _csv
    root=Path(root);cfg=read_json(root/'run_config.json');identity=cfg['identity']
    accuracy=read_json(root/'accuracy/complete.json');benchmark=read_json(root/'benchmark/complete.json')
    if not accuracy.get('passed') or not benchmark.get('passed') or accuracy['identity']!=identity or benchmark['identity']!=identity:
        raise ValueError('All twelve accuracy/benchmark sets required')
    by_request={};by_layer=[];summaries={};timing_requests=[];timing_events=[];setup=[]
    for vb,kb in main.COMBINATIONS:
        combo=main.combo_name(vb,kb);part=accuracy['combinations'][combo]
        if part['requests']!=50 or part['events']!=80000:raise ValueError('50requests/80k per combination required')
        folder=root/'accuracy'/combo
        if read_json(folder/'complete.json')!=part:raise ValueError('Combination accuracy summary changed')
        for rid,h in part['request_receipts'].items():
            d=folder/rid.replace(':','_');p=read_json(d/'complete.json')
            if sha_file(d/'complete.json')!=h or sha_file(d/'metrics.json')!=p['metrics_sha256'] or sha_file(d/'events.jsonl.gz')!=p['events_sha256']:
                raise ValueError('Accuracy request SHA differs')
            m=read_json(d/'metrics.json');by_request[combo,rid]=m['results']['main']
            by_layer.extend(dict(row,combo=combo,value_bits=vb,key_bits=kb) for row in m['layers'])
        values=[];token=[];commit=[];request_wall={};workspace=[];rss=[]
        for rnd in range(3):
            d=root/'benchmark'/combo/str(rnd);seal=read_json(d/'complete.json')
            if sha_file(d/'complete.json')!=benchmark['receipts'][f'{combo}/{rnd}'] or len(seal['request_receipts'])!=5:
                raise ValueError('Benchmark group not sealed')
            setup.append({'combo':combo,'round':rnd,'build_ms':seal['build_ms'],'warmup_ms':seal['warmup_ms']})
            for rid,h in seal['request_receipts'].items():
                f=d/rid.replace(':','_');p=read_json(f/'complete.json')
                if sha_file(f/'complete.json')!=h or sha_file(f/'timing.npz')!=p['timing_sha256']:
                    raise ValueError('Timing request changed')
                with np.load(f/'timing.npz') as z:e=z['events'];t=z['tokens']
                if e.shape!=(1600,3) or t.shape!=(64,3) or not np.isfinite(e).all() or not np.isfinite(t).all() or (e[:,0]<0).any():
                    raise ValueError('CPU timing coverage/values differ')
                mean=float(e[:,0].mean());p50=float(np.quantile(e[:,0],.5));p95=float(np.quantile(e[:,0],.95))
                values.extend(e[:,0].tolist());token.extend((t[:,0]/1000).tolist());commit.extend((t[:,1]/1000).tolist())
                request_wall.setdefault(rid,[]).append(p['predictor_replay_wall_ms']);workspace.append(p['workspace_bytes'])
                rss.append(p['CPU_after'].get('VmRSS_bytes',0))
                timing_requests.append({'combo':combo,'request_id':rid,'round':rnd,'prediction_mean_us':mean,
                    'prediction_p50_us':p50,'prediction_p95_us':p95,'token_mean_ms':float(t[:,0].mean()/1000),
                    'commit_mean_ms':float(t[:,1].mean()/1000),'predictor_replay_wall_ms':p['predictor_replay_wall_ms'],
                    'workspace_bytes':p['workspace_bytes'],'CPU_RSS_bytes':p['CPU_after'].get('VmRSS_bytes')})
                for i,row in enumerate(e):
                    timing_events.append({'combo':combo,'request_id':rid,'round':rnd,'decode_step':i//25,'target_layer':i%25+2,
                        'CPU_ready_us':float(row[0]),'raw_candidates':int(row[1]),'valid_candidates':int(row[2])})
        summaries[combo]={'combo':combo,'value_bits':vb,'key_bits':kb,'main':part['results']['main'],'cold':part['results']['cold'],
            'storage':part['storage'],'prediction_mean_us':statistics.mean(values),'prediction_p50_us':float(np.quantile(values,.5)),
            'prediction_p95_us':float(np.quantile(values,.95)),'token_mean_ms':statistics.mean(token),'commit_mean_ms':statistics.mean(commit),
            'request_replay_mean_ms':statistics.mean(statistics.mean(v) for v in request_wall.values()),
            'request_replay_ms':{r:statistics.mean(v) for r,v in request_wall.items()},
            'native_workspace_peak_bytes':max(workspace),'CPU_RSS_mean_bytes':statistics.mean(rss)}
    base='v16_k32';baseline=summaries[base]
    if any(baseline['main'][k]!=0 for k in ('candidate_change_rate','set_change_rate','state_change_rate','fallback_rate')):
        raise ValueError('Packed two-bit flags baseline failed exact legacy equivalence')
    comparisons=[(c,base,'versus_baseline') for c in summaries if c!=base]
    comparisons += [(main.combo_name(v,k),main.combo_name(old,k),'value_axis') for v,old in ((8,16),(4,8)) for k in main.KEY_BITS]
    comparisons += [(main.combo_name(v,k),main.combo_name(v,old),'key_axis') for v in main.VALUE_BITS for k,old in ((16,32),(8,16),(4,8))]
    paired=[]
    for left,right,kind in comparisons:
        rids=sorted(r for c,r in by_request if c==left)
        for metric in ('recall_at6','exact_set_rate'):
            delta=[by_request[left,r][metric]-by_request[right,r][metric] for r in rids]
            paired.append({'left':left,'right':right,'comparison':kind,'metric':metric,'requests':50,
                'delta':statistics.mean(delta),'ci_low':ci(delta)[0],'ci_high':ci(delta)[1]})
        a,b=summaries[left]['request_replay_ms'],summaries[right]['request_replay_ms'];delta=[a[r]-b[r] for r in sorted(a)]
        bounds=ci(delta);paired.append({'left':left,'right':right,'comparison':kind,'metric':'predictor_request_replay_ms',
            'requests':5,'delta':statistics.mean(delta),'ci_low':bounds[0],'ci_high':bounds[1]})
    out=root/'report';out.mkdir(parents=True,exist_ok=True);main.space(32<<20)
    rows=[]
    for s in summaries.values():
        rows.append({k:v for k,v in s.items() if k not in ('main','cold','storage','request_replay_ms')}|s['main']|s['storage'])
    request_rows=[{'combo':c,'request_id':r,**v} for (c,r),v in by_request.items()]
    for name,data in [('summary.csv',rows),('accuracy_by_request.csv',request_rows),('accuracy_by_layer_request.csv',by_layer),
        ('paired_differences.csv',paired),('timing_by_request.csv',timing_requests),('timing_events.csv',timing_events),('setup.csv',setup)]:
        _csv(out/name,data)
    result={'passed':True,'complete':True,'identity':identity,'config_sha256':sha_file(root/'run_config.json'),
        'combinations':summaries,'paired':paired,'accuracy_requests':50,'events_per_config':80000,'main_events_per_config':78750,
        'benchmark_requests':5,'rounds':3,'actual_benchmark_runs':180,'flags_baseline_exact':True,
        'scope':'CPU-only predictor replay. Real query/model precision unchanged; no new generation, GPU, prefetch or task score experiment.',
        'storage_scope':'Measured compressed offline arrays plus FP32 scales/norm factors and packed flags. Gate, request buffers, transient decode workspace, evaluator inputs and original audit files are separate.',
        'causal_scope':'Offline excludes same request/group; online completed real tokens only, endpoint>=1, per-request reset. Predicted vectors never enter truth history.',
        'at':now()}
    atomic_json(out/'summary.json',result)
    lines=['# 历史存储位宽12组CPU回放对照','',
        '固定提前一层、Top6、原50条GSM8K/64decode，目标2–26；准确率主集排除decode0。数值模型与当前真实查询仍为原精度，只有历史value和key的存储格式改变。',
        'a/m：BF16、对称INT8或INT4；键：FP32、FP16、对称INT8或INT4。整数按向量maxabs缩放、ties-to-even，INT4两元素/字节。压缩键读取时恢复L2单位长度；FP32基准字节不变。缩放/归一化因子FP32，计入容量。',
        '每个组件状态2bit，四个组件合装一字节；另请求可用mask按1bit打包。16/32组合必须逐事件复现旧80k候选、状态SHA和Top6，才发布其余结果。','',
        '| value/key位宽 | Recall@6 | 完整集合命中 | 候选改变率 | 预测均值/P95 μs | Token总ms | 离线历史MB | 解码工作区MB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for vb,kb in main.COMBINATIONS:
        s=summaries[main.combo_name(vb,kb)];m=s['main']
        lines.append(f"| {vb}/{kb} | {100*m['recall_at6']:.4f}% | {100*m['exact_set_rate']:.4f}% | {100*m['candidate_change_rate']:.3f}% | {s['prediction_mean_us']:.2f}/{s['prediction_p95_us']:.2f} | {s['token_mean_ms']:.3f} | {s['storage']['offline_history_bytes']/1e6:.3f} | {s['native_workspace_peak_bytes']/1e6:.3f} |")
    lines+=['','准确率先请求内按层平均，再50请求等权；差值区间按请求2000次配对bootstrap。计时固定原5题各3轮、轮换12配置顺序，预热8decode后重新建立空在线历史。计时包含解码、真实残差CPU重建、匹配、BF16状态合成、gamma/Gate/CPU ID交付；Token墙钟另含在线压缩、提交与维护。',
        '计时不是实际模型decode或完整请求延迟：本轮没有GPU、D2H、专家H2D与缓存调度。不能据此宣称端到端加速。',
        '低位库保持实际packed数组，不常驻全量FP32解码副本；C++只保留一层搜索工作区并复用。报告另列workspace和RSS。原始审计轨迹及模型权重保留，因此磁盘原文件不会随库的逻辑压缩率缩小。',
        '原始a/m值708MB，两路键40.32MB。旧6个bool标记472500B改为packed状态78750B，身份mask另计。压缩范围与输出尺度元数据均固定，不据本批结果调参。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    panels=[('Recall@6 (%)',lambda s:100*s['main']['recall_at6']),('Exact-set hit (%)',lambda s:100*s['main']['exact_set_rate']),
        ('CPU prediction mean (us)',lambda s:s['prediction_mean_us']),('Packed offline history (MB)',lambda s:s['storage']['offline_history_bytes']/1e6)]
    for ax,(title,fn) in zip(axes.flat,panels):
        matrix=np.array([[fn(summaries[main.combo_name(v,k)]) for k in main.KEY_BITS] for v in main.VALUE_BITS])
        im=ax.imshow(matrix,cmap='viridis',aspect='auto');fig.colorbar(im,ax=ax)
        ax.set_xticks(range(4),[str(x) for x in main.KEY_BITS]);ax.set_yticks(range(3),[str(x) for x in main.VALUE_BITS])
        ax.set_xlabel('Key bits');ax.set_ylabel('Value bits');ax.set_title(title)
        for i in range(3):
            for j in range(4):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<(matrix.max()+matrix.min())/2 else 'black')
    fig.savefig(out/'matrix.png',dpi=160);plt.close(fig)
    outputs=['summary.json','summary.md','summary.csv','accuracy_by_request.csv','accuracy_by_layer_request.csv',
        'paired_differences.csv','timing_by_request.csv','timing_events.csv','setup.csv','matrix.png']
    atomic_json(out/'publication.json',{'passed':True,'identity':identity,'outputs':{n:sha_file(out/n) for n in outputs},'at':now()})
    return result
