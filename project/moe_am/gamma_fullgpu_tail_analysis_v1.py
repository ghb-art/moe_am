"""Read-only, timestamp-based GC attribution for the full-GPU reproduction."""
from __future__ import annotations

import argparse
from bisect import bisect_left,bisect_right
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from .common import atomic_json, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/gamma_fullgpu_tail_v1')
PRIOR=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
METHODS=('Pure','A-S','B-S','B-A','B-C')
THRESHOLDS=(10,50,100)


def read_rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as fp:
        return [json.loads(line) for line in fp if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def quantile(values,q):
    if not values:return None
    xs=sorted(values);p=(len(xs)-1)*q;i=int(p)
    return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(p-i)


def union_length(intervals):
    total=0;end=None
    for lo,hi in sorted(intervals):
        if hi<=lo:continue
        total+=max(0,hi-max(lo,end if end is not None else lo))
        end=max(hi,end) if end is not None else hi
    return total


def pair_gc(records):
    """Pair globally by native tid/generation, ignoring mutable trial tags.

    A GC may begin with one trial tag and finish with another.  Reject missing
    or duplicate boundaries rather than discarding an awkward interval.
    """
    opened={};out=[]
    for index,row in enumerate(records):
        key=row['tid'],row['generation'];phase=row['phase']
        if phase==0:
            if key in opened:raise ValueError('Nested/duplicate GC start for tid/generation')
            opened[key]=(index,row)
        elif phase==1:
            if key not in opened:raise ValueError('Orphan GC stop')
            first_index,start=opened.pop(key)
            if row['wall_ns']<start['wall_ns'] or row['thread_cpu_ns']<start['thread_cpu_ns']:
                raise ValueError('GC clock decreased')
            out.append({'gc_index':len(out),'start_record':first_index,'stop_record':index,
                'tid':key[0],'generation':key[1],'start_ns':start['wall_ns'],'end_ns':row['wall_ns'],
                'duration_ms':(row['wall_ns']-start['wall_ns'])/1e6,
                'thread_cpu_ms':(row['thread_cpu_ns']-start['thread_cpu_ns'])/1e6,
                'start_trial_tag':start['trial'],'stop_trial_tag':row['trial'],
                'start_request_tag':start['request'],'stop_request_tag':row['request'],
                'collected':row['collected'],'uncollectable':row['uncollectable']})
        else:raise ValueError('Unknown GC boundary phase')
    if opened:raise ValueError('Unclosed GC boundary')
    return sorted(out,key=lambda g:(g['start_ns'],g['end_ns'],g['tid']))


class GCIndex:
    """Timestamp index for analysis only; no model or prediction index."""
    def __init__(self,collections):
        self.rows=sorted(collections,key=lambda g:g['start_ns'])
        self.starts=[g['start_ns'] for g in self.rows]
        self.max_ends=[];end=-1
        for row in self.rows:
            end=max(end,row['end_ns']);self.max_ends.append(end)

    def intersect(self,start,end):
        lo=bisect_right(self.max_ends,start)
        hi=bisect_left(self.starts,end)
        return [g for g in self.rows[lo:hi] if g['end_ns']>start]


def semantic_rows(events):
    seen=set();out=[]
    for e in events:
        key=e['decode_step'],e['target_layer']
        ids=e['predicted_ids']
        if key in seen or len(ids)!=6 or len(set(ids))!=6:
            raise ValueError('Duplicate coordinate or invalid Top6')
        seen.add(key)
        out.append({'step':key[0],'layer':key[1],'candidate':e['candidate'],
                    'fallback':e['fallback_reason'],'ids':sorted(ids)})
    return sorted(out,key=lambda r:(r['step'],r['layer']))


def compare_trial(current,events,old,old_events):
    for field in ('request_id','round','method','decode_forwards','generated_token_ids',
                  'stop_reason','native_expert_sha256','model_text_sha256'):
        if current[field]!=old[field]:raise ValueError('Native/request reference differs: '+field)
    expected=0 if current['method']=='Pure' else current['decode_forwards']*25
    if len(events)!=expected or len(old_events)!=expected:
        raise ValueError('Prediction coverage differs')
    actual,reference=semantic_rows(events),semantic_rows(old_events)
    if actual!=reference:raise ValueError('Candidate/fallback/Top6 differs from original same-method reference')
    return {'request_id':current['request_id'],'round':current['round'],'method':current['method'],
            'events':expected,'same_method_semantics_equal':True,'semantics_sha256':digest(actual),
            'native_generation_sha256':digest({k:current[k] for k in ('generated_token_ids',
                'stop_reason','native_expert_sha256','model_text_sha256')})}


def diagnose_event(event,collections,main_tid=None):
    start,end=event['cpu_e0_submit_ns'],event['cpu_id_ready_ns']
    if end<start:raise ValueError('Negative prediction wall time')
    touched=(collections.intersect(start,end) if isinstance(collections,GCIndex) else
             [g for g in collections if min(end,g['end_ns'])>max(start,g['start_ns'])])
    overlap=union_length([(max(start,g['start_ns']),min(end,g['end_ns'])) for g in touched])
    main=[g for g in touched if main_tid is not None and g['tid']==main_tid]
    main_overlap=union_length([(max(start,g['start_ns']),min(end,g['end_ns'])) for g in main])
    wall=end-start
    row={k:event[k] for k in ('request_id','round','method','decode_step','target_layer')}
    row.update(cpu_e0_ns=start,cpu_ready_ns=end,cpu_ready_wall_ms=wall/1e6,
        gc_overlap_ms=overlap/1e6,gc_coverage_ratio=overlap/wall if wall else 0,
        gc_indices=json.dumps([g['gc_index'] for g in touched]),
        gc_tids=','.join(str(t) for t in sorted({g['tid'] for g in touched})),
        gc_generations=','.join(str(n) for n in sorted({g['generation'] for g in touched})),
        gc_complete_interval_thread_cpu_ms=sum(g['thread_cpu_ms'] for g in touched
            if g['start_ns']>=start and g['end_ns']<=end),
        main_thread_gc_overlap_ms=main_overlap/1e6 if main_tid is not None else None,
        main_thread_gc_complete_cpu_ms=sum(g['thread_cpu_ms'] for g in main
            if g['start_ns']>=start and g['end_ns']<=end) if main_tid is not None else None,
        main_prediction_thread_cpu_ms=None,
        gc_dominates_wall_90pct=bool(wall and overlap/wall>=.9))
    for name,a,b in (('gpu_e0_to_start_ms','gpu_e0_offset_ns','gpu_prediction_start_offset_ns'),
                     ('gpu_start_to_done_ms','gpu_prediction_start_offset_ns','gpu_prediction_done_offset_ns'),
                     ('gpu_done_to_copy_ms','gpu_prediction_done_offset_ns','gpu_id_copy_done_offset_ns')):
        row[name]=(event[b]-event[a])/1e6 if event.get(a) is not None and event.get(b) is not None else None
    for threshold in THRESHOLDS:row[f'gt_{threshold}ms']=wall>threshold*1e6
    return row


def write_csv(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def render_timeline(metadata,output):
    """CPU export only; CPU and CUDA panels deliberately have separate axes."""
    if not metadata['drawn']:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    case=metadata['event'];wall=case['cpu_ready_wall_ms']
    fig,axes=plt.subplots(2,1,figsize=(11,6.5),constrained_layout=True)
    ax=axes[0];ax.broken_barh([(0,wall)],(2,.6),facecolors='#4378a8')
    labels=['Prediction E0 to CPU ID ready'];positions=[2.3]
    for i,g in enumerate(metadata['gc_intersections']):
        y=1-i*.8
        ax.broken_barh([(g['intersection_start_ms'],g['intersection_end_ms']-g['intersection_start_ms'])],
                       (y,.6),facecolors='#c94b40')
        labels.append(f"GC gen{g['generation']} TID {g['tid']}: wall {g['duration_ms']:.3f} ms; thread CPU {g['thread_cpu_ms']:.3f} ms")
        positions.append(y+.3)
    ax.set_yticks(positions,labels,fontsize=8);ax.set_xlim(0,wall*1.035)
    ax.set_xlabel('CPU monotonic time relative to E0 (ms)')
    ax.set_title(f"CPU wall: {wall:.3f} ms; GC coverage {case['gc_coverage_ratio']:.2%}")
    ax.grid(axis='x',alpha=.25)
    ax=axes[1];offset=0
    for width,label,color in ((case['gpu_e0_to_start_ms'],'Before prediction start','#dca54c'),
                             (case['gpu_start_to_done_ms'],'GPU prediction segment','#4f9b72'),
                             (case['gpu_done_to_copy_ms'],'ID copy boundary','#9b76b8')):
        if width is None:continue
        ax.broken_barh([(offset,width)],(0,.6),facecolors=color,label=f'{label}: {width:.3f} ms')
        offset+=width
    ax.set_yticks([]);ax.set_xlim(0,max(offset,.001)*1.035)
    ax.set_xlabel('CUDA event time relative to GPU E0 (ms); independent clock axis')
    ax.set_title('CUDA marker intervals; input copies + Graph inside prediction segment')
    ax.legend(loc='lower right',fontsize=8);ax.grid(axis='x',alpha=.25)
    fig.suptitle(f"{case['method']} | {case['request_id']} | round {case['round']} | decode {case['decode_step']} | layer {case['target_layer']}")
    fig.savefig(Path(output)/'tail_timeline.png',dpi=180)
    fig.savefig(Path(output)/'tail_timeline.pdf')
    plt.close(fig)


def plot_timeline(output,cases,collections,sources):
    eligible=[e for e in cases if e['method']=='B-S' and e['gt_100ms'] and e['gc_overlap_ms']>0]
    meta={'drawn':bool(eligible),'scope':'CPU figure export; clock axes kept separate; not a performance run',
          'analysis_source_sha256':sha_file(__file__),'sources':sources}
    if not eligible:
        meta['reason']='No B-S >100 ms event with observed GC overlap'
    else:
        import matplotlib
        case=max(eligible,key=lambda e:e['cpu_ready_wall_ms']);start,end=case['cpu_e0_ns'],case['cpu_ready_ns']
        meta['event']=case;meta['matplotlib_version']=matplotlib.__version__
        meta['gc_intersections']=[{**g,'intersection_start_ms':(max(start,g['start_ns'])-start)/1e6,
            'intersection_end_ms':(min(end,g['end_ns'])-start)/1e6,
            'actual_gc_start_relative_ms':(g['start_ns']-start)/1e6,
            'actual_gc_end_relative_ms':(g['end_ns']-start)/1e6} for g in collections
            if min(end,g['end_ns'])>max(start,g['start_ns'])]
        render_timeline(meta,output)
    atomic_json(Path(output)/'tail_timeline_source.json',meta)
    return meta


def verify_inputs(controller=None):
    if controller is None:
        from . import gamma_fullgpu_tail_controller_v1 as controller
    if controller.ROOT.resolve()!=ROOT.resolve():raise ValueError('Unexpected full-GPU analysis root')
    contract=controller.verify_contract();identity=contract['identity']
    for stage in ('smoke','reproduce'):
        if controller.verify_stage(stage,identity) is None or controller.verify_controller(stage,identity) is None:
            raise ValueError('Native smoke and reproduction need successful outer guards')
    new=controller.verify_stage('reproduce',identity)
    old=controller.prior._live_complete('request',contract['prior']['source_identity'])
    if old is None:raise ValueError('Original 75-trial reference is incomplete')
    sources={}
    for root,marker in ((ROOT,new),(PRIOR,old)):
        for rel,wanted in marker['outputs'].items():
            path=root/rel
            if path.is_symlink() or not path.is_file() or sha_file(path)!=wanted:
                raise ValueError('Stage output SHA mismatch: '+str(path))
            sources[str(path)]=wanted
    for path in (ROOT/'system_config.json',ROOT/'receipts/contracts.json',ROOT/'reproduce/complete.json',
                 ROOT/'receipts/reproduce.json',ROOT/'smoke/complete.json',ROOT/'receipts/smoke.json',
                 PRIOR/'request/complete.json'):
        sources[str(path)]=sha_file(path)
    receipt=controller.verify_controller('reproduce',identity)
    for name in ('complete.json','release.json'):
        path=Path(receipt['attempt'])/name;sources[str(path)]=sha_file(path)
    for name,wanted in contract['sources'].items():sources[str(ROOT/'source_snapshot'/name)]=wanted
    return contract,new,old,sources


def _bound(base,marker,name):
    path=(base/marker['attempt']/name).resolve()
    if (not path.is_relative_to(base.resolve()) or str(path.relative_to(base)) not in marker['outputs']
            or sha_file(path)!=marker['outputs'][str(path.relative_to(base))]):
        raise ValueError('Unbound analysis input: '+name)
    return path


def main_thread_proof(contract,sources):
    path=ROOT.parent.parent/'execution'/ROOT.name/'thread_identity_reproduce.json'
    if not path.exists():return None,{'verified':False,'reason':'No external thread identity observation'}
    if path.is_symlink():raise ValueError('Unsafe external thread observation')
    data=read_json(path);sources[str(path)]=sha_file(path)
    ns=data.get('nspid')
    tid=data.get('inside_main_tid')
    if (data.get('identity')!=contract['identity'] or not isinstance(tid,int)
            or not isinstance(ns,list) or not ns or ns[-1]!=tid or ns[0]!=data.get('host_pid')
            or data.get('nstgid')!=ns
            or not isinstance(data.get('container_id'),str) or data['container_id'] not in data.get('cgroup','')
            or not isinstance(data.get('host_start_ticks'),int)
            or 'moe_am.gamma_fullgpu_tail_v1' not in str(data.get('worker_cmdline',''))):
        return None,{'verified':False,'reason':'External observation lacks canonical process/thread proof','source':str(path)}
    release=read_json(Path(read_json(ROOT/'receipts/reproduce.json')['attempt'])/'release.json')
    if release.get('container_id')!=data['container_id']:
        return None,{'verified':False,'reason':'Observed container differs from released owned worker','source':str(path)}
    return tid,{'verified':True,'inside_main_tid':tid,'source':str(path),'source_sha256':sha_file(path)}


def run():
    from .gamma_async_report import frozen_schedule
    from .gamma_async_experiment import trial_key
    contract,new,old,sources=verify_inputs()
    output=ROOT/'analysis_v1'
    if output.exists():raise ValueError('Analysis already exists; never overwrite')
    output.mkdir()
    main_tid,thread_proof=main_thread_proof(contract,sources)
    current=read_json(_bound(ROOT,new,'trials.json'))
    original=read_json(_bound(PRIOR,old,'trials.json'))
    expected=[{'request_id':b['request_id'],'round':b['round'],'method':m} for b in frozen_schedule() for m in b['order']]
    if len(current)!=75 or read_json(_bound(ROOT,new,'trial_order.json'))!=expected:
        raise ValueError('Faithful 75-trial sequence differs')
    if [{k:r[k] for k in ('request_id','round','method')} for r in current]!=expected:
        raise ValueError('Saved trial order differs')
    old_index={(r['request_id'],r['round'],r['method']):r for r in original}
    if len(old_index)!=75 or set(old_index)!={(r['request_id'],r['round'],r['method']) for r in current}:
        raise ValueError('Original trial identity set differs')
    raw=read_rows(_bound(ROOT,new,'gc_events.jsonl.gz'));collections=pair_gc(raw)
    for collection in collections:
        collection['is_verified_main_thread']=collection['tid']==main_tid if main_tid is not None else None
    gc_index=GCIndex(collections)
    details=[];semantics=[];trial_rows=[];ab={}
    for sequence,trial in enumerate(current):
        rid,rnd,method=trial['request_id'],trial['round'],trial['method'];key=(rid,rnd,method)
        name='trials/'+trial_key(*key)+'/events.jsonl.gz'
        events=read_rows(_bound(ROOT,new,name));old_events=read_rows(_bound(PRIOR,old,name))
        semantics.append(compare_trial(trial,events,old_index[key],old_events))
        rows=[diagnose_event(e,gc_index,main_tid) for e in events]
        details.extend(rows)
        times=[r['cpu_ready_wall_ms'] for r in rows]
        trial_rows.append({'sequence':sequence,'request_id':rid,'round':rnd,'method':method,
            'request_complete_ms':trial['request_complete_ms'],'decode_ms':trial['decode_ms'],
            'events':len(rows),'mean_prediction_ms':statistics.mean(times) if times else None,
            'p99_prediction_ms':quantile(times,.99),'max_prediction_ms':max(times) if times else None,
            **{f'gt_{n}ms':sum(r[f'gt_{n}ms'] for r in rows) for n in THRESHOLDS}})
        if method in ('A-S','B-S'):ab[(rid,rnd,method)]=semantic_rows(events)
    ab_rows=[]
    for rid,rnd in sorted({(r['request_id'],r['round']) for r in current}):
        a,b=ab[(rid,rnd,'A-S')],ab[(rid,rnd,'B-S')]
        candidate_equal=all((x['step'],x['layer'],x['candidate'],x['fallback'])==
            (y['step'],y['layer'],y['candidate'],y['fallback']) for x,y in zip(a,b))
        if not candidate_equal:raise ValueError('A/B historical retrieval differs')
        ab_rows.append({'request_id':rid,'round':rnd,'events':len(a),'candidates_fallback_equal':True,
                        'top6_set_mismatches':sum(x['ids']!=y['ids'] for x,y in zip(a,b))})
    summary=[]
    for method in METHODS:
        es=[r for r in details if r['method']==method];ts=[t for t in trial_rows if t['method']==method]
        values=[e['cpu_ready_wall_ms'] for e in es]
        row={'method':method,'requests':5,'rounds':3,'events':len(es),
            'request_complete_ms':statistics.mean(t['request_complete_ms'] for t in ts),
            'prediction_mean_ms':statistics.mean(values) if values else None,
            'prediction_p50_ms':quantile(values,.5),'prediction_p99_ms':quantile(values,.99),
            'prediction_max_ms':max(values) if values else None}
        for n in THRESHOLDS:
            long=[e for e in es if e[f'gt_{n}ms']]
            row[f'events_gt_{n}ms']=len(long)
            row[f'gt_{n}ms_gc_dominant_90pct']=sum(e['gc_dominates_wall_90pct'] for e in long)
        summary.append(row)
    cases=[r for r in details if r['gt_10ms']]
    write_csv(output/'events.csv',details);write_csv(output/'long_events.csv',cases)
    write_csv(output/'gc_intervals.csv',collections);write_csv(output/'trial_summary.csv',trial_rows)
    write_csv(output/'method_summary.csv',summary);write_csv(output/'semantics_vs_original.csv',semantics)
    write_csv(output/'ab_pairs.csv',ab_rows)
    old_audit_path=PRIOR/'gamma_serial_tail_audit_v1/event_audit.json'
    old_audit=read_json(old_audit_path)
    if (old_audit.get('passed') is not True or
            old_audit.get('request_complete_sha256')!=sha_file(PRIOR/'request/complete.json')):
        raise ValueError('Original unobserved-tail audit is not bound to original requests')
    sources[str(old_audit_path)]=sha_file(old_audit_path)
    historical=[]
    for row in old_audit['request_analysis']['outliers']:
        historical.append({**row,'gc_coverage_ratio':None,
                           'scope':'historical event without recorded GC; cause remains unconfirmed'})
    write_csv(output/'old_unobserved_cases.csv',historical)
    atomic_json(output/'thread_identity_proof.json',thread_proof)
    figure=plot_timeline(output,cases,collections,sources)
    atomic_json(output/'source_manifest.json',{'identity':contract['identity'],'files':sources,
        'analysis_source_sha256':sha_file(__file__),'analysis_tests_sha256':sha_file(Path(__file__).parents[1]/'tests/test_gamma_fullgpu_tail_analysis_v1.py')})
    lines=['# 原全GPU路径：低干扰GC观测','',
        '模型全部参数在GPU；复用原25次预热与75轮五组顺序及逐请求提交。仅新增预分配数值GC callback，预测/CUDA API无新增wrapper或采样线程。',
        '新旧同方法逐事件候选、回退、Top6集合、原生生成和路由哈希均一致；A/B的最终集合可因FullRMS与gamma-only而不同，详见ab_pairs.csv。','',
        '|方法|事件数|CPU-ready均值 μs|P99 μs|最大 ms|>10/50/100ms|其中GC覆盖≥90%的次数|完整请求 ms|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        fmt=lambda key,scale=1:'NA' if r[key] is None else f'{r[key]*scale:.3f}'
        lines.append('|'+r['method']+'|'+str(r['events'])+'|'+fmt('prediction_mean_ms',1000)+'|'+fmt('prediction_p99_ms',1000)+'|'+fmt('prediction_max_ms')+'|'+
            '/'.join(str(r[f'events_gt_{n}ms']) for n in THRESHOLDS)+'|'+
            '/'.join(str(r[f'gt_{n}ms_gc_dominant_90pct']) for n in THRESHOLDS)+'|'+fmt('request_complete_ms')+'|')
    serial=[r for r in cases if r['method']=='B-S']
    lines.extend(['',f"本轮B-S出现 {sum(r['gt_100ms'] for r in serial)} 个>100ms事件；其中GC覆盖≥90%的为 {sum(r['gt_100ms'] and r['gc_dominates_wall_90pct'] for r in serial)} 个。以下直接展示新捕获的最长事件。",'',
        '|方法/请求/轮次/Token/层|CPU-ready ms|GPU E0→start ms|GPU start→done ms|GC覆盖|GC实际tid|完整落入窗口的GC线程CPU ms|',
        '|---|---:|---:|---:|---:|---|---:|'])
    for case in sorted(cases,key=lambda r:r['cpu_ready_wall_ms'],reverse=True)[:20]:
        gfmt=lambda name:'NA' if case[name] is None else f'{case[name]:.3f}'
        coordinate=f"{case['method']} / {case['request_id']} / {case['round']} / {case['decode_step']} / {case['target_layer']}"
        lines.append(f"|{coordinate}|{case['cpu_ready_wall_ms']:.3f}|{gfmt('gpu_e0_to_start_ms')}|{gfmt('gpu_start_to_done_ms')}|{case['gc_coverage_ratio']:.2%}|{case['gc_tids']}|{case['gc_complete_interval_thread_cpu_ms']:.3f}|")
    lines.extend(['','GC起止按tid＋generation在完整时间轴配对；不依据会跨边界变化的trial标签排除记录。GC覆盖以实际CPU E0至CPU收到ID的区间交集计算。',
        'GC线程CPU时间是callback所在实际线程的CPU时间；仅当GC完整落在一个事件内时才将其完整CPU值列入该事件，部分重叠不能按均匀速率分摊。',
        '主预测线程自身的完整CPU时间未加新探针，标为未测。主线程GC归属：'+('外部进程/线程证据已核验。' if main_tid is not None else '缺少充分外部证明，标为未测；GC实际tid及其CPU时间仍有效。'),
        'GPU marker之间的区间可包含主机延迟提交后续marker形成的设备空档，不能当作纯kernel时间。',
        '本轮出现的同型长尾若被GC时间直接覆盖，可支持本轮机制；原先三次无GC观测的135–157ms异常仍不能被追溯确诊。',
        '新增callback、初始对象与预算/输出目录行为仍会改变GC相位；同源码与同运行顺序不等于相同对象分配时刻。',
        '本报告未单凭观察性捕获宣称消除长尾；后续干预须计入回收维护和完整请求成本。'])
    lines.extend(['','最长合格B-S长尾图：'+('tail_timeline.png／tail_timeline.pdf；两种时钟分面，来源与重放数据见tail_timeline_source.json。' if figure['drawn'] else '未绘制：'+figure['reason'])])
    (output/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    marker={'passed':True,'stage':'fullgpu_tail_analysis','identity':contract['identity'],
            'trials':75,'events':len(details),'gc_intervals':len(collections),
            'same_method_semantics_equal':True,'outputs':{p.name:sha_file(p) for p in output.iterdir() if p.is_file()},'completed_at':now()}
    atomic_json(output/'complete.json',marker)
    return marker


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(),ensure_ascii=False))


if __name__=='__main__':main()
