"""Independent CPU readback and actual kernel-overlap accounting for the pilot."""
import argparse,bisect,collections,csv,gzip,json,statistics,random
from pathlib import Path
from .common import atomic_json,read_json,sha_file,digest,now
from .shared_stream_small import ROOT,EX,FIRST,PARENT,MODEL,ARMS,budget,guarded


def merged(intervals):
    result=[]
    for start,end in sorted(intervals):
        if not result or start>result[-1][1]:result.append([start,end])
        else:result[-1][1]=max(end,result[-1][1])
    return result


def length(intervals):return sum(b-a for a,b in intervals)


def intersection(a,b):
    i=j=0;total=0.
    while i<len(a) and j<len(b):
        total+=max(0.,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total


def trace_result(path):
    with gzip.open(path,'rt') as f:trace=json.load(f)
    events=trace['traceEvents']
    # Kineto can emit device-side user-annotation ranges as CUDA events too.
    # They span launch gaps and are not executed kernels; never count them as
    # compute activity even when the compact raw export used a generic cat.
    kernels=[x for x in events if x.get('cat')=='kernel' and x.get('ph')=='X'
             and not x.get('name','').startswith('dual_shared_layer_')]
    streams=collections.Counter(x['args']['stream'] for x in kernels)
    markers=[x for x in events if x.get('cat')=='user_annotation'
             and x.get('name','').startswith('dual_shared_layer_') and x.get('ph')=='X']
    result=dict(method=path.stem.split('.')[0],kernel_streams=dict(streams),shared_markers=len(markers),
        profile_includes_prefill=True,shared_kernel_overlap_fraction=None,
        note='Independent8decode profile,not formal timing; kernel intervals measure activity,not occupancy or exact critical-path stall.')
    if not markers:
        result['note']+=' Serial control has no auxiliary-stream markers; no zero-imputation of unmeasured shared-only intervals.'
        return result
    by_thread=collections.defaultdict(list)
    for x in markers:by_thread[x['pid'],x['tid']].append(x)
    starts={}
    for key,xs in by_thread.items():xs.sort(key=lambda x:x['ts']);starts[key]=[x['ts'] for x in xs]
    external=set()
    for x in events:
        key=x.get('pid'),x.get('tid')
        if x.get('cat')!='cpu_op' or key not in starts:continue
        i=bisect.bisect_right(starts[key],x['ts'])-1
        if i>=0:
            m=by_thread[key][i]
            if x['ts']+x.get('dur',0)<=m['ts']+m['dur']+1:
                external.add(x.get('args',{}).get('External id'))
    candidates={x['args']['stream'] for x in kernels if x.get('args',{}).get('External id') in external}
    if len(candidates)!=1:
        result.update(stream_identification='unmeasured/ambiguous',candidate_shared_streams=sorted(candidates));return result
    shared=next(iter(candidates));others=set(streams)-{shared}
    if len(others)!=1:
        result.update(stream_identification='unmeasured/ambiguous_model',candidate_model_streams=sorted(others));return result
    model=next(iter(others))
    intervals=lambda xs:merged((x['ts'],x['ts']+x['dur']) for x in xs if x.get('dur',0)>0)
    s=intervals([x for x in kernels if x['args']['stream']==shared])
    m=intervals([x for x in kernels if x['args']['stream']==model])
    h=intervals([x for x in events if x.get('cat')=='gpu_memcpy' and 'HtoD' in x.get('name','')])
    result.update(stream_identification='shared CUDA stream identified by CPU annotation/External-id correlation',
        shared_trace_stream=shared,model_trace_stream=model,shared_kernel_busy_us=length(s),
        shared_model_kernel_overlap_us=intersection(s,m),shared_kernel_overlap_fraction=intersection(s,m)/length(s),
        shared_H2D_overlap_us=intersection(s,h),shared_H2D_overlap_fraction=intersection(s,h)/length(s),
        overlap_denominator='Shared decode kernel interval union only. Model/H2D prefill intervals cannot intersect these causally later shared kernels. Fractions overlap and are not additive.')
    return result


def analyze():
    cfg=read_json(ROOT/'config.json')
    for p,h in cfg['sources'].items():
        if sha_file(p)!=h:raise ValueError('Pilot source changed')
    inputs=read_json(PARENT/'inputs.json')['requests'];refs={};files={}
    for item in inputs:
        p=Path(item['reference_path']);assert sha_file(p)==item['reference_sha256'];files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:ref={(r['decode_step'],r['target_layer']):r for r in map(json.loads,f)}
        p=FIRST/'accuracy'/(item['id'].replace(':','_')+'.json.gz');files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:ref.update({(r['step'],1):r for r in json.load(f)})
        refs[item['id']]=ref
    grouping=collections.defaultdict(list);predictions=0
    trials=sorted((ROOT/'timing').glob('*.json.gz'));assert len(trials)==45
    for p in trials:
        files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        grouping[r['id']].append(r)
        assert r['decode_steps']==64
        if r['method']=='local_dual_stream':assert r['shared_stream']['shared_decode_calls']==1664
        for row in r.get('prediction_events',[]):
            wanted=refs[r['id']][row['step'],row['layer']]
            assert row['candidate']==wanted['candidate'] and row['fallback_reason']==wanted['fallback_reason']
            assert set(row['ids'])==set(wanted['predicted_experts']);predictions+=1
    assert predictions==2*15*64*26
    for rid,rows in grouping.items():
        assert len(rows)==9 and {r['method'] for r in rows}==set(ARMS)
        assert len({tuple(r['generated_token_ids']) for r in rows})==1
        assert len({r['stop_reason'] for r in rows})==1
        assert len({r['native_expert_sha256'] for r in rows})==1
    measurements={}
    for rid,rows in grouping.items():
        for arm in ARMS:
            group=[r for r in rows if r['method']==arm];assert len(group)==3
            measurements[rid,arm]={
                'request_ms':statistics.mean(r['request_ms'] for r in group),
                'decode_ms_per_token':statistics.mean(r['decode_ms']/r['decode_steps'] for r in group),
                'copies':statistics.mean(sum(e['phase']=='decode' for e in r['transfers']) for r in group)}
    for row in csv.DictReader((ROOT/'report/summary.csv').open()):
        for metric in ('request_ms','decode_ms_per_token','copies'):
            value=statistics.mean(measurements[rid,row['method']][metric] for rid in grouping)
            assert abs(value-float(row[metric]))<1e-7
    for row in csv.DictReader((ROOT/'report/paired.csv').open()):
        diffs=[measurements[rid,row['candidate']][row['metric']]-measurements[rid,row['reference']][row['metric']] for rid in sorted(grouping)]
        rng=random.Random(17);boot=sorted(statistics.mean(rng.choices(diffs,k=5)) for _ in range(2000))
        for key,value in [('difference',statistics.mean(diffs)),('low',boot[49]),('high',boot[1949])]:
            assert abs(float(row[key])-value)<1e-7
    shared_checks=0
    for p in sorted((ROOT/'smoke').glob('*.json.gz')):
        files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        assert r['decode_steps']==8
        shared_checks+=r['shared_stream']['bitwise_shared_checks']
    assert shared_checks==416
    profiles=[]
    for arm in ('local_serial','local_dual_stream'):
        p=ROOT/'profile'/(arm+'.json.gz');files[str(p)]=sha_file(p);profiles.append(trace_result(p))
    atomic_json(ROOT/'report/kernel_overlap.json',dict(profiles=profiles))
    summary=list(csv.DictReader((ROOT/'report/summary.csv').open()))
    result=dict(passed=True,at=now(),identity=cfg['identity'],verification_source_sha256=sha_file(Path(__file__)),
        formal_requests=45,unique_prompts=5,rounds=3,prediction_candidate_fallback_top6_checks=predictions,
        shared_output_bitwise_checks=shared_checks,all_generation_stops_native_routes_equal=True,
        sources_read_only=files,resources=budget(),profiles=profiles,
        control_recovery='Original formal worker completed45 then exited73 during oversized trace export; original false release retained and exact stop independently confirmed. Missing dual profile completed in fresh worker/exit0; its cleanup warning independently reconciled. No formal reruns.',
        formal_NVML_series='unavailable after first worker interruption; per-trial Torch allocation peaks retained; diagnostic NVML is not the formal peak')
    atomic_json(ROOT/'report/independent_verification.json',result)
    text=['双计算流小规模实测结论','', '同轮固定5题，各3轮；以下完整请求含生成、必要GPU完成及原有尾排空。','方法 | 请求ms | decode ms/Token | 复制/请求']
    text += [f"{r['method']} | {float(r['request_ms']):.3f} | {float(r['decode_ms_per_token']):.3f} | {float(r['copies']):.3f}" for r in summary]
    table={r['method']:r for r in summary}
    for key in ('local_serial','lru'):
        a=float(table['local_dual_stream']['request_ms']);b=float(table[key]['request_ms'])
        text.append(f'双流相对{key}：完整请求变化{a-b:+.3f}ms，{100*(a/b-1):+.3f}%。配对区间见paired.csv。')
    text += ['',f'真实共享输出逐位检查{shared_checks}次；正式预测候选/回退/Top6独立核对{predictions}次；全部生成、停止原因及原生路由一致。',
        '只改变共享MLP计算流：预测规则、共享权重、原生forward、最终BF16加法、256槽、H2D和提前取消规则不变。',
        '共享流在原生shared_experts调用时提交，保留原CPU调用顺序；并未把CPU共享调用移动到Gate前。GPU能否实际交叠由trace决定。']
    for p in profiles:
        if p.get('shared_kernel_overlap_fraction') is not None:
            text.append(f"独立8decode：共享计算kernel时间中，与模型流kernel交叠{100*p['shared_kernel_overlap_fraction']:.2f}%，与H2D区间交叠{100*p['shared_H2D_overlap_fraction']:.2f}%。这些比例不可相加，不等于关键路径节省。")
            text.append(f"该8decode诊断的共享kernel总量约{p['shared_kernel_busy_us']/8000:.3f}ms/Token；这是诊断工作量，不能作为正式每Token墙钟分解或已节省时间。已排除Kineto的GPU用户注释范围，避免把发射间隙当计算。")
        else:text.append(f"{p['method']} shared-only overlap：未测/不适用；{p.get('stream_identification',p['note'])}")
    text += ['','资源：共同预建一条共享流、3328个有界事件；无新增专家槽或历史/权重副本。流工作区和并行临时张量仍有内存成本，GPU allocated/reserved/peak见trials.csv。正式45次的完整NVML序列因导出中断未保存；diagnostic_resume/memory.json只覆盖新诊断worker，不能冒充正式峰值。',
        '控制异常：正式45次之后，导出完整Chrome trace时临时149,759,874字节突破128MiB新产物限额，原worker退出73；原失败与release未知收据均保留。已逐字节验证无损gzip并移除本轮冗余明文，再用新worker只补缺失的双流8decode诊断。新诊断科学worker退出0，Docker收尾超时另行确证容器/PID/GPU退出；不将旧false改为true。',
        '仅本机固定5题条件描述；不把3轮视为15道独立题目。初始化、方法切换、预热和profiler在正式请求计时外并单独保存。',
        '结论仅适用于这版保留CPU原始调用顺序的双流接入，不证明更早提交共享分支的版本也无效。没有获得净加速，不改变当前串行默认，也不自动继续GPU实验。',
        '当前结果：python3 -m moe_am.shared_stream_run status。新目录完整复现见REPRODUCE.txt；独立读回：python3 -m moe_am.shared_stream_analysis run。']
    (ROOT/'report/CONCLUSION.txt').write_text('\n'.join(text)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('run','worker'));parser.add_argument('--lease-path');a=parser.parse_args()
    if a.command=='worker':
        from .common import check_lease
        check_lease(a.lease_path);analyze();return
    if (ROOT/'final_complete.json').exists():
        print(json.dumps(read_json(ROOT/'final_complete.json')));return
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .speculating_experts import usable
    atomic_json(EX/'analysis_source.json',dict(source=__file__,sha256=sha_file(Path(__file__)),at=now()))
    with guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                'python3','-m','moe_am.shared_stream_analysis','worker','--lease-path',str(monitor.path)],label='shared-stream-independent-analysis')
    if not usable(attempt,False):raise RuntimeError('CPU analysis worker did not release')
    atomic_json(ROOT/'final_complete.json',dict(passed=True,identity=read_json(ROOT/'config.json')['identity'],
        verification_sha256=sha_file(ROOT/'report/independent_verification.json'),conclusion_sha256=sha_file(ROOT/'report/CONCLUSION.txt'),
        cpu_analysis_attempt=str(attempt),resources=budget(),automatic_resume=False,at=now()))
    atomic_json(ROOT/'status.json',dict(phase='complete',formal=45,automatic_resume=False,at=now()))
    atomic_json(ROOT/'progress.json',dict(stage='complete',complete=45,total=45,automatic_resume=False,at=now()))


if __name__=='__main__':main()
