"""Independent CPU readback of submit/shared/wait trials and Kineto activities."""
import argparse,bisect,collections,csv,gzip,json,random,statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file,now
from .shared_copy_overlap import ROOT,EX,FIRST,PARENT,MODEL,ARMS,budget,guarded


def intervals(xs):
    out=[]
    for a,b in sorted(xs):
        if not out or a>out[-1][1]:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out


def length(xs):return sum(b-a for a,b in xs)


def overlap(a,b):
    i=j=0;result=0.
    while i<len(a) and j<len(b):
        result+=max(0.,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return result


def trace(path):
    with gzip.open(path,'rt') as f:events=json.load(f)['traceEvents']
    markers=[r for r in events if r['cat']=='user_annotation' and r['name'].startswith('copy_overlap_shared_layer_')]
    kernels=[r for r in events if r['cat']=='kernel' and not r['name'].startswith('copy_overlap_shared_layer_')]
    copies=[r for r in events if r['cat']=='gpu_memcpy' and 'HtoD' in r['name']]
    result=dict(method=path.name.split('.')[0],shared_markers=len(markers),
        compute_streams=dict(collections.Counter(str(r['args']['stream']) for r in kernels)),
        scope='Independent8decode profile; includes prefill globally, tagged shared intervals are decode only; real kernel activity,not critical-path savings')
    if not markers:return dict(result,shared_overlap=None,reason='Original shared call has no early-shared annotation; not imputed as zero')
    groups=collections.defaultdict(list)
    for r in markers:groups[r['pid'],r['tid']].append(r)
    for rows in groups.values():rows.sort(key=lambda x:x['ts'])
    starts={k:[r['ts'] for r in v] for k,v in groups.items()};external=set()
    for r in events:
        key=r['pid'],r['tid']
        if r['cat']!='cpu_op' or key not in groups:continue
        i=bisect.bisect_right(starts[key],r['ts'])-1
        if i>=0:
            marker=groups[key][i]
            if r['ts']+r['dur']<=marker['ts']+marker['dur']+1:external.add(r['args']['External id'])
    selected=[r for r in kernels if r['args']['External id'] in external]
    s=intervals((r['ts'],r['ts']+r['dur']) for r in selected)
    h=intervals((r['ts'],r['ts']+r['dur']) for r in copies)
    if not s:raise ValueError('No actual kernels linked to early-shared annotations')
    return dict(result,shared_kernel_count=len(selected),shared_kernel_busy_us=length(s),
        shared_H2D_overlap_us=overlap(s,h),shared_overlap=overlap(s,h)/length(s),
        note='Only kernels correlated to CPU shared-call annotations; excludes device annotation ranges. Same compute stream,not compute/compute concurrency.')


def analyze():
    cfg=read_json(ROOT/'config.json');files={}
    for p,h in {**cfg['sources'],**cfg['retained_sources']}.items():
        if sha_file(p)!=h:raise ValueError('Frozen source changed: '+p)
    items=read_json(PARENT/'inputs.json')['requests'];refs={};meta={r['id']:r for r in items}
    assert sha_file(PARENT/'inputs.json')==cfg['inputs_sha256']
    for item in items:
        p=Path(item['reference_path']);assert sha_file(p)==item['reference_sha256'];files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:ref={(r['decode_step'],r['target_layer']):r for r in map(json.loads,f)}
        p=FIRST/'accuracy'/(item['id'].replace(':','_')+'.json.gz');files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:ref.update({(r['step'],1):r for r in json.load(f)})
        refs[item['id']]=ref
    records=[];native=collections.defaultdict(set);predictions=0;shared_checks=0
    trials=sorted((ROOT/'timing').glob('*.json.gz'));assert len(trials)==60
    for p in trials:
        files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        assert r['method'] in ARMS and r['decode_steps']==64
        assert r['generated_token_ids']==meta[r['id']]['generated_token_ids']
        assert r['stop_reason']==meta[r['id']]['stop_reason']
        native[r['id']].add((tuple(r['generated_token_ids']),r['stop_reason'],r['native_expert_sha256']))
        assert all(x['completion_event_count']==2 for x in r['transfers'])
        seen=set()
        for row in r['prediction_events']:
            key=row['step'],row['layer'];assert key not in seen;seen.add(key)
            wanted=refs[r['id']][key]
            assert row['candidate']==wanted['candidate'] and row['fallback_reason']==wanted['fallback_reason']
            assert set(row['ids'])==set(wanted['predicted_experts']);predictions+=1
        assert len(seen)==(1664 if r['method'].startswith('local') else 0)
        stats=r['shared_overlap']
        if r['method'].endswith('overlap'):
            assert stats['prepared_batches']==1664 and stats['prepared_leases']==9984
            assert stats['shared_moved_before_wait']==stats['shared_results_consumed']
            assert stats['bitwise_shared_checks']==0
        copies=[x for x in r['transfers'] if x['phase']=='decode']
        records.append(dict(id=r['id'],method=r['method'],round=r['round'],request_ms=r['request_ms'],
            decode_ms_per_token=r['decode_ms']/64,copies=len(copies)))
    assert predictions==49920 and len(native)==5 and all(len(x)==1 for x in native.values())
    assert len({(r['id'],r['method'],r['round']) for r in records})==60
    measured={}
    for rid in native:
        for arm in ARMS:
            part=[r for r in records if r['id']==rid and r['method']==arm];assert len(part)==3
            measured[rid,arm]={k:statistics.mean(r[k] for r in part) for k in ('request_ms','decode_ms_per_token','copies')}
    for row in csv.DictReader((ROOT/'report/summary.csv').open()):
        for metric in ('request_ms','decode_ms_per_token','copies'):
            assert abs(float(row[metric])-statistics.mean(measured[rid,row['method']][metric] for rid in native))<1e-7
    for row in csv.DictReader((ROOT/'report/paired.csv').open()):
        ds=[measured[rid,row['candidate']][row['metric']]-measured[rid,row['reference']][row['metric']] for rid in sorted(native)]
        rng=random.Random(17);boot=sorted(statistics.mean(rng.choices(ds,k=5)) for _ in range(2000))
        for k,v in [('difference',statistics.mean(ds)),('low',boot[49]),('high',boot[1949])]:assert abs(float(row[k])-v)<1e-7
    smokes=list((ROOT/'smoke').glob('*.json.gz'));assert len(smokes)==8
    for p in smokes:
        files[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        assert r['decode_steps']==8 and r['generated_token_ids']==meta[r['id']]['generated_token_ids'][:9]
        if r['method'].endswith('overlap'):
            s=r['shared_overlap'];assert s['bitwise_shared_checks']==s['shared_moved_before_wait']
            shared_checks+=s['bitwise_shared_checks']
        assert r['audit_checks']==(208 if r['method'].startswith('local') else 0)
    profiles=[]
    for arm in ('local_serial','local_overlap'):
        p=ROOT/'profile'/(arm+'.json.gz');files[str(p)]=sha_file(p);profiles.append(trace(p))
    mem=read_json(ROOT/'memory.json');assert mem['sampled_peak']<13000000000
    for phase in ('prepare','measure','report'):
        receipt=read_json(ROOT/'receipts'/(phase+'.json'));assert receipt['passed'] and receipt['identity']==cfg['identity']
        assert sha_file(ROOT/'phases'/(phase+'.json'))==receipt['output_sha256']
        from .speculating_experts import usable
        assert usable(Path(receipt['attempt']),phase=='measure')
    atomic_json(ROOT/'report/kernel_overlap.json',dict(profiles=profiles))
    value=dict(passed=True,at=now(),identity=cfg['identity'],verification_source_sha256=sha_file(Path(__file__)),
        formal=60,prediction_checks=predictions,shared_output_bitchecks=shared_checks,
        native_generation_routes_stops_identical=True,formal_NVML_sample_peak=mem['sampled_peak'],
        inputs=files,profiles=profiles,resources=budget())
    atomic_json(ROOT/'report/independent_verification.json',value)
    summary=list(csv.DictReader((ROOT/'report/summary.csv').open()));table={r['method']:r for r in summary}
    lines=[(ROOT/'report/summary.txt').read_text(),'','独立读回与结论：']
    for a,b in [('lru_overlap','lru_serial'),('local_overlap','local_serial'),('local_overlap','lru_overlap')]:
        x,y=float(table[a]['request_ms']),float(table[b]['request_ms'])
        lines.append(f'{a}相对{b}：完整请求{x-y:+.3f}ms（{100*(x/y-1):+.3f}%）。')
    lines += [f'60次正式生成/停止/原生路由一致；{predictions}次预测候选/回退/Top6一致；{shared_checks}次共享输出BF16逐位检查通过。',
        '新方案同时用于LRU与局部预取；预取收益应与同样优化后的LRU相比，不能把通用MoE执行优化算成预测收益。']
    for p in profiles:
        if p.get('shared_overlap') is not None:lines.append(f"独立8decode诊断：前移共享kernel {p['shared_kernel_busy_us']/8000:.3f}ms/Token，其中{100*p['shared_overlap']:.2f}%与H2D活动区间交叠。这不是关键路径节省量，也不作为正式耗时分解。")
    lines += ['这是同机固定5题3轮小试，不自动改默认运行路径、不自动继续其他GPU实验。',
        '代码：moe_am/shared_during_copy.py；入口：python3 -m moe_am.shared_copy_overlap run/status。',
        '正式计时不执行共享输出复算；只有smoke逐位审计增加该诊断计算。']
    (ROOT/'report/CONCLUSION.txt').write_text('\n'.join(lines)+'\n')
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','worker'));p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='worker':
        from .common import check_lease
        check_lease(a.lease_path);analyze();return
    if (ROOT/'final_complete.json').exists():print(json.dumps(read_json(ROOT/'final_complete.json')));return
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
                'python3','-m','moe_am.shared_copy_analysis','worker','--lease-path',str(monitor.path)],label='shared-copy-analysis')
    if not usable(attempt,False):raise RuntimeError('Analysis worker release unverified')
    atomic_json(ROOT/'final_complete.json',dict(passed=True,identity=read_json(ROOT/'config.json')['identity'],
        verification_sha256=sha_file(ROOT/'report/independent_verification.json'),conclusion_sha256=sha_file(ROOT/'report/CONCLUSION.txt'),
        cpu_analysis_attempt=str(attempt),resources=budget(),automatic_resume=False,at=now()))
    atomic_json(ROOT/'progress.json',dict(stage='complete',complete=60,total=60,automatic_resume=False,at=now()))


if __name__=='__main__':main()
