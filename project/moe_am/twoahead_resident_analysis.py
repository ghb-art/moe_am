"""Independent CPU readback, latency/queue bounds and final Chinese conclusion."""
import argparse,collections,csv,gzip,json,random,statistics
from pathlib import Path
from .common import atomic_json,read_json,sha_file,now,check_lease
from .twoahead_resident import ROOT,EX,MODEL,ARMS,budget,guarded,prediction_reference


def quantile(v,p):
    if not v:return None
    v=sorted(v);return v[round((len(v)-1)*p)]


def write(path,rows):
    if not rows:return
    fields=sorted(set().union(*(r.keys() for r in rows)));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def occupied(start,end,demands):
    return sum(max(0,min(end,r['gpu_end_offset_ns'])-max(start,r['gpu_start_offset_ns'])) for r in demands)


def accepted(phase):
    from .speculating_experts import usable
    path=ROOT/'receipts'/(phase+'.json');receipt=read_json(path)
    assert receipt['passed'] and receipt['identity']==read_json(ROOT/'config.json')['identity']
    assert receipt['output_sha256']==sha_file(ROOT/'phases'/(phase+'.json'))
    if usable(Path(receipt['attempt']),phase in ('smoke','timing','diagnose')):return
    proof=Path(receipt['release_reverification']);assert sha_file(proof)==receipt['release_reverification_sha256']
    recovered=read_json(proof);original=Path(receipt['attempt'])/'release.json'
    assert recovered['original_release_sha256']==sha_file(original) and recovered['original_release_unchanged']
    assert not recovered['remaining_owned_gpu'] and all(x is None for x in recovered['processes'].values())
    assert recovered['state']['ExitCode']==0 and not recovered['state']['Running'] and recovered['state']['Pid']==0


def analyze():
    cfg=read_json(ROOT/'config.json');inputs={};checks=0;states=collections.defaultdict(set);measurements={}
    for p,h in {**cfg['sources'],**cfg['retained'],**read_json(ROOT/'gpu_config.json')['sources']}.items():assert sha_file(p)==h
    refs={}
    paths=list((ROOT/'timing/requests').glob('*.json.gz'));assert len(paths)==45
    copied=collections.defaultdict(list);latencies=collections.defaultdict(list)
    for p in sorted(paths):
        inputs[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        rid,arm=r['id'],r['method'];assert r['decode_steps']==64 and r['expert_slots']==310
        states[rid].add((tuple(r['generated_token_ids']),r['stop_reason'],r['native_expert_sha256']))
        if (arm,rid) not in refs:refs[arm,rid]=prediction_reference(arm,rid)
        for row in r['prediction_events']:
            want=refs[arm,rid][row['step'],row['layer']]
            assert row['candidate']==want['candidate'] and row['fallback_reason']==want['fallback_reason']
            assert set(row['ids'])==set(want['predicted_experts']);checks+=1
            latencies[arm].append((row['cpu_result_ready_ns']-row['enqueued_ns'])/1e6)
        assert len(r['prediction_events'])==(0 if arm=='demand' else 1600)
        assert not any(x['layer']==1 for x in r['transfers'])
        assert all(x['completion_event_count']==2 for x in r['transfers'])
        stats=r['shared_copy'];assert stats['prepared_batches']==1664 and stats['prepared_leases']==9984
        value=dict(request_ms=r['request_ms'],decode_ms_per_token=r['decode_ms']/64,
            copies=sum(x['phase']=='decode' for x in r['transfers']))
        measurements.setdefault((rid,arm),[]).append(value)
        copied[arm].append(value['copies'])
    assert checks==48000 and len(states)==5 and all(len(v)==1 for v in states.values())
    means={key:{m:statistics.mean(r[m] for r in rows) for m in rows[0]} for key,rows in measurements.items()}
    assert all(len(v)==3 for v in measurements.values())
    for row in csv.DictReader((ROOT/'report/timing_summary.csv').open()):
        for m in ('request_ms','decode_ms_per_token','copies'):
            assert abs(float(row[m])-statistics.mean(means[rid,row['method']][m] for rid in states))<1e-7
    for row in csv.DictReader((ROOT/'report/paired.csv').open()):
        differences=[means[rid,row['candidate']][row['metric']]-means[rid,row['reference']][row['metric']] for rid in sorted(states)]
        rng=random.Random(17);draws=sorted(statistics.mean(rng.choices(differences,k=5)) for _ in range(2000))
        assert abs(float(row['difference'])-statistics.mean(differences))<1e-7
        assert abs(float(row['low'])-draws[49])<1e-7 and abs(float(row['high'])-draws[1949])<1e-7
    shared_checks=0
    for p in (ROOT/'smoke').glob('*.json.gz'):
        with gzip.open(p,'rt') as f:r=json.load(f)
        shared_checks+=r['shared_copy']['bitwise_shared_checks']
        assert r['decode_steps']==8 and r['audit_checks']==(0 if r['method']=='demand' else 200)
    assert len(list((ROOT/'smoke').glob('*.json.gz')))==6
    panels=[];windows=[];queue=[];layer_diagnostics=[];profiles=[]
    diagnostic=list((ROOT/'diagnose/requests').glob('*.json.gz'));assert len(diagnostic)==15
    for p in sorted(diagnostic):
        inputs[str(p)]=sha_file(p)
        with gzip.open(p,'rt') as f:r=json.load(f)
        rid,arm=r['id'],r['method'];d=r['diagnostic'];clock=d['clock']
        assert (tuple(r['generated_token_ids']),r['stop_reason'],r['native_expert_sha256']) in states[rid]
        assert len(d['copies'])==len(r['transfers']) and not any(x['layer']==1 for x in d['copies'])
        if arm=='demand':assert not r['prediction_events'];continue
        readiness=r['all_prefetch_readiness'];assert readiness['total']==sum(x['kind']=='prefetch' for x in r['transfers'])
        assert readiness['total']==readiness['ready']+readiness['not_ready']
        query={(x['step'],x['target']):x for x in d['query_readiness']};assert len(query)==1600
        checkpoints={(x['step'],x['layer']):x['started_ns'] for x in readiness['checkpoints']}
        gates={(x['step'],x['target']):x for x in r['gate_events']}
        for row in r['prediction_events']:
            key=row['step'],row['layer'];q=query[key];gate=gates[key]
            assert q['source']==row['layer']-(2 if arm=='two' else 1)
            end=row['cpu_result_ready_ns'];entry=gate['native_gate_cpu_ns'];target=checkpoints[key]
            item=dict(id=rid,method=arm,step=key[0],layer=key[1],source=q['source'],
                enqueue_to_ID_ms=(end-q['packet_enqueue_ns'])/1e6,
                D2H_ready_to_ID_ms=(end-q['d2h_cpu_ready_ns'])/1e6,
                CPU_ID_to_Gate_pre_ms=(entry-end)/1e6,CPU_ID_to_real_Top6_ms=(target-end)/1e6,
                ID_before_Gate_pre=end<entry,ID_before_real_Top6=end<target,clock_valid=clock['valid'])
            if clock['valid']:
                item.update(snapshot_to_Gate_pre_low_ms=(entry-clock['origin_high_ns']-q['producer_gpu_offset_ns'])/1e6,
                    snapshot_to_Gate_pre_high_ms=(entry-clock['origin_low_ns']-q['producer_gpu_offset_ns'])/1e6)
            windows.append(item)
        backlog=d['prediction_backlog'];assert len(backlog)==1600
        demand=[x for x in d['copies'] if x['kind']=='demand']
        for row in d['copies']:
            if row['kind']!='prefetch' or row['phase']!='decode':continue
            item=dict(id=rid,method=arm,copy_id=row['copy_id'],step=row['step'],layer=row['layer'],expert=row['expert'],clock_valid=clock['valid'])
            if clock['valid']:
                start=row['gpu_start_offset_ns'];submit=row['submit_ns']
                low=occupied(submit-clock['origin_low_ns'],start,demand)/1e6
                high=occupied(submit-clock['origin_high_ns'],start,demand)/1e6
                assert high>=low-1e-7
                item.update(queued_demand_bracket_lower_ms=low,queued_demand_bracket_upper_ms=high,
                    confirmed_demand_ahead=low>0,
                    submit_to_gpu_start_lower_ms=(clock['origin_low_ns']+start-submit)/1e6,
                    submit_to_gpu_start_upper_ms=(clock['origin_high_ns']+start-submit)/1e6)
            queue.append(item)
        counts=collections.Counter(x['reason'] for x in readiness['events'])
        retries=collections.Counter()
        for x in d['admission_block_intervals']:retries[x['reason']]+=x['attempts']
        panels.append(dict(id=rid,method=arm,clock_valid=clock['valid'],physical_prefetch=readiness['total'],
            ready=readiness['ready'],not_ready=readiness['not_ready'],ready_fraction=readiness['ready']/readiness['total'],
            predictions_with_prior_demands=sum(x['unfinished_demand_count']>0 for x in backlog),predictions=1600,
            demand_rejections=sum(retries[k] for k in ('demand_submitter_active','demand_batch_not_submitted','demand_submission_priority','submission_lock_busy')),
            rejection_by_reason=dict(retries),readiness_reasons=dict(counts)))
        for layer in range(2,27):
            part=[x for x in readiness['events'] if x['layer']==layer]
            layer_diagnostics.append(dict(id=rid,method=arm,layer=layer,physical_prefetch=len(part),ready=sum(x['ready'] for x in part),
                unfinished_prior_demand_predictions=sum(x['unfinished_demand_count']>0 for x in backlog if x['target']==layer)))
    summaries=[]
    for arm in ('one','two'):
        ws=[r for r in windows if r['method']==arm];ps=[r for r in panels if r['method']==arm];qs=[r for r in queue if r['method']==arm]
        valid=[r for r in qs if r['clock_valid']]
        row=dict(method=arm,diagnostic_requests=len(ps),ready_fraction_request_equal=statistics.mean(r['ready_fraction'] for r in ps),
            ready_copies_per_request=statistics.mean(r['ready'] for r in ps),physical_prefetch_per_request=statistics.mean(r['physical_prefetch'] for r in ps),
            prediction_with_demand_inflight_fraction=statistics.mean(r['predictions_with_prior_demands']/1600 for r in ps),
            demand_admission_rejection_attempts=sum(r['demand_rejections'] for r in ps),
            enqueue_to_ID_mean_ms=statistics.mean(r['enqueue_to_ID_ms'] for r in ws),enqueue_to_ID_P95_ms=quantile([r['enqueue_to_ID_ms'] for r in ws],.95),
            D2H_ready_to_ID_mean_ms=statistics.mean(r['D2H_ready_to_ID_ms'] for r in ws),
            CPU_ID_to_Gate_pre_mean_ms=statistics.mean(r['CPU_ID_to_Gate_pre_ms'] for r in ws),
            CPU_ID_to_real_Top6_mean_ms=statistics.mean(r['CPU_ID_to_real_Top6_ms'] for r in ws),
            ID_before_Gate_pre_fraction=statistics.mean(r['ID_before_Gate_pre'] for r in ws),
            ID_before_real_Top6_fraction=statistics.mean(r['ID_before_real_Top6'] for r in ws),
            calibrated_prefetch=len(valid),confirmed_demand_ahead_copies=sum(r['confirmed_demand_ahead'] for r in valid))
        if valid:
            row.update(queued_demand_lower_mean_ms=statistics.mean(r['queued_demand_bracket_lower_ms'] for r in valid),
                queued_demand_upper_mean_ms=statistics.mean(r['queued_demand_bracket_upper_ms'] for r in valid))
        timed=[r for r in ws if r['clock_valid']]
        if timed:row.update(snapshot_to_Gate_pre_low_mean_ms=statistics.mean(r['snapshot_to_Gate_pre_low_ms'] for r in timed),snapshot_to_Gate_pre_high_mean_ms=statistics.mean(r['snapshot_to_Gate_pre_high_ms'] for r in timed))
        summaries.append(row)
    for name,rows in [('event_windows',windows),('queue_bounds',queue),('diagnostic_summary',summaries),('diagnostic_by_layer',layer_diagnostics)]:write(ROOT/'report'/(name+'.csv'),rows)
    memory=[]
    p=ROOT/'host_memory_samples.jsonl'
    if p.exists():
        for line in p.open():memory.append(json.loads(line))
    memory_report=dict(scope='Host samples of this campaign only; processRSS/PSS and cgroup charge are different accounting',
        sampled_process_RSS_peak=max((r.get('VmRSS_bytes',0) for r in memory),default=None),
        sampled_process_PSS_peak=max((r.get('smaps_Pss_bytes',0) for r in memory),default=None),
        observed_kernel_cgroup_peak=max((int(r['memory.peak']) for r in memory),default=None),
        GPU={phase:read_json(ROOT/phase/'memory.json')['sampled_peak'] for phase in ('smoke','timing','diagnose')})
    assert all(v<13000000000 for v in memory_report['GPU'].values())
    atomic_json(ROOT/'report/memory_summary.json',memory_report)
    for phase in ('audit','accuracy','smoke','timing','diagnose','report'):accepted(phase)
    table=list(csv.DictReader((ROOT/'report/timing_summary.csv').open()));quality=read_json(ROOT/'accuracy/summary.json')['results']
    text=[(ROOT/'report/summary.txt').read_text(),'','独立诊断结果：']
    for r in summaries:
        text.append(f"{r['method']}：预测发布至CPU ID平均{r['enqueue_to_ID_mean_ms']:.3f}ms/P95{r['enqueue_to_ID_P95_ms']:.3f}ms；ID至Gate入口余量{r['CPU_ID_to_Gate_pre_mean_ms']:.3f}ms，至真实Top6 CPU-ready余量{r['CPU_ID_to_real_Top6_mean_ms']:.3f}ms。")
        text.append(f"全部物理预取：每请求{r['physical_prefetch_per_request']:.1f}次，检查点ready{r['ready_copies_per_request']:.1f}次，请求等权就绪率{r['ready_fraction_request_equal']:.2%}；不按是否选中过滤。")
        text.append(f"预测就绪时仍有按需复制未完成的比例{r['prediction_with_demand_inflight_fraction']:.2%}；真实按需优先/提交锁拒绝重试{r['demand_admission_rejection_attempts']}次。重试次数不是等待毫秒。")
        if r['calibrated_prefetch']:
            text.append(f"已校准{r['calibrated_prefetch']}次预取，其中{r['confirmed_demand_ahead_copies']}次确认提交后队列前方仍有按需复制Event括号占用；按需占用均值界[{r['queued_demand_lower_mean_ms']:.3f},{r['queued_demand_upper_mean_ms']:.3f}]ms。这是排队证据，不是纯DMA或独立因果延迟。")
        else:text.append('跨时钟校准未满足：提交后队列时间未测，不补零。')
    text += ['',f'独立逐事件核对正式预测{checks}次、共享输出BF16核对{shared_checks}次，全部生成、原生路由和停止原因一致。',
        '第2层新增3200事件经过独立CPU匹配/状态/Gate核验；3–26层76800历史事件只读复用。',
        '时间线文件：event_windows.csv逐Token/层；queue_bounds.csv逐复制；admission_retries.csv记录真实拒绝原因；all_prefetch_readiness.csv记录统一检查点状态。',
        '跨设备时间保留校准误差；无效校准不输出时间。初始化搬运64专家单列在每阶段setup，不算请求内搬运。',
        '计时只代表固定5题3轮条件；三组共用310槽及第1层全常驻，不能把首层驻留的收益当成提前两层的独立收益。']
    (ROOT/'report/CONCLUSION.txt').write_text('\n'.join(text)+'\n')
    value=dict(passed=True,at=now(),source_sha256=sha_file(__file__),formal=45,diagnostic=15,prediction_checks=checks,
        shared_bitchecks=shared_checks,all_native_generation_stops_routes_identical=True,inputs=inputs,memory=memory_report,resources=budget())
    atomic_json(ROOT/'report/independent_verification.json',value);return value


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','worker'));p.add_argument('--lease-path');a=p.parse_args()
    if a.command=='worker':check_lease(a.lease_path);analyze();return
    if (ROOT/'final_complete.json').exists():print(json.dumps(read_json(ROOT/'final_complete.json')));return
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .speculating_experts import usable
    atomic_json(EX/'analysis_source.json',dict(source=__file__,sha256=sha_file(__file__)))
    with guarded() as guard:
        cls=cpu_monitor_type(guard.GammaBudgetMonitor)
        with cls(output=ROOT,execution=EX,poll=1) as monitor:
            configure(monitor,ROOT,MODEL)
            attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','python3','-m','moe_am.twoahead_resident_analysis','worker','--lease-path',str(monitor.path)],label='resident-final-analysis')
    assert usable(attempt,False)
    atomic_json(ROOT/'final_complete.json',dict(passed=True,analysis_attempt=str(attempt),
        verification_sha256=sha_file(ROOT/'report/independent_verification.json'),conclusion_sha256=sha_file(ROOT/'report/CONCLUSION.txt'),
        automatic_resume=False,resources=budget(),at=now()))
    atomic_json(ROOT/'progress.json',dict(stage='complete',formal=45,diagnostic=15,automatic_resume=False,at=now()))


if __name__=='__main__':main()
