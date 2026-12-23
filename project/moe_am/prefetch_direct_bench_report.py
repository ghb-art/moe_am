"""Read-only direct-path pilot selection and conditional fair confirmation."""
from collections import Counter
from pathlib import Path
import math,statistics
from .common import atomic_json,read_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import CORE_METRICS,SERVICE_METRICS,aggregate,paired_results,_phase,_input_sets
from .prefetch_lossless_log import decode,SCHEMA

require=old.require


def select_configuration(requests,summaries):
    ranking=[]
    for depth in (2,3):
        own=[r for r in requests if r['resident_depth']==depth];index={(r['id'],r['method']):r for r in own}
        ids=sorted({r['id'] for r in own});names=('demand','managed_demand','direct')
        require(len(ids)==5 and len(index)==len(own) and set(index)=={(rid,name) for rid in ids for name in names},
                'Each direct pilot needs the same five requests and both fair LRUs')
        means={r['method']:r for r in summaries if r['resident_depth']==depth}
        require(set(means)==set(names),'Direct pilot means are incomplete')
        baselines=['demand']
        if any(means['managed_demand'][m]<means['demand'][m] for m in CORE_METRICS):baselines.append('managed_demand')
        gains={}
        for baseline in baselines:
            for metric in CORE_METRICS:
                values=[(index[rid,'direct'][metric],index[rid,baseline][metric]) for rid in ids]
                require(all(math.isfinite(a) and math.isfinite(b) and a>0 and b>0 for a,b in values),'Invalid direct pilot latency')
                gains[baseline+':'+metric]=statistics.mean(1-a/b for a,b in values)
        ranking.append(dict(depth=depth,lead=depth,k=4,method='direct',baselines=baselines,
            mean_relative_gains=gains,weakest_mean_relative_gain=min(gains.values()),
            **{m:means['direct'][m] for m in CORE_METRICS}))
    ranking.sort(key=lambda r:(-r['weakest_mean_relative_gain'],r['service_wall_ms'],r['depth']))
    best=ranking[0]
    return dict(selected={k:best[k] for k in ('depth','lead','k','method')},baselines=best['baselines'],
                promising=best['weakest_mean_relative_gain']>=.02,ranking=ranking)


def confirmation_pairs(requests,ids,phase,baselines):
    return [r for baseline in baselines for r in paired_results(requests,ids,phase=phase,candidate='direct',reference=baseline)]


def achieved(batches,baselines):
    require(set(batches)=={'confirm1','confirm2'} and baselines and baselines[0]=='demand'
        and len(set(baselines))==len(baselines) and set(baselines)<={'demand','managed_demand'},'Two fair confirmations are required')
    expected={(b,m) for b in baselines for m in CORE_METRICS}
    for phase,rows in batches.items():
        require(len(rows)==len(expected) and {(r['reference'],r['metric']) for r in rows}==expected
            and all(r['phase']==phase and r['candidate']=='direct' and r['requests']==10
                and r['repeats_per_request']==3 and r['bootstrap_repeats']==2000 for r in rows),'Incomplete direct confirmation scope')
    return all(r['relative_speedup_low95']>=.02 for rows in batches.values() for r in rows)


def service_values(raw,managed):
    timing=raw['cpu_memory_after_request'].get('service_timing')
    require(isinstance(timing,dict) and timing['method']==raw['method'] and timing['request_id']==raw['id']
        and timing['managed'] is managed and timing['diagnostic_trace'] is False,'Wrong direct GC/service ownership')
    value={name:timing[name] for name in SERVICE_METRICS}
    require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in value.values())
        and value['service_wall_ms']+1e-6>=value['callback_wall_ms']+value['maintenance_wall_ms']
        and value['callback_wall_ms']>=raw['request_ms'],'Direct service excludes necessary work')
    maintenance=timing['maintenance']
    if managed:
        require(maintenance['generation']==2 and maintenance['reason']=='request_full_gc'
            and abs(maintenance['wall_ns']/1e6-value['maintenance_wall_ms'])<1e-6,'Managed direct GC is hidden')
    else:require(maintenance is None and value['maintenance_wall_ms']==0,'Default LRU received forced GC')
    return value


def _collect(root,phase,cfg,items,inputs,reference,selection=None):
    from .prefetch_direct_bench import plan_for
    from .prefetch_fused_grid_cache import slots
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    from .prefetch_stable_runtime import request_plan
    plan=plan_for(phase,selection);depth=plan['depth'];stage=_phase(root,phase,cfg,inputs)
    methods={m['name']:m for m in plan['methods']};names=list(methods);ids=[r['id'] for r in items]
    require(stage['methods']==plan['methods'] and stage['resident_depth']==depth and stage['slots']==slots(depth)
        and stage['request_ids']==ids and stage['rounds']==3,'Direct stage input/layout/plan differs')
    truths={item['id']:old._truth(item,inputs) for item in items};refs={rid:reference(depth,rid) for rid in ids}
    resources=_setup(root,phase,depth,inputs);prep=old._read(root/phase/'direct_preparation.json',inputs)
    require(prep['identity']==cfg['identity'] and prep['rekey_calls']==1 and prep['prepare_context_calls']==1
        and prep['resident_depth']==depth and prep['history_requests']==50 and prep['history_rows']==3150
        and prep['storage_unchanged'] and prep['post_ranked_compact_binding']
        and prep['first_history_shared_and_unused'] and prep['new_GPU_history_storage_bytes']==0,
        'Direct history was not prepared once in the original storage')
    rows=[];order=[];seen=set();kinds=Counter();checks=0;prefill={};serialization=[]
    for proof in stage['outputs']:
        path=Path(proof['path']);require(path.is_relative_to(root/phase) and sha_file(path)==proof['sha256'],'Direct raw path/SHA changed')
        archive=old._zipped(path,inputs);require(archive.get('schema')==SCHEMA,'Missing full lossless direct raw log')
        raw=decode(archive);rid,name,kind=raw['id'],raw['method'],raw['grid_kind'];marker=kind,rid,name,raw['round']
        require(rid in truths and name in methods and marker not in seen and raw['grid_identity']==cfg['identity']
            and (proof['id'],proof['method'],proof['kind'])==(rid,name,kind),'Foreign/duplicate direct result')
        seen.add(marker);order.append(marker);kinds[kind]+=1
        require(kind in ('smoke','warmup','timing') and raw['decode_steps']==(64 if kind=='timing' else 8)
            and raw['performance_comparison'] is (kind=='timing') and raw['profiling'] is None
            and raw['prefetch_readiness'] is None,'Diagnostic contamination or incomplete direct request')
        method=methods[name];info=raw['candidate_optimization']
        if method['lead']:
            require(info['mechanism']=='same_row_direct_path' and info['compact_projection'] and info['finite_commit']
                and info['native_composer'] and info['additional_GPU_history_storage_bytes']==0
                and info['preparation']==prep,'Actual direct candidate uses different setup or numerical helpers')
            bridge=info['live_bridge']
            require(bridge['mechanism']=='same_row_direct_path' and bridge['lead']==depth
                and bridge['predictions_per_token']==25 and bridge['matcher_calls_per_prediction']==1
                and bridge['intermediate_gate_calls']==0 and bridge['requests']==bridge['retired']==1
                and bridge['drained'] and bridge['new_GPU_history_storage_bytes']==0,'Direct bridge lifecycle differs')
            audit=info['actual_native_audit']
            if kind=='timing':require(audit is None,'Native call counters contaminated formal timing')
            else:
                expected=25*raw['decode_steps']
                require(audit['actual_native_calls_counted'] and audit['match']==audit['route']==audit['forecasts']==expected
                    and audit['intermediate_gate_calls']==0 and 0<=audit['compose']<=expected
                    and sum(audit['composition_path_lengths'].values())==audit['compose'],'Actual direct native call count differs')
        else:require(info is None,'Direct predictor leaked into LRU')
        checks+=validate_request(raw,steps=raw['decode_steps'],method=method,depth=depth,
            reference=refs[rid] if method['lead'] else {},truth=truths[rid],audit=kind!='timing')
        sequence=[(c['layer'],c['expert']) for c in raw['transfers'] if c['phase']=='prefill']
        require(rid not in prefill or prefill[rid]==sequence,'Resident-layout prefill copy sequence changed')
        prefill[rid]=sequence
        serialization.append(dict(path=str(path),raw_json_bytes=archive['raw_json_bytes'],serialization_ns=archive['serialization_ns']))
        if kind=='timing':
            row=_row(raw,method);row.update(service_values(raw,name!='demand'))
            row.update(phase=phase,resident_depth=depth,expert_slots=slots(depth));rows.append(row)
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],
        'Actual direct method positions differ from the fixed rotation')
    require(kinds==Counter(smoke=2*len(names),warmup=len(names),timing=len(ids)*len(names)*3)
        and stage['formal_requests']==len(ids)*len(names)*3,'Direct run is incomplete')
    requests,summaries=aggregate(rows,names,ids,3)
    for collection in (requests,summaries):
        for row in collection:row.update(phase=phase,resident_depth=depth,expert_slots=slots(depth))
    maintenance=[]
    for path in sorted((root/phase/'maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['identity']==cfg['identity'] and gc['gc_state_restored'] and not gc['diagnostic_only']
            and gc['managed_by_method']=={name:name!='demand' for name in names} and gc['tail_maintenance'] is None,
            'Direct mixed-method GC policy or restoration differs')
        maintenance.append(value)
    require(maintenance,'Actual direct service/continuous maintenance record missing')
    return dict(rows=rows,requests=requests,summary=summaries,resources=resources,preparation=prep,
                maintenance=maintenance,serialization=serialization,reference_checks=checks)


def _pilots(root,cfg,pilot,inputs,reference):
    results={phase:_collect(root,phase,cfg,pilot,inputs,reference) for phase in ('pilot2','pilot3')}
    selection=select_configuration([r for v in results.values() for r in v['requests']],
                                   [r for v in results.values() for r in v['summary']])
    return results,selection


def select():
    from .prefetch_direct_bench import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);pilot,_=_input_sets(cfg,inputs)
    pilots,chosen=_pilots(ROOT,cfg,pilot,inputs,prediction_reference)
    value=dict(passed=True,identity=cfg['identity'],**chosen,
        pilot_summary=[r for v in pilots.values() for r in v['summary']],inputs=inputs,
        hypothesis='One final-target search avoids repeated rolling matching/Gates; full same-row BF16 path may lose quality. Actual end-to-end benefit is not assumed.',
        scope='Selection is not goal completion. Confirmations run only if the weakest pilot mean gain is at least2%.')
    path=ROOT/'selection.json'
    if path.exists():require(read_json(path)==value,'Frozen direct selection changed')
    else:budget(128<<10);atomic_json(path,value)
    return value


def report():
    from .prefetch_direct_bench import ROOT,CPU,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);pilot,confirmation=_input_sets(cfg,inputs)
    results,chosen=_pilots(ROOT,cfg,pilot,inputs,prediction_reference);selection=old._read(ROOT/'selection.json',inputs)
    require(all(selection[k]==v for k,v in chosen.items()),'Direct selection changed after pilot')
    pairs={};passed=False
    if selection['promising']:
        for phase in ('confirm1','confirm2'):
            results[phase]=_collect(ROOT,phase,cfg,confirmation,inputs,prediction_reference,selection)
            pairs[phase]=confirmation_pairs(results[phase]['requests'],[r['id'] for r in confirmation],phase,selection['baselines'])
        passed=achieved(pairs,selection['baselines'])
    cpu=old._read(CPU/'complete.json',inputs)
    require(inputs[str(CPU/'complete.json')]==cfg['cpu_complete_sha256'],'New direct quality source changed')
    summary=dict(passed=True,campaign_complete=True,identity=cfg['identity'],stable_two_percent_achieved=passed,
        selected=selection['selected'],promising=selection['promising'],baselines=selection['baselines'],
        confirmation_status='measured' if pairs else 'not_measured_pilot_weakest_mean_below2pct',confirmation_paired=pairs,
        summaries=[r for v in results.values() for r in v['summary']],new_CPU_quality=cpu['panels'],
        CPU_quality_scope='Independent NEW direct all50 CPU reference ledgers, not old rolling D2/D3 quality',
        inputs=inputs,reference_checks=sum(v['reference_checks'] for v in results.values()),
        resources={p:dict(setup=v['resources']['setup'],sampled=v['resources']['memory']['sampled_peak'],
                         preparation=v['preparation'],continuous_maintenance=v['maintenance']) for p,v in results.items()},
        serialization=[r for v in results.values() for r in v['serialization']],
        caveats=['D2/D3 reuse one historical row for the full ordered path; they are new methods, not the old rolling definition.',
            'Exactly25 actual native matches and Gates per Token are counted in new CPU all50 proof and real smokes; formal diagnostics are off.',
            'Each resident layout has its own default-GC and managed-GC demand LRU; more resident layers also change capacity and available time.',
            'Default LRU gets no per-request forced GC. Managed cleanup stays inside its own service; mixed-process cleanup can benefit the following default request.',
            'Three repeats are averaged within request, then request-equal;2000 paired whole-request bootstrap resamples with seed17.',
            'Two confirmation workers reuse the same10 requests, disjoint from this pilot but measured before in other campaigns; not independent datasets.',
            'CPU quiet replay is not model decode/request latency. After-request RSS is not a CPU peak; sampled GPU budget is not a hard cap.',
            'Full actual native and predicted events are retained in lossless archives; preparation and writing are separate costs, not deleted work.'])
    destination=ROOT/'report';budget(3<<20);destination.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary')):
        old._write(destination/filename,[r for v in results.values() for r in v[key]])
    if pairs:old._write(destination/'paired.csv',[r for rows in pairs.values() for r in rows])
    old._write(destination/'serialization.csv',summary['serialization']);atomic_json(destination/'summary.json',summary)
    lines=['DeepSeek 单次检索、同记录完整路径：D2/D3预取公平对照','',
        '稳定至少2%目标：'+('通过' if passed else '未通过')+'；确认状态：'+summary['confirmation_status']+'。',
        '新CPU准确率独立测量，不能沿用旧滚动方法的D2/D3准确率。','',
        '阶段 | 方法 | 槽数 | 核心请求ms | decode ms/Token | 含维护服务ms | 显式GC ms | 按需/预取复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---: | ---:']
    for r in summary['summaries']:lines.append('%s | %s | %d | %.3f | %.6f | %.3f | %.3f | %.1f / %.1f' %
        (r['phase'],r['method'],r['expert_slots'],r['request_ms'],r['decode_ms_per_token'],r['service_wall_ms'],
         r['maintenance_wall_ms'],r['demand'],r['prefetch']))
    lines+=['','只在试点最弱主指标均值提速达到2%后继续确认；均值达到2%本身仍不是稳定通过。',
        '最终通过需要两个确认worker相对所有保留LRU基线、三项主指标的请求配对95%区间下界均达到2%。',
        '目标层真实专家、分支、生成与停止仍按原生模型；预测只驱动预取。',
        '初始化重建键只发生一次，复用原矩阵容量；模型推进中不按请求重建历史。']
    (destination/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,campaign_complete=True,stable_two_percent_achieved=passed,
        confirmation_status=summary['confirmation_status'],selected=selection['selected'],summary_sha256=sha_file(destination/'summary.json'))
