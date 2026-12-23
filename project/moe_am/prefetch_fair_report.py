"""Whole-request fair-baseline selection and two-worker confirmation.

Uses complete actual raw logs after lossless decoding, including unchanged
native labels and transfer events. No matching, model forward or timing is
performed by the report. The old accuracy evidence is referenced explicitly.
"""
from collections import Counter
from pathlib import Path
import math
import statistics

from .common import atomic_json,read_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import (CORE_METRICS,SERVICE_METRICS,aggregate,
    paired_results,_phase,_input_sets)
from .prefetch_lossless_log import decode,SCHEMA

require=old.require


def select_configuration(requests,summaries):
    """Never discard untouched default LRU, even if managed LRU is slower."""
    names={'demand','managed_demand','base','optimized'}
    index={(row['id'],row['method']):row for row in requests}
    ids=sorted({row['id'] for row in requests})
    require(len(ids)==5 and len(index)==len(requests) and set(index)=={(rid,name) for rid in ids for name in names},
            'Fair pilot needs all four methods on the same five requests')
    summary={row['method']:row for row in summaries}
    require(len(summary)==len(summaries) and set(summary)==names,'Missing or duplicate fair pilot summaries')
    baselines=['demand']
    if any(summary['managed_demand'][metric]<summary['demand'][metric] for metric in CORE_METRICS):
        baselines.append('managed_demand')
    ranking=[]
    for name in ('base','optimized'):
        gains={}
        for baseline in baselines:
            for metric in CORE_METRICS:
                pairs=[(index[rid,name][metric],index[rid,baseline][metric]) for rid in ids]
                require(all(math.isfinite(p) and math.isfinite(d) and p>0 and d>0 for p,d in pairs),
                        'Nonpositive or nonfinite pilot latency')
                gains[baseline+':'+metric]=statistics.mean(1-p/d for p,d in pairs)
        ranking.append(dict(method=name,mean_relative_gains=gains,
            weakest_mean_relative_gain=min(gains.values()),
            **{metric:summary[name][metric] for metric in CORE_METRICS}))
    ranking.sort(key=lambda row:(-row['weakest_mean_relative_gain'],row['service_wall_ms'],row['method']))
    return dict(selected=dict(method=ranking[0]['method'],depth=1,lead=1,k=4),
                baselines=baselines,ranking=ranking)


def confirmation_pairs(requests,ids,*,phase,candidate,baselines):
    return [row for reference in baselines for row in paired_results(requests,ids,phase=phase,
                                                                    candidate=candidate,reference=reference)]


def achieved(batches,*,candidate,baselines):
    require(set(batches)=={'confirm1','confirm2'} and baselines and baselines[0]=='demand'
        and len(set(baselines))==len(baselines) and set(baselines)<={'demand','managed_demand'}
        and candidate in ('base','optimized'),
        'Need two confirmation workers and untouched default LRU')
    expected={(reference,metric) for reference in baselines for metric in CORE_METRICS}
    for phase,rows in batches.items():
        require(len(rows)==len(expected) and {(r['reference'],r['metric']) for r in rows}==expected
            and all(r['phase']==phase and r['candidate']==candidate and r['requests']==10
                and r['repeats_per_request']==3 and r['bootstrap_repeats']==2000 for r in rows),
            'Confirmation scope is incomplete or foreign')
    return all(row['relative_speedup_low95']>=.02 for rows in batches.values() for row in rows)


def service_values(raw,*,managed):
    timing=raw['cpu_memory_after_request'].get('service_timing')
    require(isinstance(timing,dict) and timing['method']==raw['method'] and timing['request_id']==raw['id']
        and timing['managed'] is managed and timing['diagnostic_trace'] is False,'Wrong method-specific GC timing')
    values={name:timing[name] for name in SERVICE_METRICS}
    require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values.values())
        and values['service_wall_ms']+1e-6>=values['callback_wall_ms']+values['maintenance_wall_ms']
        and values['callback_wall_ms']>=raw['request_ms'],'Service boundary excludes required work')
    maintenance=timing['maintenance']
    if managed:
        require(isinstance(maintenance,dict) and maintenance['generation']==2 and maintenance['reason']=='request_full_gc'
            and abs(maintenance['wall_ns']/1e6-values['maintenance_wall_ms'])<1e-6,'Managed GC was hidden or missing')
    else:
        require(maintenance is None and values['maintenance_wall_ms']==0,'Untouched LRU was charged a forced collection')
    return values


def _collect(root,phase,cfg,items,inputs,reference,*,selection=None):
    from .prefetch_fair import plan_for
    from .prefetch_fused_grid_report import validate_request,_setup,_row
    stage=_phase(root,phase,cfg,inputs);plan=plan_for(phase,selection)
    parameters={m['name']:m for m in plan['methods']};names=list(parameters);ids=[r['id'] for r in items]
    require(stage['methods']==plan['methods'] and stage['resident_depth']==1 and stage['slots']==310
        and stage['rounds']==3 and stage['request_ids']==ids,'Fair stage plan/input/layout differs')
    truths={item['id']:old._truth(item,inputs) for item in items}
    refs={rid:reference(1,rid) for rid in ids};resources=_setup(root,phase,1,inputs)
    rows=[];seen=set();actual_order=[];kinds=Counter();checks=0;prefill={};serialization=[]
    for proof in stage['outputs']:
        path=Path(proof['path'])
        require(path.is_relative_to(root/phase) and sha_file(path)==proof['sha256'],'Committed archive path/SHA differs')
        archive=old._zipped(path,inputs)
        require(archive.get('schema')==SCHEMA,'Supplement must retain full actual lossless raw logs')
        raw=decode(archive);rid,name,kind=raw['id'],raw['method'],raw['grid_kind']
        require(rid in truths and name in parameters and proof['id']==rid and proof['method']==name
            and proof['kind']==kind and raw['grid_identity']==cfg['identity'],'Foreign fair raw receipt')
        marker=kind,rid,name,raw['round'];require(marker not in seen,'Duplicate actual raw receipt');seen.add(marker)
        actual_order.append(marker)
        require(kind in ('smoke','warmup','timing') and raw['decode_steps']==(64 if kind=='timing' else 8)
            and raw['performance_comparison'] is (kind=='timing') and raw['prefetch_readiness'] is None
            and raw['profiling'] is None,'Incomplete actual run or profiling in formal timing')
        method=parameters[name];actual=raw['candidate_optimization']
        if method['lead']:
            require(isinstance(actual,dict) and actual['compact_projection'] is True and actual['finite_commit'] is True
                and actual['additional_GPU_history_storage_bytes']==0,'Existing exact CPU helpers are missing')
            lazy=actual.get('lazy_admission')
            if name=='optimized':
                require(isinstance(lazy,dict) and lazy['enabled'] and lazy['admission_control_flow_AST_equal']
                    and lazy['ranked_loop_changed_calls']==1 and lazy['original_public_prefetch_unchanged']
                    and lazy['new_GPU_or_pinned_storage_bytes']==lazy['new_history_or_queue_bytes']==0,
                    'Lazy admission was not actually installed with identical control flow')
            else:require(lazy is None,'Lazy admission leaked into base')
            ranked=actual.get('ranked_gate_smoke')
            if kind=='timing':require(ranked is None,'Diagnostic ranked Gate ran inside formal performance')
            else:
                require(isinstance(ranked,dict) and ranked['enabled'] and ranked['coverage_passed']
                    and ranked['calls']==25*raw['decode_steps']
                    and ranked['additional_history_key_value_or_weight_storage_bytes']==0,
                    'Smoke full6 score order was not checked by original ranked Gate')
        else:require(actual is None,'Prediction helpers leaked into demand LRU')
        checks+=validate_request(raw,steps=raw['decode_steps'],method=method,depth=1,
            reference=refs[rid] if method['lead'] else {},truth=truths[rid],audit=kind!='timing')
        sequence=[(r['layer'],r['expert']) for r in raw['transfers'] if r['phase']=='prefill']
        require(rid not in prefill or prefill[rid]==sequence,'Cold prefill physical sequence changed')
        prefill[rid]=sequence;kinds[kind]+=1
        serialization.append(dict(path=str(path),raw_json_bytes=archive['raw_json_bytes'],serialization_ns=archive['serialization_ns']))
        if kind=='timing':
            row=_row(raw,method);row.update(service_values(raw,managed=name!='demand'))
            row.update(phase=phase,resident_depth=1,expert_slots=310,lead=method['lead'],k=method['k'])
            rows.append(row)
    formal=len(ids)*len(names)*3
    require(kinds==Counter(smoke=2*len(names),warmup=len(names),timing=formal)
        and stage['formal_requests']==formal,'Not all planned fair requests completed')
    from .prefetch_fair_runtime import request_plan
    expected_order=[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)]
    require(actual_order==expected_order,'Actual method positions differ from the frozen request/round rotation')
    requests,summaries=aggregate(rows,names,ids,3)
    for collection in (requests,summaries):
        for row in collection:row.update(phase=phase,resident_depth=1,expert_slots=310)
    maintenance=[];expected_modes={name:name!='demand' for name in names}
    for path in sorted((root/phase/'maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['identity']==cfg['identity'] and gc['managed_by_method']==expected_modes
            and gc['gc_state_restored'] and gc['diagnostic_only'] is False and gc['tail_maintenance'] is None
            and gc['initial_maintenance']['reason']=='common_post_warmup_initial_full_gc',
            'Mixed-process GC policy, common initialization or restoration differs')
        maintenance.append(value)
    require(maintenance,'Actual continuous worker/maintenance records missing')
    return dict(rows=rows,requests=requests,summary=summaries,resources=resources,
                maintenance=maintenance,serialization=serialization,reference_checks=checks)


def select():
    from .prefetch_fair import ROOT,budget,prediction_reference
    inputs={};cfg=old._configuration(ROOT,inputs);pilot,_=_input_sets(cfg,inputs)
    result=_collect(ROOT,'pilot',cfg,pilot,inputs,prediction_reference)
    value=dict(passed=True,identity=cfg['identity'],**select_configuration(result['requests'],result['summary']),
        pilot_summary=result['summary'],
        hypothesis='Delaying protection-object construction until admission passes early rejection may reduce Python allocation/GC cost; prediction, public cache decisions and full-six protection remain unchanged. This is unproven before full service timing.',
        inputs=inputs,scope='Pilot selection is not goal completion. It selects one candidate, never removes default LRU; carry managed LRU if faster on any main mean')
    path=ROOT/'selection.json'
    if path.exists():require(read_json(path)==value,'Frozen fair selection changed')
    else:budget(128<<10);atomic_json(path,value)
    return value


def report():
    from .prefetch_fair import ROOT,budget,prediction_reference
    from .prefetch_fused_grid_report import _quality
    inputs={};cfg=old._configuration(ROOT,inputs);pilot,confirmation=_input_sets(cfg,inputs)
    selection=old._read(ROOT/'selection.json',inputs)
    pilot_result=_collect(ROOT,'pilot',cfg,pilot,inputs,prediction_reference)
    computed=select_configuration(pilot_result['requests'],pilot_result['summary'])
    require(all(selection[key]==computed[key] for key in computed),'Selection changed after confirmation')
    results={'pilot':pilot_result}
    for phase in ('confirm1','confirm2'):
        results[phase]=_collect(ROOT,phase,cfg,confirmation,inputs,prediction_reference,selection=selection)
    chosen=selection['selected']['method'];baselines=selection['baselines'];ids=[r['id'] for r in confirmation]
    pairs={phase:confirmation_pairs(results[phase]['requests'],ids,phase=phase,candidate=chosen,baselines=baselines)
           for phase in ('confirm1','confirm2')}
    passed=achieved(pairs,candidate=chosen,baselines=baselines)
    summary=dict(passed=True,campaign_complete=True,stable_two_percent_achieved=passed,identity=cfg['identity'],
        selected=selection['selected'],baselines=baselines,confirmation_paired=pairs,
        summaries=[row for result in results.values() for row in result['summary']],
        reused_quality_reference=_quality(inputs),inputs=inputs,
        reference_checks=sum(result['reference_checks'] for result in results.values()),
        resources={phase:dict(setup=result['resources']['setup'],sampled=result['resources']['memory']['sampled_peak'],
                             continuous_maintenance=result['maintenance']) for phase,result in results.items()},
        serialization=[r for result in results.values() for r in result['serialization']],
        caveats=['The default LRU keeps original automatic GC and receives no forced per-request GC.',
            'Methods share one interpreter; preceding managed cleanup can benefit the following default request. This is not independent-interpreter evidence.',
            'Three rounds are averaged per request, then requests are equal;2000 whole-request paired resamples with seed17.',
            'Four-arm three-round pilot position counts differ by at most one overall; not all four positions occur per request.',
            'Two confirmations use the same10 IDs in fresh workers. They are disjoint from this pilot but were already measured in an earlier campaign; not two independent data sets.',
            'Service includes each managed fullGC and cleanup. Actual raw compression/write cost is outside prediction service and inside worker/setup wall.',
            'Pure LRU shares model/history allocation in this worker; no extra cache capacity is granted to any arm.',
            'CPU RSS/PSS are after-request samples, not peaks; sampled total GPU use is not an instantaneous hard cap.',
            'Prior accuracy was not recomputed; unchanged reference candidates, full6 labels, state hashes in real smokes and actual generated/native IDs are validated.'])
    destination=ROOT/'report';budget(3<<20);destination.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary')):
        old._write(destination/filename,[row for result in results.values() for row in result[key]])
    old._write(destination/'paired.csv',[row for values in pairs.values() for row in values])
    old._write(destination/'serialization.csv',summary['serialization']);atomic_json(destination/'summary.json',summary)
    lines=['DeepSeek 单层Top4：原样默认GC LRU公平补充对照','',
        '完整执行不等于目标通过；两个确认worker的所有保留基线和三项主指标，95%请求配对增益区间下界均须达到2%。',
        '本轮稳定2%目标：'+('通过' if passed else '未通过')+'；选择方法：'+chosen+'。','',
        '阶段 | 方法 | 核心请求ms | decode ms/Token | 含自身维护的服务ms | 显式GC ms | 按需/预取复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in summary['summaries']:
        lines.append('%s | %s | %.3f | %.6f | %.3f | %.3f | %.1f / %.1f' %
            (row['phase'],row['method'],row['request_ms'],row['decode_ms_per_token'],row['service_wall_ms'],
             row['maintenance_wall_ms'],row['demand'],row['prefetch']))
    lines+=['','批次 | 相对基线 | 指标 | 请求等权提速 | 95%区间','--- | --- | --- | ---: | ---']
    for phase,rows in pairs.items():
        for row in rows:lines.append('%s | %s | %s | %.3f%% | [%.3f%%, %.3f%%]' %
            (phase,row['reference'],row['metric'],100*row['request_equal_relative_speedup'],
             100*row['relative_speedup_low95'],100*row['relative_speedup_high95']))
    lines+=['','默认LRU无强制每请求GC；managed方法的完整回收计入自身service成本。',
        '同解释器混跑可能让默认LRU受益于前个请求的回收，不称为独立解释器实验。',
        '全量实际事件以无损压缩封装保留，解码后才执行原完整校验；不是用真实标签补写日志。',
        '初始回收、worker连续墙钟、加载建库及写盘分别保留，不用请求时间之和冒充连续墙钟。']
    (destination/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,campaign_complete=True,stable_two_percent_achieved=passed,
                selected=selection['selected'],summary_sha256=sha_file(destination/'summary.json'),output=str(destination))
