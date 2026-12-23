"""Two actual arms for the earlier CPU-progress submission cutoff.

No model, build, controller or GPU work runs on import. Old three-arm system
results are background only. Existing CPU math/inputs remain fixed; this run
judges the whole native-cutoff system against its fresh same-layout LRU.
"""
from collections import Counter
from pathlib import Path
import math
import statistics

from .common import atomic_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase,CORE_METRICS
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA
from .prefetch_first_complete_report import quality
from .prefetch_inline_report import native_entry_proof
from .prefetch_direct_complete_report import (cpu_evidence,input_proof,prediction_signature,
    protocol_evidence,_fresh_workers)

require=old.require
METHODS=('demand','native')
PAIRS=(('native','demand'),)
PHASES=('lead2','lead3','confirm2','confirm3')
REPORT_PHASE={'lead2':'report2','lead3':'report3','confirm2':'reportconfirm2','confirm3':'reportconfirm3'}
INPUT_METRICS=('d2h_native_submit_ms_per_token','d2h_native_wait_ms_per_token',
    'd2h_prepare_ms_per_token','event_setup_us','event_teardown_us',
    'source0_submit_ms_per_token','source0_wait_ms_per_token','source0_bytes_per_token')
POLICY_METRICS=('previous_gate_cutoff_actions','previous_gate_cutoff_token_layers')
EXTRA_METRICS=INPUT_METRICS+POLICY_METRICS
ACTION='previous_gate_submission_cutoff'


def submission_proof(raw,cfg):
    value=raw['candidate_optimization']['submission_cutoff']
    helper=Path(__file__).with_name('prefetch_submission_cutoff.py')
    files={**cfg.get('retained',{}),**cfg.get('sources',{})}
    require(value['enabled'] and value['action']==ACTION and value['source_AST_reversion_verified']
        and files.get(str(helper))==value['helper_source_sha256']
        and value['score_loop_previous_gate_checks']==value['actual_shared_deadline_callsites']==2
        and value['CPU_progress_not_GPU_completion'] is True and value['nonresident_targets_only']
        and value['real_target_Gate_action_has_priority'] and value['future_Token_Gate_not_used']
        and value['full_forecast_and_ranked_prefix_unchanged'] and value['actual_demand_priority_unchanged']
        and value['already_submitted_copies_unchanged'] and value['scope_restored']
        and value['GPU_or_actor_drain_verified_by_this_scope'] is False
        and all(value[key]==0 for key in ('new_GPU_or_pinned_storage_bytes','new_tensor_payload_bytes',
            'new_hooks','new_tables_or_indices','new_queues','per_event_wrapper_calls')),
        'Actual source-bound CPU submission cutoff/restoration must not claim a GPU completion deadline')
    require(len(value['references'])==2 and all(files.get(str(helper.with_name(name)))==wanted
        for name,wanted in value['references'].items()),'Original score-loop/deadline source identities changed')
    return value


def cutoff_observation(raw,depth):
    """Only existing final Gate-action records: intents, not physical copies."""
    actions=layers=0
    for row in raw['gate_events']:
        own=sum(value==ACTION for value in row['actions'].values())
        if own:require(row['target']>depth,'Resident targets must not receive the earlier submission cutoff')
        actions+=own;layers+=bool(own)
    return dict(previous_gate_cutoff_actions=actions,previous_gate_cutoff_token_layers=layers)


def stage_specs(methods,lead):
    return lead in (2,3) and methods==[dict(name=name,lead=0 if name=='demand' else lead,
        k=0 if name=='demand' else 4,candidate=name!='demand') for name in METHODS]


def candidate_gate(pairs,*,phase):
    """Only native versus its same-layout default-GC demand LRU qualifies."""
    require(phase in PHASES,'Unknown fixed-horizon GPU batch')
    expected={(candidate,reference,metric) for candidate,reference in PAIRS for metric in CORE_METRICS}
    require(len(pairs)==3 and {(r['candidate'],r['reference'],r['metric']) for r in pairs}==expected,
            'All three native/LRU timing boundaries are required')
    require(all(r['phase']==phase and r['requests']==10 and r['repeats_per_request']==3
        and r['bootstrap_repeats']==2000 and r['bootstrap_seed']==17
        and all(math.isfinite(r[k]) for k in ('request_equal_relative_speedup','relative_speedup_low95','relative_speedup_high95'))
        and r['relative_speedup_low95']<=r['relative_speedup_high95'] for r in pairs),
        'Wrong request-equal bootstrap scope or nonfinite timing interval')
    selected=[r for r in pairs if r['candidate']=='native' and r['reference']=='demand']
    return ['native'] if all(r['relative_speedup_low95']>=.02 for r in selected) else []


def report_candidate_gate(first_pairs,lead):
    require(type(lead) is int and lead in (2,3),'First-batch horizon must be2 or3')
    return candidate_gate(first_pairs,phase='lead'+str(lead))


def confirmation_outcome(batches):
    require('lead2' in batches and set(batches)<=set(PHASES),'Horizon2 must be evaluated first')
    eligible=[];confirmed=[];status={2:None,3:None}
    for lead in (2,3):
        first='lead'+str(lead);second='confirm'+str(lead)
        if first not in batches:
            require(second not in batches,'Cannot confirm an unmeasured horizon');continue
        if lead==3:
            require(2 not in confirmed,'Horizon3 stays unmeasured after horizon2 achieved the two-worker objective')
            require(2 not in eligible or 'confirm2' in batches,'Horizon2 qualification must be confirmed before advancing to3')
        own=report_candidate_gate(batches[first],lead)
        if own:eligible.append(lead)
        if second in batches:
            require(own,'Fresh confirmation forbidden after no first-batch qualifying native method')
            passed=bool(candidate_gate(batches[second],phase=second))
            if passed:confirmed.append(lead)
            status[lead]='confirmed' if passed else 'confirmation_failed'
        else:status[lead]='confirmation_unmeasured' if own else 'first_batch_failed'
    return dict(selected_lead=next(iter(confirmed),None),first_batch_eligible_leads=eligible,confirmed_leads=confirmed,
        confirmed_methods=['native'] if confirmed else [],stable_two_percent_achieved=bool(confirmed),
        second_worker_measured=any(phase.startswith('confirm') for phase in batches),
        lead2_status=status[2],lead3_status=status[3],
        reason='Native passed all three lower95>=2% bounds in both fresh workers of the same horizon' if confirmed else
            'No horizon has met all three lower95>=2% bounds in two fresh same-horizon workers')


def quality_summary(rows,ids):
    result=[]
    for method,scope in sorted({(row['method'],row['scope']) for row in rows}):
        require(method in METHODS[1:],'Demand LRU cannot have forecast quality')
        groups=[[r for r in rows if (r['method'],r['scope'],r['id'])==(method,scope,rid)] for rid in ids]
        require(all(len(part)==3 for part in groups),'Every quality request must retain three actual repeats')
        result.append(dict(method=method,scope=scope,requests=10,repeats_per_request=3,
            **{name:statistics.mean(statistics.mean(r[name] for r in part) for part in groups)
               for name in ('recall_at_6','exact_match')}))
    for scope in {row['scope'] for row in result}:
        part=[r for r in result if r['scope']==scope]
        require({r['method'] for r in part}==set(METHODS[1:])
            and len(part)==1,
            'Only native has actual forecast quality; no absent reference row may be fabricated')
    return result


def collect(root,phase,cfg,inputs,reference):
    from . import prefetch_submission_bench as experiment
    from .prefetch_submission_runtime import validate_saved
    from .prefetch_fused_grid_report import _setup,_row
    from .prefetch_fused_grid_cache import slots
    from .prefetch_stable_runtime import request_plan
    require(phase in PHASES,'Unknown direct GPU batch')
    fresh=old._read(cfg['pilot_manifest'],inputs);items,ids=fresh['requests'],fresh['request_ids']
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and tuple(ids)==tuple(experiment.REQUEST_IDS)
        and ids==[r['id'] for r in items] and len(ids)==len(set(ids))==10 and 'gsm8k:test:203' in ids,
        'All ten fixed confirmation requests, including203, must remain')
    plan=experiment.plan_for(phase);lead=plan['depth'];methods={m['name']:m for m in plan['methods']}
    require(tuple(methods)==METHODS and stage_specs(plan['methods'],lead),'Wrong fixed-horizon two-arm plan')
    stage=_phase(root,phase,cfg,inputs)
    require(stage['methods']==plan['methods'] and stage['request_ids']==ids and stage['rounds']==3
        and stage['resident_depth']==lead and stage['slots']==slots(lead),'Actual plan/resident layout changed')
    truths={r['id']:old._truth(r,inputs) for r in items};refs={rid:reference(lead,rid) for rid in ids}
    resources=_setup(root,phase,lead,inputs);preparation=old._read(root/phase/'direct_preparation.json',inputs)
    require(preparation['identity']==cfg['identity'] and preparation['resident_depth']==lead
        and preparation['rekey_calls']==preparation['prepare_context_calls']==1
        and preparation['history_requests']==50 and preparation['history_rows']==3150
        and preparation['storage_unchanged'] and preparation['post_ranked_compact_binding']
        and preparation['first_history_shared_and_unused'] and preparation['new_GPU_history_storage_bytes']==0,
        'One worker must prepare/rekey the original full50 bank once before measurement')
    submission_setup=old._read(root/phase/'submission_setup.json',inputs)
    require(submission_setup['identity']==cfg['identity'] and submission_setup['prepare_calls']==1
        and submission_setup['compiled_functions']==2 and submission_setup['source_AST_reversion_verified']
        and submission_setup['actual_model_runner_calls']==1
        and submission_setup['actual_candidate_scopes']==submission_setup['actual_restored_scopes']==33
        and submission_setup['new_tensor_payload_bytes']==submission_setup['new_GPU_or_pinned_storage_bytes']==0,
        'One worker prepares the two small policy functions once and restores all33 native request scopes')
    rows=[];quality_rows=[];proofs=[];events=[];cutoff_rows=[]
    seen=set();order=[];kinds=Counter();prefill={};signatures={};variants={};checks=0;native_entries=0;native_requests=0
    for item in stage['outputs']:
        path=Path(item['path']);require(path.is_relative_to(root/phase) and sha_file(path)==item['sha256'],'Actual raw archive identity changed')
        packed=old._zipped(path,inputs);require(packed.get('schema')==SCHEMA,'Lossless full raw archive required')
        raw=decode(packed);rid,name,kind=raw['id'],raw['method'],raw['grid_kind'];marker=kind,rid,name,raw['round']
        require(rid in truths and name in methods and raw['grid_identity']==cfg['identity'] and marker not in seen
            and (item['id'],item['method'],item['kind'])==(rid,name,kind),'Foreign/duplicate actual request')
        seen.add(marker);order.append(marker);audit=kind!='timing';steps=raw['decode_steps']
        require(kind in ('smoke','warmup','timing') and steps==(8 if audit else 64)
            and raw['performance_comparison'] is (not audit) and raw['profiling'] is None and raw['prefetch_readiness'] is None,
            'Diagnostic or shortened run substituted for formal timing')
        native_entry_proof(raw,cfg);native_entries+=raw['native_entry_coverage']['actual_entries']
        native_requests+=name=='native';extra={key:None for key in EXTRA_METRICS}
        if name=='demand':require(raw['candidate_optimization'] is None,'Prediction work leaked into fair demand LRU')
        else:
            signature=prediction_signature(raw);key=rid,steps
            require(key not in signatures or signatures[key]==signature,'Direct candidate/fallback/score/ranked6 changed between native repeats')
            signatures[key]=signature;variants.setdefault(key,set()).add(name)
            extra.update(input_proof(raw));actual=raw['candidate_optimization']
            require(actual['preparation']==preparation,'A predictor request crossed its one prepared history/key bank')
            submission_proof(raw,cfg);observed=cutoff_observation(raw,lead);extra.update(observed)
            cutoff_rows.append(dict(id=rid,kind=kind,round=raw['round'],**observed))
            events.append(dict(kind=kind,proof=actual['input_event']))
            if audit:proofs.append(dict(id=rid,method=name,kind=kind,direct=actual,input_event=actual['input_event']))
        checked=validate_saved(raw,steps=steps,method=methods[name],depth=lead,
            reference=refs[rid] if name!='demand' else {},truth=truths[rid],audit=audit)
        require(type(checked) is int and checked==(25*steps if name!='demand' else 0),'Actual reference checker coverage changed')
        checks+=checked
        sequence=[(r['layer'],r['expert']) for r in raw['transfers'] if r['phase']=='prefill']
        require(rid not in prefill or prefill[rid]==sequence,'Logical-cold prefill physical sequence changed');prefill[rid]=sequence
        gc=raw['cpu_memory_after_request']['gc_policy']
        require(gc['name']=='original_auto_all' and gc['automatic_gc_enabled'] is True
            and gc['forced_collection_per_request'] is False and gc['natural_gc_cost_included_in_wall'] is True
            and gc['natural_gc_time_ms'] is None,'Default automatic-GC fairness changed')
        kinds[kind]+=1
        if not audit:
            row=_row(raw,methods[name]);row.update(service_values(raw,managed=False));row.update(extra)
            row.update(phase=phase,resident_depth=lead,expert_slots=slots(lead),decode_steps=steps);rows.append(row)
            if name!='demand':quality_rows.extend(quality(raw))
    require(kinds==Counter(smoke=4,warmup=2,timing=60) and stage['formal_requests']==60 and checks==48600
        and native_entries==101088 and native_requests==33,
        'All66 raw/60 formal requests and48600 old Direct checks are mandatory')
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],
        'Frozen round/request/method positions changed')
    require(len(events)==33 and len({r['proof']['actual_completion_handle'] for r in events})==1
        and sum(r['proof']['initialization_this_scope'] for r in events)==1
        and events[0]['kind']=='smoke' and events[0]['proof']['initialization_this_scope'],
        'One ordinary blocking Event must initialize once and serve all33 predictor requests')
    require(all(names==set(METHODS[1:]) for names in variants.values()),'The native arm must retain every evaluated request')
    maintenance=[]
    for path in sorted((root/phase/'maintenance').glob('*.json')):
        value=old._read(path,inputs);gc=value['gc']
        require(value['passed'] and value['identity']==cfg['identity'] and value['gc_policy']=='original_auto_all'
            and gc['managed_by_method']=={name:False for name in METHODS} and gc['original_gc_enabled'] and gc['gc_state_restored']
            and not gc['diagnostic_only'] and gc['tail_maintenance'] is None and gc['request_maintenance_wall_ms_sum']==0
            and gc['initial_maintenance']['reason']=='common_post_warmup_initial_full_gc','Default-GC continuous accounting changed')
        maintenance.append(value)
    require(maintenance,'Worker/continuous maintenance receipt missing')
    requests,summary=aggregate(rows,list(METHODS),ids,3)
    for request in requests:
        own=[r for r in rows if (r['id'],r['method'])==(request['id'],request['method'])]
        request.update({k:old._mean([r[k] for r in own]) for k in EXTRA_METRICS})
    for row in summary:
        own=[r for r in requests if r['method']==row['method']]
        row.update({k:old._mean([r[k] for r in own]) for k in EXTRA_METRICS})
    cutoff_total=sum(row['previous_gate_cutoff_actions'] for row in cutoff_rows)
    return dict(rows=rows,requests=requests,summary=summary,quality=quality_rows,proofs=proofs,resources=resources,
        maintenance=maintenance,preparation=preparation,submission_setup=submission_setup,ids=ids,lead=lead,reference_checks=checks,actual_event_scopes=33,
        actual_native_requests=native_requests,actual_native_entry_requests=len(seen),actual_native_entries=native_entries,native_entry_timing_collected=False,
        actual_submission_cutoff_requests=len(cutoff_rows),cutoff_observations=cutoff_rows,
        observed_cutoff_actions=cutoff_total,cutoff_action_observed=cutoff_total>0,
        actual_prediction_trace_equality_checked=True,prediction_trace_signatures=
            [dict(id=rid,decode_steps=steps,sha256=value) for (rid,steps),value in sorted(signatures.items())])


def report_batch(phase):
    from . import prefetch_submission_bench as experiment
    inputs={};cfg=old._configuration(experiment.ROOT,inputs)
    cpu=dict(accepted_math=cpu_evidence(experiment,cfg,inputs),current_protocol=protocol_evidence(experiment,cfg,inputs))
    result=collect(experiment.ROOT,phase,cfg,inputs,experiment.prediction_reference)
    pairs=[row for candidate,reference in PAIRS for row in paired_results(result['requests'],result['ids'],
        phase=phase,candidate=candidate,reference=reference)]
    eligible=candidate_gate(pairs,phase=phase);qualities=quality_summary(result['quality'],result['ids'])
    value=dict(passed=True,identity=cfg['identity'],phase=phase,lead=result['lead'],eligible_methods=eligible,
        performance=result['summary'],paired=pairs,actual_fixed10_quality=qualities,
        resources=result['resources'],maintenance=result['maintenance'],preparation=result['preparation'],
        submission_setup=result['submission_setup'],metadata_and_input_smokes=result['proofs'],
        reference_checks=48600,actual_raw_requests=66,actual_event_scopes=33,actual_native_requests=33,
        actual_native_entry_requests=66,actual_native_entries=101088,native_entry_timing_collected=False,
        actual_submission_cutoff_requests=result['actual_submission_cutoff_requests'],
        cutoff_observations=result['cutoff_observations'],observed_cutoff_actions=result['observed_cutoff_actions'],
        cutoff_action_observed=result['cutoff_action_observed'],
        actual_prediction_trace_equality_checked=True,prediction_trace_signatures=result['prediction_trace_signatures'],
        CPU_evidence=cpu,aggregation='Three rounds within request, then10 requests equal;2000 paired whole-request resamples,seed17',
        inputs=inputs,objective_complete=False)
    dest=experiment.ROOT/'report'/phase;experiment.budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),('quality.csv','quality')):
        old._write(dest/filename,result[key])
    old._write(dest/'paired.csv',pairs);old._write(dest/'quality_summary.csv',qualities);atomic_json(dest/'summary.json',value)
    old._write(dest/'cutoff_observations.csv',result['cutoff_observations'])
    return dict(passed=True,phase=phase,lead=result['lead'],eligible_methods=eligible,paired=pairs,
        summary_path=str(dest/'summary.json'),summary_sha256=sha_file(dest/'summary.json'),
        reference_checks=48600,raw_requests=66,objective_complete=False)


def _batch(root,phase,cfg,inputs):
    from .speculating_experts import usable
    name=REPORT_PHASE[phase];receipt=old._read(root/'receipts'/(name+'.json'),inputs)
    path=root/'phases'/(name+'.json');output=old._read(path,inputs);attempt=Path(receipt['attempt'])
    require(receipt['passed'] and output['passed'] and not receipt['gpu']
        and receipt['identity']==output['identity']==cfg['identity'] and receipt['output_sha256']==sha_file(path)
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json') and receipt['release_sha256']==sha_file(attempt/'release.json')
        and usable(attempt,False),'The actual batch report must exit and release before a continuation decision')
    result=output['result'];value=old._read(result['summary_path'],inputs)
    require(sha_file(result['summary_path'])==result['summary_sha256'] and value['identity']==cfg['identity']
        and value['phase']==phase and value['lead']==result['lead'] and value['reference_checks']==48600
        and value['actual_raw_requests']==66 and value['actual_event_scopes']==33 and value['actual_native_requests']==33
        and value['actual_submission_cutoff_requests']==33
        and value['actual_native_entries']==101088 and not value['native_entry_timing_collected']
        and value['paired']==result['paired'] and candidate_gate(value['paired'],phase=phase)==result['eligible_methods'],
        'Actual batch coverage/decision changed after release')
    return value


def report():
    from . import prefetch_submission_bench as experiment
    root=experiment.ROOT;inputs={};cfg=old._configuration(root,inputs)
    summaries={}
    for lead in (2,3):
        first='lead'+str(lead);second='confirm'+str(lead)
        summaries[first]=_batch(root,first,cfg,inputs)
        require(summaries[first]['lead']==lead,'First worker changed its fixed horizon/layout')
        eligible=report_candidate_gate(summaries[first]['paired'],lead)
        decision=old._read(root/('decision'+str(lead)+'.json'),inputs)
        require(decision['identity']==cfg['identity'] and decision['request_ids']==list(experiment.REQUEST_IDS)
            and decision['no_request_exclusion'] and decision['lead']==lead
            and decision['eligible_native']==eligible and decision['second_worker_enabled'] is bool(eligible)
            and decision['first_phase']==first and decision['report_sha256']==sha_file(root/'report'/first/'summary.json'),
            'Per-horizon continuation changed after the measured first-batch intervals')
        if eligible:
            summaries[second]=_batch(root,second,cfg,inputs)
            require(summaries[second]['lead']==lead,'Fresh confirmation changed its first-batch horizon/layout')
            _fresh_workers(root,first,cfg,inputs)
        else:
            require(not any((root/name).exists() for name in ('receipts/'+second+'.json','phases/'+second+'.json',
                'receipts/'+REPORT_PHASE[second]+'.json','phases/'+REPORT_PHASE[second]+'.json',
                'report/'+second+'/summary.json')),'Confirmation remains unmeasured after a nonqualifying first batch')
        partial=confirmation_outcome({phase:value['paired'] for phase,value in summaries.items()})
        if partial['stable_two_percent_achieved']:
            if lead==2:
                require(not any((root/name).exists() for name in ('receipts/lead3.json','phases/lead3.json',
                    'receipts/confirm3.json','phases/confirm3.json','decision3.json')),
                    'Horizon3 remains unmeasured after horizon2 already achieved the two-worker objective')
            break
    outcome=confirmation_outcome({phase:value['paired'] for phase,value in summaries.items()})
    performance=[dict(row,phase=phase,lead=value['lead']) for phase,value in summaries.items() for row in value['performance']]
    pairs=[row for value in summaries.values() for row in value['paired']]
    qualities=[dict(row,phase=phase,lead=value['lead']) for phase,value in summaries.items() for row in value['actual_fixed10_quality']]
    cutoff_evidence=[dict(phase=phase,lead=batch['lead'],requests=batch['actual_submission_cutoff_requests'],
        observed_actions=batch['observed_cutoff_actions'],action_observed=batch['cutoff_action_observed'])
        for phase,batch in summaries.items()]
    value=dict(passed=True,identity=cfg['identity'],objective_complete=False,**outcome,performance=performance,paired=pairs,
        actual_fixed10_quality=qualities,submission_cutoff_observations=cutoff_evidence,
        request_ids=list(experiment.REQUEST_IDS),measured_batches=list(summaries),
        unmeasured_leads=[lead for lead in (2,3) if 'lead'+str(lead) not in summaries],inputs=inputs,caveats=[
            'Each batch fixes one horizon2/3 and the same364/418-slot resident layout for demand/native.',
            'All methods use default automaticGC; service includes each request own cleanup. Old managed-GC GPU timings are not reused.',
            'Native uses the same one-search direct mechanism and same-row ordered BF16 path; this is not rolling lookahead.',
            'Native retains53 ordinary real vectors plus3 source0 vectors; only ordinary D2H uses the current persistent blocking Event.',
            'All methods retain actual native entry coverage; GPU entry timing is deliberately unmeasured.',
            'Only native relative to its fresh same-layout demand qualifies. Old three-arm timings are background, never same-round controls.',
            'Previous-Gate actions are counted from existing Gate records: they are expert-intent observations, not physical-copy cancellations or causal saved time.',
            'The cutoff uses CPU publication progress. It does not prove GPU completion or remove the small recheck-to-submit race window.',
            'Two fresh same-horizon workers must each pass the request/decode/service lower95>=2% bounds. CPU quiet does not prove model gains.',
            'Fixed ten requests include203 and belong to the old50, not a new independent dataset. No requests are excluded.',
            'Sampled13GB is not a hard memory partition; CPU after-request samples are not peak RSS.'])
    dest=root/'report';experiment.budget(2<<20);old._write(dest/'summary.csv',performance);old._write(dest/'paired.csv',pairs)
    old._write(dest/'quality_summary.csv',qualities);atomic_json(dest/'summary.json',value)
    lines=['DeepSeek：相同常驻布局的Direct单入口对照','','每批固定十题（含203），各方法三轮，默认自动GC。',
        '批次 | 方法 | 提前层数 | 请求ms | decode ms/Token | 服务ms | decode按需/预取/总复制',
        '--- | --- | ---: | ---: | ---: | ---: | ---:']
    for row in performance:
        lines.append('%s | %s | %d | %.3f | %.6f | %.3f | %.1f / %.1f / %.1f'%(row['phase'],row['method'],row['lead'],
            row['request_ms'],row['decode_ms_per_token'],row['service_wall_ms'],row['demand'],row['prefetch'],row['copies']))
    lines+=['','准入只看native相对同布局按需LRU的请求、decode、服务三界95%下界均≥2%，且同一提前距离在两次新worker中通过。',
        '第二worker：'+('已测' if outcome['second_worker_measured'] else '未测'),
        '稳定条件：'+('通过' if outcome['stable_two_percent_achieved'] else '未通过'),
        '未测提前距离：'+(','.join(map(str,value['unmeasured_leads'])) or '无'),
        '仅比较本轮native与同布局按需LRU，不把旧轮次当同轮对照。',
        'CPU23合同/24万事件证明直接引用；不重跑旧准确率，不把CPU回放耗时当模型提速。',
        'cutoff_observations.csv只记录既有Gate actions中的专家意图/Token层数，不等于取消在途搬运或省下的延迟。',
        '这是CPU进度截止；不声称GPU已完成，也不声称复核到提交之间完全没有竞态窗口。',
        '本轮未额外测Gate前就绪率、逐算子GPU耗时或GIL占比，不能用搬运窗口推算这些指标。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,objective_complete=False,stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'],selected_lead=outcome['selected_lead'],
        second_worker_measured=outcome['second_worker_measured'],summary_sha256=sha_file(dest/'summary.json'))
