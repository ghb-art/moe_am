"""Same-layout old/new one-entry Direct finite-predicate comparison.

No prediction, model, build or worker runs on import. Each GPU batch has one
fixed horizon and resident layout. Only the native implementation is eligible
for the two-worker objective; the reference arm and incremental comparison
remain descriptive. CPU replay never substitutes for measured model latency.
"""
from collections import Counter
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics

from .common import atomic_json,sha_file
from . import prefetch_multihop_report as old
from .prefetch_stable_report import aggregate,paired_results,_phase,CORE_METRICS
from .prefetch_fair_report import service_values
from .prefetch_lossless_log import decode,SCHEMA
from .prefetch_first_complete_report import quality
from .prefetch_input_event_report import input_proof as event_input_proof
from .prefetch_inline_report import native_entry_proof

require=old.require
METHODS=('demand','reference','native')
PAIRS=(('reference','demand'),('native','demand'),('native','reference'))
PHASES=('lead1','lead2','lead3','confirm1','confirm2','confirm3')
REPORT_PHASE={phase:('reportconfirm' if phase.startswith('confirm') else 'report')+phase[-1] for phase in PHASES}
INPUT_METRICS=('d2h_native_submit_ms_per_token','d2h_native_wait_ms_per_token',
    'd2h_prepare_ms_per_token','event_setup_us','event_teardown_us',
    'source0_submit_ms_per_token','source0_wait_ms_per_token','source0_bytes_per_token')
CPU_FINAL='79ca120f62d61e00f04a2f85c2b9a8950c01e3110d23eaa2e26c181974176c52'
REFERENCE_CPU_FINAL='da70af52a7508208d485b7d7775cf3f0530c3a80190b523706466d7ab751845d'
CPU_INDEPENDENT='4a801db8c9dee0a79d2ffab816ba7da25e81c9c3893247cbc45929c692085778'


def stage_specs(methods,lead):
    return lead in (1,2,3) and methods==[dict(name=name,lead=0 if name=='demand' else lead,
        k=0 if name=='demand' else 4,candidate=name!='demand') for name in METHODS]


def prediction_signature(raw):
    """Full ordered actual retrieval records, including the winning score."""
    rows=[];seen=set()
    for value in sorted(raw['prediction_events'],key=lambda r:(r['step'],r['layer'])):
        key=value['step'],value['layer'];require(key not in seen,'Duplicate actual direct prediction')
        seen.add(key);hops=value['hop_records']
        require(len(hops)==1 and hops[0]['layer']==value['layer'] and hops[0]['matched'] is True,
                'A direct prediction must contain one final-target retrieval, not rolling hops')
        rows.append(dict(step=value['step'],layer=value['layer'],source=value['source_layer'],
            distance=value['distance'],max_lead=value['max_lead'],candidate=value['candidate'],
            fallback=value['fallback_reason'],ids=value['ids'],hop_records=list(hops),
            intermediate_candidate=value.get('intermediate_candidate'),
            intermediate_fallback_reason=value.get('intermediate_fallback_reason'),failed_hop=value.get('failed_hop')))
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def input_proof(raw,*,lead):
    """Ordinary53 real inputs always; only D2/3 add the original source0 triplet."""
    require(raw['method'] in METHODS[1:] and type(lead) is int and lead in (1,2,3),
        'Event input proof needs an actual one-entry Direct predictor and its lead')
    result=event_input_proof(dict(raw,method='event'),enabled=True)
    inputs=raw['queue']['inputs'];steps=raw['decode_steps'];first=raw['queue'].get('first_inputs')
    require(inputs.get('d2h_backend') is None and inputs.get('d2h_batch_native_counts') is None
        and inputs.get('d2h_cpu_view_publication') is None and inputs.get('d2h_packet_prepared_marker') is None,
        'Batch/no-view changes are outside the finite-predicate comparison')
    result.update(d2h_native_submit_ms_per_token=inputs['d2h_native_inner_submit_ns']/steps/1e6,
        d2h_native_wait_ms_per_token=inputs['d2h_native_inner_wait_ns']/steps/1e6,
        d2h_prepare_ms_per_token=inputs['d2h_prepare_wall_ns']/steps/1e6,
        source0_submit_ms_per_token=None,source0_wait_ms_per_token=None,source0_bytes_per_token=None)
    if lead==1:
        require(first is None and raw.get('source0_direct_inputs') is None,
            'D1 uses only original53 inputs; source0 transport must not be manufactured')
    else:
        require(first['packets']==steps and first['bytes']==12288*steps
            and raw['source0_direct_inputs']['vectors_per_token']==56,
            'The original three real source0 inputs are missing')
        result.update(source0_submit_ms_per_token=first['submit_ns']/steps/1e6,
            source0_wait_ms_per_token=first['wait_ns']/steps/1e6,source0_bytes_per_token=first['bytes']/steps)
    return result


def implementation_proof(raw,cfg,*,lead,audit):
    """Both actual predictors are single-entry; only the finite scan differs."""
    name=raw['method'];require(name in METHODS[1:],'Actual prediction implementation required')
    info=raw['candidate_optimization'];steps=raw['decode_steps']
    module='moe_cpu_direct_complete_v1' if name=='reference' else 'moe_cpu_direct_compose_finite_v1'
    backend='ATen_isfinite_all_item' if name=='reference' else 'native_bit_scan'
    build=cfg['reference_cpu_build_sha256'] if name=='reference' else cfg['cpu_build_sha256']
    require(info['native_module']==module and info['module_build_sha256']==build
        and info['composed_state_finite_backend']==backend,
        'Actual predictor binary/finite backend must not be relabeled or loaded by the old fixed-name loader')
    actual=info['actual_native_audit']
    if not audit:
        require(actual is None,'Formal requests must not contain per-event native counters')
        return
    width=50 if lead==1 else 52;vectors={int(key):value for key,value in actual['finite_commit_vectors'].items()}
    require(actual['direct_complete']==25*steps and actual['publish_completed']==steps
        and actual['close_values']==1 and actual['forecasts']==25*steps
        and actual['actual_native_calls_counted'] and actual['intermediate_gate_calls']==0
        and actual['finite_commit_calls']==max(0,steps-1)
        and vectors==({width:steps-1} if steps>1 else {}),
        'Each implementation must make25 actual native entries and the correct true-query finite commit')
    before,after=actual['metadata_before_retirement'],actual['metadata_after_retirement']
    require(not before['closed'] and before['published_tokens']==steps and before['online_tensor_handles']==52*steps
        and after['closed'] and after['online_tensor_handles']==after['offline_tensor_handles']==0
        and all(after[key]==count for key,count in (('actual_audit_direct_calls',25*steps),
            ('actual_audit_match_calls',25*steps),('actual_audit_route_calls',25*steps),
            ('actual_audit_publish_calls',steps),('actual_audit_close_calls',1))),
        'Single-entry real52-handle publication and retirement differ')


def candidate_gate(pairs,*,phase):
    """Only native versus its same-layout default-GC demand LRU qualifies."""
    require(phase in PHASES,'Unknown fixed-horizon GPU batch')
    expected={(candidate,reference,metric) for candidate,reference in PAIRS for metric in CORE_METRICS}
    require(len(pairs)==9 and {(r['candidate'],r['reference'],r['metric']) for r in pairs}==expected,
            'All same-batch reference/LRU, native/LRU and native/reference bounds are required')
    require(all(r['phase']==phase and r['requests']==10 and r['repeats_per_request']==3
        and r['bootstrap_repeats']==2000 and r['bootstrap_seed']==17
        and all(math.isfinite(r[k]) for k in ('request_equal_relative_speedup','relative_speedup_low95','relative_speedup_high95'))
        and r['relative_speedup_low95']<=r['relative_speedup_high95'] for r in pairs),
        'Wrong request-equal bootstrap scope or nonfinite timing interval')
    selected=[r for r in pairs if r['candidate']=='native' and r['reference']=='demand']
    return ['native'] if all(r['relative_speedup_low95']>=.02 for r in selected) else []


def report_candidate_gate(first_pairs,lead):
    require(type(lead) is int and lead in (1,2,3),'First-batch horizon must be1,2 or3')
    return candidate_gate(first_pairs,phase='lead'+str(lead))


def confirmation_outcome(batches):
    require('lead1' in batches and set(batches)<=set(PHASES),'Horizon1 must be evaluated first')
    eligible=[];confirmed=[];status={1:None,2:None,3:None}
    for lead in (1,2,3):
        first='lead'+str(lead);second='confirm'+str(lead)
        if first not in batches:
            require(second not in batches,'Cannot confirm an unmeasured horizon')
            require(not any('lead'+str(later) in batches for later in range(lead+1,4)),
                'Earlier horizon cannot be skipped')
            continue
        for earlier in range(1,lead):
            require(earlier not in confirmed,'Later horizons stay unmeasured after two-worker success')
            require(earlier not in eligible or 'confirm'+str(earlier) in batches,
                'A qualifying earlier horizon must finish confirmation before advancing')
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
        lead1_status=status[1],lead2_status=status[2],lead3_status=status[3],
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
            and len({(r['recall_at_6'],r['exact_match']) for r in part})==1,
            'Native fusion changed direct quality; event equality is independently required')
    return result


def cpu_evidence(experiment,cfg,inputs):
    """Bind the NEW finite binary proof; the old one-entry proof remains separate."""
    from .speculating_experts import usable
    folder=experiment.CPU;execution=experiment.CPU_COMPLETE_EX
    final=old._read(folder/'final_complete.json',inputs);science=old._read(folder/'complete.json',inputs)
    worker=old._read(folder/'worker_complete.json',inputs);receipt=old._read(folder/'release_receipt.json',inputs)
    independent=old._read(execution/'independent/readback_v1.json',inputs);attempt=Path(receipt['attempt'])
    build=old._read(execution/'native/build.json',inputs)
    require(inputs[str(folder/'final_complete.json')]==cfg['cpu_final_sha256']==CPU_FINAL
        and inputs[str(folder/'complete.json')]==cfg['cpu_complete_sha256']
        and inputs[str(execution/'independent/readback_v1.json')]==cfg['cpu_independent_sha256']==CPU_INDEPENDENT
        and inputs[str(folder/'release_receipt.json')]==cfg['cpu_receipt_sha256']
        and inputs[str(execution/'native/build.json')]==cfg['cpu_build_sha256'],
        'Sealed NEW compose-finite CPU/binary identity changed')
    require(final['passed'] and final['CPU_only'] and final['new_events']==240000 and final['tests']==18
        and len(final['files'])==191 and all(sha_file(path)==wanted for path,wanted in final['files'].items())
        and final['old_full50_replayed'] is False and final['gpu_model_gain_measured'] is False
        and final['independent_query_oracle_events']==600 and final['independent_sha256']==CPU_INDEPENDENT
        and independent['passed'] and science['passed'] and science['events']==240000 and science['requests']==50
        and science['old_full50_replayed'] is False and science['cuda_initialized'] is False
        and set(science['lead_results'])=={'1','2','3'}
        and all(v['passed'] and v['events']==80000 for v in science['lead_results'].values()),
        'New finite variant needs its own actual18-contract/240k proof, not relabeled old23-contract evidence')
    require(worker['passed'] and worker['tests']==18 and worker['cuda_initialized'] is False and worker['model_loaded'] is False
        and worker['GPU_work'] is False and receipt['passed'] and worker['identity']==receipt['identity']==final['identity']
        and receipt['output_sha256']==worker['output_sha256']==inputs[str(folder/'complete.json')]
        and receipt['worker_sha256']==inputs[str(folder/'worker_complete.json')]
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and build['passed'] and build['cuda_initialized'] is False
        and build['extension_sha256']==sha_file(build['extension']),
        'Actual new finite CPU build/proof must have exited normally and released')
    reference_folder=getattr(experiment,'CPU_REFERENCE_COMPLETE',folder.parent/'deepseek_direct_complete_cpu_v1')
    reference_execution=getattr(experiment,'CPU_REFERENCE_COMPLETE_EX',execution.parent/'deepseek_direct_complete_cpu_v1')
    reference_final=old._read(reference_folder/'final_complete.json',inputs)
    reference_build=old._read(reference_execution/'native/build.json',inputs)
    require(inputs[str(reference_folder/'final_complete.json')]==cfg['reference_cpu_final_sha256']==REFERENCE_CPU_FINAL
        and inputs[str(reference_execution/'native/build.json')]==cfg['reference_cpu_build_sha256']
        and reference_final['passed'] and reference_final['CPU_only'] and reference_final['tests']==23
        and reference_final['new_events']==240000 and reference_build['passed']
        and reference_build['extension_sha256']==sha_file(reference_build['extension'])
        and reference_build['extension_sha256']!=build['extension_sha256'],
        'The same-round reference must be the separately sealed OLD single-entry binary')
    roles=science['benchmark']['module_roles']
    require(roles['reference']['build_sha256']==cfg['reference_cpu_build_sha256']
        and roles['candidate']['build_sha256']==cfg['cpu_build_sha256']
        and roles['reference']['single_native_entry'] and roles['candidate']['single_native_entry']
        and roles['legacy_composer_loaded_by_frozen_setup_but_not_timed_as_reference'],
        'CPU quiet role names must not disguise the unused old three-call composer')
    return dict(passed=True,tests=18,new_events=240000,old_full50_replayed=False,
        independent_query_oracle_events=600,final_sha256=CPU_FINAL,independent_sha256=CPU_INDEPENDENT,
        reference_final_sha256=REFERENCE_CPU_FINAL,reference_build_sha256=cfg['reference_cpu_build_sha256'],
        candidate_build_sha256=cfg['cpu_build_sha256'],both_predictors_single_native_entry=True,
        CPU_only=True,CPU_quiet_not_GPU_gain=True,production_pinned_D2H_or_model_verified_by_CPU=False)


def protocol_evidence(experiment,cfg,inputs):
    from .speculating_experts import usable
    receipt=old._read(experiment.ROOT/'receipts/audit.json',inputs);path=experiment.ROOT/'phases/audit.json'
    output=old._read(path,inputs);attempt=Path(receipt['attempt']);value=output['result']
    require(receipt['passed'] and output['passed'] and receipt['identity']==output['identity']==cfg['identity']
        and not receipt['gpu'] and receipt['output_sha256']==sha_file(path)
        and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
        and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,False)
        and value['passed'] and value['cuda_initialized'] is False and type(value['tests']) is int and value['tests']>0,
        'Actual released current bridge/report protocol tests required')
    return dict(tests=value['tests'],protocol_only=True,cuda_initialized=False,
        native_recompiled=False,new_full50_replayed=False)


def collect(root,phase,cfg,inputs,reference):
    from . import prefetch_compose_finite_bench as experiment
    from .prefetch_compose_finite_runtime import validate_saved
    from .prefetch_fused_grid_report import _setup,_row
    from .prefetch_fused_grid_cache import slots
    from .prefetch_stable_runtime import request_plan
    require(phase in PHASES,'Unknown direct GPU batch')
    fresh=old._read(cfg['pilot_manifest'],inputs);items,ids=fresh['requests'],fresh['request_ids']
    require(sha_file(cfg['pilot_manifest'])==cfg['pilot_manifest_sha256'] and tuple(ids)==tuple(experiment.REQUEST_IDS)
        and ids==[r['id'] for r in items] and len(ids)==len(set(ids))==10 and 'gsm8k:test:203' in ids,
        'All ten fixed confirmation requests, including203, must remain')
    plan=experiment.plan_for(phase);lead=plan['depth'];methods={m['name']:m for m in plan['methods']}
    require(tuple(methods)==METHODS and stage_specs(plan['methods'],lead),'Wrong fixed-horizon three-arm plan')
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
    rows=[];quality_rows=[];proofs=[];events=[]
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
        native_requests+=name=='native';extra={key:None for key in INPUT_METRICS}
        if name=='demand':require(raw['candidate_optimization'] is None,'Prediction work leaked into fair demand LRU')
        else:
            signature=prediction_signature(raw);key=rid,steps
            require(key not in signatures or signatures[key]==signature,'Direct candidate/fallback/score/ranked6 changed between implementations or repeats')
            signatures[key]=signature;variants.setdefault(key,set()).add(name)
            extra.update(input_proof(raw,lead=lead));implementation_proof(raw,cfg,lead=lead,audit=audit)
            actual=raw['candidate_optimization']
            require(actual['preparation']==preparation,'A predictor request crossed its one prepared history/key bank')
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
    require(kinds==Counter(smoke=6,warmup=3,timing=90) and stage['formal_requests']==90 and checks==97200
        and native_entries==151632 and native_requests==33,
        'All99 raw/90 formal requests and97200 old Direct checks are mandatory')
    require(order==[(r['kind'],r['item']['id'],r['method']['name'],r['repeat']) for r in request_plan(plan,items)],
        'Frozen round/request/method positions changed')
    require(len(events)==66 and len({r['proof']['actual_completion_handle'] for r in events})==1
        and sum(r['proof']['initialization_this_scope'] for r in events)==1
        and events[0]['kind']=='smoke' and events[0]['proof']['initialization_this_scope'],
        'One ordinary blocking Event must initialize once and serve all66 predictor requests')
    require(all(names==set(METHODS[1:]) for names in variants.values()),'Both actual direct implementations must retain each request')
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
        request.update({k:old._mean([r[k] for r in own]) for k in INPUT_METRICS})
    for row in summary:
        own=[r for r in requests if r['method']==row['method']]
        row.update({k:old._mean([r[k] for r in own]) for k in INPUT_METRICS})
    return dict(rows=rows,requests=requests,summary=summary,quality=quality_rows,proofs=proofs,resources=resources,
        maintenance=maintenance,preparation=preparation,ids=ids,lead=lead,reference_checks=checks,actual_event_scopes=66,
        actual_native_requests=native_requests,actual_native_entry_requests=len(seen),actual_native_entries=native_entries,native_entry_timing_collected=False,
        actual_prediction_trace_equality_checked=True,prediction_trace_signatures=
            [dict(id=rid,decode_steps=steps,sha256=value) for (rid,steps),value in sorted(signatures.items())])


def report_batch(phase):
    from . import prefetch_compose_finite_bench as experiment
    inputs={};cfg=old._configuration(experiment.ROOT,inputs)
    cpu=dict(accepted_math=cpu_evidence(experiment,cfg,inputs),current_protocol=protocol_evidence(experiment,cfg,inputs))
    result=collect(experiment.ROOT,phase,cfg,inputs,experiment.prediction_reference)
    pairs=[row for candidate,reference in PAIRS for row in paired_results(result['requests'],result['ids'],
        phase=phase,candidate=candidate,reference=reference)]
    eligible=candidate_gate(pairs,phase=phase);qualities=quality_summary(result['quality'],result['ids'])
    value=dict(passed=True,identity=cfg['identity'],phase=phase,lead=result['lead'],eligible_methods=eligible,
        performance=result['summary'],paired=pairs,actual_fixed10_quality=qualities,
        resources=result['resources'],maintenance=result['maintenance'],preparation=result['preparation'],metadata_and_input_smokes=result['proofs'],
        reference_checks=97200,actual_raw_requests=99,actual_event_scopes=66,actual_native_requests=33,
        actual_native_entry_requests=99,actual_native_entries=151632,native_entry_timing_collected=False,
        actual_prediction_trace_equality_checked=True,prediction_trace_signatures=result['prediction_trace_signatures'],
        CPU_evidence=cpu,aggregation='Three rounds within request, then10 requests equal;2000 paired whole-request resamples,seed17',
        inputs=inputs,objective_complete=False)
    dest=experiment.ROOT/'report'/phase;experiment.budget(3<<20);dest.mkdir(parents=True,exist_ok=True)
    for filename,key in (('trials.csv','rows'),('by_request.csv','requests'),('summary.csv','summary'),('quality.csv','quality')):
        old._write(dest/filename,result[key])
    old._write(dest/'paired.csv',pairs);old._write(dest/'quality_summary.csv',qualities);atomic_json(dest/'summary.json',value)
    return dict(passed=True,phase=phase,lead=result['lead'],eligible_methods=eligible,paired=pairs,
        summary_path=str(dest/'summary.json'),summary_sha256=sha_file(dest/'summary.json'),
        reference_checks=97200,raw_requests=99,objective_complete=False)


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
        and value['phase']==phase and value['lead']==result['lead'] and value['reference_checks']==97200
        and value['actual_raw_requests']==99 and value['actual_event_scopes']==66 and value['actual_native_requests']==33
        and value['actual_native_entries']==151632 and not value['native_entry_timing_collected']
        and value['paired']==result['paired'] and candidate_gate(value['paired'],phase=phase)==result['eligible_methods'],
        'Actual batch coverage/decision changed after release')
    return value


def _fresh_workers(root,first_phase,cfg,inputs):
    from .speculating_experts import usable
    records=[]
    for phase in (first_phase,'confirm'+first_phase[-1]):
        receipt=old._read(root/'receipts'/(phase+'.json'),inputs);attempt=Path(receipt['attempt'])
        terminal=old._read(attempt/'terminal.json',inputs);release=old._read(attempt/'release.json',inputs)
        require(receipt['passed'] and receipt['gpu'] and receipt['identity']==cfg['identity']
            and receipt['terminal_sha256']==sha_file(attempt/'terminal.json')
            and receipt['release_sha256']==sha_file(attempt/'release.json') and usable(attempt,True),
            'Both GPU workers must have exited normally and released')
        records.append((receipt,terminal,release))
    first,second=records;parse=lambda s:datetime.datetime.fromisoformat(s.replace('Z','+00:00'))
    require(first[0]['attempt']!=second[0]['attempt'] and first[2]['container_id']!=second[2]['container_id']
        and parse(first[1]['FinishedAt'])<=parse(second[1]['StartedAt'])
        and parse(first[2]['gpu_release']['checked_at'])<=parse(second[1]['StartedAt']),
        'Fresh second worker started before the first worker exit/GPU release')
    report=old._read(root/'receipts'/(REPORT_PHASE[first_phase]+'.json'),inputs)
    terminal=old._read(Path(report['attempt'])/'terminal.json',inputs)
    require(parse(terminal['FinishedAt'])<=parse(second[1]['StartedAt']),'First report decision must precede confirmation')


def report():
    from . import prefetch_compose_finite_bench as experiment
    root=experiment.ROOT;inputs={};cfg=old._configuration(root,inputs)
    summaries={}
    for lead in (1,2,3):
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
            for later in range(lead+1,4):
                require(not any((root/name).exists() for name in ('receipts/lead%d.json'%later,'phases/lead%d.json'%later,
                    'receipts/confirm%d.json'%later,'phases/confirm%d.json'%later,'decision%d.json'%later)),
                    'Later horizons remain unmeasured after the two-worker objective is achieved')
            break
    outcome=confirmation_outcome({phase:value['paired'] for phase,value in summaries.items()})
    performance=[dict(row,phase=phase,lead=value['lead']) for phase,value in summaries.items() for row in value['performance']]
    pairs=[row for value in summaries.values() for row in value['paired']]
    qualities=[dict(row,phase=phase,lead=value['lead']) for phase,value in summaries.items() for row in value['actual_fixed10_quality']]
    value=dict(passed=True,identity=cfg['identity'],objective_complete=False,**outcome,performance=performance,paired=pairs,
        actual_fixed10_quality=qualities,request_ids=list(experiment.REQUEST_IDS),measured_batches=list(summaries),
        unmeasured_leads=[lead for lead in (1,2,3) if 'lead'+str(lead) not in summaries],inputs=inputs,caveats=[
            'Each batch fixes one horizon1/2/3 and the same310/364/418-slot layout within demand/reference/native.',
            'All methods use default automaticGC; service includes each request own cleanup. Old managed-GC GPU timings are not reused.',
            'Reference is OLD single-entry DirectComplete and native is NEW single-entry compose-finite. Their one-search, same-row BF16 path is unchanged; this is not old three-call versus one-call.',
            'Both predictors retain53 ordinary real inputs; only D2/3 add3 source0 inputs. D1 finite commit checks50 vectors, D2/3 check52; native publication still borrows52 true handles per Token.',
            'All methods retain actual native entry coverage; GPU entry timing is deliberately unmeasured.',
            'Only native relative to same-layout demand qualifies; reference/LRU and native/reference intervals are descriptive.',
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
        'native−reference增量与reference−LRU均在paired.csv单列，不增加准入门槛。',
        '新CPU18合同/24万事件及旧单入口基线封存证明直接引用；不重跑旧准确率，不把CPU回放耗时当模型提速。',
        '本轮未额外测Gate前就绪率、逐算子GPU耗时或GIL占比，不能用搬运窗口推算这些指标。']
    (dest/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return dict(passed=True,objective_complete=False,stable_two_percent_achieved=outcome['stable_two_percent_achieved'],
        confirmed_methods=outcome['confirmed_methods'],selected_lead=outcome['selected_lead'],
        second_worker_measured=outcome['second_worker_measured'],summary_sha256=sha_file(dest/'summary.json'))
