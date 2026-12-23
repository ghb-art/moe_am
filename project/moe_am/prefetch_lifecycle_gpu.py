"""Same-layout LRU and single-layer CPU prefetch with lifecycle specialization."""
from contextlib import nullcontext
from pathlib import Path
import csv,gzip,json,random,shutil,statistics,time
from .common import atomic_json,read_json,sha_file,digest,now,check_lease
from .prefetch_lifecycle_bench import ROOT,EX,MODEL,PARENT,ARMS,budget,save,prediction_reference,config
from .oneahead_top3_policy import ranked_history
from .prefetch_budget_policy import installed as policy
from .prefetch_serial_prefill import installed as serial_prefill
from .prefetch_light_producer import installed as light_producer
from .prefetch_tail_profile import installed as tail_profile
from .prefetch_lean_observer import dedicated_input
from .prefetch_direct_inputs import installed as direct_inputs
from .prefetch_hotpath import installed as hotpath
from .prefetch_runtime_capture import installed as native_export,decode_visits
from .prefetch_actor_cleanup import installed as actor_cleanup
from .prefetch_cache_fast import installed as cache_fast
from .prefetch_fused_live import run as fused_run
from .prefetch_twohop_inputs import installed as source0_inputs
from .twoahead_resident_live import installed as twoahead


def run(phase,lease):
    import os
    from . import twoahead_resident_cache as cache_module
    # The CPU-frozen helper's newly added allocation path needs this standard
    # library binding. Keep its CPU accuracy source/receipts unchanged.
    cache_module.os=os
    import torch
    from . import cpu_pooled_fences as pooled
    pooled.MAX_SLOTS=310
    initialize=cache_module.initialize_persistent_slots
    def initialize_resident(*args,**kwargs):
        with torch.inference_mode():return initialize(*args,**kwargs)
    cache_module.initialize_persistent_slots=initialize_resident
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request,boundary_scope
    from .cpu_background_live import run as original_run
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .twoahead_resident_cache import installed as resident
    # No two-layer method is used in this experiment.
    from .twoahead_resident_diag import installed as diagnosis
    from .prefetch_ready_probe import installed as readiness
    cfg=config();_apply_precision(torch);dest=ROOT/phase
    def sample():
        value=gpu_snapshot(lease)
        path=dest/'device_samples.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),sample=value),separators=(',',':'))+'\n')
        return value
    samples=DeviceSamples(sample,maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,fault_path=dest/'memory_fault.json').start();ctx=None
    with resident(),cache_binding():
        try:
            started=time.perf_counter()
            with execution('l1',torch),shared():
                ctx,layout,plan,cap,move,records,prepared,setup=build(dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
            ctx.layout,ctx.records,ctx.prepared=layout,records,prepared;prepare_context(ctx)
            ranked_history(ctx)
            setup.update(actual_memory_plan=vars(plan),resident_initialization=ctx.resident_initialization,
                setup_wall_seconds=time.perf_counter()-started,resident_layer=1,actual_slot_count=310)
            atomic_json(dest/'setup.json',setup)
            items=read_json(PARENT/'inputs.json')['requests'];refs={arm:{i['id']:prediction_reference(arm,i['id']) for i in items} for arm in ARMS}
            engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            def one(item,arm,maximum=65,audit=False,diagnostic=False):
                check_lease(lease);guard();record,metadata=prepared[item['id']];record=load_request_record(record)
                with native_counter_capture(),execution('demand' if arm=='demand' else 'l1',torch),shared():
                    with (tail_profile(ctx) if phase=='profile' else nullcontext()) as probe:
                        with (readiness(ctx) if diagnostic and not arm=='demand' else nullcontext()) as ready:
                            with cache_fast(True),hotpath(True) as telemetry,native_export() as captured,engine.installed(audit=audit):
                                if arm=='demand':
                                    r=run_request(ctx,layout,plan,cap,move,guard,record,metadata,arm='lru_demand',maximum=maximum,audit=audit)
                                else:
                                    ctx.resident_audit_record=record if audit and arm.startswith('two') else None
                                    try:
                                        with (source0_inputs(ctx) if arm.startswith('two') else nullcontext()) as source0,dedicated_input(ctx,True),direct_inputs(ctx,enabled=True),policy(6 if arm=='score_opt' else 3) as pipeline_metrics,light_producer(ctx,enabled=arm.endswith('_opt')),serial_prefill(enabled=arm.endswith('_opt')) as prefill_metrics,\
                                            (twoahead(ctx) if arm.startswith('two') else evaluator(record,enabled=audit)),actor_cleanup(),boundary_scope(ctx,no_reuse=False) as boundary:
                                            r=fused_run(ctx,layout,plan,cap,move,guard,record,metadata,mode='background',
                                                maximum=maximum,reference=refs[arm][item['id']],audit=audit)
                                            r['cache_boundaries']=boundary.summary(r['decode_steps'])
                                            if source0 is not None:r['source0_direct_inputs']=dict(source0)
                                            r['prefetch_pipeline']=dict(pipeline_metrics)
                                            r['serial_prefill']=dict(prefill_metrics) if prefill_metrics is not None else dict(enabled=False)
                                            r['light_producer_enabled']=arm.endswith('_opt')
                                            if pipeline_metrics['requests']!=1:raise ValueError('Incomplete prefetch drain')
                                            validate_caps(r,arm)
                                    finally:ctx.resident_audit_record=None
                            if 'ids' not in captured:raise ValueError('Actual native ID export missing')
                            r['native_expert_ids']=captured['ids']
                            r['demand_diagnostics_enabled']=False
                            r['cache_fast_enabled']=True
                            r['prediction_distance']=None if arm=='demand' else 2 if arm.startswith('two') else 1
                            r['prefetch_score_order']=arm!='demand'
                            if True:
                                if r['demand_events']:raise ValueError('Disabled demand logger still collected data')
                                r['demand_events']=decode_visits(captured['ids'])
                                r['diagnostic_scope']=telemetry
                            r['shared_copy']=engine.validate(r['decode_steps'])
                            if ready is not None:r['all_prefetch_readiness']=ready.finish(r['decode_steps'])
                    if probe is not None:
                        r['tail_profile_events']=list(probe.events)
                        r['tail_profile_summary']=probe.summary()
                if any(t['layer']==1 for t in r['transfers']):raise ValueError('Resident layer1 was transferred during request')
                for row in r['prediction_events']:
                    want=refs[arm][item['id']][row['step'],row['layer']]
                    if row['candidate']!=want['candidate'] or row['fallback_reason']!=want['fallback_reason'] or set(row['ids'])!=set(want['predicted_experts']):
                        raise ValueError('Prediction differs from own frozen CPU reference')
                if arm.startswith('two') and any(x.get('distance')!=2 or x.get('source_layer')!=x['layer']-2 for x in r['prediction_events']):raise ValueError('Not genuine two-layer forecast')
                if len(r['prediction_events'])!=(0 if arm=='demand' else 25*r['decode_steps']):raise ValueError('Wrong forecast coverage')
                if any(t.get('completion_event_count')!=2 for t in r['transfers']):raise ValueError('Copy-event implementation changed')
                r.update(id=item['id'],method=arm,resident_layer1=True,expert_slots=310)
                return r
            if phase=='smoke':
                for item in items[:2]:
                    for arm in ARMS:
                        p=dest/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                        if not p.exists():save(p,one(item,arm,9,True))
                        print(json.dumps(dict(stage=phase,id=item['id'],arm=arm,passed=True)),flush=True)
                count=8
            elif phase=='profile':
                for arm in ARMS:
                    path=dest/(arm+'.json.gz')
                    if not path.exists():save(path,one(items[0],arm))
                count=4
            else:
                for arm in ARMS:save(dest/'warmup'/(arm+'_'+str(int(time.time()))+'.json.gz'),one(items[0],arm,9,audit=True))
                order=list(ARMS);random.Random(17).shuffle(order)
                rounds=4;count=rounds*20
                for n in range(rounds):
                    for j,item in enumerate(items):
                        shift=(n+j)%4
                        for arm in order[shift:]+order[:shift]:
                            p=dest/'requests'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                            if p.exists():continue
                            budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
                            value=one(item,arm,diagnostic=phase=='diagnose');value['round']=n;save(p,value)
                            done=len(list((dest/'requests').glob('*.json.gz')))
                            atomic_json(ROOT/'progress.json',dict(stage=phase,complete=done,total=count,at=now()))
                            print(json.dumps(dict(stage=phase,complete=done,total=count,arm=arm,request_ms=value['request_ms'])),flush=True)
            assert config()==cfg
            return dict(passed=True,requests=count,resident_layer1=True,slots=310)
        finally:
            try:
                if ctx is not None:close_persistent_slots(ctx)
            finally:guard.stop();atomic_json(dest/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))



def validate_caps(r,arm):
    k=6 if arm=='score_opt' else 3
    cap=2
    if r['prefetch_pipeline']['capacity']!=cap or r['prefetch_pipeline']['observed_max_inflight']>cap:
        raise ValueError('Prefetch pipeline capacity differs')
    events={(p['step'],p['layer']):p for p in r['prediction_events']}
    for g in r['gate_events']:
        p=events[g['step'],g['target']]
        if tuple(g['ranked_prediction_ids'])!=tuple(p['ids']) or g['prefetch_top_k']!=k:raise ValueError('Ranked budget differs')
        copied={int(e) for e,a in g['actions'].items() if a=='started'}
        if not copied<=set(p['ids'][:k]) or len(copied)>k:raise ValueError('Copy exceeds score budget')
        if any(g['actions'].get(e,g['actions'].get(str(e)))!='outside_budget' for e in p['ids'][k:]):raise ValueError('Excluded rank was scheduled')

