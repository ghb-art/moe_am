"""Same-worker LRU/current/native-real-residual three-arm measurement.

The model, expert transport, full50 history, Top4 prefetch and consumer remain
identical. Only the native arm replaces CPU RealResidual.accept. No workload,
controller, compilation or GPU operation starts when this module is imported.
"""
from contextlib import ExitStack
from pathlib import Path
import json
import random
import time

from .common import atomic_json,check_lease,now,read_json,sha_file
from .prefetch_residual_bench import (ROOT,EX,MODEL,ARMS,CONFIRMATION,budget,
                                    save,config,prediction_reference)
from .oneahead_top3_policy import ranked_history
from .prefetch_budget_policy import installed as policy
from .prefetch_serial_prefill import installed as serial_prefill
from .prefetch_light_producer import installed as light_producer
from .prefetch_native_h2d import installed as native_h2d,load as native_h2d_load
from .prefetch_transfer_finish import installed as transfer_finish
from .prefetch_residual_native import installed as native_residual,load as residual_load,DEFAULT_BUILD
from .prefetch_lean_observer import dedicated_input
from .prefetch_direct_inputs import installed as direct_inputs
from .prefetch_hotpath import installed as hotpath
from .prefetch_runtime_capture import installed as native_export,decode_visits
from .prefetch_actor_cleanup import installed as actor_cleanup
from .prefetch_cache_fast import installed as cache_fast
from .prefetch_fused_live import run as fused_run


class ResidualCallAudit:
    """Smoke-only forwarding counter; never installed in formal timing."""
    def __init__(self,module):
        self.module,self.calls=module,0
    def accept(self,*args):
        value=self.module.accept(*args)
        self.calls+=1
        return value


def phase_plan(phase):
    if phase not in ('smoke','timing') or tuple(ARMS) != ('demand','current','native'):
        raise ValueError('Expected the three fixed residual-system methods')
    fresh=read_json(CONFIRMATION)
    items=fresh['requests']
    if (fresh['seed'] != 23 or fresh['planned_rounds'] != 3
            or len(items) != 5 or len({row['id'] for row in items}) != 5
            or [row['id'] for row in items] != fresh['request_ids']):
        raise ValueError('Frozen fresh-five manifest is incomplete')
    return fresh,items


def method_order(repeat,request_index):
    order=list(ARMS);random.Random(17).shuffle(order)
    shift=(repeat+request_index)%len(order)
    return tuple(order[shift:]+order[:shift])


def prepare_selected_requests(records,fresh):
    """Join the chosen original inputs explicitly, without patching old globals."""
    from .five_core_live import assemble_input
    source_path=Path(fresh['source_manifest_path'])
    if sha_file(source_path) != fresh['source_manifest_sha256']:
        raise ValueError('Original input source manifest changed')
    source=read_json(source_path)
    prompt_path=Path(source['prompt_path'])
    if sha_file(prompt_path) != source['prompts_sha256']:
        raise ValueError('Original complete prompt text changed')
    by_id={row['id']:row for row in records}
    traces={row['id']:row for row in source['traces']}
    prompts={row['id']:row for row in
             (json.loads(line) for line in prompt_path.read_text().splitlines() if line.strip())}
    if len(by_id) != 50 or set(by_id) != set(traces) or set(traces) != set(prompts):
        raise ValueError('The unchanged full50 historical bank is required')
    prepared={}
    for chosen in fresh['requests']:
        rid=chosen['id'];trace=traces[rid]
        if any(chosen[name] != trace[name] for name in
               ('document_group','trace_path','trace_sha256','metadata_path','metadata_sha256')):
            raise ValueError('Fresh request is not its original native trajectory')
        metadata_path=Path(trace['metadata_path'])
        if sha_file(metadata_path) != trace['metadata_sha256']:
            raise ValueError('Original request metadata changed')
        metadata=read_json(metadata_path)
        if metadata['input_ids'] != chosen['input_ids']:
            raise ValueError('Original prompt token IDs differ from the frozen selection')
        original=assemble_input(prompts[rid],trace,metadata)
        prepared[rid]=(dict(by_id[rid],**original),metadata)
    return prepared,dict(source_manifest_path=str(source_path),source_manifest_sha256=sha_file(source_path),
                         prompt_path=str(prompt_path),prompts_sha256=sha_file(prompt_path),
                         request_ids=list(prepared))


def cpu_memory_after_request(path=Path('/proc/self/smaps_rollup')):
    """Read host memory after the request timer and all predictor work end."""
    sampled=time.perf_counter_ns()
    try:
        fields={}
        for line in Path(path).read_text().splitlines():
            key,_,value=line.partition(':')
            if key in ('Rss','Pss'):
                fields[key]=int(value.split()[0])*1024
        if set(fields) != {'Rss','Pss'}:
            raise ValueError('Missing Rss/Pss in smaps_rollup')
        return dict(sampled_ns=sampled,rss_bytes=fields['Rss'],pss_bytes=fields['Pss'],reason=None,
                    scope='after_request_outside_timing',
                    accounting='Actual RSS/PSS, not cgroup memory limit or pinned-byte accounting')
    except (OSError,ValueError) as error:
        return dict(sampled_ns=sampled,rss_bytes=None,pss_bytes=None,reason=repr(error),
                    scope='after_request_outside_timing',
                    accounting='Unavailable; never substitute the container memory limit')


def validate_forecasts(result,arm,reference):
    if arm not in ARMS:
        raise ValueError('Unknown residual-system method')
    expected=arm == 'native'
    if (result.get('native_residual_enabled') is not expected
            or result.get('native_h2d_enabled') is not True
            or result.get('idempotent_transfer_finish') is not True):
        raise ValueError('Residual/transport method marker differs')
    # This frozen validator inspects predictions and scheduling only; mapping
    # the audit label does not mutate the actual scientific method or result.
    from .prefetch_multihop_gpu import validate_forecasts as validate
    validate(result,'demand' if arm == 'demand' else 'd1k4',reference)


def run(phase,lease):
    fresh,items=phase_plan(phase)
    cfg=config()
    import os
    import torch
    from . import twoahead_resident_cache as cache_module,cpu_pooled_fences as pooled
    from .cache_ablation_gpu import _apply_precision
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request,boundary_scope
    from .cpu_executor_system import native_counter_capture
    from .cpu_incremental_live_audit import installed as evaluator
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .local_prediction_current import prepare_context
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .twoahead_resident_cache import installed as resident
    from .prefetch_multihop_gpu import native_payload_evidence

    _apply_precision(torch)
    h2d_module=native_h2d_load();residual_module=residual_load()
    residual_build=read_json(DEFAULT_BUILD/'build.json')
    native_proof=native_payload_evidence()
    destination=ROOT/phase
    def sample():
        value=gpu_snapshot(lease)
        path=destination/'device_samples.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as file:
            file.write(json.dumps(dict(at=now(),sample=value),separators=(',',':'))+'\n')
        return value
    samples=DeviceSamples(sample,maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,lease,
                            fault_path=destination/'memory_fault.json').start()
    ctx=None
    old_initialize=cache_module.initialize_persistent_slots;old_max_slots=pooled.MAX_SLOTS
    cache_module.os=os;pooled.MAX_SLOTS=310
    def initialize(*args,**kwargs):
        with torch.inference_mode():return old_initialize(*args,**kwargs)
    cache_module.initialize_persistent_slots=initialize
    try:
        with resident(),cache_binding():
            try:
                started=time.perf_counter()
                with execution('l1',torch),shared():
                    ctx,layout,plan,cap,move,records,_,setup=build(
                        dict(model_path=str(MODEL),mode='background',lease_path=lease),guard)
                prepared,input_binding=prepare_selected_requests(records,fresh)
                ctx.layout,ctx.records,ctx.prepared=layout,records,prepared
                prepare_context(ctx);ranked_history(ctx)
                expert_stream=ctx.expert_slot_engine._transport_factory.stream
                streams=dict(model_M=int(ctx.model_stream.cuda_stream),prediction_P=int(ctx.prediction_stream.cuda_stream),
                    original_input_C=int(ctx.copy_stream.cuda_stream),actual_expert_H2D=int(expert_stream.cuda_stream),
                    expert_is_original_input=expert_stream is ctx.copy_stream)
                setup.update(actual_memory_plan=vars(plan),resident_initialization=ctx.resident_initialization,
                    setup_wall_seconds=time.perf_counter()-started,resident_layer=1,actual_slot_count=310,
                    stream_identities=streams,input_binding=input_binding,
                    confirmation_sha256=sha_file(CONFIRMATION),native_h2d_reused=native_proof,
                    cpu_residual_build_sha256=sha_file(DEFAULT_BUILD/'build.json'),
                    cpu_residual_extension_sha256=residual_build['extension_sha256'],
                    residual_native_common_loaded=True,
                    scope='All groups retain identical common resources; only native arm replaces real CPU residual reconstruction')
                atomic_json(destination/'setup.json',setup)
                refs={item['id']:prediction_reference('current',item['id']) for item in items}
                engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)

                def one(item,arm,maximum=65,audit=False):
                    check_lease(lease);guard()
                    descriptor,metadata=prepared[item['id']]
                    record=load_request_record(descriptor)
                    predicts=arm != 'demand'
                    with native_counter_capture(),execution('l1' if predicts else 'demand',torch),shared(),ExitStack() as scopes:
                        h2d=scopes.enter_context(native_h2d(ctx,module=h2d_module))
                        scopes.enter_context(transfer_finish(True));scopes.enter_context(cache_fast(True))
                        telemetry=scopes.enter_context(hotpath(True));captured=scopes.enter_context(native_export())
                        scopes.enter_context(engine.installed(audit=audit))
                        if not predicts:
                            result=run_request(ctx,layout,plan,cap,move,guard,record,metadata,
                                               arm='lru_demand',maximum=maximum,audit=audit)
                        else:
                            from .cpu_incremental_actor import RealResidual
                            original_accept=RealResidual.accept
                            checker=ResidualCallAudit(residual_module) if audit and arm=='native' else None
                            with ExitStack() as prediction:
                                prediction.enter_context(dedicated_input(ctx,True))
                                prediction.enter_context(direct_inputs(ctx))
                                pipeline=prediction.enter_context(policy(4))
                                prediction.enter_context(light_producer(ctx))
                                prefill=prediction.enter_context(serial_prefill(enabled=True))
                                prediction.enter_context(evaluator(record,enabled=audit))
                                prediction.enter_context(actor_cleanup())
                                boundary=prediction.enter_context(boundary_scope(ctx,no_reuse=False))
                                prediction.enter_context(native_residual(enabled=arm == 'native',
                                    module=residual_module if checker is None else checker))
                                active_accept=RealResidual.accept
                                if (active_accept is original_accept) != (arm!='native'):
                                    raise ValueError('Actual residual method binding differs from its arm')
                                result=fused_run(ctx,layout,plan,cap,move,guard,record,metadata,
                                    mode='background',maximum=maximum,reference=refs[item['id']],audit=audit)
                                if (type(ctx.last_gpu_actor.residual).accept is not active_accept
                                        or ctx.last_gpu_actor.worker.is_alive()):
                                    raise ValueError('CPU actor did not use and drain the selected residual implementation')
                                if checker is not None and checker.calls != 25*result['decode_steps']:
                                    raise ValueError('Native residual smoke did not actually call the extension for every source')
                                result.update(cache_boundaries=boundary.summary(result['decode_steps']),
                                    prefetch_pipeline=dict(pipeline),serial_prefill=dict(prefill),
                                    actual_input_D2H_stream=int(ctx.background_pool.stream.cuda_stream),
                                    light_producer_enabled=True,native_residual_binding_verified=True,
                                    native_residual_audit_calls=None if checker is None else checker.calls)
                            if RealResidual.accept is not original_accept:
                                raise ValueError('CPU residual binding was not restored after the request')
                        if 'ids' not in captured:
                            raise ValueError('Actual native ID export missing')
                        if result['demand_events']:
                            raise ValueError('Disabled demand diagnostics still collected data')
                        result.update(native_expert_ids=captured['ids'],demand_events=decode_visits(captured['ids']),
                            demand_diagnostics_enabled=False,cache_fast_enabled=True,diagnostic_scope=telemetry,
                            shared_copy=engine.validate(result['decode_steps']),native_h2d_enabled=True,
                            idempotent_transfer_finish=True,native_h2d=dict(h2d),stream_identities=streams,
                            native_residual_enabled=arm == 'native',prediction_distance=1 if predicts else None,
                            prefetch_score_order=predicts,id=item['id'],method=arm,resident_layer1=True,expert_slots=310)
                    if (any(row['layer'] == 1 or row.get('completion_event_count') != 2 for row in result['transfers'])
                            or h2d['submissions'] != len(result['transfers']) or h2d['copier_handles'] != 1):
                        raise ValueError('Resident layer/native H2D coverage differs')
                    validate_forecasts(result,arm,refs[item['id']] if predicts else {})
                    result['cpu_memory_after_request']=cpu_memory_after_request()
                    return result

                if phase == 'smoke':
                    for item in items[:2]:
                        for arm in ARMS:
                            path=destination/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                            if not path.exists():save(path,one(item,arm,maximum=9,audit=True))
                            print(json.dumps(dict(stage=phase,id=item['id'],arm=arm,passed=True)),flush=True)
                    count=6
                else:
                    for arm in ARMS:
                        save(destination/'warmup'/(arm+'_'+str(time.time_ns())+'.json.gz'),
                             one(items[0],arm,maximum=9,audit=True))
                    count=45
                    for repeat in range(3):
                        for index,item in enumerate(items):
                            for arm in method_order(repeat,index):
                                path=destination/'requests'/f'{repeat}_{item["id"].split(":")[-1]}_{arm}.json.gz'
                                if path.exists():continue
                                budget(1<<20);guard();torch.cuda.reset_peak_memory_stats()
                                value=one(item,arm);value['round']=repeat
                                save(path,value)
                                done=len(list((destination/'requests').glob('*.json.gz')))
                                atomic_json(ROOT/'progress.json',dict(stage=phase,complete=done,total=count,at=now()))
                                print(json.dumps(dict(stage=phase,complete=done,total=count,arm=arm,
                                                      request_ms=value['request_ms'])),flush=True)
                if config() != cfg:
                    raise ValueError('Residual system source/configuration changed')
                return dict(passed=True,requests=count,slots=310,resident_layer1=True,
                            request_ids=[row['id'] for row in items],arms=list(ARMS))
            finally:
                if ctx is not None:close_persistent_slots(ctx)
    finally:
        cache_module.initialize_persistent_slots=old_initialize;pooled.MAX_SLOTS=old_max_slots
        guard.stop()
        atomic_json(destination/'memory.json',dict(sampled_peak=guard.max_device_used_bytes,samples=samples.samples))
