"""Small guarded comparison; borrow the exercised native model runtime."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
import csv
import gzip
import hashlib
import json
import time
import unittest

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_system_live as old
from . import wildchat_oneahead_replay as replay

ARMS = ('demand','reference','optimized')


def require(ok,message):
    if not ok: raise ValueError(message)


def _load_scored(experiment,build=False):
    from .wildchat_ready_cpu import build as compile_cpu, load
    directory=experiment.EX/'scored_route_build'
    if build and not (directory/'build.json').exists(): compile_cpu(directory)
    return load(directory)


def audit(lease,experiment):
    import torch
    check_lease(lease); _load_scored(experiment,build=True)
    names=['tests.test_wildchat_ready_'+name for name in ('cpu','schedule','probe','bench')]
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    require(result.wasSuccessful() and not result.skipped and not torch.cuda.is_initialized(),
            'CPU/native contracts must pass without CUDA')
    return dict(passed=True,tests=result.testsRun,cuda_initialized=False,
                build_sha256=sha_file(experiment.EX/'scored_route_build/build.json'))


def accuracy(lease,experiment):
    import statistics
    import torch
    from .wildchat_ready_cpu import installed
    from .wildchat_oneahead_evaluate import CsvSink, EVENT_FIELDS, quality_tables, quality_summary, _csv
    check_lease(lease);source,rows,_=old._inputs(experiment);cfg=experiment.config()
    prepared=read_json(cfg['reference_prepare_path']);root=experiment.ROOT/'accuracy'
    root.mkdir(parents=True,exist_ok=True);module=_load_scored(experiment)
    layers=[];requests=[];events=0;started=time.perf_counter()
    with CsvSink(root/'events.csv.gz',EVENT_FIELDS) as event_sink, installed(module) as metrics:
        history,_=replay.prepare_history(experiment.MODEL,lease,arm='coarse_fifo64')
        for row in rows:
            check_lease(lease);experiment.budget(1<<20)
            arrays=replay.load_request(row,source/'collection')
            ref=prepared['request_refs']['fifo'][row['id']]
            require(sha_file(ref['event_path'])==ref['event_sha256'],'Stored same-order reference changed')
            with gzip.open(ref['event_path'],'rt') as stream:
                reference=list(csv.DictReader(stream))
            require(len(reference)==25*row['n_decode'],'Reference event coverage differs')
            offset=0
            def compare(event):
                nonlocal offset
                expected=reference[offset];offset+=1
                candidate=json.loads(expected['candidate']) if expected['candidate'] else None
                coordinate=lambda value:None if value is None else (value['request_id'],value['decode_step'])
                require((event['decode_step'],event['target_layer'])==
                        (int(expected['decode_step']),int(expected['target_layer']))
                    and event['predicted_experts']==json.loads(expected['predicted_experts'])
                    and coordinate(event['candidate'])==coordinate(candidate)
                    and event['fallback_reason']==(expected['fallback_reason'] or None)
                    and event['predicted_state_sha256']==expected['predicted_state_sha256']
                    and event['raw_candidates']==int(expected['raw_candidates'])
                    and event['valid_candidates']==int(expected['valid_candidates']),
                    'Optimized CPU prediction differs from the stored exact event')
                require(event['score']==(float(expected['score']) if expected['score'] else None)
                    and event['candidate_source']==(expected['candidate_source'] or None)
                    and event['real_source_state_sha256']==expected['real_source_state_sha256'],
                    'Exact match score, source or real residual changed')
                event_sink.write(event)
            result=replay.replay(history,row,arrays,audit=True,log=compare,lease=lease)
            require(offset==len(reference),'A CPU event was omitted')
            own_layer,own_request=quality_tables(result,row,'optimized')
            layers.extend(own_layer);requests.extend(own_request);events+=offset
            del result,arrays,reference
        summary=quality_summary(requests,experiment.CATEGORIES)
        cache=history.state.identity_cache_stats()
        require(metrics['route_calls']==metrics['scored_calls']==events==cfg['accuracy_events'],
                'Exactly one scored route per original event is required')
    require(not torch.cuda.is_initialized(),'Accuracy replay must not initialize CUDA')
    _csv(root/'by_request.csv',requests);_csv(root/'by_layer.csv',layers);_csv(root/'summary.csv',summary)
    quality={}
    for scope in replay.SCOPES:
        own=next(r for r in summary if r['category']=='all' and r['scope']==scope)
        pair=dict(recall_at6=own['recall_at_6'],exact_set=own['exact_match'])
        quality[scope]={'reference':pair,'optimized':dict(pair)}
    value=dict(passed=True,identity=cfg['identity'],requests=len(rows),events=events,mismatches=0,
        quality=quality,metrics=metrics,identity_cache=cache,wall_seconds=time.perf_counter()-started,
        stored_reference_reused=True,reference_sha256=cfg['reference_prepare_sha256'],
        outputs={p.name:sha_file(p) for p in root.iterdir() if p.is_file() and p.name!='complete.json'},at=now())
    atomic_json(root/'complete.json',value);return value


def _save(folder,result,row,position,identity,policy,observation=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'policy.json',policy)
    if observation is not None:
        for name in ('checkpoints','predictions','native','copies'):
            entries=observation[name]
            fields=tuple(dict.fromkeys(k for entry in entries for k in entry)) if entries else ('request_id',)
            old._write_csv(folder/('readiness_'+name+'.csv.gz'),entries,fields)
        atomic_json(folder/'readiness.json',{k:v for k,v in observation.items()
            if k not in ('checkpoints','predictions','native','copies')})
    return old._save(folder,result,row,0,position,identity)


def run(phase,lease,experiment):
    """Two smoke requests, eight small comparison requests, or separate probes."""
    import torch
    from . import prefetch_p75_cache as capacity
    from . import cache_transfer_probe as probe
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cpu_background_model import build
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .shared_during_copy import cache_binding,SharedDuringCopies
    from .prefetch_native_h2d import installed as native_h2d,load as h2d_load
    from .prefetch_transfer_finish import installed as transfer_finish
    from .prefetch_cache_fast import installed as cache_fast
    from .prefetch_hotpath import installed as hotpath
    from .prefetch_runtime_capture import installed as native_export
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .fine_sim_lru_replay import load_fixed_bank
    from .history_bitwidth_native import load as matcher_load
    from .cpu_native_core import numpy_blas_provider
    from .prefetch_residual_native import load as residual_load
    from .cache_ablation_gpu import _apply_precision
    from .wildchat_ready_cpu import installed as cpu_scope
    from .wildchat_ready_schedule import installed as schedule_scope
    from .wildchat_ready_probe import installed as readiness_scope
    require(phase in ('smoke','timing','diagnose'),'Unknown small live phase')
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,'Retain fixed CPU/model environment')
    check_lease(lease);cfg=experiment.config();source,rows,source_binding=old._inputs(experiment)
    selected=rows[:2] if phase=='smoke' else rows[:8]
    require([r['category'] for r in rows[:8]]==list(experiment.CATEGORIES),'Eight categories must alternate')
    root=experiment.ROOT/phase;root.mkdir(parents=True,exist_ok=True)
    binding=dict(config_identity=cfg['identity'],phase=phase,request_ids=[r['id'] for r in selected],
        source=source_binding,arms=list(ARMS if phase!='diagnose' else ARMS[1:]),rounds=1,
        max_new_tokens=9 if phase=='smoke' else 65,diagnostic_only=phase=='diagnose',
        same_layout=True,cache_slots=560,resident_layers=[1,2,3],GPU_sample_target=24_000_000_000)
    identity=digest(binding);done=root/'complete.json'
    if done.exists():
        value=read_json(done);require(value['identity']==identity and value['passed'],'Completed small phase changed')
        return value
    atomic_json(root/'binding.json',dict(identity=identity,**binding))
    refs=old.load_references(Path(cfg['reference_prepare_path']).parent,rows)['fifo']
    metadata={r['id']:old._metadata(r) for r in rows}
    records={r['id']:{k:r[k] for k in ('id','prompt','document_group','category')} for r in rows}
    bank,coordinates,bank_sha=load_fixed_bank(replay.COARSE_ROOT/'bank_1024')
    module,provider,residual,h2d_module,scored=matcher_load(),numpy_blas_provider(),residual_load(),h2d_load(),_load_scored(experiment)
    histories={}
    def factory(_records,gate,**_kwargs):
        for arm in ARMS[1:]:
            with cpu_scope(scored,enabled=arm=='optimized'):
                history=replay.StreamHistory(bank,coordinates,(gate,module,provider),arm='coarse_fifo64')
            history.gate=gate;history._wildchat_residual_module=residual;histories[arm]=history
        return histories['reference']
    run_one,runner_proof=old.adapted_request_runner()
    _apply_precision(torch);ctx=None;guard=None;primary=None;completed=[];warmups=[]
    started=time.perf_counter();restore_seconds=0.
    try:
        with capacity.memory_target(),capacity.installed(3),cache_binding():
            guard=SampledMemoryGuard(probe.nvml_snapshot,probe.enforce_device_limit,lease,interval=.5,stale_after=3.,
                fault_path=experiment.EX/(phase+'_memory_fault.json')).start()
            with execution('l1',torch),shared(),old.input_scope(records,metadata,factory):
                ctx,layout,plan,cap,move,_,_,setup=build(dict(mode='background',model_path=str(experiment.MODEL),lease_path=lease),guard)
            require(ctx.expert_slot_engine.slot_count==560 and len(histories)==2,'Unchanged cache/history layout required')
            engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            from .collector import json_native_info
            from .wildchat_oneahead_metadata import canonicalize_setup_keys
            setup.update(runner=runner_proof,coarse_sha256=bank_sha,model_setup_seconds=time.perf_counter()-started,
                old_GSM50_raw_loaded=False,shared_coarse_and_Gate=True,history_key_value_copies=False)
            atomic_json(root/'setup.json',json_native_info(canonicalize_setup_keys(setup)))

            def reset(arm):
                with cpu_scope(scored,enabled=arm=='optimized'): histories[arm].reset_stream()

            def one(row,arm,maximum,reference,*,audit=False,diagnostic=False):
                check_lease(lease);guard();values=replay.load_request(row,source/'collection')
                record=old.request_record(row,values,audit=audit)
                with cpu_scope(scored,enabled=arm=='optimized') as cpu_metrics:
                    request=None
                    if arm!='demand':
                        ctx.cpu_history=histories[arm];request=histories[arm].for_request(row,audit=False)
                    with execution('demand' if arm=='demand' else 'l1',torch),shared(),ExitStack() as stack:
                        h2d=stack.enter_context(native_h2d(ctx,module=h2d_module))
                        stack.enter_context(transfer_finish(True));stack.enter_context(cache_fast(True))
                        stack.enter_context(hotpath(True));stack.enter_context(native_export())
                        stack.enter_context(engine.installed(audit=audit))
                        pipeline=old._prediction_scopes(stack,ctx,residual) if arm!='demand' else None
                        ready_policy=stack.enter_context(schedule_scope(enabled=arm=='optimized'))
                        recorder=stack.enter_context(readiness_scope(ctx,row['id'])) if diagnostic else None
                        torch.cuda.reset_peak_memory_stats()
                        result=run_one(ctx,layout,plan,cap,move,guard,record,metadata[row['id']],
                            arm='demand' if arm=='demand' else 'fifo',maximum=maximum,
                            reference=reference,prepared_request=request,audit=audit)
                        observation=None if recorder is None else recorder.finalize(result)
                    if arm!='demand': histories[arm].retire_request(row,result['decode_steps'])
                    result['arm']=arm;result['shared_copy']=engine.validate(result['decode_steps'])
                    result['native_h2d']=dict(h2d);result['prefetch_pipeline']=None if pipeline is None else dict(pipeline)
                    result['synchronous_transfer_wait_probe_enabled']=False
                    policy=dict(CPU=dict(cpu_metrics),scheduler=dict(ready_policy),
                        identity_cache=None if arm!='optimized' else histories[arm].state.identity_cache_stats())
                del values,record
                return result,policy,observation

            # The short smoke reference uses the same two eight-token prefixes,
            # not a full64-token previous request or future request history.
            short_refs={};temporary=histories['reference'];reset('reference')
            for row in rows[:2]:
                values=replay.load_request(row,source/'collection');n=min(8,replay.validate_arrays(values))
                short_refs[row['id']]=old._reference_from_result(old.cpu_replay(temporary,row,old._short(values,n),lease=lease))
            for arm in ARMS[1:]:reset(arm)
            if phase=='timing':
                for arm in ARMS:
                    result,_,_=one(rows[0],arm,9,None if arm=='demand' else short_refs[rows[0]['id']])
                    warmups.append(dict(arm=arm,request_id=rows[0]['id'],decode_steps=result['decode_steps'],request_ms=result['request_ms']))
                for arm in ARMS[1:]:reset(arm)
            continuous=time.perf_counter()
            for position,row in enumerate(selected):
                methods=list(ARMS if phase!='diagnose' else ARMS[1:])
                shift=position%len(methods);methods=methods[shift:]+methods[:shift]
                for arm in methods:
                    check_lease(lease);experiment.budget(1<<20)
                    folder=root/'round0'/arm/hashlib.sha256(row['id'].encode()).hexdigest()[:24]
                    reference=None if arm=='demand' else (short_refs[row['id']] if phase=='smoke' else refs[row['id']])
                    previous=old._checked(folder,identity)
                    if previous is not None:
                        if arm!='demand':
                            values=replay.load_request(row,source/'collection')
                            if phase=='smoke':values=old._short(values,min(8,replay.validate_arrays(values)))
                            with cpu_scope(scored,enabled=arm=='optimized'):
                                restore_seconds+=old._restore(histories[arm],row,values,reference,lease)
                        completed.append(dict(request_id=row['id'],arm=arm,metadata_path=str(folder/'complete.json'),metadata_sha256=sha_file(folder/'complete.json')))
                        continue
                    result,policy,observation=one(row,arm,9 if phase=='smoke' else 65,reference,
                                                  audit=phase=='smoke',diagnostic=phase=='diagnose')
                    _save(folder,result,row,position,identity,policy,observation)
                    completed.append(dict(request_id=row['id'],arm=arm,metadata_path=str(folder/'complete.json'),metadata_sha256=sha_file(folder/'complete.json')))
                    print(json.dumps(dict(phase=phase,arm=arm,completed=len(completed)),ensure_ascii=False),flush=True)
                    del result,policy,observation
            expected=len(selected)*(2 if phase=='diagnose' else 3)
            require(len(completed)==expected,'Incomplete small comparison')
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):stream.synchronize()
            close_persistent_slots(ctx);ctx=None;memory=guard.stop();guard=None
            value=dict(passed=True,identity=identity,config_identity=cfg['identity'],binding=binding,
                requests=completed,trials=len(completed),warmups=warmups,resources_closed=True,
                continuous_wall_seconds=time.perf_counter()-continuous,worker_wall_seconds=time.perf_counter()-started,
                recovery_prefix_CPU_seconds=restore_seconds,memory=memory,at=now())
            require(experiment.config()['identity']==cfg['identity'],'Frozen small trial sources changed')
            atomic_json(done,value);return value
    except BaseException as error:
        primary=error;raise
    finally:
        if ctx is not None:
            try:
                for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):stream.synchronize()
                if ctx.active:ctx.release()
                close_persistent_slots(ctx)
            except BaseException as error:
                if primary is not None:primary.add_note('Cleanup failed: '+repr(error))
                else:raise
        if guard is not None:guard.stop()
