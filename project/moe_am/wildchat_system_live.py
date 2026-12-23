"""Real WildChat CPU-prefetch comparison over the retained native runtime.

The caller owns admission and worker limits. Frozen implementations are only
borrowed through bounded scopes; importing this module starts no work. A real
request is submitted once, drained once and saved only after timing ends.
"""
from collections import defaultdict
from contextlib import contextmanager, ExitStack, nullcontext
import csv
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import random
import statistics
import textwrap
import time
from types import SimpleNamespace, FunctionType

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from . import wildchat_oneahead_replay as replay

SOURCE = Path('/opt/moe/data/results/deepseek_wildchat_oneahead_v1')
ARMS = ('demand','coarse','fifo')
CATEGORY_ORDER = ('knowledge','math','code','writing','summary','translation','planning','chat')
HISTORY_ARMS = {'coarse':'coarse_only','fifo':'coarse_fifo64'}
PAYLOAD_BYTES = 17_301_504
SCHEMA = 'wildchat-cpu-prefetch-system-v1'


def require(ok,message):
    if not ok:raise ValueError(message)


def method_order(round_index,position):
    order=list(ARMS);random.Random(17).shuffle(order)
    shift=(round_index+position)%3
    return tuple(order[shift:]+order[:shift])


def schedule(rows,rounds):
    """Round -> eight-category block -> method -> requests within the block."""
    result=[]
    for rnd in range(rounds):
        for start in range(0,len(rows),8):
            for arm in method_order(rnd,start//8):
                for position in range(start,min(start+8,len(rows))):
                    result.append(dict(round=rnd,stream_position=position,request_id=rows[position]['id'],arm=arm))
    return result


def _metadata(row):
    path=Path(row['metadata_path'])
    require(sha_file(path)==row['metadata_sha256'],'Native request metadata changed')
    result=read_json(path)
    require(result.get('passed') is True and result.get('id')==row['id']
            and result.get('row_sha256')==row['row_sha256']
            and result.get('input_ids')==row['input_ids'],'Native request/input identity differs')
    return result


def _inputs(experiment):
    from .wildchat_oneahead_evaluate import _inputs as original
    source=Path(getattr(experiment,'DATA_ROOT',SOURCE))
    rows,inputs,manifest,path=original(SimpleNamespace(ROOT=source,CATEGORIES=experiment.CATEGORIES))
    cpu=read_json(source/'evaluation/complete.json')
    require(cpu.get('passed') is True and cpu['binding']['capture_identity']==manifest['identity'],
            'The matching80-request CPU reference must be complete')
    for name,expected in cpu['outputs'].items():
        require(sha_file(source/'evaluation'/name)==expected,'CPU reference artifact changed: '+name)
    cfg=experiment.config();by_id={row['id']:row for row in rows};ordered=cfg.get('request_ids')
    require(isinstance(ordered,list) and len(ordered)==len(set(ordered))==80 and set(ordered)==set(by_id),
            'System stream must contain exactly the original80 reviewed inputs')
    rows=[by_id[rid] for rid in ordered]
    require(tuple(row['category'] for row in rows)==CATEGORY_ORDER*10,
            'Every stream cycle must alternate all eight fixed categories')
    return source,rows,dict(capture_identity=manifest['identity'],capture_manifest_sha256=sha_file(path),
        evaluation_identity=cpu['identity'],evaluation_complete_sha256=sha_file(source/'evaluation/complete.json'),
        inputs_sha256=inputs['sha256'],review_sha256=inputs['review_sha256'])


def load_references(prepare_root,rows):
    """Read the new alternating-stream references, including emptyD0 panels."""
    prepare_root=Path(prepare_root);manifest=read_json(prepare_root/'complete.json')
    require(manifest.get('passed') is True,'The new causal CPU reference must complete before model execution')
    ids=[row['id'] for row in rows]
    require(manifest['binding']['ordered_request_ids']==ids,'Reference FIFO order differs from the live stream')
    output={}
    for arm in HISTORY_ARMS:
        own={rid:{} for rid in ids}
        require(set(manifest['request_refs'][arm])==set(ids),'Missing CPU reference request, includingD0')
        for item in rows:
            ref=manifest['request_refs'][arm][item['id']];path=Path(ref['event_path'])
            require(path.resolve().is_relative_to(prepare_root.resolve()) and sha_file(path)==ref['event_sha256'],
                    'Causal reference shard identity differs')
            with gzip.open(path,'rt',encoding='utf-8',newline='') as stream:
                for row in csv.DictReader(stream):
                    rid=row['request_id'];key=int(row['decode_step']),int(row['target_layer'])
                    require(rid==item['id'] and key not in own[rid],'Duplicate/cross-request reference event')
                    own[rid][key]=dict(candidate=json.loads(row['candidate']) if row['candidate'] else None,
                        predicted_ids=json.loads(row['predicted_experts']),
                        fallback_reason=row['fallback_reason'] or None,
                        predicted_state_sha256=row['predicted_state_sha256'])
            require(set(own[item['id']])=={(t,l) for t in range(item['n_decode']) for l in replay.TARGETS},
                    'CPU reference must cover every actual step and all25 targets')
        output[arm]=own
    return output


def prepare(lease,experiment):
    """New alternating-order CPU reference; never load or execute a model."""
    import torch
    from .wildchat_oneahead_evaluate import CsvSink,EVENT_FIELDS,quality_tables,quality_summary,_csv
    from .wildchat_bank import memory_snapshot
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1
            and not torch.cuda.is_initialized(),'Prepare the exact reference in the fixed CPU-only worker')
    check_lease(lease);source,rows,source_binding=_inputs(experiment)
    cfg=experiment.config();root=Path(experiment.ROOT)/'prepare';root.mkdir(parents=True,exist_ok=True)
    binding=dict(config_identity=cfg['identity'],source=source_binding,model_revision=replay.MODEL_REVISION,
        ordered_request_ids=[r['id'] for r in rows],category_order=list(CATEGORY_ORDER),cycles=10,
        seed=17,lead=1,top_k=6,coarse_records=1024,fifo_capacity=64,
        live_source_sha256=sha_file(__file__),replay_source_sha256=sha_file(replay.__file__))
    identity=digest(binding);done=root/'complete.json'
    if done.exists():
        result=read_json(done)
        require(result.get('passed') is True and result.get('binding')==binding,'Alternating CPU reference changed')
        for name,expected in result['outputs'].items():require(sha_file(root/name)==expected,'CPU reference output changed')
        return result
    started=time.perf_counter();experiment.budget(1<<20)
    atomic_json(root/'binding.json',dict(identity=identity,**binding))
    histories={};setups={};accuracy={};request_refs={}
    for arm,history_arm in HISTORY_ARMS.items():
        history,setup=replay.prepare_history(experiment.MODEL,lease,arm=history_arm,
            shared=histories.get('coarse'))
        histories[arm],setups[arm]=history,setup
        history.reset_stream();layer_rows=[];request_rows=[];request_refs[arm]={}
        folder=root/'accuracy'/arm
        for row in rows:
            check_lease(lease);experiment.budget(128<<10)
            arrays=replay.load_request(row,source/'collection')
            path=folder/'requests'/hashlib.sha256(row['id'].encode()).hexdigest()[:24]/'events.csv.gz'
            with CsvSink(path,EVENT_FIELDS) as sink:
                def log(event):sink.write(dict(event,arm=arm))
                result=replay.replay(history,row,arrays,audit=True,log=log,lease=lease)
            layers,requests=quality_tables(result,row,arm)
            layer_rows.extend(layers);request_rows.extend(requests)
            request_refs[arm][row['id']]=dict(request_id=row['id'],n_decode=result['decode_steps'],
                event_path=str(path),event_sha256=sha_file(path))
            del result,arrays
        summary=quality_summary(request_rows,CATEGORY_ORDER)
        for name,entries in (('by_request_layer.csv',layer_rows),('by_request.csv',request_rows),('summary.csv',summary)):
            _csv(folder/name,entries)
        accuracy[arm]=dict(requests=len(rows),actual_decode_tokens=sum(r['n_decode'] for r in rows),
            main=next(r for r in summary if r['category']=='all' and r['scope']=='main'),
            first_decode=next(r for r in summary if r['category']=='all' and r['scope']=='first_decode'),
            paths={name:str((folder/name).relative_to(root)) for name in ('by_request.csv','by_request_layer.csv','summary.csv')})
    atomic_json(root/'setup.json',dict(passed=True,identity=identity,contexts=setups,memory=memory_snapshot(),
        CPU_only=True,old_random_order_FIFO_reference_used=False))
    require(not torch.cuda.is_initialized() and experiment.config()['identity']==cfg['identity'],
            'CPU prepare initialized CUDA or configuration changed')
    outputs={str(path.relative_to(root)):sha_file(path) for path in root.rglob('*')
        if path.is_file() and path.name!='complete.json' and not path.name.endswith('.partial')}
    result=dict(passed=True,schema=SCHEMA,identity=identity,binding=binding,source_binding=source_binding,
        accuracy=accuracy,request_refs=request_refs,outputs=outputs,CPU_only=True,
        wall_seconds=time.perf_counter()-started,written_at=now())
    check_lease(lease);experiment.budget(128<<10);atomic_json(done,result)
    return result


def _short(arrays,count):
    return {key:value[:count] for key,value in arrays.items()}


def request_record(row,arrays,*,audit):
    """Current truth belongs to the evaluator, not the CPU history factory."""
    result={key:row[key] for key in ('id','prompt','document_group','category')}
    result['expert_ids']=arrays['expert_ids']
    if audit:
        from .wildchat_oneahead_collect import reconstruct_residuals
        result.update(a=arrays['a'],ffn=arrays['ffn'],router_residual=reconstruct_residuals(arrays))
    return result


def _new_native_audit():
    from .fifo_capacity_live import NativeAudit
    class CompactNativeAudit(NativeAudit):
        def __enter__(self):
            import torch
            from .local_single_no_clone import _hook_snapshot
            self.before=_hook_snapshot(self.ctx.model)
            def check(branch,layer,value):
                if self.observer.phase!='decode':return
                if isinstance(value,tuple):value=value[0]
                step=getattr(self.observer,'step',None)
                if step is None:step=self.observer.calls-2
                if branch=='a':expected=self.record['a'][step,layer-1]
                elif branch=='z':expected=self.record['router_residual'][step,layer-1]
                else:expected=self.record['ffn'][step,layer]
                actual=value.detach().reshape(-1).to('cpu')
                require(actual.dtype==torch.bfloat16 and torch.equal(actual.view(torch.uint16),
                    expected.reshape(-1).view(torch.uint16)),f'Native compact {branch}{layer} changed at{step}')
                self.counts['dense0' if branch=='ffn' and layer==0 else branch]+=1
            for layer in range(27):
                _,attention,mlp,norm=self.ctx.modules[layer]
                if layer:
                    self.handles.append(attention.register_forward_hook(
                        lambda _m,_a,out,l=layer:check('a',l,out)))
                    self.handles.append(norm.register_forward_pre_hook(
                        lambda _m,args,l=layer:check('z',l,args[0])))
                # m26 is absent from compact capture and never invented.
                if layer<=25:
                    self.handles.append(mlp.register_forward_hook(
                        lambda _m,_a,out,l=layer:check('ffn',l,out)))
            if hasattr(self.observer,'_expected_hooks'):self.observer._expected_hooks=_hook_snapshot(self.ctx.model)
            return self
    return CompactNativeAudit


def adapted_request_runner():
    """Only compact smoke coverage differs from the retained real runner."""
    from . import fifo_capacity_live as original
    source=textwrap.dedent(inspect.getsource(original.run_request))
    old="{'a':26*steps,'ffn':26*steps,'dense0':steps,'z':26*steps}"
    new="{'a':26*steps,'ffn':25*steps,'dense0':steps,'z':26*steps}"
    require(source.count(old)==1,'Frozen request smoke coverage source changed')
    replacements=((old,new),
        ("'decode_ms':(model_done-begin)/1e6", "'decode_ms':None if begin is None else (model_done-begin)/1e6"),
        ("'prefill_ms':(begin-observer.prefill_start_ns)/1e6", "'prefill_ms':((model_done if begin is None else begin)-observer.prefill_start_ns)/1e6"))
    adapted=source
    for before,after in replacements:
        require(adapted.count(before)==1,'Frozen real request boundary source changed')
        adapted=adapted.replace(before,after)
    recovered=adapted
    for before,after in reversed(replacements):recovered=recovered.replace(after,before)
    require(recovered==source,'Unreviewed real request modification')
    namespace=dict(vars(original));namespace['NativeAudit']=_new_native_audit()
    exec(compile(adapted,__file__+':compact_native_smoke','exec'),namespace)
    proof=dict(original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_source_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        modification='Saved m1..25 smoke count/axis mapping, and explicit no-decode latency missing; all other original request code unchanged',
        original_source_exactly_recovered=True)
    return namespace['run_request'],proof


@contextmanager
def input_scope(records,metadata,factory):
    """New input metadata, not old50 raw trajectories, enters model assembly."""
    from . import cpu_background_inputs, cpu_prefetch_core
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings
    old=cpu_background_inputs.load_inputs,cpu_prefetch_core.CpuHistory
    def load(_job):
        prepared={rid:(record,metadata[rid]) for rid,record in records.items()}
        return list(records.values()),prepared,{'dataset':'fresh held-out WildChat80'},\
            {'precision':runtime_precision(),'settings':settings()},\
            {'old_GSM50_raw_loaded':False,'history':'fixed WildChat1024 with optional FIFO64'}
    cpu_background_inputs.load_inputs=load;cpu_prefetch_core.CpuHistory=factory
    try:yield
    finally:cpu_background_inputs.load_inputs,cpu_prefetch_core.CpuHistory=old


def _reference_from_result(result):
    return {(event['decode_step'],event['target_layer']):dict(candidate=event['candidate'],
        predicted_ids=event['predicted_experts'],fallback_reason=event['fallback_reason'],
        predicted_state_sha256=event['predicted_state_sha256']) for event in result['events']}


def _restore(history,row,arrays,reference,lease):
    """Rebuild only a submitted/prefix request; this never runs the GPU."""
    started=time.perf_counter_ns()
    result=cpu_replay(history,row,arrays,audit=True,lease=lease)
    for event in result['events']:
        expected=reference[event['decode_step'],event['target_layer']]
        coord=lambda c:None if c is None else(c['request_id'],c['decode_step'])
        require(coord(event['candidate'])==coord(expected['candidate'])
            and event['fallback_reason']==expected['fallback_reason']
            and set(event['predicted_experts'])==set(expected['predicted_ids'])
            and event['predicted_state_sha256']==expected['predicted_state_sha256'],
            'Restored causal CPU prefix differs from its sealed reference')
    return (time.perf_counter_ns()-started)/1e9


@contextmanager
def _live_cpu_scope(history):
    """The same CPU mathematics can execute in a model-owning process."""
    import torch
    from .prefetch_residual_native import installed
    require(torch.get_num_threads()==1,'Retain the one-thread CPU numeric path')
    with torch.inference_mode(),installed(module=history._wildchat_residual_module):yield


def cpu_replay(history,row,arrays,**kwargs):
    """Exact original replay bytecode; only its CPU-only process assertion differs."""
    namespace=dict(replay.replay.__globals__);namespace['_scope']=_live_cpu_scope
    function=FunctionType(replay.replay.__code__,namespace,replay.replay.__name__,replay.replay.__defaults__,replay.replay.__closure__)
    function.__kwdefaults__=replay.replay.__kwdefaults__
    return function(history,row,arrays,**kwargs)


def _quantile(values,p):
    if not values:return None
    values=sorted(values);index=(len(values)-1)*p;lower=int(index);upper=min(lower+1,len(values)-1)
    return values[lower]+(values[upper]-values[lower])*(index-lower)


def summarize_request(result,row,round_index,position):
    copies=result['transfers'];predictions=result['prediction_events']
    copy_summary={}
    for kind in ('demand','prefetch'):
        own=[r for r in copies if r['kind']==kind and r.get('phase')=='decode']
        copy_summary[kind+'_copies']=len(own);copy_summary[kind+'_bytes']=len(own)*PAYLOAD_BYTES
        values=[r.get('gpu_stream_ms') for r in own]
        copy_summary[kind+'_gpu_stream_ms']=sum(values) if all(v is not None for v in values) else None
    copy_summary['total_copies']=copy_summary['demand_copies']+copy_summary['prefetch_copies']
    copy_summary['total_bytes']=copy_summary['demand_bytes']+copy_summary['prefetch_bytes']
    ready=[(r['cpu_result_ready_ns']-r['enqueued_ns'])/1000 for r in predictions]
    queue=[r['queue_wait_ns']/1000 for r in predictions if r.get('queue_wait_ns') is not None]
    return dict(request_id=row['id'],category=row['category'],arm=result['arm'],round=round_index,
        stream_position=position,decode_steps=result['decode_steps'],request_ms=result['request_ms'],
        decode_ms=result['decode_ms'],decode_ms_per_token=result['decode_ms']/result['decode_steps'] if result['decode_steps'] else None,
        prefill_ms=result['prefill_ms'],text_ready_ms=result['text_ready_ms'],tail_drain_ms=result['tail_drain_ms'],
        generated_token_ids=result['generated_token_ids'],stop_reason=result['stop_reason'],
        native_expert_sha256=result['native_expert_sha256'],copy_summary=copy_summary,
        prediction_summary=dict(events=len(predictions),cpu_ready_mean_us=statistics.mean(ready) if ready else None,
            cpu_ready_p50_us=_quantile(ready,.5),cpu_ready_p95_us=_quantile(ready,.95),
            queue_mean_us=statistics.mean(queue) if queue else None,
            scope='Enqueued legal input to CPU-usable IDs; includes queue/D2H/compute, not isolated prediction compute'),
        native_smoke_checks=result.get('native_smoke_checks'),prediction_smoke_checks=result.get('prediction_smoke_checks'),
        shared_copy=result['shared_copy'],native_h2d=result['native_h2d'],prefetch_pipeline=result.get('prefetch_pipeline'),
        input_statistics=None if result.get('queue') is None else result['queue'].get('inputs'),
        gpu_allocated_bytes=result['gpu_allocated_bytes'],gpu_reserved_bytes=result['gpu_reserved_bytes'],
        gpu_peak_allocated_bytes=result['gpu_peak_allocated_bytes'],gpu_peak_reserved_bytes=result['gpu_peak_reserved_bytes'],
        timing_scope=result['decode_wall_scope'],isolated_gpu_stall_ms=None,
        transfer_wait_scope_installed=bool(result.get('synchronous_transfer_wait_probe_enabled',False)))


def _write_csv(path,rows,fields):
    from .wildchat_oneahead_evaluate import CsvSink
    with CsvSink(path,fields) as sink:
        for row in rows:sink.write({key:row.get(key) for key in fields})


def _save(folder,result,row,round_index,position,identity,*,profile_result=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    copies=('kind','phase','step','layer','expert','bytes','submit_ns','gpu_stream_ms','model_sync_wall_ns','model_sync_calls')
    predictions=('step','layer','stage','source_layer','distance','enqueued_ns','worker_started_ns',
        'cpu_result_ready_ns','queue_wait_ns','ids','candidate','fallback_reason')
    _write_csv(folder/'copies.csv.gz',(dict(row,bytes=PAYLOAD_BYTES) for row in result['transfers']),copies)
    _write_csv(folder/'predictions.csv.gz',result['prediction_events'],predictions)
    if profile_result is not None:
        require(profile_result.get('passed',True),'Per-layer profile did not pass')
        _write_csv(folder/'layers.csv.gz',profile_result['rows'],
            tuple(dict.fromkeys(key for row in profile_result['rows'] for key in row))
            if profile_result['rows'] else ('request_id','decode_step','physical_layer'))
        for name in ('predictions','transfers'):
            entries=profile_result.get(name,[])
            _write_csv(folder/('profile_'+name+'.csv.gz'),entries,
                tuple(dict.fromkeys(key for row in entries for key in row)) if entries else ('request_id',))
        atomic_json(folder/'profile_clock.json',profile_result.get('clock',{}))
    trial=summarize_request(result,row,round_index,position)
    atomic_json(folder/'trial.json',trial)
    files={path.name:sha_file(path) for path in folder.iterdir() if path.is_file()
           and path.name not in ('complete.json','trial.json') and not path.name.endswith('.partial')}
    value=dict(passed=True,schema=SCHEMA,identity=identity,request_id=row['id'],category=row['category'],
        arm=result['arm'],round=round_index,decode_steps=result['decode_steps'],
        trial_path=str(folder/'trial.json'),trial_sha256=sha_file(folder/'trial.json'),files=files)
    atomic_json(folder/'complete.json',value)
    return value


def _checked(folder,identity):
    folder=Path(folder);path=folder/'complete.json'
    if not path.exists():return None
    value=read_json(path)
    require(value.get('passed') is True and value.get('identity')==identity
            and sha_file(value['trial_path'])==value['trial_sha256'],'Submitted real request changed')
    for name,expected in value['files'].items():require(sha_file(folder/name)==expected,'Submitted event file changed')
    return value


def _prediction_scopes(stack,ctx,residual_module):
    from .prefetch_lean_observer import dedicated_input
    from .prefetch_direct_inputs import installed as direct_inputs
    from .prefetch_light_producer import installed as light_producer
    from .prefetch_serial_prefill import installed as serial_prefill
    from .prefetch_actor_cleanup import installed as actor_cleanup
    from .prefetch_residual_native import installed as native_residual
    from .prefetch_full_policy import installed as policy
    stack.enter_context(dedicated_input(ctx,True));stack.enter_context(direct_inputs(ctx,True))
    stack.enter_context(light_producer(ctx,True));stack.enter_context(serial_prefill(True))
    stack.enter_context(actor_cleanup());stack.enter_context(native_residual(module=residual_module))
    return stack.enter_context(policy(k=6,pipeline=True,score_order=False))


def run(phase,lease,experiment):
    """Actual model execution. This function never grants its own admission."""
    require(phase in ('smoke','timing','diagnose') and bool(lease),'Admitted scientific phase required')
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
    require(torch.__version__=='2.11.0+cu130' and torch.get_num_threads()==1,'Fixed one-thread numerical runtime required')
    check_lease(lease);source,rows,source_binding=_inputs(experiment)
    cfg=experiment.config();root=Path(experiment.ROOT)/phase;root.mkdir(parents=True,exist_ok=True)
    require(cfg.get('request_ids')==[r['id'] for r in rows],'System order differs from its frozen alternating stream')
    reference_manifest=read_json(Path(experiment.ROOT)/'prepare/complete.json')
    require(reference_manifest.get('passed') is True
            and reference_manifest['binding']['config_identity']==cfg['identity'],
            'New alternating-stream CPU references are required')
    refs=load_references(Path(experiment.ROOT)/'prepare',rows);metadata={r['id']:_metadata(r) for r in rows}
    records={r['id']:{key:r[key] for key in ('id','prompt','document_group','category')} for r in rows}
    run_one,runner_proof=adapted_request_runner()
    binding=dict(config_identity=cfg['identity'],phase=phase,source=source_binding,
        ordered_request_ids=[r['id'] for r in rows],runner=runner_proof,
        CPU_reference_identity=reference_manifest['identity'],
        CPU_reference_receipt_sha256=sha_file(Path(experiment.ROOT)/'prepare/complete.json'),
        model_revision=replay.MODEL_REVISION,lead=1,top_k=6,slots=560,resident_layers=[1,2,3],
        GPU_sample_target_bytes=24_000_000_000,fifo_capacity=64,history='WildChat BF161024',
        prefetch_max_inflight=2,prefetch_order='expert_id',rounds=3 if phase=='timing' else 1)
    identity=digest(binding);done=root/'complete.json'
    if done.exists():
        value=read_json(done);require(value.get('passed') is True and value['identity']==identity,'Completed phase changed')
        for row in value['requests']:_checked(Path(row['metadata_path']).parent,identity)
        return value
    experiment.budget(2<<20);atomic_json(root/'binding.json',dict(identity=identity,**binding))
    arrays,coordinates,coarse_sha=load_fixed_bank(replay.COARSE_ROOT/'bank_1024')
    histories={};module=matcher_load();provider=numpy_blas_provider();residual=residual_load();h2d_module=h2d_load()
    def factory(_records,gate,**_kwargs):
        for arm in ('coarse','fifo'):
            history=replay.StreamHistory(arrays,coordinates,(gate,module,provider),arm=HISTORY_ARMS[arm])
            history.gate=gate;history._wildchat_residual_module=residual
            histories[arm]=history
        return histories['coarse']
    _apply_precision(torch);ctx=None;guard=None;primary=None;completed=[];restore_s=0.;started=time.perf_counter()
    try:
        with capacity.memory_target(),capacity.installed(3),cache_binding():
            guard=SampledMemoryGuard(probe.nvml_snapshot,probe.enforce_device_limit,lease,interval=.5,stale_after=3.,
                fault_path=Path(experiment.EX)/(phase+'_memory_fault.json')).start()
            with execution('l1',torch),shared(),input_scope(records,metadata,factory):
                ctx,layout,plan,cap,move,_,_,setup=build(dict(mode='background',model_path=str(experiment.MODEL),lease_path=lease),guard)
            require(ctx.expert_slot_engine.slot_count==560 and len(histories)==2,'Common560-slot/context setup differs')
            engine=SharedDuringCopies(torch,ctx.model,ctx.modules,ctx.model_stream)
            setup.update(source_binding=source_binding,runner=runner_proof,coarse_sha256=coarse_sha,
                fixed_history_shared=True,old_GSM50_raw_loaded=False,common_resources_retained_in_demand=True,
                semantic_scope='Current lead1 joint CPU gammaTop6; no DirectComplete or score ordering',
                model_setup_seconds=time.perf_counter()-started)
            from .collector import json_native_info
            from .wildchat_oneahead_metadata import canonicalize_setup_keys
            atomic_json(root/'setup.json',json_native_info(canonicalize_setup_keys(setup)))
            def one(row,arm,maximum,reference,*,audit=False,diagnostic=False):
                check_lease(lease);guard()
                arrays=replay.load_request(row,source/'collection')
                record=request_record(row,arrays,audit=audit)
                request=None
                if arm!='demand':
                    ctx.cpu_history=histories[arm];request=histories[arm].for_request(row,audit=False)
                from .wildchat_system_profile import profile
                from .fifo_capacity_live import transfer_wait_scope
                with execution('demand' if arm=='demand' else 'l1',torch),shared(),ExitStack() as scopes:
                    h2d=scopes.enter_context(native_h2d(ctx,module=h2d_module))
                    scopes.enter_context(transfer_finish(True));scopes.enter_context(cache_fast(True))
                    telemetry=scopes.enter_context(hotpath(True));captured=scopes.enter_context(native_export())
                    scopes.enter_context(engine.installed(audit=audit))
                    if diagnostic:scopes.enter_context(transfer_wait_scope())
                    pipeline=_prediction_scopes(scopes,ctx,residual) if arm!='demand' else None
                    measurement=scopes.enter_context(profile(ctx,enabled=diagnostic,request_id=row['id'],calibrate_clock=diagnostic))
                    torch.cuda.reset_peak_memory_stats()
                    result=run_one(ctx,layout,plan,cap,move,guard,record,metadata[row['id']],arm=arm,
                        maximum=maximum,reference=reference,prepared_request=request,audit=audit)
                if arm!='demand':histories[arm].retire_request(row,result['decode_steps'])
                result['shared_copy']=engine.validate(result['decode_steps']);result['native_h2d']=dict(h2d)
                result['prefetch_pipeline']=None if pipeline is None else dict(pipeline)
                result['demand_telemetry']=telemetry
                result['synchronous_transfer_wait_probe_enabled']=diagnostic
                require(result['shared_copy']['prepared_batches']==26*result['decode_steps'],'Shared/H2D overlap was not exercised')
                diagnostic_result=measurement.resolve(result=result,synchronize=True) if diagnostic else None
                del arrays,record
                return result,diagnostic_result
            # Smoke has its own short, causal two-request stream/reference.
            by_id={row['id']:row for row in rows}
            smoke_ids=cfg.get('smoke_ids')
            require(isinstance(smoke_ids,list) and len(smoke_ids)==2 and len(set(smoke_ids))==2
                    and set(smoke_ids).issubset(by_id),'Two fixed smoke requests are required')
            smoke_rows=[by_id[rid] for rid in smoke_ids];short_refs={arm:{} for arm in ('coarse','fifo')}
            for arm,history in histories.items():
                history.reset_stream()
                for row in smoke_rows:
                    values=replay.load_request(row,source/'collection');n=min(8,replay.validate_arrays(values))
                    short_refs[arm][row['id']]=_reference_from_result(cpu_replay(history,row,_short(values,n),lease=lease))
                history.reset_stream()
            warmups=[]
            if phase!='smoke':
                for arm in ARMS:
                    if arm!='demand':histories[arm].reset_stream()
                    result,_=one(smoke_rows[0],arm,9,None if arm=='demand' else short_refs[arm][smoke_rows[0]['id']])
                    require(result['decode_steps']>0,'Warmup provided no decode')
                    warmups.append(dict(arm=arm,request_id=smoke_rows[0]['id'],decode_steps=result['decode_steps'],
                        request_ms=result['request_ms'],status='separate warmup; not formal timing'))
                for history in histories.values():history.reset_stream()
            selected={row['id'] for row in rows}
            if phase=='diagnose':
                diagnostic_ids=cfg.get('diagnostic_ids')
                require(isinstance(diagnostic_ids,list) and len(diagnostic_ids)==len(set(diagnostic_ids))==8
                        and set(diagnostic_ids).issubset(by_id)
                        and {by_id[rid]['category'] for rid in diagnostic_ids}==set(experiment.CATEGORIES),
                        'Fixed diagnostic panel must contain one request per category')
                selected=set(diagnostic_ids)
            active_rows=smoke_rows if phase=='smoke' else rows
            continuous=time.perf_counter();rounds=3 if phase=='timing' else 1
            planned=schedule(active_rows,rounds)
            if phase=='timing':require(planned==cfg.get('timing_schedule'),'Physical eight-category schedule differs')
            current_round=None
            for item in planned:
                rnd,position,arm=item['round'],item['stream_position'],item['arm'];row=by_id[item['request_id']]
                if current_round!=rnd:
                    for history in histories.values():history.reset_stream()
                    current_round=rnd
                check_lease(lease);guard();experiment.budget(1<<20)
                chosen=phase!='diagnose' or row['id'] in selected
                folder=root/f'round{rnd}'/arm/hashlib.sha256(row['id'].encode()).hexdigest()[:24]
                previous=_checked(folder,identity) if chosen else None
                reference=None if arm=='demand' else (short_refs[arm][row['id']] if phase=='smoke' else refs[arm][row['id']])
                if not chosen or previous is not None:
                    if arm!='demand':
                        values=replay.load_request(row,source/'collection')
                        if phase=='smoke':values=_short(values,min(8,replay.validate_arrays(values)))
                        restore_s+=_restore(histories[arm],row,values,reference,lease);del values
                    if previous is not None:
                        completed.append(dict(request_id=row['id'],arm=arm,round=rnd,
                            metadata_path=str(folder/'complete.json'),metadata_sha256=sha_file(folder/'complete.json')))
                    continue
                result,diagnostic=one(row,arm,9 if phase=='smoke' else 65,reference,
                    audit=phase=='smoke',diagnostic=phase=='diagnose')
                _save(folder,result,row,rnd,position,identity,profile_result=diagnostic)
                completed.append(dict(request_id=row['id'],arm=arm,round=rnd,
                    metadata_path=str(folder/'complete.json'),metadata_sha256=sha_file(folder/'complete.json')))
                del result,diagnostic
                print(json.dumps(dict(phase='wildchat_system',stage=phase,arm=arm,round=rnd,
                    request_id=row['id'],completed=len(completed))),flush=True)
            expected=(2 if phase=='smoke' else (8 if phase=='diagnose' else 80))*3*rounds
            require(len(completed)==expected,'Real system panel is incomplete')
            for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):stream.synchronize()
            close_persistent_slots(ctx);ctx=None
            memory=guard.stop();guard=None
            result=dict(passed=True,schema=SCHEMA,identity=identity,binding=binding,phase=phase,
                requests=completed,trials=len(completed),source_binding=source_binding,
                recovery_or_diagnostic_prefix_cpu_replay_seconds=restore_s,
                warmups=warmups,
                continuous_wall_seconds=time.perf_counter()-continuous,
                worker_wall_seconds=time.perf_counter()-started,memory=memory,
                resources_closed=True,actual_cuda=True,formal_timing=phase=='timing',
                diagnostic_probe_enabled=phase=='diagnose',new_true_trajectory_saved=False,written_at=now())
            require(experiment.config()['identity']==cfg['identity'],'Frozen system config changed')
            experiment.budget(128<<10);atomic_json(done,result)
            return result
    except BaseException as error:
        primary=error;raise
    finally:
        if ctx is not None:
            try:
                for stream in (ctx.model_stream,ctx.copy_stream,ctx.prediction_stream):stream.synchronize()
                if ctx.active:ctx.release()
                close_persistent_slots(ctx)
            except BaseException as error:
                if primary is not None:primary.add_note('Discard system worker after cleanup failure: '+repr(error))
                else:raise
        if guard is not None:guard.stop()
