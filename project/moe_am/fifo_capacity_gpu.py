"""Small real inference worker; launching and platform guards belong to caller."""
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, read_json, sha_file
from .fifo_capacity_live import ARMS, run_request, trial_plan, transfer_wait_scope

ROOT = Path('/opt/moe/data/results/deepseek_fifo_capacity_v1')
OLD = Path('/opt/moe/data/results/deepseek_wildchat_fine_sim_lru_v1')
BANK = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/bank_1024')


def load_inputs():
    """Metadata only. Actual saved activations remain owned by the evaluator."""
    config = read_json(OLD/'benchmark/config.json')
    chosen = list(config['selected_requests'])
    if len(chosen)!=5 or len(set(chosen))!=5:
        raise ValueError('The original fixed five-request timing list changed')
    items = {str(x['id']):x for x in read_json(OLD/'collection/test/trace_manifest.json')['traces']}
    with (OLD/'inputs/test.jsonl').open(encoding='utf-8') as stream:
        prompts = {str(x['id']):x for x in (json.loads(line) for line in stream if line.strip())}
    records, metadata = {}, {}
    for rid in chosen:
        item=items[rid]
        if sha_file(item['metadata_path'])!=item['metadata_sha256']:
            raise ValueError('Native input/generation metadata changed')
        meta=read_json(item['metadata_path'])
        records[rid]={'id':rid,'prompt':prompts[rid]['prompt'],
            'document_group':item['document_group'],'category':item['category'],
            'n_decode':item['n_decode']}
        metadata[rid]=meta
    return chosen, items, records, metadata


def read_reference(arm, capacity, rid):
    if arm=='demand': return None
    folder=(OLD/'evaluation/seed17/coarse_only' if arm=='coarse'
            else ROOT/f'test/seed17/fifo_{capacity}')
    request=folder/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]
    receipt=read_json(request/'request.json')
    path=request/'events.jsonl.gz'
    if not receipt.get('passed') or sha_file(path)!=receipt['outputs']['events.jsonl.gz']:
        raise ValueError('Selected same-capacity CPU reference is not sealed')
    rows={}
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            value=json.loads(line);key=int(value['decode_step']),int(value['target_layer'])
            if key in rows or value['request_id']!=rid:
                raise ValueError('Invalid reference prediction coordinates')
            rows[key]=value
    if set(rows)!={(step,layer) for step in range(receipt['n_decode']) for layer in range(2,27)}:
        raise ValueError('The complete reference prediction panel is missing')
    return rows


@contextmanager
def input_scope(records, metadata, history_factory):
    """Replace old GSM50 assembly inputs within this worker only, then restore."""
    from . import cpu_background_inputs, cpu_prefetch_core
    from .history_capture_v2 import runtime_precision
    from .noextra_precision import settings
    previous=(cpu_background_inputs.load_inputs,cpu_prefetch_core.CpuHistory)
    def inputs(_job):
        prepared={rid:(record,metadata[rid]) for rid,record in records.items()}
        return list(records.values()),prepared,{'dataset':'fixed WildChat test five'}, \
            {'precision':runtime_precision(),'settings':settings()}, \
            {'old_benchmark_config_sha256':sha_file(OLD/'benchmark/config.json'),
             'not_old_GSM50_history':True}
    cpu_background_inputs.load_inputs=inputs
    cpu_prefetch_core.CpuHistory=history_factory
    try:yield
    finally:cpu_background_inputs.load_inputs,cpu_prefetch_core.CpuHistory=previous


def _write_trial(base, result, job):
    base.mkdir(parents=True,exist_ok=True)
    detail={name:result.pop(name) for name in ('transfers','demand_events','gate_events','prediction_events')}
    path=base/'events.json.gz';temp=base/'.events.json.gz.partial'
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=6) as stream:
        json.dump(detail,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    temp.replace(path)
    atomic_json(base/'trial.json',result)
    receipt={'passed':True,'identity':job['identity'],'capacity':job['capacity'],
        'request_id':result['request_id'],'arm':result['arm'],'at':now(),
        'trial_sha256':sha_file(base/'trial.json'),'events_sha256':sha_file(path)}
    atomic_json(base/'complete.json',receipt)
    return receipt


def run(job, guard):
    """One model load, fixed256 layer slots, three arms, no launch side effect."""
    import torch
    from .fifo_capacity_core import FifoHistory, audit as audit_online_keys
    from .fine_sim_lru_replay import load_fixed_bank, TraceRowResolver
    from .fine_lossless_store import decode_trace, replay_extension
    from .fifo_capacity_replay import load_prefix
    from .cpu_background_model import build
    from .layer_lru_13g import execution
    from .layer_lru_13g_cache import layout_metadata
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .five_core_live import _rss
    stage=job['stage'];capacity=int(job['capacity'])
    selection=read_json(ROOT/'selection.json')
    if (stage not in ('smoke','request') or capacity not in (64,256)
            or selection.get('chosen_capacity')!=capacity
            or selection.get('test_labels_used_for_choice') is not False
            or torch.get_num_threads()!=1):
        raise ValueError('Validation-selected capacity and the fixed one-thread runtime are required')
    started=time.perf_counter();check_lease(job['lease_path']);guard()
    # Same explicit CUDA arithmetic switches as the native WildChat capture.
    # Reduction switches come from the retained fixed-image baseline receipt.
    from .noextra_precision import settings
    saved_precision=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')['settings']
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=saved_precision['bf16_reduced_precision_reduction']
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=saved_precision['fp16_reduced_precision_reduction']
    if settings()!=saved_precision:
        raise ValueError('The retained fixed-image reduction settings differ')
    chosen,items,records,metadata=load_inputs()
    ids=chosen[:2] if stage=='smoke' else chosen
    arrays,coordinates,coarse_sha=load_fixed_bank(BANK)
    stage_root=ROOT/'gpu'/stage
    stage_root.mkdir(parents=True,exist_ok=True)
    key_audit_path=ROOT/'gpu/smoke/online_key_audit.json'
    if stage=='smoke':
        # Diagnostic CPU replay occurs before creating a model/CUDA context.
        # It never substitutes saved future keys into the actual live core.
        from .coarse_replay import context as cpu_context
        with replay_extension():
            audit_context=cpu_context(job['model_path'])
            key_audit=audit_online_keys(audit_context,[items[rid] for rid in chosen],
                arrays=arrays,coordinates=coordinates,capacity=capacity,
                prefix_loader=lambda rid:load_prefix(capacity,rid,root=ROOT),
                max_decode=64,guard=guard,output=key_audit_path)
            del audit_context
    else:
        key_audit=read_json(key_audit_path)
    if (not key_audit.get('passed') or key_audit.get('capacity')!=capacity
            or key_audit.get('predictions_equivalent_to_saved_key_replay') is not True):
        raise ValueError('Causal live-key replay differs from the saved-key reference; see online_key_audit.json before any model build')
    histories={};context_object=[]
    def factory(_ignored_records,gate,**_kwargs):
        from .history_bitwidth_native import load
        from .cpu_native_core import numpy_blas_provider
        module,provider=load(),numpy_blas_provider()
        context_object.append((gate,module,provider))
        for arm in ('coarse','fifo'):
            histories[arm]=FifoHistory(arrays,coordinates,gate,module,provider,
                # The retained actor already checks its cached live lease
                # before every packet and after D2H waits. Avoid repeating
                # NVML/JSON sampling for every reveal/project inside that
                # protected packet; the host guard and memory watcher remain.
                capacity=capacity,mode=arm,bindings=None,guard=lambda:None)
        return histories['coarse']
    ctx=None;primary=None
    try:
        # Existing scopes select optimized input copies/native expert execution
        # and exact layer-LRU classes. The inner scope overrides only old inputs
        # and history, without mutating the frozen files or old campaign output.
        with execution('layer_prefetch',torch),input_scope(records,metadata,factory):
            ctx,layout,plan,cap,move,_old_records,_prepared,setup=build({**job,'mode':'background'},guard)
        setup.update(capacity=capacity,coarse_tensor_sha256=coarse_sha,
            selection_sha256=sha_file(ROOT/'selection.json'),fixed_request_ids=chosen,
            common_resources_retained_in_demand=True,
            physical_layer_cache=layout_metadata(ctx,'layer'),
            live_unused_m26='Explicit unused zero padding; never a real observed output or prediction key/value.',
            prediction_GPU_compute=False)
        setup['online_key_audit_sha256']=sha_file(key_audit_path)
        setup['online_keys_bitwise_equal_saved_fullbatch']=key_audit['online_keys_bitwise_equal_saved_fullbatch']
        stage_root.mkdir(parents=True,exist_ok=True);atomic_json(stage_root/'setup.json',setup)
        setup_seconds=time.perf_counter()-started
        evaluator={}
        for rid in ids:
            value=decode_trace(items[rid]);value.update(records[rid]);evaluator[rid]=value
        refs={(arm,rid):read_reference(arm,capacity,rid) for arm in ('coarse','fifo') for rid in ids}
        def prepare(arm,rid):
            if arm=='demand':return None,0.
            history=histories[arm];ctx.cpu_history=history
            before=time.perf_counter()
            if arm=='fifo':
                snapshot=load_prefix(capacity,rid,root=ROOT)['fine_state']
                with replay_extension():history.prepare_request(records[rid],snapshot,loader=TraceRowResolver())
            else:history.prepare_request(records[rid],None)
            return history.for_request(records[rid]),time.perf_counter()-before
        warmup=[]
        if stage=='request':
            for arm in ARMS:
                with execution('layer_demand' if arm=='demand' else 'layer_prefetch',torch),transfer_wait_scope():
                    request,prefix_s=prepare(arm,ids[0]);began=time.perf_counter()
                    warmed=run_request(ctx,layout,plan,cap,move,guard,evaluator[ids[0]],metadata[ids[0]],
                        arm=arm,maximum=9,reference=refs.get((arm,ids[0])),prepared_request=request,audit=False)
                    if warmed['decode_steps']!=8:
                        raise ValueError('The fixed warmup request did not provide eight real decode steps')
                    warmup.append({'arm':arm,'decode_steps':warmed['decode_steps'],'prefix_restore_s':prefix_s,
                                   'wall_s':time.perf_counter()-began})
        trials=trial_plan(ids,rounds=1 if stage=='smoke' else 3)
        completed=[];continuous=time.perf_counter()
        for rnd,rid,arm in trials:
            check_lease(job['lease_path']);guard()
            directory=stage_root/f'round{rnd}'/arm/hashlib.sha256(rid.encode()).hexdigest()[:24]
            marker=directory/'complete.json'
            if marker.exists():
                prior=read_json(marker)
                if (not prior.get('passed') or prior['identity']!=job['identity']
                        or prior['capacity']!=capacity or sha_file(directory/'trial.json')!=prior['trial_sha256']
                        or sha_file(directory/'events.json.gz')!=prior['events_sha256']):
                    raise ValueError('A completed real request changed')
                completed.append(prior);continue
            with execution('layer_demand' if arm=='demand' else 'layer_prefetch',torch),transfer_wait_scope():
                request,prefix_s=prepare(arm,rid)
                torch.cuda.reset_peak_memory_stats()
                result=run_request(ctx,layout,plan,cap,move,guard,evaluator[rid],metadata[rid],arm=arm,
                    maximum=9 if stage=='smoke' else 65,reference=refs.get((arm,rid)),
                    prepared_request=request,audit=stage=='smoke')
            result.update(round=rnd,capacity=capacity,prefix_restore_s=prefix_s,
                cache_layout=layout_metadata(ctx,'layer'),cpu_memory=_rss(),
                sampled_device_peak_since_worker_start_bytes=guard.max_device_used_bytes,
                finite_rate_sample_target_not_instantaneous_hard_limit=True,
                correctness_coverage=('Real branch/residual and predicted-state bitwise smoke; native Gate/IDs/generation/stop' if stage=='smoke'
                    else 'All CPU candidate/ID/fallback and native Gate/IDs/generation/stop; per-event state hashes not measured in formal hot path.'))
            if result['cache_layout']!=setup['physical_layer_cache']:
                raise RuntimeError('The common layer expert arena changed')
            guard();completed.append(_write_trial(directory,result,job))
            print(json.dumps({'phase':'fifo_gpu','stage':stage,'round':rnd,'arm':arm,'request_id':rid}),flush=True)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        result={'passed':True,'stage':stage,'identity':job['identity'],'capacity':capacity,'at':now(),
            'trials':len(completed),'trial_receipts':completed,'setup_s':setup_seconds,'warmups':warmup,
            'continuous_wall_s':time.perf_counter()-continuous,'worker_wall_s':time.perf_counter()-started,
            'resources_closed':True,'all_current_trace_values_evaluator_owned':True,
            'one_model_load':True,'one_long_lived_layer_arena':True,'GPU_sample_target_bytes':13_000_000_000}
        atomic_json(stage_root/'complete.json',result)
        return result
    except BaseException as error:
        primary=error;raise
    finally:
        if ctx is not None and not ctx.expert_slot_engine.closed:
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as cleanup:
                if primary is not None:primary.add_note('Persistent slot cleanup: '+repr(cleanup))
                else:raise
