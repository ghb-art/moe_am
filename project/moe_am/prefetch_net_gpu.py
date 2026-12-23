"""One small real-model pilot; old experiment entry points are never launched."""
from contextlib import ExitStack, nullcontext
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_prefetch_net_small_v1')
BANK=Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1/bank_1024')
VARIANTS=('demand','original','optimized','selective')
DIAGNOSTICS=('shadow','oracle')


def cgroup_memory():
    """Actual charged cgroup counters, outside measured request boundaries."""
    result={}
    for name in ('memory.current','memory.peak','memory.max','memory.events'):
        p=Path('/sys/fs/cgroup')/name
        try: result[name]=p.read_text().strip()
        except OSError as error: result[name]={'unmeasured':str(error)}
    return result


def cpu_references(rid, variant, active, record):
    from .prefetch_net_eval import load_reference
    rows=load_reference(ROOT,rid).values()
    result={}
    for row in rows:
        key=int(row['decode_step']),int(row['target_layer'])
        # The evaluator alone has the oracle; ordinary predictors never see it.
        if variant=='oracle':
            ids=record['expert_ids'][key[0],key[1]-1].tolist()
            value=dict(candidate=None,fallback_reason='diagnostic_oracle',predicted_ids=ids,
                       predicted_state_sha256=None)
        elif variant=='selective' and key[1] not in active:
            value=dict(candidate=None,fallback_reason='policy_disabled',predicted_ids=[],
                       predicted_state_sha256=None)
        else:
            value=dict(candidate=row['candidate'],fallback_reason=row['fallback_reason'],
                predicted_ids=row['predicted_ids'],predicted_state_sha256=row['state_sha256'])
        result[key]=value
    return result


def plan(selection, stage):
    ordered=[rid for panel in ('wildchat','gsm8k') for rid in selection['orders'][panel]]
    if stage=='smoke':
        chosen=[selection['orders'][p][0] for p in ('wildchat','gsm8k')]
        return [(rid,v) for rid in chosen for v in (*VARIANTS,*DIAGNOSTICS)]
    base=list(VARIANTS);random.Random(1703).shuffle(base)
    primary=[(rid,v) for i,rid in enumerate(ordered)
        for v in base[i%4:]+base[:i%4]]
    extra=[(selection['orders'][panel][0],v) for panel in ('wildchat','gsm8k') for v in DIAGNOSTICS]
    return primary+extra


def _save(directory,result,job):
    directory.mkdir(parents=True,exist_ok=True)
    details={k:result.pop(k) for k in ('transfers','demand_events','gate_events','prediction_events')}
    path=directory/'events.json.gz';temp=directory/'.events.partial'
    with gzip.open(temp,'wt',compresslevel=6) as stream:
        json.dump(details,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    temp.replace(path);atomic_json(directory/'trial.json',result)
    value=dict(passed=True,identity=job['identity'],variant=result['variant'],request_id=result['request_id'],
        trial_sha256=sha_file(directory/'trial.json'),events_sha256=sha_file(path))
    atomic_json(directory/'complete.json',value);return value


def run(job,guard):
    import torch
    from .prefetch_net_data import load_record
    from .prefetch_net_live import run_request
    from .prefetch_net_cache import installed as cache_scope
    from .prefetch_net_match import installed as match_scope
    from .prefetch_net_policy import TARGETS,delivery_scope,predictor_scope
    from .fine_sim_lru_replay import load_fixed_bank
    from .fifo_capacity_core import FifoHistory
    from . import fifo_capacity_core as core
    from .fifo_capacity_gpu import input_scope
    from .cpu_background_model import build
    from .layer_lru_13g import execution
    from .layer_lru_13g_cache import layout_metadata
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .fifo_capacity_live import transfer_wait_scope
    from .five_core_live import _rss
    from .cpu_native_core import numpy_blas_provider
    from .history_bitwidth_native import load
    stage=job['stage'];selection=read_json(ROOT/'inputs/selection.json')
    active=frozenset(read_json(ROOT/'inputs/layer_policy.json')['active_layers'])
    records={r['id']:r for r in selection['records']}
    metadata={rid:read_json(r['metadata_path']) for rid,r in records.items()}
    # Same software/numerical switches as frozen native capture.
    from .noextra_precision import settings
    saved=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')['settings']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=saved['bf16_reduced_precision_reduction']
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=saved['fp16_reduced_precision_reduction']
    if settings()!=saved:raise RuntimeError('Frozen precision differs')
    arrays,coordinates,_sha=load_fixed_bank(BANK)
    box=[]
    def factory(_records,gate,**kwargs):
        h=FifoHistory(arrays,coordinates,gate,load(),numpy_blas_provider(),capacity=64,
                      mode='fifo',guard=lambda:None)
        box.append(h);return h
    ctx=None;error=None;started=time.perf_counter();completed=[]
    base=ROOT/'gpu'/stage;base.mkdir(parents=True,exist_ok=True)
    try:
        with execution('layer_prefetch',torch),input_scope(records,metadata,factory):
            ctx,layout,mem_plan,cap,move,_,_,setup=build({**job,'mode':'background'},guard)
        history=box[0]
        setup.update(selection_sha256=sha_file(ROOT/'inputs/selection.json'),
            layer_policy_sha256=sha_file(ROOT/'inputs/layer_policy.json'),
            physical_layer_cache=layout_metadata(ctx,'layer'),fine_history_policy='each_request_empty',
            common_prediction_resources_retained_in_demand=True,
            GPU_sample_target_bytes=13_000_000_000,cgroup_before=cgroup_memory())
        atomic_json(base/'setup.json',setup)
        trials=plan(selection,stage)
        # Model weights/slot arena remain resident; one fine state at a time.
        def one(rid,variant,maximum,audit):
            record=load_record(records[rid]);record.update(prompt=records[rid]['prompt'])
            reference=None if variant=='demand' else cpu_references(rid,variant,active,record)
            enabled=tuple(active) if variant=='selective' else TARGETS
            original_math=variant in ('original','shadow')
            oracle={(rid,t,l):record['expert_ids'][t,l-1].tolist()
                    for t in range(record['n_decode']) for l in TARGETS} if variant=='oracle' else None
            before_setup=time.perf_counter()
            with ExitStack() as stack:
                stack.enter_context(execution('layer_demand' if variant=='demand' else 'layer_prefetch',torch))
                stack.enter_context(cache_scope('low_priority' if variant in ('optimized','selective') else 'original'))
                if not original_math:stack.enter_context(match_scope())
                stack.enter_context(predictor_scope(enabled,oracle=oracle))
                if variant!='demand':
                    if history._request is not None and not history._request.closed:
                        raise RuntimeError('Previous predictor did not retire')
                    history._request=None
                    history.state=core._new_state(history.arrays,history.coordinates,64,'fifo',{})
                    history._ready=rid;request=history.for_request(records[rid])
                else:request=None
                preparation=time.perf_counter()-before_setup
                charged_before=cgroup_memory()
                stack.enter_context(delivery_scope(ctx,enabled=enabled,shadow=variant=='shadow'))
                stack.enter_context(transfer_wait_scope())
                torch.cuda.reset_peak_memory_stats()
                value=run_request(ctx,layout,mem_plan,cap,move,guard,record,metadata[rid],
                    arm='demand' if variant=='demand' else 'fifo',maximum=maximum,
                    reference=reference,prepared_request=request,audit=audit)
                value.update(variant=variant,panel=records[rid]['panel'],category=records[rid]['category'],
                    round=0,prepare_empty_fine_s=preparation,active_prediction_layers=list(sorted(enabled)),
                    fine_history_initial_records=0,cpu_memory=_rss(),cgroup_before=charged_before,
                    cgroup_after=cgroup_memory(),cache_layout=layout_metadata(ctx,'layer'),
                    sampled_device_peak_bytes=guard.max_device_used_bytes,
                    diagnostic=variant in DIAGNOSTICS,
                    scope='Small single-round pilot; no throughput generalization; all snapshots/maintenance/drain included')
            return value
        warm=[]
        if stage=='pilot':
            rid=selection['orders']['wildchat'][0]
            for variant in VARIANTS:
                result=one(rid,variant,9,False)
                warm.append(dict(variant=variant,decode_steps=result['decode_steps']))
        for rid,variant in trials:
            check_lease(job['lease_path']);guard()
            directory=base/variant/hashlib.sha256(rid.encode()).hexdigest()[:24]
            marker=directory/'complete.json'
            if marker.exists():
                proof=read_json(marker)
                if (not proof['passed'] or proof['identity']!=job['identity']
                        or sha_file(directory/'trial.json')!=proof['trial_sha256']
                        or sha_file(directory/'events.json.gz')!=proof['events_sha256']):
                    raise RuntimeError('Completed small trial changed')
            else:
                result=one(rid,variant,9 if stage=='smoke' else 65,stage=='smoke')
                proof=_save(directory,result,job)
            completed.append(proof)
            print(json.dumps(dict(stage=stage,completed=len(completed),total=len(trials),variant=variant,request_id=rid)),flush=True)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        value=dict(passed=True,stage=stage,trials=len(completed),trial_receipts=completed,warmup=warm,
            primary_trials=64 if stage=='pilot' else 0,diagnostic_trials=4 if stage=='pilot' else 12,
            resources_closed=True,at=now(),wall_s=time.perf_counter()-started,
            selection_sha256=sha_file(ROOT/'inputs/selection.json'))
        atomic_json(base/'complete.json',value);return value
    except BaseException as exc:error=exc;raise
    finally:
        if ctx is not None and not ctx.expert_slot_engine.closed:
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as extra:
                if error is None:raise
                error.add_note('Small-pilot model cleanup: '+repr(extra))
