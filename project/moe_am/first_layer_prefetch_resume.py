"""Resume the two missing requests; original43 science and all old sources stay sealed."""
from pathlib import Path
from contextlib import contextmanager
import argparse,json,random,shutil,time
from .common import atomic_json,read_json,sha_file,digest,now
from . import first_layer_prefetch as main
from .first_layer_prefetch import ROOT,EX,MODEL,PARENT,ARMS,budget,first_reference,save
from .first_layer_prefetch_control import config as parent_config,worker_scope


def config():
    parent=parent_config();prefix=read_json(ROOT/'resume_prefix.json')
    for p,h in prefix['files'].items():
        if sha_file(p)!=h:raise ValueError('Committed43-request prefix changed')
    cfg=dict(parent_identity=parent['identity'],source_sha256=sha_file(Path(__file__)),
        source=__file__,prefix_sha256=sha_file(ROOT/'resume_prefix.json'),
        changes=['Reuse43 completed trials','Fresh8decode warmup eacharm in new worker',
                 'Always persist continuation memory samples even if cleanup raises'],
        same_prediction_math=True,same256slots=True)
    cfg['identity']=digest(cfg);p=ROOT/'resume_config.json'
    if p.exists():
        if read_json(p)!=cfg:raise ValueError('Continuation identity changed')
    else:
        atomic_json(p,cfg);a=EX/'resume_source'/cfg['identity'];a.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(__file__,a/Path(__file__).name)
    return cfg


def measure_resume(lease):
    import torch
    from .cache_ablation_gpu import _apply_precision, load_reference
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .cache_transfer_probe import enforce_device_limit
    from .rolling_shared_observation import gpu_snapshot
    from .layer_ahead_13g import execution
    from .cpu_shared_completion import installed as shared
    from .cpu_background_model import build
    from .cache_ablation_live import run_request
    from .cpu_executor_system import native_counter_capture
    from .first_layer_prefetch_core import FirstLayerHistory
    from .first_layer_prefetch_runtime import FirstInputs, installed as first_installed
    from .first_layer_prefetch_live import run as extended_run
    from .cpu_incremental_live_audit import installed as evaluator_audit
    from .five_core_evaluation import load_request_record
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    _apply_precision(torch)
    samples = DeviceSamples(lambda: gpu_snapshot(lease), maximum=500000)
    guard = SampledMemoryGuard(samples, enforce_device_limit, lease, fault_path=ROOT/'resume_memory_fault.json').start()
    ctx = None
    try:
        with execution('l1', torch), shared():
            ctx, layout, plan, cap, move, records, prepared, setup = build(dict(model_path=str(MODEL), mode='background', lease_path=lease), guard)
        ctx.first_history = FirstLayerHistory(ctx.cpu_history);ctx.first_inputs = FirstInputs(ctx.background_pool)
        setup.update(first_index_bytes=ctx.first_history.storage_bytes(), first_pinned_bytes=ctx.first_inputs.storage.untyped_storage().nbytes())
        atomic_json(ROOT/'resume_setup.json', setup)
        items = read_json(PARENT/'inputs.json')['requests']
        references = {r['id']: load_reference(r) for r in items}
        first_refs = {r['id']:first_reference(r['id']) for r in items}

        def one(item, arm, maximum=65, audit=False):
            rid = item['id'];record, metadata = ctx.prepared[rid];record = load_request_record(record)
            with native_counter_capture(), execution('demand' if arm=='lru' else 'l1', torch), shared():
                if arm == 'local_1_26':
                    with first_installed(ctx), evaluator_audit(record, enabled=audit):
                        ref = {**references[rid], **first_refs[rid]}
                        ctx.first_audit_record = record if audit else None
                        try:
                            result = extended_run(ctx, layout, plan, cap, move, guard, record, metadata, mode='background', maximum=maximum, reference=ref, audit=audit)
                        finally:ctx.first_audit_record = None
                        if len(result['prediction_events']) != result['decode_steps']*26:raise ValueError('Missing extended prediction')
                    for row in result['prediction_events']:
                        ref = first_refs[rid] if row['layer']==1 else references[rid]
                        wanted = ref[row['step'], row['layer']]
                        if row['candidate'] != wanted['candidate'] or row['fallback_reason'] != wanted['fallback_reason'] or set(row['ids']) != set(wanted['predicted_experts']):
                            raise ValueError('Async prediction differs from its frozen same-device reference')
                else:
                    result = run_request(ctx, layout, plan, cap, move, guard, record, metadata,
                        arm='lru_demand' if arm=='lru' else 'lru_prefetch', maximum=maximum,
                        reference=None if arm=='lru' else references[rid], audit=audit)
            result.update(id=rid, method=arm)
            return result

        for item in items[:2]:
            for arm in ARMS:
                path = ROOT/'smoke'/(item['id'].split(':')[-1]+'_'+arm+'.json.gz')
                if not path.exists():save(path, one(item, arm, maximum=9, audit=True))
                print(json.dumps(dict(stage='smoke', id=item['id'], method=arm, passed=True)), flush=True)
        for arm in ARMS:
            path = ROOT/'resume_warmup'/(arm+'.json.gz')
            if not path.exists():save(path, one(items[0], arm, maximum=9))
        order = list(ARMS);random.Random(17).shuffle(order)
        trials = [(n, item, arm) for n in range(3) for i, item in enumerate(items) for arm in order[(i+n)%3:]+order[:(i+n)%3]]
        for index, (n, item, arm) in enumerate(trials):
            path = ROOT/'timing'/f'{n}_{item["id"].split(":")[-1]}_{arm}.json.gz'
            if path.exists():continue
            budget(3<<20);guard();torch.cuda.reset_peak_memory_stats()
            result = one(item, arm);result.update(round=n, index=index, resumed_after_business_preemption=True)
            save(path, result)
            atomic_json(ROOT/'progress.json', dict(stage='timing', complete=index+1, total=45, at=now()))
            print(json.dumps(dict(stage='timing', complete=index+1, total=45, method=arm, request_ms=result['request_ms'])), flush=True)
        return dict(passed=True, smokes_reused=6, formal=45, reused_formal=43, fresh_formal=2)
    finally:
        try:
            if ctx is not None:close_persistent_slots(ctx)
        finally:
            guard.stop();atomic_json(ROOT/'memory_resume.json', dict(sampled_peak=guard.max_device_used_bytes, samples=samples.samples,
                scope='Fresh continuation worker/warmups/last2 formal requests only; first43 full NVML series unavailable'))


@contextmanager
def launcher_scope():
    from . import gamma_async_guard as guard
    before=guard.run_gpu_container
    def run(monitor,argv,**kwargs):
        return before(monitor,['moe_am.first_layer_prefetch_resume' if x=='moe_am.first_layer_prefetch' else x for x in argv],**kwargs)
    guard.run_gpu_container=run
    try:yield
    finally:guard.run_gpu_container=before


def run():
    cfg=config()
    with launcher_scope():
        for phase in ('prepare','measure','report'):main.launch(phase)
    atomic_json(ROOT/'complete.json',dict(passed=True,identity=main.freeze()['identity'],
        operational_identity=parent_config()['identity'],resume_identity=cfg['identity'],
        resources=budget(),automatic_resume=False,at=now()))
    atomic_json(ROOT/'status.json',dict(phase='complete',automatic_resume=False,at=now()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','measure','status'));p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:
        config();previous=main.measure;main.measure=measure_resume
        try:
            with worker_scope():main.worker(a.command,a.lease_path)
        finally:main.measure=previous
    elif a.command=='run':run()
    elif a.command=='status':print(read_json(ROOT/'status.json'))
    else:
        config()
        with launcher_scope():main.launch(a.command)
