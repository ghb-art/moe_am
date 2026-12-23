"""13GB worker: layer-local continuous256-slot arena, zero/one/two-layer CPU forecasts.

Derived from cpu_background_worker.py; mathematical and request paths retained.
"""
import gzip
import json
import time
from contextlib import nullcontext

from .common import atomic_json,check_lease,now,read_json,sha_file
from .layer_ahead_13g import ROOT, space, LIMIT, cache_policy
from .cache_transfer_probe import enforce_device_limit


def run(job):
    import torch
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_live import _rss
    from .five_core_evaluation import load_request_record
    from .gamma_async_report import REQUEST_IDS
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .rolling_shared_observation import gpu_snapshot
    from .cpu_prefetch_worker import cpu_reference
    from .cpu_background_model import build
    from .cpu_background_live import run as trial

    mode,stage=job['mode'],job['stage']
    if (mode not in ('demand','owner','background') or stage not in ('smoke','timing','profile')
            or (stage=='profile' and mode!='background')):
        raise ValueError('Invalid background comparison job')
    for path in (ROOT/'accuracy/summary.json',ROOT/'async_replay/complete.json'):
        if read_json(path).get('passed') is not True:raise ValueError('CPU correctness not complete')
    check_lease(job['lease_path']);space(32<<20)
    samples=DeviceSamples(lambda:gpu_snapshot(job['lease_path']),maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,job['lease_path'],fault_path=ROOT/'memory_fault.json').start()
    ctx=None;primary=None
    try:
        ctx,layout,plan,cap,move,records,prepared,setup=build(job,guard)
        from .layer_lru_13g_cache import layout_metadata
        cache_layout = layout_metadata(ctx, cache_policy(job['arm']))
        setup.update(memory_plan=vars(plan), allocator_cap=vars(cap),
                     sampled_target_bytes=LIMIT, cache_layout=cache_layout)
        base=ROOT/stage/mode/str(job['round']);base.mkdir(parents=True,exist_ok=True)
        atomic_json(base/'setup.json',setup)
        ids=REQUEST_IDS[:1] if stage=='profile' else REQUEST_IDS[:2] if stage=='smoke' else REQUEST_IDS
        started=time.perf_counter_ns();warmup_ms=None
        if stage in ('timing','profile'):
            record,meta=prepared[ids[0]];record=load_request_record(record);warm=time.perf_counter_ns()
            trial(ctx,layout,plan,cap,move,guard,record,meta,mode=mode,maximum=9)
            warmup_ms=(time.perf_counter_ns()-warm)/1e6
        for rid in ids:
            check_lease(job['lease_path']);guard();space(8<<20)
            record,meta=prepared[rid];record=load_request_record(record)
            out=base/rid.replace(':','_');marker=out/'complete.json'
            if marker.exists():
                old=read_json(marker)
                if old.get('identity')!=job['identity'] or sha_file(out/'trial.json')!=old['trial_sha256']:
                    raise ValueError('Existing trial identity differs')
                continue
            reference=None if mode=='demand' else cpu_reference(rid)
            before=len(samples.samples);guard._sample();torch.cuda.reset_peak_memory_stats()
            if stage=='profile':
                from .cpu_background_profile import profile
                instrumentation=profile(base/rid.replace(':','_'))
            else:instrumentation=nullcontext()
            with instrumentation:
                result=trial(ctx,layout,plan,cap,move,guard,record,meta,mode=mode,
                             maximum=65 if stage=='timing' else 9,reference=reference,audit=stage=='smoke')
            if stage=='profile':
                import threading
                if any(t['kind']=='prefetch' and t.get('submission_thread')==threading.get_ident()
                       for t in result['transfers']):
                    raise ValueError('The model thread submitted speculative H2D')
            result['cache_layout'] = layout_metadata(ctx, cache_policy(job['arm']))
            if result['cache_layout'] != cache_layout:
                raise RuntimeError('Request changed cache ownership or physical layout')
            guard._sample();observed=samples.samples[before:]
            if not observed or max(x['used_bytes'] for x in observed)+(1<<20)>LIMIT:
                raise RuntimeError('13 GB sampling target reached')
            result['sampled_gpu_peak_bytes']=max(x['used_bytes'] for x in observed)
            rss=_rss();result['cpu_rss_bytes']=rss.get('VmRSS_bytes');result['cpu_pss_bytes']=rss.get('Pss_bytes')
            for event in result['prediction_events']:
                expected=reference[event['step'],event['layer']]
                if (set(event['ids'])!=set(expected['predicted_experts']) or event['candidate']!=expected['candidate']
                        or event['fallback_reason']!=expected['fallback_reason']):
                    raise ValueError('Live prediction differs from the strict CPU reference')
            for event in result['prediction_events']:
                expected=reference[event['step'],event['layer']]
                for key in ('intermediate_candidate','intermediate_fallback_reason'):
                    if event.get(key)!=expected.get(key):
                        raise ValueError('Live intermediate forecast differs from sealed CPU reference')
            if stage=='smoke' and result['decode_steps']!=8:raise ValueError('Smoke did not reach eight decode')
            out.mkdir(parents=True,exist_ok=True)
            details={k:result.pop(k) for k in ('transfers','demand_events','gate_events','prediction_events')}
            temp=out/'events.json.gz.partial'
            with gzip.open(temp,'wt') as stream:json.dump(details,stream,separators=(',',':'))
            temp.replace(out/'events.json.gz');atomic_json(out/'trial.json',result)
            atomic_json(marker,{'passed':True,'identity':job['identity'],'id':rid,
                'trial_sha256':sha_file(out/'trial.json'),'events_sha256':sha_file(out/'events.json.gz'),'at':now()})
            print(json.dumps({'stage':stage,'mode':mode,'round':job['round'],'id':rid}),flush=True)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        result={'passed':True,'identity':job['identity'],'stage':stage,'mode':mode,'round':job['round'],
                'requests':len(ids),'warmup_ms':warmup_ms,'continuous_wall_including_warmup_ms':(time.perf_counter_ns()-started)/1e6,
                'resources_closed':True,'at':now()}
        atomic_json(base/'complete.json',result)
        return result
    except BaseException as error:primary=error;raise
    finally:
        if ctx is not None and not ctx.expert_slot_engine.closed:
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as error:
                if primary is not None:primary.add_note('Background cleanup: '+repr(error))
                else:raise
        guard.stop()
