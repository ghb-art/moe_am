"""One guarded method/round of the 13 GB CPU-prefetch comparison."""
import gzip
import json
from pathlib import Path
import time

from .common import atomic_json, check_lease, now, sha_file
from .cpu_prefetch_accuracy import ROOT, space


def cpu_reference(rid):
    from .gamma_async_accuracy import request_key
    folder=ROOT/'accuracy/requests'/request_key(rid)
    receipt=json.loads((folder/'complete.json').read_text());path=folder/'events.jsonl.gz'
    if receipt.get('passed') is not True or sha_file(path)!=receipt['events_sha256']:
        raise ValueError('CPU serial reference changed')
    with gzip.open(path,'rt') as stream:
        return {(r['decode_step'],r['target_layer']):{
            'predicted_experts':r['cpu_ids'],'candidate':r['cpu_candidate'],
            'fallback_reason':r['cpu_fallback'],'predicted_state_sha256':r['cpu_state_sha256']}
            for r in map(json.loads,stream)}


def run(job):
    import torch
    from .cache_transfer_probe import enforce_device_limit
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_live import _rss
    from .five_core_evaluation import load_request_record
    from .gamma_async_experiment import _full_reference
    from .gamma_async_report import REQUEST_IDS
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .rolling_shared_observation import gpu_snapshot
    from .cpu_prefetch_live import run as trial
    from .cpu_prefetch_model import build

    mode,stage=job['mode'],job['stage']
    if mode not in ('demand','gpu','cpu') or stage not in ('smoke','timing') or not job.get('lease_path'):
        raise ValueError('Expected a guarded CPU-prefetch job')
    serial=json.loads((ROOT/'accuracy/summary.json').read_text())
    replay=json.loads((ROOT/'async_replay/complete.json').read_text())
    if not serial.get('passed') or not replay.get('passed') or replay.get('events')!=80000:
        raise ValueError('CPU serial and FIFO accuracy are required')
    check_lease(job['lease_path']);space(32<<20)
    ds=DeviceSamples(lambda:gpu_snapshot(job['lease_path']),maximum=500000)
    guard=SampledMemoryGuard(ds,enforce_device_limit,job['lease_path'],
                             fault_path=ROOT/'memory_fault.json').start()
    ctx=None;primary=None
    try:
        ctx,layout,plan,cap,move,records,prepared,setup=build(job,guard)
        base=ROOT/stage/mode/str(job['round']);base.mkdir(parents=True,exist_ok=True)
        atomic_json(base/'setup.json',setup)
        ids=REQUEST_IDS[:2] if stage=='smoke' else REQUEST_IDS
        start=time.perf_counter_ns();warmup_ms=None
        if stage=='timing':
            record,meta=prepared[ids[0]];record=load_request_record(record);t=time.perf_counter_ns()
            trial(ctx,layout,plan,cap,move,guard,record,meta,mode=mode,maximum=9)
            warmup_ms=(time.perf_counter_ns()-t)/1e6
        for rid in ids:
            check_lease(job['lease_path']);guard();space(8<<20)
            record,meta=prepared[rid];record=load_request_record(record)
            out=base/rid.replace(':','_');marker=out/'complete.json'
            if marker.exists():
                saved=json.loads(marker.read_text())
                if saved.get('identity')!=job['identity'] or sha_file(out/'trial.json')!=saved['trial_sha256']:
                    raise ValueError('Prior trial identity differs')
                continue
            ref=None
            if mode=='cpu':ref=cpu_reference(rid)
            elif mode=='gpu':ref=_full_reference(Path('/opt/moe/data/results/deepseek_gamma_async_system_v1'),rid)['gpu']
            before=len(ds.samples);guard._sample();torch.cuda.reset_peak_memory_stats()
            result=trial(ctx,layout,plan,cap,move,guard,record,meta,mode=mode,
                         maximum=9 if stage=='smoke' else 65,reference=ref,audit=stage=='smoke')
            guard._sample();samples=ds.samples[before:]
            if not samples or max(x['used_bytes'] for x in samples)+(1<<20)>13_000_000_000:
                raise RuntimeError('GPU memory sample reached the 13 GB target')
            result['sampled_gpu_peak_bytes']=max(x['used_bytes'] for x in samples)
            rss=_rss();result['cpu_rss_bytes']=rss.get('VmRSS_bytes');result['cpu_pss_bytes']=rss.get('Pss_bytes')
            if mode!='demand':
                for event in result['prediction_events']:
                    expected=ref[event['step'],event['layer']]
                    if (set(event['ids'])!=set(expected['predicted_experts']) or
                        event['candidate']!=expected['candidate'] or event['fallback_reason']!=expected['fallback_reason']):
                        raise ValueError('Live prediction differs from same-device replay')
            if stage=='smoke' and result['decode_steps']!=8:raise ValueError('Smoke needs eight real decode steps')
            out.mkdir(parents=True,exist_ok=True)
            detail={k:result.pop(k) for k in ('transfers','demand_events','gate_events','prediction_events')}
            tmp=out/'events.json.gz.partial'
            with gzip.open(tmp,'wt') as stream:json.dump(detail,stream,separators=(',',':'))
            tmp.replace(out/'events.json.gz');atomic_json(out/'trial.json',result)
            atomic_json(marker,{'passed':True,'identity':job['identity'],'id':rid,
                'trial_sha256':sha_file(out/'trial.json'),'events_sha256':sha_file(out/'events.json.gz'),'at':now()})
            print(json.dumps({'stage':stage,'mode':mode,'round':job['round'],'id':rid}),flush=True)
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        result={'passed':True,'identity':job['identity'],'stage':stage,'mode':mode,'round':job['round'],
                'requests':len(ids),'warmup_ms':warmup_ms,'continuous_wall_ms':(time.perf_counter_ns()-start)/1e6,
                'resources_closed':True,'at':now()}
        atomic_json(base/'complete.json',result)
        atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
                                           'stage':stage,'resources_closed':True,'at':now()})
        return result
    except BaseException as error:
        primary=error;raise
    finally:
        if ctx is not None and not getattr(ctx.expert_slot_engine,'closed',False):
            try:torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as error:
                if primary is not None:primary.add_note('GPU cleanup failed; worker exits: '+repr(error))
                else:raise
        guard.stop()
