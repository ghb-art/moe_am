"""Real 13 GB three-policy smoke/count/timing worker; guarded invocation only."""
import argparse
import gzip
import json
from pathlib import Path
import random
import time

from .common import atomic_json,check_lease,digest,now,read_json,sha_file
from .rolling_artifacts import commit,decode
from .rolling_budget import ROOT,budget


def verify_binding(job):
    """Check the exact worker/source and history identities before using GPU."""
    from .local_single_pipeline import MODEL
    config=read_json(ROOT/'evaluation'/'run_config.json');binding=config['binding']
    if digest(binding)!=config['identity'] or job['identity']!=digest(
            {'experiment':config['identity'],'stage':job['stage'],'dataset':job['dataset']}):
        raise ValueError('Frozen evaluation identity differs')
    if (binding['requests_sha256']!=sha_file(ROOT/'requests.jsonl')
            or binding['parity_sha256']!=sha_file(ROOT/'equivalence'/'complete.json')
            or binding['history_config_sha256']!=sha_file(ROOT/'history_run_config.json')
            or binding['model_verification_sha256']!=sha_file(MODEL/'.moe_am_verified.json')
            or binding['precision_settings_sha256']!=sha_file(
                Path('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json'))):
        raise ValueError('Evaluation input or proof changed')
    actor=read_json(ROOT/'actor_parity'/'release_complete.json')
    if (actor.get('passed') is not True or actor.get('events')!=80000
            or actor.get('report_sha256')!=sha_file(ROOT/'actor_parity'/'complete.json')):
        raise ValueError('Single-layer actor parity has not passed')
    for domain,wanted in binding['history_release_sha256'].items():
        if sha_file(ROOT/'history'/domain/'release_complete.json')!=wanted:
            raise ValueError('History release receipt changed')
    base=Path(__file__).parent
    for name,wanted in binding['sources'].items():
        if Path(name).name!=name or sha_file(base/name)!=wanted:
            raise ValueError('Scientific source changed: '+name)
    for name,wanted in binding['tests'].items():
        if not name.startswith('tests.test_') or sha_file(base.parent/(name.replace('.','/')+'.py'))!=wanted:
            raise ValueError('Acceptance test source changed: '+name)
    return config


def schedule(stage,rows,timing_ids,dataset,audit_ids=None):
    rows=sorted(rows,key=lambda r:r['id'])
    if stage=='smoke':return [(r,m,0) for r in rows[:8] for m in ('demand','fixed','rolling')]
    if stage=='audit':
        selected=[r for r in rows if r['id'] in set(audit_ids or [])]
        if len(selected)!=5:raise ValueError('Audit subset differs')
        return [(r,m,0) for r in selected for m in ('demand','fixed','rolling')]
    if stage=='count':return [(r,m,0) for r in rows for m in ('demand','fixed','rolling')]
    if stage!='timing':raise ValueError('Unknown evaluation stage')
    selected={r['id']:r for r in rows if r['id'] in set(timing_ids)}
    if len(selected)!=20:raise ValueError('Timing subset differs')
    base=['demand','fixed','rolling'];random.Random(f'17:methods:{dataset}').shuffle(base)
    out=[]
    for round_index in range(3):
        for i,rid in enumerate(sorted(selected)):
            shift=(round_index+i)%3
            out.extend((selected[rid],m,round_index) for m in base[shift:]+base[:shift])
    return out


def folder(stage,dataset,rid,mode,round_index):
    key=digest([dataset,rid,mode,round_index])[:24]
    return ROOT/'evaluation'/stage/dataset/key


def resume(path,identity,rid,mode):
    marker=Path(path)/'complete.json'
    if not marker.exists():return None
    data=read_json(marker)
    if data.get('passed') is not True or data.get('identity')!=identity or data.get('id')!=rid or data.get('mode')!=mode:
        raise ValueError('Existing request receipt differs')
    for name,wanted in data.get('outputs',{}).items():
        if Path(name).name!=name or sha_file(Path(path)/name)!=wanted:
            raise ValueError('Existing request output changed')
    return read_json(Path(path)/'summary.json')


def expected(path):
    path=Path(path);summary=read_json(path/'summary.json')
    with gzip.open(path/'events.bin.gz','rb') as stream:parts=decode(stream.read())
    raw=parts['native_ids'];steps=summary['decode_steps']
    if len(raw)!=steps*26*6:raise ValueError('Saved baseline native labels differ')
    native=[[list(raw[(t*26+l)*6:(t*26+l+1)*6]) for l in range(26)] for t in range(steps)]
    return {'generated_token_ids':summary['generated_token_ids'],'native_ids':native,
            'stop_reason':summary['stop_reason']}


def equal_trace(reference,current):
    import torch
    if set(reference)!=set(current):raise ValueError('Audit trace fields differ')
    for key in reference:
        a,b=reference[key],current[key]
        if a.dtype!=b.dtype or a.shape!=b.shape:
            raise ValueError('Audit trace dtype or shape differs: '+key)
        if a.dtype==torch.bfloat16:
            equal=torch.equal(a.reshape(-1).view(torch.int16),b.reshape(-1).view(torch.int16))
        elif a.dtype==torch.float32:
            equal=torch.equal(a.reshape(-1).view(torch.int32),b.reshape(-1).view(torch.int32))
        else:equal=torch.equal(a,b)
        if not equal:raise ValueError('Actual native trace differs: '+key)
    return True


def run(job):
    import torch
    from safetensors.torch import load_file
    from .cache_transfer_probe import enforce_device_limit
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .rolling_shared_observation import gpu_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .gamma_13g_experiment_v2 import REVISION
    from .local_cross_layer_request import _stop_reason
    from .five_core_live import _rss
    from .local_prefetch_13g_runtime_v2 import close_persistent_slots
    from .rolling_live_trial import run as trial
    from .rolling_model import build

    stage=job.get('stage');dataset=job.get('dataset')
    if (stage not in ('smoke','audit','count','timing') or dataset not in ('gsm8k','math','code')
            or job.get('revision')!=REVISION or not job.get('lease_path') or not job.get('identity')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()):
        raise ValueError('Invalid guarded rolling evaluation job')
    check_lease(job['lease_path']);budget(64<<20)
    verify_binding(job)
    sample=read_json(ROOT/'sampling_audit.json');input_audit=read_json(ROOT/'input_audit.json')
    if not input_audit.get('passed') or input_audit.get('input_sha256')!=sha_file(ROOT/'requests.jsonl'):
        raise ValueError('Selected inputs were not audited')
    all_rows=[json.loads(line) for line in (ROOT/'requests.jsonl').read_text().splitlines() if line]
    rows=[r for r in all_rows if r['dataset']==dataset and r['role']=='evaluation']
    if len(rows)!=1000:raise ValueError('Evaluation domain does not contain 1,000 questions')
    schedule_rows=schedule(stage,rows,sample['timing_request_ids'][dataset],dataset,
                           audit_ids=sample['audit_request_ids'][dataset])
    if stage!='smoke':
        smoke=read_json(ROOT/'evaluation'/'smoke'/dataset/'release_complete.json')
        if smoke.get('passed') is not True:raise ValueError('Real-model smoke is required')
    if stage in ('count','timing'):
        audit_stage=read_json(ROOT/'evaluation'/'audit'/dataset/'release_complete.json')
        if audit_stage.get('passed') is not True:raise ValueError('Full-vector audit subset is required')
    if stage=='timing':
        count=read_json(ROOT/'evaluation'/'count'/dataset/'release_complete.json')
        if count.get('passed') is not True:raise ValueError('Full count must precede timing')
    ds=DeviceSamples(lambda:gpu_snapshot(job['lease_path']),maximum=500000)
    guard=SampledMemoryGuard(ds,enforce_device_limit,job['lease_path'],process_snapshot=None,
        fault_path=ROOT/('evaluation_'+dataset+'_memory_fault.json')).start()
    ctx=None;primary=None
    try:
        ctx,layout,plan,cap,move,records,setup=build(job,guard)
        base=ROOT/'evaluation'/stage/dataset
        atomic_json(base/'setup.json',{'identity':job['identity'],'setup':setup,
                                       'sampled_target_not_hard_limit':True,'at':now()})
        completed=0;executed=0;resumed=0;continuous_started=time.perf_counter_ns()
        smoke_qualified=[];smoke_skipped=set()
        for row,mode,round_index in schedule_rows:
            if stage=='smoke' and len(smoke_qualified)>=2:break
            if stage=='smoke' and mode!='demand' and row['id'] in smoke_skipped:continue
            check_lease(job['lease_path']);guard();budget(8<<20)
            if completed%16==0:verify_binding(job)
            rid=row['id'];target=folder(stage,dataset,rid,mode,round_index)
            identity=digest([job['identity'],stage,dataset,rid,mode,round_index])
            saved=resume(target,identity,rid,mode)
            if saved is not None:
                completed+=1;resumed+=1
                if stage=='smoke' and mode=='demand' and saved['decode_steps']!=8:smoke_skipped.add(rid)
                if stage=='smoke' and mode=='rolling':smoke_qualified.append(rid)
                continue
            baseline_path=folder('count' if stage=='timing' else stage,dataset,rid,'demand',0)
            baseline=None
            if mode!='demand' or stage=='timing':
                baseline_identity=digest([job['count_identity'] if stage=='timing' else job['identity'],
                                          'count' if stage=='timing' else stage,dataset,rid,'demand',0])
                if resume(baseline_path,baseline_identity,rid,'demand') is None:
                    raise ValueError('This request has no committed native baseline')
                baseline=expected(baseline_path)
            before=len(ds.samples);guard._sample()
            if stage=='timing':
                prefix=baseline['generated_token_ids'][:9]
                warm={'generated_token_ids':prefix,'native_ids':baseline['native_ids'][:max(0,len(prefix)-1)],
                      'stop_reason':_stop_reason(prefix,ctx.model.generation_config.eos_token_id,9)}
                trial(ctx,layout,plan,cap,move,guard,row,mode=mode,maximum=9,expected=warm)
            torch.cuda.reset_peak_memory_stats()
            result=trial(ctx,layout,plan,cap,move,guard,row,mode=mode,
                         maximum=9 if stage=='smoke' else 65,expected=baseline,
                         audit=stage in ('smoke','audit'),
                         record_versions=stage=='audit' and mode in ('fixed','rolling'))
            result['round_index']=round_index
            guard._sample();samples=ds.samples[before:]
            if not samples or any(s['used_bytes']+ (1<<20)>13_000_000_000 for s in samples):
                raise RuntimeError('GPU memory sample reached the 13 GB target')
            rss=_rss()
            result['memory']={'sampled_gpu_peak_bytes':max(s['used_bytes'] for s in samples),
                'gpu_allocated_bytes':torch.cuda.memory_allocated(),
                'gpu_reserved_bytes':torch.cuda.memory_reserved(),'samples':len(samples),
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'cpu_rss_bytes':rss.get('VmRSS_bytes'),'cpu_pss_bytes':rss.get('Pss_bytes'),
                'gpu_sample_trace':[{'monotonic_ns':s['sample_monotonic_ns'],'used_bytes':s['used_bytes'],
                                     'source_observed_at':s['source_observed_at']}
                                    for s in samples],
                'sampled_compute_process_sum_peak_bytes':None,
                'process_gpu_memory_scope':'not independently measured; device-wide platform observation only',
                'sampled_target_not_hard_limit':True}
            if stage=='smoke' and result['decode_steps']!=8:
                if mode!='demand':raise RuntimeError('Smoke decode length differs from its native baseline')
                smoke_skipped.add(rid)
            if stage in ('smoke','audit') and mode!='demand':
                baseline_tensors=load_file(str(baseline_path/'audit_native.safetensors'),device='cpu')
                equal_trace(baseline_tensors,result['audit_tensors'])
                if stage=='audit':result['audit_tensors']=None  # Identical actual trajectory stored once.
            commit(target,identity,result);completed+=1;executed+=1
            if stage=='smoke' and mode=='rolling':smoke_qualified.append(rid)
            print(json.dumps({'stage':stage,'dataset':dataset,'id':rid,'mode':mode,
                              'round':round_index,'completed':completed,'total':len(schedule_rows)}),flush=True)
        if stage=='smoke' and len(smoke_qualified)!=2:
            raise RuntimeError('Fewer than two of the first eight requests yielded eight natural decode steps')
        continuous_ns=time.perf_counter_ns()-continuous_started
        torch.cuda.synchronize();close_persistent_slots(ctx);guard()
        report={'passed':True,'identity':job['identity'],'stage':stage,'dataset':dataset,
                'trials':completed,'sampled_peak_gpu_bytes':guard.max_device_used_bytes,
                'continuous_segment_wall_ns_including_result_commits':continuous_ns,
                'continuous_segment_executed_trials':executed,'previously_committed_trials':resumed,
                'smoke_qualified_ids':smoke_qualified if stage=='smoke' else None,
                'smoke_skipped_ids':sorted(smoke_skipped) if stage=='smoke' else None,
                'sampled_target_not_hard_limit':True,'resources_closed':True,'completed_at':now()}
        atomic_json(base/'complete.json',report)
        atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
            'stage':stage,'resources_closed':True,'at':now()})
        return report
    except BaseException as error:
        primary=error;raise
    finally:
        if ctx is not None:
            try:
                torch.cuda.synchronize();close_persistent_slots(ctx)
            except BaseException as cleanup:
                if primary is not None:primary.add_note('Evaluation cleanup failed: '+repr(cleanup))
                else:raise
        guard.stop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
