"""Guarded isolated A/B router microbenchmark on twelve sealed predicted states.

No model, retrieval index, cache policy, or true forward is run here. The
worker measures the target RMSNorm+Gate versus BF16 gamma+the same Gate, both
eager and CUDA Graph. Repeated, alternating single-event GPU/CPU timestamps
are diagnostic only; they cannot reproduce or explain model-stream contention.
This module must be launched inside the existing platform-priority GPU guard.
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
import random
import statistics
import time
import uuid
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file

ROOT=Path('/opt/moe/data/results/deepseek_gamma_13g_micro_v3')
OLD=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1')
REVISION='604d5664dddd88a0433dbae533b7fe9472482de0'
METHODS=('full_eager','gamma_eager','full_graph','gamma_graph')
EVENTS=(('gsm8k:test:642',54),('gsm8k:test:642',48),('gsm8k:test:426',54))
TARGET_LAYERS=(23,2,14,26)
COORDINATES=tuple((rid,step,layer) for rid,step in EVENTS for layer in TARGET_LAYERS)


def validate_job(job):
    if (not isinstance(job,dict) or job.get('stage')!='micro' or job.get('gpu') is not True
            or not job.get('identity') or job.get('model_revision')!=REVISION or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve() or ROOT.is_symlink()
            or not isinstance(job.get('run_config_path'),str) or not isinstance(job.get('execution_dir'),str)):
        raise ValueError('Expected the SHA-bound, platform-guarded 13G microbenchmark job')
    rounds=job.get('rounds',1000);warmups=job.get('warmups',25)
    if type(rounds) is not int or rounds!=1000 or type(warmups) is not int or warmups!=25:
        raise ValueError('Measured rounds and warmups must match the frozen plan')
    return rounds,warmups


def validate_frozen_config(config, job):
    """No unbound job override can silently change the microbenchmark plan."""
    events=[{'request_id':rid,'decode_step':step} for rid,step in EVENTS]
    if (config.get('identity')!=job['identity'] or config.get('model_revision')!=REVISION
            or Path(config.get('model_path','')).resolve()!=Path(job.get('model_path','')).resolve()
            or config.get('micro_events')!=events or config.get('micro_target_layers')!=list(TARGET_LAYERS)
            or config.get('micro_methods')!=list(METHODS) or type(config.get('micro_seed')) is not int
            or config['micro_seed']!=17 or type(config.get('micro_warmups_per_case')) is not int
            or config['micro_warmups_per_case']!=25 or type(config.get('micro_measurements_per_case')) is not int
            or config['micro_measurements_per_case']!=1000):
        raise ValueError('Frozen microbenchmark coordinates or settings differ')
    overrides={'seed':17,'warmups':25,'rounds':1000,'methods':list(METHODS),
               'events':events,'target_layers':list(TARGET_LAYERS)}
    for name,wanted in overrides.items():
        if name in job and (type(job[name]) is not type(wanted) or job[name]!=wanted):
            raise ValueError('Unbound microbenchmark job override: '+name)
    return True


def schedule(rounds,seed=17):
    if type(rounds) is not int or rounds<1:raise ValueError('Expected positive rounds')
    order=list(METHODS);random.Random(seed).shuffle(order)
    for coordinate_index in range(len(COORDINATES)):
        for rnd in range(rounds):
            shift=(coordinate_index+rnd)%len(order)
            for method in order[shift:]+order[:shift]:yield coordinate_index,rnd,method


def summarize(values):
    if not values:return {'count':0,'mean':None,'p50':None,'p95':None,'p99':None,'max':None}
    values=sorted(values)
    def q(p):
        x=(len(values)-1)*p;i=int(x);j=min(i+1,len(values)-1)
        return values[i]+(values[j]-values[i])*(x-i)
    return {'count':len(values),'mean':statistics.mean(values),'p50':statistics.median(values),
            'p95':q(.95),'p99':q(.99),'max':max(values),'over_1ms':sum(v>1000 for v in values),
            'over_100ms':sum(v>100_000 for v in values)}


def reference_rows(source_path, requested):
    result={}
    with gzip.open(source_path,'rt',encoding='utf-8') as stream:
        for line in stream:
            value=json.loads(line);key=(value['decode_step'],value['target_layer'])
            if key in requested:
                if key in result:raise ValueError('Duplicate source event')
                result[key]=value
    if set(result)!=set(requested):raise ValueError('Saved source event missing')
    return result


def compare_ids(actual,expected):
    if (len(actual)!=6 or len(set(actual))!=6 or any(type(v) is not int or not 0<=v<64 for v in actual)
            or set(actual)!=set(expected)):
        raise ValueError('Microbenchmark Top-6 differs from same-state reference')
    return True


def validate_replayed_graph(graph, result, eager_ids, expected, context, sync, ids_fn, logits_diff):
    """Validate graph output only after it has actually executed.

    logits_diff compares this result with a previously executed eager result;
    the historical fixed-state receipt only contains expert IDs, not logits.
    """
    graph.replay()
    sync()
    actual=ids_fn(result)
    detail={**context, 'eager_ids':list(eager_ids), 'graph_ids':list(actual),
            'reference_ids':list(expected), 'graph_vs_eager_logits':logits_diff(result)}
    try:
        if detail['graph_vs_eager_logits'].get('both_finite') is not True:
            raise ValueError('Non-finite eager or graph logits')
        compare_ids(actual,expected)
        compare_ids(actual,eager_ids)
    except ValueError as exc:
        raise ValueError('Graph replay mismatch: '+json.dumps(detail,ensure_ascii=False)) from exc
    return detail


def run(job):
    rounds,warmups=validate_job(job)
    config=read_json(job['run_config_path']);plan_config=config.get('memory_plan',{})
    validate_frozen_config(config,job)
    if (plan_config.get('total_gpu_sampled_target_bytes')!=13_000_000_000
            or plan_config.get('allocator_limit_bytes')!=11_000_000_000
            or plan_config.get('external_context_reserve_bytes')!=2_000_000_000
            or plan_config.get('hard_process_limit') is not False):
        raise ValueError('13G sampled configuration identity differs')
    check_lease(job['lease_path'])
    from .gamma_13g_guard_v3 import run_budget
    from .cache_transfer_probe import nvml_snapshot, enforce_device_limit
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard, nvml_compute_processes
    from .deepseek_13gb_assembly_v2 import MemoryPlan, configure_allocator_cap
    execution=Path(job['execution_dir'])
    run_budget(additional=128<<20)
    out=ROOT/'micro';attempt=out/'attempts'/uuid.uuid4().hex
    if attempt.exists() or (out/'complete.json').exists():raise FileExistsError('Refuse to overwrite microbench evidence')
    attempt.mkdir(parents=True,exist_ok=False)
    guard=SampledMemoryGuard(nvml_snapshot,enforce_device_limit,job['lease_path'],
          process_snapshot=nvml_compute_processes,fault_path=attempt/'memory_fatal.json').start()
    try:
        import torch
        if torch.__version__!='2.11.0+cu130' or torch.version.cuda!='13.0' or torch.get_num_threads()!=4:
            raise ValueError('Pinned runtime or global CPU thread count differs')
        prior=read_json('/opt/moe/data/results/deepseek_13gb_native_smoke_v5/native_13gb_smoke/summary.json')
        git=prior['allocator_cap']['torch_git_commit']
        plan=MemoryPlan(fixed_nonrouted_bytes=3_000_000_000,per_expert_bytes=17_301_504,
              expert_slots=256,pinned_staging_slots=2,external_context_reserve=2_000_000_000,
              kv_reserve=900_000_000,workspace_reserve=800_000_000,prediction_reserve=1_400_000_000,
              allocator_slack=400_000_000,total_gpu_limit=13_000_000_000)
        guard();cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=git)
        from .cuda_driver_uuid import verify_current_cuda_uuid
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid']);guard()
        if torch.cuda.get_device_name(0)!='NVIDIA L20':raise ValueError('Unexpected GPU')
        from .gamma_async_accuracy import _prior,_cpu_rows,_load_records,_validate_previous_event,request_key
        from .gamma_async_accuracy import _completed_stage as fixed_complete
        from .five_core_gate_boundary import _events
        from .gamma_async_full_accuracy import _rows
        from .history_capture_v2 import GateBank,runtime_precision
        from .local_first_rms_ab_v1 import route_one,_ids
        from .joint_collector import verify_official_assets
        manifest,evaluation,cpu_events,source=_prior()
        if Path(job['model_path']).resolve()!=Path(manifest['model_path']).resolve():raise ValueError('Model path differs')
        proof=verify_official_assets({'model_key':'deepseek','revision':REVISION,'model_path':job['model_path']})
        if proof!=manifest['model_proof']:raise ValueError('Model proof differs')
        old_id=read_json(OLD/'system_config.json')['identity']
        fixed=fixed_complete(OLD/'accuracy'/'fixed_gpu',old_id)
        if fixed is None:raise ValueError('Fixed-state GPU A/B audit is incomplete')
        records=_load_records(manifest,job['lease_path']);cpu_rows=_cpu_rows(cpu_events,set(records))
        byrequest={}
        for rid in sorted({x[0] for x in COORDINATES}):
            wanted={(step,layer) for r,step,layer in COORDINATES if r==rid}
            path,_=_events(Path('/opt/moe/data/results/deepseek_five_core_comparison_v1'),'local_first',rid,evaluation)
            original=reference_rows(path,wanted)
            fpath=OLD/'accuracy'/'fixed_gpu'/'requests'/request_key(rid)/'events.jsonl.gz'
            frec=read_json(fpath.parent/'complete.json')
            if sha_file(fpath)!=frec['events_sha256']:raise ValueError('Fixed GPU reference changed')
            ref={(r['decode_step'],r['target_layer']):r for r in _rows(fpath)}
            byrequest[rid]=(original,ref)
        gate=GateBank.from_checkpoint(job['model_path'],device='cuda:0');guard()
        if runtime_precision()!=read_json(Path(manifest['source_dir'])/'route_replay_audit.json')['precision']:
            raise ValueError('Runtime precision differs from native trace')
        torch.cuda.reset_peak_memory_stats(0)
        states=[];references=[]
        for rid,step,layer in COORDINATES:
            event=byrequest[rid][0][step,layer];row=byrequest[rid][1][step,layer]
            _,_,state=_validate_previous_event(event,records[rid],records,cpu_rows[rid,step,layer])
            if row['state_sha256']!=event['predicted_state_sha256']:raise ValueError('State hash differs')
            states.append(state.to('cuda:0').reshape(1,1,-1));references.append({'full':row['a_ids'],'gamma':row['b_ids'],
                'state_sha256':row['state_sha256'],'candidate':event['candidate']})
        del records,cpu_rows
        stream=torch.cuda.Stream(device='cuda:0');stream.wait_stream(torch.cuda.current_stream())
        slots={};ids_cpu=torch.empty((6,),dtype=torch.int64,pin_memory=True)
        validation=[]
        with torch.inference_mode(),torch.cuda.stream(stream):
            for i,state in enumerate(states):
                layer=COORDINATES[i][2]
                for variant in ('native','gamma_only'):
                    for _ in range(3):eager=route_one(gate,layer,state,variant)
                    stream.synchronize()
                    expected=references[i]['full' if variant=='native' else 'gamma']
                    eager_ids=_ids(eager)
                    context={'request_id':COORDINATES[i][0], 'decode_step':COORDINATES[i][1],
                             'target_layer':layer, 'variant':variant,
                             'state_sha256':references[i]['state_sha256']}
                    try:
                        compare_ids(eager_ids,expected)
                    except ValueError as exc:
                        detail={**context,'stage':'eager','eager_ids':eager_ids,'reference_ids':expected,
                                'historical_logits_available':False}
                        validation.append(detail);atomic_json(attempt/'validation.json',{'passed':False,'events':validation})
                        raise ValueError('Eager reference mismatch: '+json.dumps(detail,ensure_ascii=False)) from exc
                    eager_logits=eager[0].detach().float().clone()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):result=route_one(gate,layer,state,variant)
                    def logits_diff(output):
                        graph_logits=output[0].detach().float()
                        if graph_logits.numel()!=64 or eager_logits.numel()!=64:
                            raise ValueError('Expected 64 logits')
                        both_finite=bool(torch.isfinite(graph_logits).all().item() and torch.isfinite(eager_logits).all().item())
                        if not both_finite:
                            return {'both_finite':False,'max_abs':None,'mean_abs':None,'exact_equal':False}
                        diff=(graph_logits-eager_logits).abs()
                        return {'max_abs':float(diff.max().item()),'mean_abs':float(diff.mean().item()),
                                'exact_equal':bool(torch.equal(graph_logits,eager_logits)), 'both_finite':True}
                    try:
                        detail=validate_replayed_graph(graph,result,eager_ids,expected,context,
                                                       stream.synchronize,_ids,logits_diff)
                    except ValueError as exc:
                        validation.append({**context,'stage':'graph','error':str(exc),
                                           'historical_logits_available':False})
                        atomic_json(attempt/'validation.json',{'passed':False,'events':validation})
                        raise
                    validation.append({**detail,'historical_logits_available':False})
                    slots[i,variant]=(graph,result[2])
            atomic_json(attempt/'validation.json',{'passed':True,'events':validation})
            for i,rnd,method in schedule(warmups):
                guard();variant='gamma_only' if method.startswith('gamma') else 'native'
                if method.endswith('graph'):slots[i,variant][0].replay();ids=slots[i,variant][1]
                else:ids=route_one(gate,COORDINATES[i][2],states[i],variant)[2]
                ids_cpu.copy_(ids.reshape(-1),non_blocking=True);stream.synchronize()
                compare_ids(ids_cpu.tolist(),references[i]['gamma' if variant=='gamma_only' else 'full'])
            samples=[]
            for i,rnd,method in schedule(rounds):
                if len(samples)%32==0:guard()
                variant='gamma_only' if method.startswith('gamma') else 'native'
                begin=torch.cuda.Event(enable_timing=True);finish=torch.cuda.Event(enable_timing=True)
                started=time.perf_counter_ns();begin.record(stream)
                if method.endswith('graph'):slots[i,variant][0].replay();ids=slots[i,variant][1]
                else:ids=route_one(gate,COORDINATES[i][2],states[i],variant)[2]
                finish.record(stream);ids_cpu.copy_(ids.reshape(-1),non_blocking=True)
                stream.synchronize();actual=ids_cpu.tolist();received=time.perf_counter_ns()
                compare_ids(actual,references[i]['gamma' if variant=='gamma_only' else 'full'])
                rid,step,layer=COORDINATES[i]
                samples.append({'request_id':rid,'decode_step':step,'target_layer':layer,'round':rnd,
                    'method':method,'gpu_us':float(begin.elapsed_time(finish))*1000,
                    'cpu_submit_to_ready_us':(received-started)/1000,'ids':actual})
        expected=len(COORDINATES)*rounds*len(METHODS)
        if len(samples)!=expected:raise ValueError('Measured sample coverage differs')
        peaks={'allocated_bytes':int(torch.cuda.max_memory_allocated()),'reserved_bytes':int(torch.cuda.max_memory_reserved())}
        memory=guard.stop();guard=None
        run_budget(additional=32<<20)
        path=attempt/'events.jsonl.gz'
        with gzip.open(path,'xt',encoding='utf-8') as f:
            for sample in samples:f.write(json.dumps(sample,separators=(',',':'))+'\n')
        summaries=[]
        for i,(rid,step,layer) in enumerate(COORDINATES):
            for method in METHODS:
                group=[x for x in samples if x['request_id']==rid and x['decode_step']==step
                       and x['target_layer']==layer and x['method']==method]
                summaries.append({'request_id':rid,'decode_step':step,'target_layer':layer,'method':method,
                    'gpu_us':summarize([x['gpu_us'] for x in group]),
                    'cpu_submit_to_ready_us':summarize([x['cpu_submit_to_ready_us'] for x in group])})
        summary={'passed':True,'identity':job['identity'],'coordinates':[list(x) for x in COORDINATES],
            'rounds_per_coordinate_method':rounds,'warmups_per_coordinate_method':warmups,'seed':17,
            'sampling_scope':'same saved BF16 zhat and target Gate; no full model, historical retrieval, expert cache or forward',
            'timing_scope':'GPU begin/end covers only the selected Gate path; CPU wall includes pinned-ID copy, synchronization and conversion to a CPU-usable ID list; correctness checks are after the timed boundary',
            'limitations':['isolated microbench does not reproduce full model resource contention',
                           'sampled GPU target is not a strict instantaneous cap',
                           'the original long-tail threshold and coordinates were selected post hoc'],
            'precision':runtime_precision(),'model_proof':proof,'source':source,'references':references,
            'allocator_limit_bytes':cap.allocator_limit_bytes,'allocator_stored_limit_bytes':cap.stored_limit_bytes,
            'sampled_memory':memory,'gpu_peaks':peaks,'device_binding':binding,'summaries':summaries,
            'events_sha256':sha_file(path),'source_sha256':sha_file(__file__),
            'run_config_sha256':sha_file(job['run_config_path']),
            'validation_sha256':sha_file(attempt/'validation.json'),'completed_at':now()}
        atomic_json(attempt/'summary.json',summary)
        policy={'sampled_target_bytes':13_000_000_000,'allocator_limit_bytes':11_000_000_000,
            'external_context_reserve_bytes':2_000_000_000,'hard_process_limit':False,
            'sample_count':memory['samples'],'max_sampled_device_used_bytes':memory['max_sampled_device_used_bytes'],
            'max_sampled_compute_process_sum_bytes':memory['max_sampled_compute_process_sum_bytes']}
        complete={'passed':True,'stage':'micro','identity':job['identity'],'memory_policy':policy,
                  'outputs':{str(path.relative_to(ROOT)):sha_file(path),
                             str((attempt/'validation.json').relative_to(ROOT)):sha_file(attempt/'validation.json'),
                             str((attempt/'summary.json').relative_to(ROOT)):sha_file(attempt/'summary.json')}}
        check_lease(job['lease_path']);atomic_json(out/'complete.json',complete)
        return complete
    finally:
        if guard is not None:guard.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();print(json.dumps(run(read_json(args.job)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
