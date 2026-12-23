"""80k causal replay of the actual rolling actor limited to one prediction."""
import argparse
import hashlib
from pathlib import Path
import threading
import time

from .common import atomic_json,check_lease,now,read_json,sha_file
from .rolling_budget import ROOT,budget
from .rolling_equivalence import GraphGammaGate,_candidate


def run(job):
    import gc
    import torch
    from .cache_transfer_probe import enforce_device_limit
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples
    from .rolling_shared_observation import gpu_snapshot
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_evaluation import _tensor_sha,load_request_record
    from .gamma_13g_experiment_v2 import REVISION,_probe,memory_plan,validate_plan
    from .gamma_async_experiment import _full_reference,_load_inputs
    from .history_capture_v2 import GateBank
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph_live import REASONS
    from .rolling_actor import RollingActor
    from .rolling_executor import RollingExecutor
    from .rolling_graph import RollingGraph

    if (job.get('stage')!='actor_parity' or job.get('revision')!=REVISION or not job.get('identity')
            or not job.get('lease_path') or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()):
        raise ValueError('Invalid guarded actor-parity job')
    check_lease(job['lease_path']);budget(64<<20)
    marker=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
    prior=read_json(marker)['identity']
    ds=DeviceSamples(lambda:gpu_snapshot(job['lease_path']),maximum=500000)
    guard=SampledMemoryGuard(ds,enforce_device_limit,job['lease_path'],process_snapshot=None,
                             fault_path=ROOT/'actor_parity_memory_fault.json').start()
    P=None;graphs={};executor=None
    try:
        plan=memory_plan();validate_plan(plan);probe=_probe()
        cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=probe['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        if cap.physical_bytes!=probe['device_total_bytes']:raise ValueError('GPU probe identity differs')
        records,_,binding,precision=_load_inputs({**job,'identity':prior})
        bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0');gate=GraphGammaGate(bank)
        M=torch.cuda.current_stream(device=gate.device);P=torch.cuda.Stream(device=gate.device)
        history=FinalHistory(records,gate,layers=tuple(range(2,27)),capacity=64,
                             lease_path=job['lease_path'],backend='triton')
        ready=torch.cuda.Event();ready.record(M);P.wait_event(ready)
        with torch.inference_mode():
            for layer in range(2,27):
                check_lease(job['lease_path']);guard()
                graph=RollingGraph(history.index,gate,layer,stream=P,setup_ready=ready)
                graph.reset_request(records[0]['id'],records[0]['document_group']);graph.capture()
                graphs[layer]=graph
        executor=RollingExecutor(graphs,P);P.synchronize()
        total=0;receipts=[]
        for descriptor in sorted(records,key=lambda r:str(r['id'])):
            check_lease(job['lease_path']);guard()
            rid=str(descriptor['id']);stem=hashlib.sha256(rid.encode()).hexdigest()[:24]
            path=ROOT/'actor_parity'/'requests'/(stem+'.json')
            if path.exists():
                item=read_json(path)
                if item.get('identity')!=job['identity'] or item.get('passed') is not True or item.get('id')!=rid:
                    raise ValueError('Actor parity resume receipt differs')
                total+=item['events'];receipts.append(item);continue
            record=load_request_record(descriptor);reference=_full_reference(
                Path('/opt/moe/data/results/deepseek_gamma_async_system_v1'),rid)['gpu']
            if record['n_decode']!=64 or len(reference)!=1600:raise ValueError('Original request coverage differs')
            executor.bind_request(rid,record['document_group']);pending={};condition=threading.Condition()
            def deliver(item,result,*,accepted,**_):
                pair=result['pair'];expected=reference[item.token,item.target]
                actual={'candidate':_candidate(pair.area,pair.index,history.index.coordinates,rid,item.token),
                        'fallback_reason':REASONS[pair.reason],'predicted_experts':list(result['ids']),
                        'predicted_state_sha256':_tensor_sha(result['state'].tensor)}
                differences=[k for k in ('candidate','fallback_reason','predicted_state_sha256')
                             if actual[k]!=expected[k]]
                if set(actual['predicted_experts'])!=set(expected['predicted_experts']):differences.append('top6_set')
                if not accepted or differences:
                    atomic_json(ROOT/'actor_parity'/'mismatch.json',{'id':rid,'step':item.token,
                        'layer':item.target,'accepted':accepted,'differences':differences,
                        'actual':actual,'expected':expected})
                    raise ValueError('Actual one-stage actor differs from frozen reference')
                with condition:
                    pending[(item.token,item.target)]=True;condition.notify_all()
            actor=RollingActor(rid,launch=executor.launch,await_result=executor.await_result,
                commit=executor.commit,deliver=deliver,invalidate=lambda *_:None,release=lambda _:None,
                acknowledge=executor.acknowledge,shutdown=executor.close,lease_path=job['lease_path'],
                audit_single_stage=True)
            for step in range(64):
                check_lease(job['lease_path']);guard()
                a=record['a'][step].to(gate.device);m=record['ffn'][step].to(gate.device)
                z=record['router_residual'][step].to(gate.device)
                ready=torch.cuda.Event();ready.record(M);ready.synchronize()
                actor.offer('begin',step)
                actor.offer('real',step,kind_of_value='m',layer=0,value=m[0],ready=ready)
                for layer in range(2,27):
                    actor.offer('real',step,kind_of_value='a',layer=layer-1,value=a[layer-1],ready=ready)
                    actor.offer('real',step,kind_of_value='z',layer=layer-1,value=z[layer-2],ready=ready)
                    with condition:
                        deadline=time.monotonic()+30
                        while (step,layer) not in pending:
                            check_lease(job['lease_path'])
                            if actor.error is not None:raise RuntimeError('Actor parity worker failed') from actor.error
                            if time.monotonic()>=deadline:raise TimeoutError('Actor parity event did not complete')
                            condition.wait(timeout=1.)
                        del pending[(step,layer)]
                    actor.close_gate(step,layer)
                    actor.offer('real',step,kind_of_value='m',layer=layer-1,value=m[layer-1],ready=ready)
                actor.offer('real',step,kind_of_value='a',layer=26,value=a[26],ready=ready)
                actor.offer('finish',step,ready=ready)
            stats=actor.finish();P.synchronize()
            if stats['committed_tokens']!=64 or stats['prediction_jobs']!=1600 or stats['stale_jobs']!=0:
                raise ValueError('Actor parity event/commit coverage differs')
            item={'passed':True,'identity':job['identity'],'id':rid,'events':1600,
                  'trace_sha256':descriptor['trace_sha256'],'completed_at':now()}
            atomic_json(path,item);receipts.append(item);total+=1600
            print(f'actor parity {len(receipts)}/50 request={rid} events=1600',flush=True)
            del actor,record
        if len(receipts)!=50 or total!=80000:raise ValueError('Actor parity panel is incomplete')
        torch.cuda.synchronize();peak=guard.max_device_used_bytes
        del executor,history,bank,gate,records;executor=None;graphs.clear();gc.collect();torch.cuda.synchronize()
        report={'passed':True,'identity':job['identity'],'stage':'actor_parity','requests':50,
                'events':total,'mismatches':0,'binding':binding,'precision':precision,
                'sampled_peak_gpu_bytes':peak,'sampled_target_not_hard_limit':True,'completed_at':now()}
        atomic_json(ROOT/'actor_parity'/'complete.json',report)
        atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
                                            'stage':'actor_parity','resources_closed':True,'at':now()})
        return report
    finally:
        if P is not None:P.synchronize()
        guard.stop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
