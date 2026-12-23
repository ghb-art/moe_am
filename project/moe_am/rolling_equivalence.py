"""Causal GPU replay of the rolling Graph against sealed one-layer events."""
import argparse
import hashlib
from pathlib import Path

from .common import atomic_json, check_lease, now, read_json, sha_file
from .rolling_budget import ROOT, budget


class GraphGammaGate:
    """Existing gamma-only route, without a CPU scalar read inside capture."""
    def __init__(self, bank): self.bank,self.layers,self.device=bank,bank.layers,bank.device
    def project(self,layer,value): return self.bank.project(layer,value)
    def native_details(self,layer,state):
        from .local_first_rms_ab_v1 import route_one
        return route_one(self.bank,layer,state,'gamma_only')
    def route(self,layer,state,mode):
        if mode!='native':raise ValueError('Expected original local route interface')
        return self.native_details(layer,state)[2].detach().reshape(-1).cpu()


def _candidate(area,index,coordinates,rid,step):
    if area == -1:return None
    if area == 0:
        if not 0 <= index < len(coordinates): raise ValueError('Invalid offline candidate')
        r,u=coordinates[index];return {'request_id':r,'decode_step':u}
    if area == 1 and 1 <= index < step:
        return {'request_id':rid,'decode_step':index}
    raise ValueError('Invalid online candidate or cutoff')


def run(job):
    import gc
    import torch
    from .cache_transfer_probe import enforce_device_limit,nvml_snapshot
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples,ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .five_core_evaluation import _tensor_sha,load_request_record
    from .gamma_13g_experiment_v2 import REVISION,_probe,memory_plan,validate_plan
    from .gamma_async_experiment import _full_reference,_load_inputs
    from .history_capture_v2 import GateBank
    from .local_single_final_adapter import FinalHistory
    from .local_single_graph_live import REASONS
    from .rolling_graph import RollingGraph

    if (job.get('stage')!='equivalence' or job.get('revision')!=REVISION
            or not job.get('identity') or not job.get('lease_path')
            or Path(job.get('output_dir','')).resolve()!=ROOT.resolve()):
        raise ValueError('Invalid guarded rolling replay job')
    check_lease(job['lease_path']);budget(64<<20)
    marker=Path('/opt/moe/data/results/deepseek_gamma_async_system_v1/accuracy/full_devices/complete.json')
    prior_id=read_json(marker)['identity']
    samples=DeviceSamples(nvml_snapshot,maximum=500000);process=ProcessSamples(maximum=500000)
    guard=SampledMemoryGuard(samples,enforce_device_limit,job['lease_path'],process_snapshot=process,
                             fault_path=ROOT/'equivalence_memory_fault.json').start()
    graph_by_layer={}; history=bank=gate=stream=None
    try:
        plan=memory_plan();validate_plan(plan);prior=_probe()
        cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        if cap.physical_bytes != prior['device_total_bytes']:
            raise ValueError('Allocator GPU differs from the prior probe')
        records,_,binding,precision=_load_inputs({**job,'identity':prior_id})
        bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0');gate=GraphGammaGate(bank)
        model_stream=torch.cuda.current_stream(device=gate.device)
        history=FinalHistory(records,gate,layers=tuple(range(2,27)),capacity=64,
                             lease_path=job['lease_path'],backend='triton')
        setup=torch.cuda.Event();setup.record(model_stream)
        stream=torch.cuda.Stream(device=gate.device);stream.wait_event(setup)
        torch.cuda.set_stream(stream)
        first=records[0]
        with torch.inference_mode():
            for layer in range(2,27):
                check_lease(job['lease_path']);guard()
                graph=RollingGraph(history.index,gate,layer,stream=stream,setup_ready=setup)
                graph.reset_request(str(first['id']),str(first['document_group']))
                graph.capture();graph_by_layer[layer]=graph
            total=0;receipts=[]
            for descriptor in sorted(records,key=lambda r:str(r['id'])):
                check_lease(job['lease_path']);guard();budget(1<<20)
                rid=str(descriptor['id']); key=hashlib.sha256(rid.encode()).hexdigest()[:24]
                path=ROOT/'equivalence'/'requests'/(key+'.json')
                if path.exists():
                    item=read_json(path)
                    if item.get('passed') is not True or item.get('identity')!=job['identity'] or item.get('id')!=rid:
                        raise ValueError('Existing equivalence request differs')
                    total+=item['events'];receipts.append(item);continue
                record=load_request_record(descriptor);reference=_full_reference(
                    Path('/opt/moe/data/results/deepseek_gamma_async_system_v1'),rid)['gpu']
                if record['n_decode']!=64 or len(reference)!=1600:
                    raise ValueError('Old frozen request does not contain 64 decode steps')
                for graph in graph_by_layer.values(): graph.reset_request(rid,record['document_group'])
                count=0
                for step in range(64):
                    check_lease(job['lease_path']);guard()
                    a=record['a'][step].to(gate.device);m=record['ffn'][step].to(gate.device)
                    z=record['router_residual'][step].to(gate.device)
                    for layer in range(2,27):
                        out=graph_by_layer[layer].match_pair(z=z[layer-2],query_a=a[layer-1],
                                                             query_m=m[layer-2],cutoff=step)
                        ids=out['ids'].reshape(-1).cpu().tolist()
                        area,index,reason=(int(out[x].item()) for x in ('area','index','reason'))
                        if reason not in REASONS: raise ValueError('Unknown prediction fallback')
                        expected=reference[step,layer]
                        observed={'candidate':_candidate(area,index,history.index.coordinates,rid,step),
                                  'fallback_reason':REASONS[reason],'predicted_experts':ids,
                                  'predicted_state_sha256':_tensor_sha(out['state'])}
                        mismatch=[x for x in ('candidate','fallback_reason','predicted_state_sha256')
                                  if observed[x]!=expected[x]]
                        if set(ids)!=set(expected['predicted_experts']): mismatch.append('top6_set')
                        if mismatch:
                            atomic_json(ROOT/'equivalence'/'mismatch.json',{'id':rid,'step':step,
                                'layer':layer,'fields':mismatch,'actual':observed,'expected':expected})
                            raise ValueError('Rolling Graph differs from the fixed one-layer reference')
                        count+=1
                    # The evaluator commits only real branches after this token.
                    for layer in range(2,27):
                        graph_by_layer[layer].stage_real(step,query_a=a[layer-1],query_m=m[layer-2],
                                                         value_a=a[layer],value_m=m[layer-1])
                torch.cuda.synchronize()
                item={'passed':True,'identity':job['identity'],'id':rid,'events':count,
                      'trace_sha256':descriptor['trace_sha256'],'completed_at':now()}
                atomic_json(path,item);receipts.append(item);total+=count
                print(f'equivalence {len(receipts)}/50 request={rid} events={count}',flush=True)
                del record
            if total!=80000 or len(receipts)!=50: raise ValueError('Full 80,000-event coverage differs')
        torch.cuda.synchronize(); peak=guard.max_device_used_bytes
        graph_by_layer.clear();del history,gate,bank,records
        history=gate=bank=None;gc.collect();torch.cuda.synchronize()
        report={'passed':True,'identity':job['identity'],'stage':'equivalence','requests':50,
                'events':total,'mismatches':0,'prior_gamma_identity':prior_id,
                'prior_complete_sha256':sha_file(marker),'binding':binding,'precision':precision,
                'sampled_peak_gpu_bytes':peak,'sampled_target_not_hard_limit':True,'completed_at':now()}
        atomic_json(ROOT/'equivalence'/'complete.json',report)
        if job.get('completion_hint'):
            atomic_json(job['completion_hint'],{'nonce':job['attempt_nonce'],'identity':job['identity'],
                'stage':'equivalence','resources_closed':True,'at':now()})
        return report
    finally:
        if stream is not None:
            try:stream.synchronize()
            finally:guard.stop()
        else:guard.stop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
