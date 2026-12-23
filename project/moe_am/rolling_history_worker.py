"""Guarded native history collection; invoked only by a dedicated controller."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .rolling_budget import ROOT, budget
from .rolling_capture import capture


def run(job):
    import torch
    from .cache_transfer_probe import enforce_device_limit, nvml_snapshot
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .deepseek_13gb_assembly_v2 import (configure_allocator_cap, load_fixed_deepseek_cpu,
                                            move_nonrouted_to_cuda)
    from .deepseek_13gb_lru_timing_v4 import DeviceSamples, ProcessSamples
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .gamma_13g_experiment_v2 import REVISION, _probe, memory_plan, validate_plan
    from .history_capture_v2 import validate_architecture
    from .joint_adapters import decoder_spec
    from .local_prefetch_13g_pinned import pin_routed_parameters
    from .local_prefetch_13g_runtime_v2 import initialize_persistent_slots, slot_audit

    if (job.get('stage') not in ('history_smoke','history') or job.get('revision') != REVISION
            or job.get('dataset') not in ('gsm8k','math','code') or not job.get('lease_path')
            or not job.get('model_path') or not job.get('identity')
            or Path(job.get('output_dir','')).resolve() != ROOT.resolve()):
        raise ValueError('Invalid rolling-history worker job')
    if torch.__version__ != '2.11.0+cu130' or torch.version.cuda != '13.0' or torch.get_num_threads()!=4:
        raise ValueError('Pinned Torch/CUDA and four CPU threads are required')
    check_lease(job['lease_path']); budget(64<<20)
    source=ROOT/'requests.jsonl';input_audit=read_json(ROOT/'input_audit.json')
    if not input_audit.get('passed') or input_audit.get('input_sha256') != sha_file(source):
        raise ValueError('Selected inputs were not independently audited')
    rows=[json.loads(line) for line in source.read_text().splitlines() if line]
    rows=sorted((r for r in rows if r['dataset']==job['dataset'] and r['role']=='history'), key=lambda r:r['id'])
    if len(rows)!=100: raise ValueError('The requested domain requires exactly 100 history inputs')
    if job['stage']=='history_smoke': rows=rows[:2]
    ds=DeviceSamples(nvml_snapshot,maximum=500000); ps=ProcessSamples(maximum=500000)
    guard=SampledMemoryGuard(ds,enforce_device_limit,job['lease_path'],process_snapshot=ps,
        fault_path=ROOT/'history_memory_fault.json').start()
    engine=None; primary=None
    try:
        plan=memory_plan(); validate_plan(plan); prior=_probe()
        cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,
                                    expected_torch_git=prior['torch_git_commit'])
        torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
        binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
        if cap.physical_bytes!=prior['device_total_bytes'] or binding['cuda_uuid']!=prior['cuda_uuid']:
            raise ValueError('GPU differs from the allocator probe')
        torch.manual_seed(17)
        model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                              plan=plan,allocator_receipt=cap)
        pinned=pin_routed_parameters(model,layout,observe=guard)
        move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
        spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
        stream=torch.cuda.current_stream(device='cuda:0')
        ctx=SimpleNamespace(model=model,active=False,model_stream=stream,
                            prediction_stream=stream,copy_stream=stream,
                            sink=SimpleNamespace(_request=None))
        engine,allocation=initialize_persistent_slots(ctx,layout,plan,cap,move,guard)
        ctx.expert_slot_storage_signature=slot_audit(ctx)['storage_signature']
        setup={'identity':job['identity'],'dataset':job['dataset'],'stage':job['stage'],
               'binding':binding,'official_assets':proof,'pinned_master':pinned,
               'slot_allocation':allocation,'sampled_target_not_hard_limit':True,
               'input_sha256':sha_file(source),'worker_sha256':sha_file(__file__),
               'model_source_sha256':spec['source_sha256'],'at':now()}
        atomic_json(ROOT/job['stage']/job['dataset']/'setup.json',setup)
        results=[]
        for row in rows:
            check_lease(job['lease_path']);guard();budget(32<<20)
            rec=capture(model,engine,layout,spec,modules,row,job,job['identity'],
                        smoke=job['stage']=='history_smoke')
            results.append({'id':row['id'],'n_decode':rec['n_decode'],'trace_sha256':rec['trace_sha256']})
            print(json.dumps({'stage':job['stage'],'dataset':job['dataset'],'id':row['id'],
                              'complete':len(results),'total':len(rows)}),flush=True)
        torch.cuda.synchronize()
        if engine.active_request is not None: raise RuntimeError('History request still owns expert slots')
        engine.close(); engine=None; guard()
        report={'passed':True,'identity':job['identity'],'stage':job['stage'],
                'dataset':job['dataset'],'requests':results,
                'sampled_peak_gpu_bytes':guard.max_device_used_bytes,
                'sampled_target_not_hard_limit':True,'resources_closed':True,'completed_at':now()}
        atomic_json(ROOT/job['stage']/job['dataset']/'complete.json',report)
        hint=job.get('completion_hint')
        if hint:
            atomic_json(hint,{'nonce':job['attempt_nonce'],'identity':job['identity'],
                              'stage':job['stage'],'resources_closed':True,'at':now()})
        return report
    except BaseException as error:
        primary=error
        raise
    finally:
        if engine is not None:
            try:
                torch.cuda.synchronize()
                if engine.active_request is not None:
                    raise RuntimeError('Cannot close an active history request')
                engine.close()
            except BaseException as cleanup:
                if primary is not None: primary.add_note('History cleanup failed: '+repr(cleanup))
                else: raise
        guard.stop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__ == '__main__': main()
