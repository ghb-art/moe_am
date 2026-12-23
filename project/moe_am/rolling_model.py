"""Build the 13 GB shared model, history bank, graphs and persistent slots."""
import json
from pathlib import Path
from types import SimpleNamespace

from .common import check_lease,read_json,sha_file
from .rolling_budget import ROOT
from .rolling_capture import checked


def load_history(dataset):
    from safetensors import safe_open
    if dataset not in ('gsm8k','math','code'):raise ValueError('Unknown task history')
    seal=read_json(ROOT/'history'/dataset/'release_complete.json')
    if seal.get('passed') is not True or seal.get('count')!=100:
        raise ValueError('Task history or GPU-release receipt is incomplete')
    rows=[json.loads(line) for line in (ROOT/'requests.jsonl').read_text().splitlines() if line]
    rows=sorted((x for x in rows if x['dataset']==dataset and x['role']=='history'),key=lambda x:x['id'])
    if len(rows)!=100:raise ValueError('Task history manifest has changed')
    records=[]
    for row in rows:
        meta=checked(ROOT/'history',row,seal['identity'])
        if meta is None:raise ValueError('History request is not committed')
        path=ROOT/'history'/meta['trace_path']
        with safe_open(str(path),framework='pt',device='cpu') as data:
            a,ffn=data.get_tensor('a'),data.get_tensor('ffn')
        if a.shape!=ffn.shape or tuple(a.shape[1:])!=(27,2048) or a.shape[0]!=meta['n_decode']:
            raise ValueError('History branch geometry differs')
        records.append(dict(row,a=a,ffn=ffn,n_decode=meta['n_decode'],trace_file=str(path),
                            trace_sha256=meta['trace_sha256']))
    return records


def validate_history_replay(records,bank,guard,lease):
    """Compare native one-event norm/Gate outputs to every captured label."""
    import torch
    from safetensors import safe_open
    checked_states=0
    with torch.inference_mode():
        for record in records:
            check_lease(lease);guard()
            with safe_open(record['trace_file'],framework='pt',device='cpu') as data:
                z=data.get_tensor('router_residual'); logits=data.get_tensor('router_logits')
                weights=data.get_tensor('expert_weights');ids=data.get_tensor('expert_ids')
            n=record['n_decode']
            if (tuple(z.shape)!=(n,26,2048) or tuple(logits.shape)!=(n,26,64)
                    or tuple(weights.shape)!=(n,26,6) or tuple(ids.shape)!=(n,26,6)):
                raise ValueError('Captured native router data has invalid shape')
            if not n:continue
            source=z.to(bank.device);out_logits=torch.empty((n,26,64),dtype=logits.dtype,device=bank.device)
            out_weights=torch.empty((n,26,6),dtype=weights.dtype,device=bank.device)
            out_ids=torch.empty((n,26,6),dtype=ids.dtype,device=bank.device)
            for step in range(n):
                check_lease(lease)
                for layer in range(1,27):
                    lg,w,ix=bank.native_details(layer,source[step,layer-1])
                    out_logits[step,layer-1].copy_(lg.reshape(-1))
                    out_weights[step,layer-1].copy_(w.reshape(-1))
                    out_ids[step,layer-1].copy_(ix.reshape(-1))
            actual_logits=out_logits.cpu();actual_weights=out_weights.cpu();actual_ids=out_ids.cpu()
            if (not torch.equal(actual_logits.reshape(-1).view(torch.int32),logits.reshape(-1).view(torch.int32))
                    or not torch.equal(actual_weights.reshape(-1).view(torch.int32),weights.reshape(-1).view(torch.int32))
                    or not torch.equal(actual_ids,ids)):
                raise ValueError('Native history Gate replay differs: '+record['id'])
            checked_states+=n*26
    return {'requests':len(records),'one_event_native_states':checked_states,
            'logits_weights_ids_bitwise_equal':True}


def build(job,guard):
    import torch
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .deepseek_13gb_assembly_v2 import (configure_allocator_cap,load_fixed_deepseek_cpu,
                                            move_nonrouted_to_cuda)
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from .gamma_13g_experiment_v2 import REVISION,_probe,memory_plan,validate_plan
    from .gamma_13g_trial_v2 import CpuIdSink,SharedTrialContext
    from .gamma_async_lifecycle import PinnedAsyncGraph,PinnedGraphDelivery,StableGpuArena
    from .history_capture_v2 import GateBank,runtime_precision,validate_architecture
    from .joint_adapters import decoder_spec
    from .local_first_rms_gate_proxy_v1 import PredictionGateBank
    from .local_prefetch_13g_pinned import pin_routed_parameters
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink,initialize_persistent_slots,slot_audit
    from .local_single_final_adapter import FinalHistory
    from .local_single_no_clone_v2 import audit_model_v2
    from .noextra_precision import settings
    from .rolling_executor import RollingExecutor
    from .rolling_graph import RollingGraph
    from . import five_core_live

    if (job.get('revision')!=REVISION or job.get('dataset') not in ('gsm8k','math','code')
            or not job.get('lease_path') or torch.__version__!='2.11.0+cu130'
            or torch.version.cuda!='13.0' or torch.get_num_threads()!=4):
        raise ValueError('Fixed model and runtime required')
    precision=read_json('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')
    if precision.get('passed') is not True or precision.get('settings')!=settings():
        raise ValueError('Frozen BF16/reduction settings differ')
    native_precision=read_json('/opt/moe/data/results/deepseek_history_prediction_v2/route_replay_audit.json')
    if native_precision.get('passed') is not True or native_precision.get('precision')!=runtime_precision():
        raise ValueError('Frozen native CUDA/TF32 precision settings differ')
    plan=memory_plan();validate_plan(plan);prior=_probe();check_lease(job['lease_path']);guard()
    cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=prior['torch_git_commit'])
    torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize('cuda:0')
    binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
    if cap.physical_bytes!=prior['device_total_bytes'] or binding['cuda_uuid']!=prior['cuda_uuid']:
        raise ValueError('GPU differs from the fixed allocator probe')
    torch.manual_seed(17)
    model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                         plan=plan,allocator_receipt=cap)
    pinned=pin_routed_parameters(model,layout,observe=guard)
    move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
    gate_audit=verify_gatebank_against_native(model,bank,observe=guard)
    gamma=PredictionGateBank(bank,'gamma_only',model=model)
    model_stream=torch.cuda.current_stream(device=bank.device)
    prediction_stream=torch.cuda.Stream(device=bank.device);copy_stream=torch.cuda.Stream(device=bank.device)
    records=load_history(job['dataset'])
    replay=validate_history_replay(records,bank,guard,job['lease_path'])
    history=FinalHistory(records,bank,layers=tuple(range(2,27)),capacity=64,
                         lease_path=job['lease_path'],backend='triton')
    ready=torch.cuda.Event();ready.record(model_stream);prediction_stream.wait_event(ready)
    delivery=PinnedGraphDelivery(prediction_stream,'setup',consumer=lambda *_:None)
    fixed={};rolling={};first=records[0]
    with torch.inference_mode():
        for layer in range(2,27):
            check_lease(job['lease_path']);guard()
            fixed_graph=PinnedAsyncGraph(history.index,gamma,layer,stream=prediction_stream,
                                         setup_ready=ready,delivery=delivery)
            fixed_graph.reset_request(first['id'],first['document_group']);fixed_graph.capture()
            roll_graph=RollingGraph(history.index,gamma,layer,stream=prediction_stream,setup_ready=ready)
            roll_graph.reset_request(first['id'],first['document_group']);roll_graph.capture()
            fixed[layer]=fixed_graph;rolling[layer]=roll_graph
    arena=StableGpuArena(model_stream)
    ctx=SharedTrialContext(torch=torch,model=model,tokenizer=tokenizer,spec=spec,modules=modules,
        gpu_history=history,cpu_history=None,graphs_a=fixed,graphs_b=fixed,arena=arena,delivery=delivery,
        cpu_pool=SimpleNamespace(transfer_stream=copy_stream),model_stream=model_stream,
        prediction_stream=prediction_stream,copy_stream=copy_stream,lease_path=job['lease_path'],
        revision=REVISION,diagnostic_source_sha256=sha_file(five_core_live.__file__))
    ctx.sink=EngineBridgeSink(CpuIdSink(),ctx);delivery.consumer=ctx.sink
    ctx.dispatch_source,ctx.dispatch_proof=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    ctx.rolling_executor=RollingExecutor(rolling,prediction_stream)
    engine,allocation=initialize_persistent_slots(ctx,layout,plan,cap,move,guard)
    guard();torch.cuda.synchronize();guard()
    setup={'model_proof':proof,'gpu_binding':binding,'gate_audit':gate_audit,
        'precision_settings':settings(),'runtime_precision':runtime_precision(),'history_native_gate_replay':replay,
        'history_requests':len(records),'history_index_bytes':history.offline_bytes,
        'history_coordinates':list(history.index.coordinates),
        'pinned_expert_bytes':pinned['pinned_expert_bytes'],'slots':slot_audit(ctx),
        'rolling_gpu_buffer_bytes':ctx.rolling_executor.gpu_storage_bytes,
        'rolling_pinned_buffer_bytes':ctx.rolling_executor.pinned_storage_bytes,
        'snapshot_bytes':arena.storage_bytes,'allocated_bytes':torch.cuda.memory_allocated(),
        'reserved_bytes':torch.cuda.memory_reserved(),
        'allocator_cap':vars(cap),'memory_plan':vars(plan),'native_dispatch_source':ctx.dispatch_source,
        'parameter_device_bytes':{str(device):sum(p.numel()*p.element_size() for p in model.parameters()
            if p.device==device) for device in {p.device for p in model.parameters()}},
        'sampled_target_not_hard_limit':True,'gpu_common_resources_shared':True}
    return ctx,layout,plan,cap,move,records,setup
