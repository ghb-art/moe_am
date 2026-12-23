"""Load one 13 GB model and only the requested predictor's state."""
import threading
import time


class Context:
    def claim(self):
        if self.active or threading.get_ident() != self.owner:
            raise RuntimeError('Only the model owner may execute a request')
        self.active = True

    def release(self):
        self.active = False


def build(job, guard):
    import torch
    from .common import sha_file
    from .cuda_driver_uuid import verify_current_cuda_uuid
    from .deepseek_13gb_assembly_v2 import configure_allocator_cap, load_fixed_deepseek_cpu, move_nonrouted_to_cuda
    from .deepseek_13gb_local_prefetch import verify_gatebank_against_native
    from .gamma_13g_experiment_v2 import REVISION, _prior, _probe, memory_plan, validate_plan
    from .gamma_async_lifecycle import StableGpuArena, FullRequestPinnedPool, PinnedGraphDelivery, PinnedAsyncGraph
    from .gamma_async_trial import CpuIdSink
    from .history_capture_v2 import GateBank, validate_architecture
    from .joint_adapters import decoder_spec
    from .local_prefetch_13g_pinned import pin_routed_parameters
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink, initialize_persistent_slots, slot_audit
    from .local_single_no_clone_v2 import audit_model_v2
    from . import five_core_live

    mode=job['mode']
    if mode not in ('demand','gpu','cpu') or torch.__version__ != '2.11.0+cu130' or torch.get_num_threads()!=4:
        raise ValueError('Pinned runtime, four CPU threads and a known method required')
    start=time.perf_counter();plan=memory_plan();validate_plan(plan);probe=_probe()
    cap=configure_allocator_cap(torch,'cuda:0',plan,admitted=True,expected_torch_git=probe['torch_git_commit'])
    torch.cuda.current_stream(device='cuda:0');torch.cuda.synchronize()
    binding=verify_current_cuda_uuid(torch,guard.latest['uuid'])
    if cap.physical_bytes!=probe['device_total_bytes'] or binding['cuda_uuid']!=probe['cuda_uuid']:
        raise ValueError('The allocator probe device differs')
    torch.manual_seed(17)
    model,tokenizer,layout,proof=load_fixed_deepseek_cpu(job['model_path'],revision=REVISION,
                                                         plan=plan,allocator_receipt=cap)
    pinned=pin_routed_parameters(model,layout,observe=guard)
    move=move_nonrouted_to_cuda(model,layout,'cuda:0',plan=plan,allocator_receipt=cap,observe=guard)
    spec,modules=decoder_spec(model,'deepseek');validate_architecture(model,spec,modules)
    model_seconds=time.perf_counter()-start
    start=time.perf_counter();records,prepared,source,precision,reference=_prior(job)
    M=torch.cuda.current_stream();P=torch.cuda.Stream();C=torch.cuda.Stream()
    ctx=Context();ctx.active=False;ctx.owner=threading.get_ident();ctx.torch=torch
    ctx.model,ctx.tokenizer,ctx.spec,ctx.modules=model,tokenizer,spec,modules
    ctx.model_stream,ctx.prediction_stream,ctx.copy_stream=M,P,C
    ctx.lease_path,ctx.revision=job['lease_path'],REVISION
    ctx.diagnostic_source_sha256=sha_file(five_core_live.__file__)
    ctx.last_gpu_actor=ctx.last_fixed_actor=None
    ctx.gpu_history=ctx.cpu_history=ctx.arena=ctx.delivery=ctx.cpu_pool=None
    ctx.graphs_a=ctx.graphs_b={}
    gate_audit=None
    if mode=='cpu':
        from .cpu_prefetch_core import CpuHistory
        from .gamma_async_cpu_index import CpuGammaGate
        from .local_single_cpu_core import CpuGateBank
        ctx.cpu_history=CpuHistory(records,CpuGammaGate(CpuGateBank.from_checkpoint(job['model_path'])),
                                   lease_path=job['lease_path'])
        ctx.arena=StableGpuArena(M)
        ctx.cpu_pool=FullRequestPinnedPool(transfer_stream=C,observer_token=object())
    elif mode=='gpu':
        from .local_first_rms_gate_proxy_v1 import PredictionGateBank
        from .local_single_final_adapter import FinalHistory
        bank=GateBank.from_checkpoint(job['model_path'],device='cuda:0')
        gate_audit=verify_gatebank_against_native(model,bank,observe=guard)
        gamma=PredictionGateBank(bank,'gamma_only',model=model)
        ctx.gpu_history=FinalHistory(records,bank,layers=tuple(range(2,27)),capacity=64,
                                     lease_path=job['lease_path'],backend='triton')
        ready=torch.cuda.Event();ready.record(M);P.wait_event(ready)
        ctx.delivery=PinnedGraphDelivery(P,'setup',consumer=lambda *_:None)
        graphs={};first=records[0]
        with torch.inference_mode():
            for layer in range(2,27):
                guard()
                graph=PinnedAsyncGraph(ctx.gpu_history.index,gamma,layer,stream=P,
                                        setup_ready=ready,delivery=ctx.delivery)
                graph.reset_request(first['id'],first['document_group']);graph.capture();graphs[layer]=graph
        ctx.graphs_a=ctx.graphs_b=graphs
        ctx.arena=StableGpuArena(M)
    ctx.sink=EngineBridgeSink(CpuIdSink(),ctx)
    if ctx.delivery is not None:ctx.delivery.consumer=ctx.sink
    with torch.cuda.stream(M):ctx.native_ids=torch.empty((64,26,6),dtype=torch.int64,device=M.device)
    ctx.dispatch_source,ctx.dispatch_proof=audit_model_v2(model,spec,modules,revision=REVISION,torch=torch)
    engine,allocation=initialize_persistent_slots(ctx,layout,plan,cap,move,guard)
    torch.cuda.synchronize();guard()
    setup={'mode':mode,'model_load_seconds':model_seconds,'history_setup_seconds':time.perf_counter()-start,
           'model_proof':proof,'prior':reference,'binding':binding,'precision':precision,
           'source':source,'native_gate_audit':gate_audit,'pinned_expert_bytes':pinned['pinned_expert_bytes'],
           'slots':slot_audit(ctx),'allocation':allocation,
           'gpu_history_bytes':None if ctx.gpu_history is None else ctx.gpu_history.offline_bytes,
           'cpu_gate_bytes':None if ctx.cpu_history is None else ctx.cpu_history.gate.bank.storage_bytes(),
           'gpu_snapshot_bytes':0 if ctx.arena is None else ctx.arena.storage_bytes,
           'pinned_snapshot_bytes':0 if ctx.cpu_pool is None else ctx.cpu_pool.storage.untyped_storage().nbytes(),
           'gpu_allocated_bytes':torch.cuda.memory_allocated(),'gpu_reserved_bytes':torch.cuda.memory_reserved(),
           'sampled_target_not_hard_limit':True}
    return ctx,layout,plan,cap,move,records,prepared,setup
