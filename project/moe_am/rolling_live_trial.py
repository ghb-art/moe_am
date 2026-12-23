"""One real request for the three cache policies (experimental, guarded)."""
import contextlib
import time
from collections import Counter

from .common import check_lease


@contextlib.contextmanager
def arbiter_policy(mode):
    """Scoped to the experiment process; never alters the platform service."""
    from . import local_prefetch_13g_runtime_v2 as runtime
    from .rolling_arbiter_live import FixedLiveArbiter,LiveRollingArbiter
    original=runtime.PrefetchArbiter
    runtime.PrefetchArbiter=LiveRollingArbiter if mode=='rolling' else FixedLiveArbiter
    try:yield
    finally:runtime.PrefetchArbiter=original


@contextlib.contextmanager
def drain_failed_rolling_request(ctx,actor):
    """Stop the failed predictor before the cache context releases its leases."""
    try:
        yield
    except BaseException as error:
        try:
            actor.abort(timeout=15.)
            for stream in (ctx.model_stream,ctx.prediction_stream,ctx.copy_stream):
                stream.synchronize()
            if ctx.active:ctx.release()
        except BaseException as cleanup:
            error.add_note('Rolling request drain failed; worker must exit: '+repr(cleanup))
        raise


def run(ctx,layout,plan,cap,move,guard,row,*,mode,maximum=65,expected=None,audit=False,
        record_versions=False):
    """Return native output and prediction/cache observations for one request.

    This integration is not an acceptance receipt: the caller must compare
    all three methods and run actual-branch smoke before publishing results.
    """
    import torch
    from .adapters import input_device,reset_request_state
    from .collector import generation_config
    from .gamma_13g_dispatch_v2 import LruDispatchHooks
    from .gamma_13g_trial_v2 import CpuIdSink,NativeGateCapture
    from .gamma_async_lifecycle import PinnedGraphRequest,rebind_graphs,stable_graph_observer_class
    from .history_live_b import PureDecodeObserver
    from .local_cross_layer_request import _stop_reason
    from .local_prefetch_13g_runtime_v2 import install_persistent_lru
    from .local_single_graph_live import PacketLedger,make_graph_actor
    from .rolling_actor import RollingActor
    from .rolling_observer import RollingObserver
    from .rolling_sink import RollingSink
    from .history_capture_v2 import HistoryObserver,assemble

    if mode not in ('demand','fixed','rolling') or not 2<=maximum<=65:
        raise ValueError('Invalid live request mode')
    rid=row['id']; request_group=row['document_group']; started=time.perf_counter_ns()
    check_lease(ctx.lease_path);ctx.claim()
    actor=observer=ledger=None;cache_state=None;error=None;queue=None;stale=[];deadline_lock_wait_ns={}
    fixed_results={}
    first_seen={}; completed_versions={}
    lead_counts=Counter()
    version_vectors=[];version_metadata=[]
    fixed_states={}
    M,P=ctx.model_stream,ctx.prediction_stream
    try:
        ctx.sink.inner=RollingSink() if mode=='rolling' else CpuIdSink()
        ctx.sink.reset(rid)
        ids=ctx.tokenizer.encode(row['prompt'],add_special_tokens=True,truncation=False)
        if ids!=row['input_ids'] or not 1<=len(ids)<=512:
            raise ValueError('Live input differs from frozen complete prompt')
        inputs=torch.tensor([ids],dtype=torch.long,device=input_device(ctx.model))
        reset_request_state(ctx.model);torch.manual_seed(17)
        if mode=='demand':
            observer=PureDecodeObserver(ctx.model,ctx.lease_path)
        elif mode=='fixed':
            previous=getattr(ctx,'last_fixed_actor',None)
            rebind_graphs(list(ctx.graphs_b.values()),ctx.delivery,P,request_id=rid,mode='async',
                          previous_actor=previous)
            ctx.arena.begin_request(rid);P.wait_stream(M)
            def fixed_audit(step,layer,stage,value):
                if stage!='first' or (step,layer) in fixed_states:raise ValueError('Duplicate fixed audit')
                fixed_states[(step,layer)]=value['state'].detach().to('cpu',copy=True)
            predictor=PinnedGraphRequest(ctx.graphs_b,ctx.gpu_history.index.coordinates,rid,
                request_group,execution_context=torch.inference_mode,
                audit_callback=fixed_audit if record_versions else None)
            ledger=PacketLedger(rid,int(M.cuda_stream))
            actor=make_graph_actor(predictor,P,ledger,lease_path=ctx.lease_path,
                                  max_pending_bytes=64<<20,max_messages=8192)
            base=stable_graph_observer_class()
            class FixedObserver(base):
                def __enter__(self):
                    # The worker already audited unhooked model dispatch at
                    # build time. These request-scoped audit/deadline hooks are
                    # intentionally present before the observer is installed.
                    from .local_single_async import SingleDecodeObserver
                    from .local_single_no_clone import _hook_snapshot
                    self.source_receipt=ctx.dispatch_source;self._dispatch_proof=ctx.dispatch_proof
                    self._actor_check()
                    SingleDecodeObserver.__enter__(self)
                    self._expected_hooks=_hook_snapshot(self.model)
                    return self
            observer=FixedObserver(ctx.model,ctx.spec,ctx.modules,actor,
                target_layers=tuple(range(2,27)),prediction_stream=P,revision=ctx.revision,
                lease_path=ctx.lease_path,diagnostic_source_sha256=ctx.diagnostic_source_sha256,
                audit_snapshots=False,ledger=ledger,arena=ctx.arena)
            ctx.last_fixed_actor=actor;ctx.last_gpu_actor=actor
        else:
            executor=ctx.rolling_executor;executor.bind_request(rid,request_group)
            ctx.arena.begin_request(rid);P.wait_stream(M)
            def deliver(job,result,*,accepted,launch_ns,ready_ns,trigger_ns):
                if record_versions:
                    version_vectors.append(torch.stack([result[name].tensor.detach().to('cpu',copy=True)
                                                        for name in ('state','attention','moe')]))
                    pair=result['pair']
                    version_metadata.append([job.token,job.target,job.version,int(accepted),pair.area,
                                             pair.index,pair.reason,launch_ns,ready_ns])
                key=(job.token,job.target)
                first_seen.setdefault(key,{'ids':tuple(result['ids']),'ready_ns':ready_ns,
                                           'launch_ns':launch_ns,'trigger_ns':trigger_ns,'accepted':accepted})
                completed_versions[key]=completed_versions.get(key,0)+1
                if accepted:
                    with actor.lock:
                        current=max(actor.deadline_layers[job.token],default=1)
                    lead_counts[(job.target,max(0,job.target-current))]+=1
                    ctx.sink({'request_id':rid,'decode_step':job.token,'target_layer':job.target,
                              'version':job.version,'ready_ns':ready_ns,'launch_ns':launch_ns},
                             list(result['ids']))
                else:
                    stale.append((job.token,job.target,job.version))
            def invalidate(step,target,version):
                arb=ctx.sink.arbiter
                if arb is None:raise RuntimeError('Missing live cache arbiter')
                arb.invalidate(step,target,version)
            actor=RollingActor(rid,launch=executor.launch,await_result=executor.await_result,
                commit=executor.commit,deliver=deliver,invalidate=invalidate,release=lambda _:None,
                acknowledge=executor.acknowledge,shutdown=executor.close,lease_path=ctx.lease_path)
            observer=RollingObserver(ctx.model,ctx.spec,ctx.modules,actor,target_layers=tuple(range(2,27)),
                                     lease_path=ctx.lease_path,arena=ctx.arena)
            ctx.last_gpu_actor=actor
        def actor_check(observed,method,owner):
            if mode=='demand':return
            if (observed.actor is not actor or actor.worker.ident in (None,owner)
                    or not actor.worker.is_alive() or actor.closed):
                raise RuntimeError('Prediction actor identity differs')
        cache_mode='demand' if mode=='demand' else 'prefetch'
        with arbiter_policy(mode),torch.inference_mode(),contextlib.ExitStack() as stack:
            # This prehook runs before all existing Gate prehooks. The cache's
            # own hook later acknowledges the same boundary without launching
            # an already-late prefetch.
            def early(layer):
                def hook(_module,_args):
                    if observer.phase!='decode':return
                    step=getattr(observer,'step',None)
                    if step is None:step=observer.calls-2
                    arb=ctx.sink.arbiter
                    if arb is None:raise RuntimeError('Native Gate has no live cache arbiter')
                    if mode=='rolling':actor.close_gate(step,layer)
                    arb.close_early(step,layer)
                return hook
            for layer in range(2,27):
                handle=ctx.modules[layer][2].gate.register_forward_pre_hook(early(layer),prepend=True)
                stack.callback(handle.remove)
            trace=HistoryObserver(ctx.model,ctx.spec,ctx.modules,len(ids),lease_path=ctx.lease_path,
                                  validate_residual=True,chunk_steps=16) if audit else None
            if trace is not None:stack.enter_context(trace)
            stack.enter_context(observer)
            native=stack.enter_context(NativeGateCapture(torch,ctx.model,ctx.modules,observer,ctx.native_ids,M))
            stack.enter_context(LruDispatchHooks(ctx.model,ctx.dispatch_proof,observer,
                'Pure' if mode=='demand' else 'B-A',actor_check=actor_check))
            cache_state=stack.enter_context(install_persistent_lru(ctx,layout,plan,cap,move,guard,
                                                                    mode=cache_mode,request_id=rid))
            if mode=='rolling':stack.enter_context(drain_failed_rolling_request(ctx,actor))
            output=ctx.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                      generation_config=generation_config(ctx.model,maximum))
            generated=output.sequences[0,len(ids):].detach().cpu().tolist()
            M.synchronize();model_done=time.perf_counter_ns()
            text=ctx.tokenizer.decode(generated,skip_special_tokens=True);text_ready=time.perf_counter_ns()
            steps=max(0,len(generated)-1)
            if trace is not None:
                trace.flush()
                if trace.route_checks!=steps*26 or trace.residual_checks!=steps*27*2:
                    raise ValueError('Native audit branch/residual/route coverage differs')
                audit_tensors=assemble(trace,ctx.spec,generated,len(ids))
            else:audit_tensors=None
            if actor is not None:
                if mode=='fixed':
                    actor_rows,queue=actor.finish();ledger.complete();P.synchronize()
                    fixed_results={(value['step'],value['layer']):value for value in actor_rows}
                else:
                    queue=actor.finish();P.synchronize()
                    deadline_lock_wait_ns=dict(actor.deadline_lock_wait_ns)
                ctx.arena.end_request(steps,actor=actor,consumer_streams=[P])
            ctx.release()
            arb=ctx.sink.arbiter
            if arb is None:raise RuntimeError('No cache request was bound')
            demand=list(arb.demand_events);at_gate=dict(arb.at_gate_events);first=dict(arb.first)
            gate_ns=dict(arb.gate_ns);revisions=dict(arb.revisions)
            arbiter_counts={'cancelled':arb.cancelled,'coalesced':arb.coalesced,
                            'prefetch_origins':len(arb.origins),'used_origins':len(arb.used_origins)}
            origins=[{'layer':key[0][0],'expert':key[0][1],'generation':key[1],
                      'prediction_origin':origin,'used_before_end':key in arb.used_origins,
                      'old_version_at_gate':(None if at_gate.get((origin[0],origin[1])) is None else
                          origin[2]<at_gate[(origin[0],origin[1])]['version'])}
                     for key,origin in arb.origins.items()]
            if mode=='rolling':
                first_ready=first_seen
                revisions=completed_versions
            elif mode=='fixed':
                first_ready={key:{'ids':tuple(value['ids']),'ready_ns':value['cpu_id_ready_ns'],
                                  'launch_ns':fixed_results[key]['worker_started_ns'],
                                  'trigger_ns':fixed_results[key]['enqueued_ns'],
                                  'queue_wait_ns':fixed_results[key]['queue_wait_ns']}
                             for key,value in ctx.delivery.records.items()}
                for (step,target),value in first_ready.items():
                    current=max((l for (t,l),ns in gate_ns.items() if t==step and ns<=value['ready_ns']),default=1)
                    if value['ready_ns']<gate_ns.get((step,target),0):
                        lead_counts[(target,max(0,target-current))]+=1
                if record_versions:
                    if audit_tensors is None or len(fixed_states)!=steps*25:
                        raise ValueError('Fixed prediction-vector audit is incomplete')
                    for (step,layer),item in sorted(ctx.delivery.records.items()):
                        area,index,reason=item['area'],item['index'],item['reason']
                        if reason==0 and area==0:
                            candidate,u=ctx.gpu_history.index.coordinates[index]
                            source=ctx.gpu_history.records[candidate]
                            aa,mm=source['a'][u,layer],source['ffn'][u,layer-1]
                        elif reason==0 and area==1:
                            aa,mm=audit_tensors['a'][index,layer],audit_tensors['ffn'][index,layer-1]
                        elif area==-1:
                            aa=mm=torch.zeros(2048,dtype=torch.bfloat16)
                        else:raise ValueError('Fixed audit selected an invalid candidate')
                        version_vectors.append(torch.stack((fixed_states[step,layer],aa,mm)))
                        version_metadata.append([step,layer,0,1,area,index,reason,
                                                 item['cpu_copy_submit_ns'],item['cpu_id_ready_ns']])
            else:first_ready={}
            evictions=list(arb.prefetch_evictions);ctx.sink.release(expected_predictions=
                0 if mode=='demand' else ctx.sink.inner.count)
            # Model hooks, cache lease, transfers and prediction actor must all
            # be retired before the measured request-complete boundary.
            stack.close()
            completed=time.perf_counter_ns()
            actual_tensor=ctx.native_ids[:steps].detach().cpu()
            native.validate(actual_tensor,steps)
            actual=actual_tensor.tolist()
            prefill_start=getattr(observer,'prefill_start_ns',None)
            decode_start=(getattr(observer,'first_ready_ns',None) or
                          getattr(observer,'decode_start_ns',None))
            prefill_ns=(None if prefill_start is None else
                        (decode_start if decode_start is not None else model_done)-prefill_start)
            decode_ns=None if decode_start is None else model_done-decode_start
            gpu_prefill_start=(getattr(observer,'prefill_start_event',None) or
                               getattr(observer,'prefill_gpu_start',None))
            gpu_prefill_end=(getattr(observer,'prefill_end_event',None) or
                             getattr(observer,'prefill_gpu_end',None))
            prefill_gpu_ms=(None if gpu_prefill_start is None or gpu_prefill_end is None else
                            float(gpu_prefill_start.elapsed_time(gpu_prefill_end)))
            if observer.calls!=len(generated):raise ValueError('Decode forward count differs from generated IDs')
            if expected is not None and (generated!=expected['generated_token_ids'] or actual!=expected['native_ids']):
                raise ValueError('Prediction changed real generation or native expert selections')
            stop=_stop_reason(generated,ctx.model.generation_config.eos_token_id,maximum)
            if expected is not None and stop!=expected['stop_reason']:
                raise ValueError('Prediction changed natural stop reason')
            versions=(None if not record_versions else {
                'vectors':torch.stack(version_vectors) if version_vectors else
                          torch.empty((0,3,2048),dtype=torch.bfloat16),
                'metadata':torch.tensor(version_metadata,dtype=torch.int64).reshape(-1,9)})
            return {'request_id':rid,'dataset':row['dataset'],'source_dataset':row['source_dataset'],
                'mode':mode,'generated_token_ids':generated,'stop_reason':stop,'native_ids':actual,
                'decode_steps':steps,'request_start_ns':started,'request_wall_ns':completed-started,'text_ready_ns':text_ready-started,
                'model_done_ns':model_done-started,'tail_drain_ns':completed-text_ready,
                'prefill_wall_ns':prefill_ns,'prefill_gpu_ms':prefill_gpu_ms,'decode_wall_ns':decode_ns,
                'input_token_count':len(ids),'output_text':text,'queue':queue,'stale_count':len(stale),
                'cache_stats':cache_state['cache_stats'],'transfers':cache_state['transfer_records'],
                'demand_events':demand,'at_gate':at_gate,'first':first,'first_ready':first_ready,'gate_ns':gate_ns,
                'revisions':revisions,'arbiter_counts':arbiter_counts,
                'prefetch_evictions':evictions,'prefetch_origins':origins,'audit_tensors':audit_tensors,
                'audit_versions':versions,
                'deadline_lock_wait_ns':deadline_lock_wait_ns,
                'lead_by_layer':[{'layer':l,'lead_layers':lead,'count':n}
                                 for (l,lead),n in sorted(lead_counts.items())]}
    except BaseException as exc:
        error=exc
        raise
    finally:
        if ctx.active:ctx.release()
