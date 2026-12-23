"""Optional postcopy actor/sink bridge; no model, worker or build on import.

Install inside the existing incremental, direct-input and blocking-Event
scopes, before one request. The caller MUST omit the old pre-prediction
source-z evaluator for this arm: source-z is constructed inside native math,
and this bridge's evaluator checks its returned real_state afterwards. The
ordinary observer, Packet FIFO, copy stream, lease checks and ID consumer are
retained. This file does not install itself or claim a measured model gain.
"""
from contextlib import contextmanager
from pathlib import Path
import ast,inspect,textwrap,time

PACKET_SHA256='dd24e4af36ffcb89cc5634f9653b42f008bf1fe75a65109cf9bb723606c51179'
REQUEST_SHA256='cdfce1ff65b9c558ec73f29979631e321b6ecf7a393fa93798eca911729e868c'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def actor_loop():
    """Derive the old queue/accounting/error loop with explicit small edits."""
    from .local_single_packet import PacketActor
    from .common import sha_file
    require(sha_file(inspect.getfile(PacketActor))==PACKET_SHA256,'Frozen original PacketActor changed')
    original=textwrap.dedent(inspect.getsource(PacketActor._run))
    replacements=(
        ('def _run(self):','def run_packets(self):'),
        ('self.predictor.begin_token(packet.step)',
         'self.predictor.begin_token(packet.step)\n                self.residual.begin_token(packet.step)'),
        ("(packet.kind == 'predict' and packet.z is None)",
         "(packet.kind == 'predict' and ((target == 2 and packet.z is None) or (target > 2 and packet.z is not None)))"),
        ("                self.predictor.reveal('ffn', target-2, packet.m)\n                self.predictor.reveal('a', target-1, packet.a)\n",''),
        ('self.predictor.finish_token()',
         'self.predictor.finish_token()\n                    self.residual.finish_token()'),
        ('value = self.predictor.first(target, packet.z)',
         "value = self.predictor.postcopy(target)\n                    self.residual.advance(target, value.get('real_state'))\n                    self.residual_audit_events = self.predictor.source_checks"),
    )
    changed=original
    for before,after in replacements:
        require(changed.count(before)==1,'Original packet-loop replacement boundary changed')
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(replacements):
        # The removed reveal fragment is restored at its unique old position.
        if not after:
            marker='                with self.lock:\n                    self.retained_bytes += packet.branch_bytes'
            require(restored.count(marker)==1,'Original retained-byte boundary changed')
            restored=restored.replace(marker,before+marker,1)
        else:restored=restored.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False),
            'Postcopy altered old FIFO/accounting/error semantics beyond declared edits')
    namespace=dict(PacketActor._run.__globals__);exec(compile(changed,__file__+'<derived-queue-loop>','exec'),namespace)
    return namespace['run_packets']


class ResidualPosition:
    """Honest protocol position, not an alias claiming old accept was called."""
    def __init__(self):self.step=self.current=self.next_target=None;self.last_step=-1
    def begin_token(self,step):
        if type(step) is not int or self.step is not None or step!=self.last_step+1:
            raise ValueError('Postcopy residual position requires consecutive complete Tokens')
        self.step,self.next_target,self.current=step,2,None
    def advance(self,target,real_state=None):
        if self.step is None or type(target) is not int or target!=self.next_target or not 2<=target<=26:
            raise ValueError('Postcopy real source position is missing, duplicated or out of order')
        # The core exports real_state ONLY in separate audit mode. Formal
        # runs keep no additional Tensor reference for this compatibility view.
        self.current=real_state;self.next_target+=1
    def finish_token(self):
        if self.step is None or self.next_target!=27:raise ValueError('Incomplete postcopy residual position')
        self.last_step=self.step;self.step=self.current=self.next_target=None
    def accept(self,*args,**kwargs):raise RuntimeError('Postcopy never calls the old real-residual accept path')


class SourceAudit:
    """Evaluator-owned true-z only; never attached to native predictor history."""
    def __init__(self,record,request_id,*,ranked=None):
        import torch
        if not isinstance(record,dict):raise ValueError('Postcopy source audit requires a matching evaluator record')
        truth=record.get('router_residual') if isinstance(record,dict) else None
        if (record.get('id')!=request_id or not isinstance(truth,torch.Tensor) or truth.device.type!='cpu'
                or truth.dtype!=torch.bfloat16 or truth.ndim!=3 or not 1<=truth.shape[0]<=64
                or tuple(truth.shape[1:])!=(26,2048)):
            raise ValueError('Postcopy smoke requires a separate matching native CPU source-z trace')
        self.truth=truth;self.checks=0;self.ranked=ranked;self.ranked_checks=0
    def check(self,step,target,value):
        import torch
        if (self.truth is None or type(step) is not int or not 0<=step<self.truth.shape[0]
                or type(target) is not int or not 2<=target<=26):raise ValueError('Invalid postcopy source-audit coordinate')
        actual=value.get('real_state')
        if (not isinstance(actual,torch.Tensor) or actual.device.type!='cpu' or actual.dtype!=torch.bfloat16
                or actual.numel()!=2048 or not torch.equal(actual.reshape(-1).view(torch.int16),self.truth[step,target-2].reshape(-1).view(torch.int16))):
            raise ValueError('Postcopy reconstructed real residual differs from independent native trace')
        self.checks+=1
        if self.ranked is not None:
            self.ranked.check(target,value);self.ranked_checks+=1
    def close(self):self.truth=None;self.ranked=None


class RankedGate:
    """Smoke-only original ranked router with zero-row views, shared W/gamma."""
    def __init__(self,history,module):
        from .cpu_native_core import _area
        self.native=module.Matcher(*history.numpy_blas)
        for target in history.layers:
            keys=history.keys[target]
            empty={name:tuple(value[:0] for value in keys[name]) for name in ('a','old')}
            empty.update(value_a=keys['value_a'][:0],value_m=keys['value_m'][:0])
            area=_area(empty,empty['value_a'])
            self.native.add_layer(target,*history.gate.layers[target],area,area)
    def check(self,target,value):
        state=value['state'];_,ids,finite=self.native.route(target,state,state,state,False)
        if not finite or list(value['ids'])!=ids.tolist():
            raise ValueError('Postcopy actual ordered6 differs from original ranked gamma Gate')


class PostcopySink:
    """One unchanged ctx.sink(metadata,ids) delivery after the actual CPU core."""
    def __init__(self,inner,sink,request_id,*,audit_callback=None,source_record=None,ranked=None):
        self.inner,self.sink,self.request_id,self.step=inner,sink,request_id,None
        self.audit_callback=audit_callback;self.source_checks=0
        self.source_audit=SourceAudit(source_record,request_id,ranked=ranked) if source_record is not None else None
        if (self.source_audit is None)!=(audit_callback is None):
            raise ValueError('Source-z audit and original prediction callback must both be smoke-only')
    def begin_token(self,step):self.inner.begin_token(step);self.step=step
    def postcopy(self,target):
        value=self.inner.postcopy_predict(target)
        if self.source_audit is not None:
            self.source_audit.check(self.step,target,value);self.source_checks=self.source_audit.checks
        self.sink(dict(request_id=self.request_id,decode_step=self.step,target_layer=target),value['ids'])
        if self.audit_callback is not None:self.audit_callback(self.step,target,'first',value)
        return value
    def finish_token(self):
        value=self.inner.finish_token();self.step=None;return value
    def first(self,*args,**kwargs):raise RuntimeError('Postcopy sink must not reenter old CpuSinkRequest.first')
    def reveal(self,*args,**kwargs):raise RuntimeError('Postcopy sink consumes completed D2H rows, never old reveal')
    def close_prepared(self):
        if self.source_audit is not None:self.source_audit.close()
        self.audit_callback=None


class NativeCallAudit:
    """Smoke only: actual entry/counter evidence, never formal instrumentation."""
    def __init__(self,native):self.native=native;self.calls=dict(postcopy_predict=0,finish_token=0,begin_token=0,end_request=0)
    def __getattr__(self,name):return getattr(self.native,name)
    def postcopy_predict(self,*args):self.calls['postcopy_predict']+=1;return self.native.postcopy_predict(*args)
    def finish_token(self,*args):self.calls['finish_token']+=1;return self.native.finish_token(*args)
    def begin_token(self,*args):self.calls['begin_token']+=1;return self.native.begin_token(*args)
    def end_request(self,*args):self.calls['end_request']+=1;return self.native.end_request(*args)


def validate_cpu_evidence(value):
    require(isinstance(value,dict) and value.get('passed') is True and value.get('cuda_initialized') is False
        and value.get('requests')==50 and value.get('events')==80000
        and value.get('baseline_verified_before_candidate') is True and value.get('true_sources_unchanged') is True
        and value.get('storage_unchanged') is True and value.get('sequential_online_regions') is True
        and value.get('common_input_store_geometry_only') is True and value.get('pinned_D2H_actor_model_verified') is False,
        'Completed postcopy full50 CPU numerical proof required; CPU geometry is not a live pinned proof')
    result=value.get('actual_calls',{}).get('postcopy',{})
    counts=result.get('actual_audit_internal_calls',{})
    wanted=dict(actual_audit_postcopy_calls=80000,actual_audit_residual_calls=80000,actual_audit_first_complete_calls=80000,
        actual_audit_finish_calls=3200,actual_audit_finite_batches=3150,actual_audit_finite_vectors=157500,actual_audit_real_input_vectors=169600)
    require(counts==wanted and result.get('actual_ready_input_vectors')==169600,
            'Actual postcopy CPU entry/source/finite counters are incomplete')


def _storage(value):
    return (value.untyped_storage().data_ptr(),value.untyped_storage().nbytes(),tuple(value.shape),str(value.dtype))


@contextmanager
def installed(ctx,*,module,cpu_evidence,audit=False,source_record=None,reference_module=None,prepared=None,enabled=True):
    """Enter after direct+Event scopes, before an actual one-layer request.

    Do not enter the old FirstComplete request scope or old source evaluator
    for this arm. The caller must drain GPU/D2H/H2D on any error and discard
    that worker. No cleanup call here pretends an unknown stream has drained.
    """
    if type(enabled) is not bool or type(audit) is not bool:raise ValueError('Explicit postcopy flags required')
    if not enabled:yield None;return
    validate_cpu_evidence(cpu_evidence)
    from . import cpu_postcopy_complete as core,cpu_background_actor as background,gamma_async_trial as trial
    from .cpu_incremental_actor import IncrementalActor
    from .local_single_packet import PacketActor
    from .local_single_cpu_actor import CachedLease
    from . import prefetch_input_event as event
    original_history=ctx.cpu_history;pool=ctx.background_pool
    require(not isinstance(original_history,core.FirstCompleteHistory),
            'Postcopy replaces the base request factory, never an active old FirstComplete scope')
    require(not ctx.active and not pool.active and ctx.arena.request_id is None and not ctx.arena._live
        and isinstance(pool,background.InputSlots) and pool.stream is ctx.prediction_stream,
        'Install postcopy only inside drained direct-input/Event scopes')
    require(Path(background.InputSlots.prepare.__code__.co_filename).resolve()==Path(event.__file__).resolve()
        and background.InputSlots.prepare.__name__=='prepare','Postcopy requires the original Event D2H prepare binding')
    original_actor,original_sink=background.BackgroundActor,trial.CpuSinkRequest
    require(issubclass(original_actor,IncrementalActor),'Postcopy requires original incremental observer/actor setup')
    require((source_record is not None)==audit,'Only smoke may carry an evaluator source trace')
    before_store=_storage(core.validate_pool(pool));source_cell=[source_record]
    ranked_cell=[RankedGate(original_history,reference_module or original_history.native_module) if audit else None]
    queue_core=dict(mechanism='one_native_postcopy_entry',old_residual_accept_applicable=False,
        old_residual_accept_calls=0,actual_pinned_input_store=True,cpu_store_data_ptr=before_store[0],
        cpu_store_bytes=before_store[1],input_vectors_per_token=53,true_handles_per_token=52,
        input_generation=None,native_binding_verified=False,audit_native_calls=None,audit_native_residual_calls=None,
        audit_native_source_vectors=None,audit_native_finite_batches=None,actual_delivered_predictions=None,
        source_residual_checks=0,audit_ranked_gate_checks=None,actual_D2H_logical_vectors=None,
        formal_counter_scope='Formal uses existing delivered-result/input accounting and protocol position; native math counters are smoke-only, never inferred from static counts.')
    proof=dict(enabled=True,mechanism='post_D2H_real_residual_and_first_complete',requests=0,retired_requests=0,
        request_audit_enabled=audit,actual_pinned_input_store=True,actor_bridge_installed=True,
        prediction_ids=6,prefetch_prefix=4,max_lead=1,input_vectors_per_token=53,true_handles_per_token=52,
        original_FIFO_capacity=8192,new_data_queues=0,new_threads=0,new_tensor_payload_bytes=0,
        original_lease_checks_before_and_after_D2H=True,CPU_ready_consumer_unchanged=True,
        old_residual_accept_calls=None,actual_native_calls=None,metadata=None,source_residual_checks=None,
        actual_ranked_gate_checks=None,queue_core=queue_core,
        original_input_store_unchanged=False,drained=False,actor_loop_derivation_verified=True,
        CPU_proof_scope='CPU geometry proof only; actual pinned/Copier/source/core smoke is required in this request',
        integration_requirements='Caller omits old pre-native evaluator and substitutes postcopy actual counters for old accept counters; request.end_request precedes input/arena retirement after actor and transport drain.')
    run_packets=(_prepared(prepared)['actor_loop'] if prepared is not None else actor_loop())

    class Request(core.PostcopyRequest):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);proof['requests']+=1
            require(type(self.native) is module.Matcher,'Postcopy request did not bind the actual compiled native type')
            queue_core['input_generation']=self.input_generation;queue_core['native_binding_verified']=True
            if audit:
                self.native=NativeCallAudit(self.native);proof['metadata']=dict(before=self.metadata_summary())
        def end_request(self):
            if audit:proof['metadata']['before_retirement']=self.metadata_summary()
            value=super().end_request();proof['retired_requests']+=1
            if audit:
                proof['metadata']['after_retirement']=self.metadata_summary();proof['actual_native_calls']=dict(self.native.calls)
                meta=proof['metadata']['before_retirement'];queue_core.update(audit_native_calls=dict(self.native.calls),
                    audit_native_residual_calls=meta['actual_audit_residual_calls'],
                    audit_native_source_vectors=meta['actual_audit_real_input_vectors'],
                    audit_native_finite_batches=meta['actual_audit_finite_batches'])
            self.current.clear();self.completed.clear();self.pool=None;self.input_generation=None
            return value

    class History(core.PostcopyHistory):
        def for_request(self,record,**kwargs):return Request(self,record,audit=audit)

    class Sink(PostcopySink):
        def __init__(self,*args,**kwargs):super().__init__(*args,source_record=source_cell[0],ranked=ranked_cell[0],**kwargs)

    class Actor(IncrementalActor):
        def __init__(self,predictor,input_pool,*,lease_path):
            require(type(predictor) is Sink and input_pool is pool,
                    'Postcopy actor requires its explicit sink; old evaluator/first wrappers must not intercept')
            self.pool=input_pool;self.cached_lease=CachedLease(lease_path);self.residual=ResidualPosition();self.residual_audit_events=0
            cached=self.cached_lease
            def prepare(packet):
                cached.check();input_pool.prepare(packet)
                if packet.kind!='begin':cached.check()
            PacketActor.__init__(self,predictor,prepare=prepare,max_pending_bytes=64<<20,max_messages=8192)
        def _run(self):
            import torch
            with torch.inference_mode():return run_packets(self)
        def finish(self):
            predictor=self.predictor
            try:
                rows,stats=super().finish()
                queue_core.update(actual_delivered_predictions=len(rows),source_residual_checks=self.residual_audit_events,
                    actual_D2H_logical_vectors=stats['inputs'].get('d2h_logical_vectors'),
                    audit_ranked_gate_checks=predictor.source_audit.ranked_checks if audit else None)
                # This same bounded dictionary is sealed by request.end_request
                # after actor.finish; raw output keeps the actual native audit.
                stats['postcopy_core']=queue_core
                return rows,stats
            finally:
                if not self.worker.is_alive() and isinstance(predictor,PostcopySink):predictor.close_prepared()

    wrapped=History(original_history,pool,module);proof['inventory']=wrapped.inventory()
    require(wrapped.base is original_history and wrapped.records is original_history.records
        and wrapped.keys is original_history.keys and wrapped.gate is original_history.gate,
        'Postcopy bridge replaced or copied historical keys/values/parameters')
    ctx.cpu_history=wrapped;background.BackgroundActor,trial.CpuSinkRequest=Actor,Sink
    error=None
    try:
        yield proof
        actor=ctx.last_gpu_actor
        require(ctx.cpu_history is wrapped and not ctx.active and not pool.active and ctx.arena.request_id is None
            and not ctx.arena._live and actor is not None and actor.closed and not actor.worker.is_alive()
            and actor.error is None and pool.stream.query(),'Postcopy request/input/transport consumers did not drain')
        require(proof['requests']==proof['retired_requests']==1,'Postcopy must construct and retire exactly one actual request')
        steps=actor.residual.last_step+1
        require(actor.residual.step is None and actor.residual.current is None and actor.residual.next_target is None,
                'Postcopy actor retained incomplete real residual state')
        proof['old_residual_accept_calls']=0;proof['source_residual_checks']=actor.residual_audit_events
        proof['actual_ranked_gate_checks']=queue_core['audit_ranked_gate_checks']
        if audit:
            require(proof['actual_native_calls']==dict(postcopy_predict=25*steps,finish_token=steps,begin_token=steps,end_request=1),
                    'Actual postcopy native entries did not cover every target/source commit')
            before,after=proof['metadata']['before_retirement'],proof['metadata']['after_retirement']
            expected=dict(actual_audit_postcopy_calls=25*steps,actual_audit_residual_calls=25*steps,
                actual_audit_first_complete_calls=25*steps,actual_audit_finish_calls=steps,
                actual_audit_finite_batches=max(0,steps-1),actual_audit_finite_vectors=50*max(0,steps-1),
                actual_audit_real_input_vectors=53*steps)
            require(all(before[k]==v for k,v in expected.items()) and before['published_tokens']==steps
                and before['online_tensor_handles']==52*steps and actor.residual_audit_events==25*steps
                and proof['actual_ranked_gate_checks']==25*steps
                and after['input_store_bytes']==after['borrowed_input_store_tensor_handles']==after['online_tensor_handles']==after['offline_tensor_handles']==0,
                    'Postcopy smoke failed true-source/finite/history/handle-retirement coverage')
        else:require(actor.residual_audit_events==0,'Source-z evaluator leaked into formal timing')
        require(_storage(pool.storage)==before_store,'Postcopy changed original input-store storage or capacity')
        proof['original_input_store_unchanged']=True;proof['drained']=True
    except BaseException as exc:
        error=exc;raise
    finally:
        source_cell[0]=None;ranked_cell[0]=None
        background.BackgroundActor,trial.CpuSinkRequest=original_actor,original_sink;ctx.cpu_history=original_history
        if error is not None and not proof['drained']:
            error.add_note('Postcopy failed request retained evidence; original outer owner must drain GPU/D2H/H2D and terminate this worker, never reuse unknown state.')


def request_body():
    """Only move CPU end_request ahead of pool/arena retirement after drain."""
    from . import prefetch_fused_live as sealed
    from .common import sha_file
    require(sha_file(sealed.__file__)==REQUEST_SHA256,'Frozen shared request body changed')
    original=textwrap.dedent(inspect.getsource(sealed._run))
    before="""ctx.background_pool.end_request(actor)
            ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])
            request.end_request();ctx.release();arb=ctx.sink.arbiter"""
    after="""request.end_request()
            ctx.background_pool.end_request(actor)
            ctx.arena.end_request(steps,actor=actor,consumer_streams=[C])
            ctx.release();arb=ctx.sink.arbiter"""
    require(original.count(before)==1,'Original CPU/pool/arena retirement boundary changed')
    changed=original.replace(before,after,1);restored=changed.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False),
            'Postcopy changed more than the declared CPU retirement order')
    namespace=dict(sealed._run.__globals__);exec(compile(changed,__file__+'<same-request-new-retire-order>','exec'),namespace)
    return namespace['_run']


def prepare():
    """Explicit small worker-init code preparation; no data/threads/build."""
    return dict(actor_loop=actor_loop(),request_body=request_body(),packet_source_sha256=PACKET_SHA256,
                request_source_sha256=REQUEST_SHA256)


def _prepared(value):
    require(isinstance(value,dict) and value.get('packet_source_sha256')==PACKET_SHA256
        and value.get('request_source_sha256')==REQUEST_SHA256 and callable(value.get('actor_loop'))
        and callable(value.get('request_body')),'Use postcopy prepare() once outside request timing')
    return value


def run(ctx,*args,postcopy=False,prepared=None,**kwargs):
    """Baseline uses the sealed wrapper; only postcopy changes retire order."""
    from . import prefetch_fused_live as sealed
    if not postcopy:return sealed.run(ctx,*args,**kwargs)
    from .prefetch_fused_observer import installed as fused_observer
    body=_prepared(prepared)['request_body'] if prepared is not None else request_body()
    with fused_observer():return body(ctx,*args,**kwargs)
