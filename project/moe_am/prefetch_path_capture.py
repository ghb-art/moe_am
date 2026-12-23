"""Diagnostic omission consumers for the existing causal input packet path.

``hooks`` keeps publication, borrowed sources and the bounded FIFO, but has
no GPU input consumer, D2H, CPU Tensor read or predictor. ``copy`` additionally
executes the original blocking-Event InputSlots.prepare before releasing CPU
packet views. Neither mode produces expert IDs or commits a history library.
These are diagnostic paths, never alternative prediction methods.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import inspect
import textwrap

PACKET_SHA256='dd24e4af36ffcb89cc5634f9653b42f008bf1fe75a65109cf9bb723606c51179'

PREDICTION="""                    value = self.predictor.first(target, packet.z)
                    ready = time.perf_counter_ns()
                    ids = value['ids']
                    if not isinstance(ids, list) or not all(type(x) is int for x in ids):
                        raise ValueError('Prediction IDs must be CPU-readable Python integers')
                    self.results.append({'step':packet.step,'layer':target,'stage':'first',
                        'enqueued_ns':packet.enqueue_ns,'worker_started_ns':start,
                        'cpu_result_ready_ns':ready,'queue_wait_ns':start-packet.enqueue_ns,
                        'ids':ids,'candidate':value.get('candidate'),
                        'fallback_reason':value.get('fallback_reason')})"""


def require(ok,message):
    if not ok:raise RuntimeError(message)


def actor_loop():
    """Retain original FIFO/error/accounting code, explicitly omit prediction.

    The original queue loop is mechanically restored and AST-compared after
    all declared substitutions. No synthetic predictor, route or ID is used.
    The two reveal calls and the prediction block are intentionally absent.
    """
    from .local_single_packet import PacketActor
    from .common import sha_file
    require(sha_file(inspect.getfile(PacketActor))==PACKET_SHA256,'Frozen packet actor changed')
    original=textwrap.dedent(inspect.getsource(PacketActor._run))
    edits=(
        ('def _run(self):','def capture_packets(self):'),
        ('self.predictor.begin_token(packet.step)','self.capture_begin(packet.step)'),
        ("(packet.kind == 'predict' and packet.z is None)",
         "(packet.kind == 'predict' and ((target == 2 and packet.z is None) or (target > 2 and packet.z is not None)))"),
        ("                self.predictor.reveal('ffn', target-2, packet.m)\n                self.predictor.reveal('a', target-1, packet.a)\n",
         '                # Diagnostic: no CPU reveal, predictor or online history.\n'),
        ('self.predictor.finish_token()','self.capture_finish()'),
        (PREDICTION,'                    self.capture_prediction()'),
        ("            if packet.kind != 'predict':",
         "            self.capture_release(packet)\n            if packet.kind != 'predict':"),
    )
    changed=original
    for before,after in edits:
        require(changed.count(before)==1,'Capture loop rewrite boundary changed')
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(edits):
        require(restored.count(after)==1,'Capture loop restoration boundary changed')
        restored=restored.replace(after,before,1)
    require(ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False),
            'Capture changed FIFO/errors/accounting beyond its declared omissions')
    namespace=dict(PacketActor._run.__globals__)
    exec(compile(changed,__file__+'<capture-packets>','exec'),namespace)
    return namespace['capture_packets']


def prepare():
    """Worker-init source preparation only; no math, threads, Tensor or CUDA."""
    return dict(actor_loop=actor_loop(),packet_source_sha256=PACKET_SHA256)


def _prepared(value):
    require(isinstance(value,dict) and value.get('packet_source_sha256')==PACKET_SHA256
        and callable(value.get('actor_loop'))
        and value['actor_loop'].__code__.co_filename==__file__+'<capture-packets>',
        'Use capture prepare() before the request')
    return value


def validate_packet(pool,packet):
    """Metadata-only counterpart of the original direct-input slot checks."""
    require(pool.active and packet.generation==pool.generation and type(packet.slot_index) is int
        and 0<=packet.slot_index<len(pool.packets) and pool.packets[packet.slot_index] is packet
        and type(packet.step) is int and 0<=packet.step<pool.max_steps,'Stale capture input packet')
    if packet.kind=='begin':
        require(packet.slot_index==packet.step*27 and packet.layer is None
            and packet.m is packet.a is packet.z is packet.ready is None,'Invalid capture begin slot')
        return
    require(packet.kind in ('predict','finish'),'Invalid capture input packet kind')
    target=packet.layer if packet.kind=='predict' else 27
    require(type(target) is int and 2<=target<=27 and (packet.kind!='predict' or target<27)
        and packet.slot_index==packet.step*27+(26 if target==27 else target-1)
        and packet.ready is not None,'Invalid capture target/producer event')
    require(target==2 or packet.z is None,'Capture later input must not resend residual')


def actor_type(ctx,mode,proof,*,prepared):
    """Build a small consumer type using the real PacketActor FIFO and finish."""
    from .local_single_packet import PacketActor
    from .local_single_cpu_actor import CachedLease
    from .cpu_incremental_input import _counts
    require(mode in ('hooks','copy'),'Unknown diagnostic omission mode')
    run_packets=_prepared(prepared)['actor_loop'];pool,arena=ctx.background_pool,ctx.arena
    execution_context=ctx.torch.inference_mode

    class CaptureActor(PacketActor):
        def __init__(self,predictor,input_pool,*,lease_path):
            require(predictor is None and input_pool is pool,'Capture has no predictor, core or ID sink')
            self.pool=pool;self.cached_lease=CachedLease(lease_path)
            self.capture_last_step=-1;self.capture_state=proof
            proof['actors']+=1
            cached=self.cached_lease
            def prepare_input(packet):
                cached.check()
                validate_packet(pool,packet)
                if mode=='copy':pool.prepare(packet)
                else:_counts(pool)
                if packet.kind!='begin':cached.check()
            PacketActor.__init__(self,None,prepare=prepare_input,lease_path=None,
                max_pending_bytes=64<<20,max_messages=8192)

        def _run(self):
            with execution_context():return run_packets(self)

        def capture_begin(self,step):
            require(type(step) is int and step==self.capture_last_step+1,
                    'Capture requires consecutive, fully completed Tokens')

        def capture_prediction(self):proof['predict_input_packets']+=1

        def capture_finish(self):
            self.capture_last_step=self._active_step
            proof['actual_tokens']+=1;proof['finish_packets']+=1

        def capture_release(self,packet):
            if packet.kind!='begin':
                target=packet.layer if packet.kind=='predict' else 27
                names=('m','a','z') if target==2 else ('m','a')
                if mode=='hooks':
                    # BorrowedArena permits only exact independent outputs
                    # produced on M. No P/GPU/CPU data consumer is introduced
                    # in hooks mode. Freeing owners therefore returns storage
                    # to its original allocation stream M; model operations
                    # already submitted on M retain their CUDA stream order.
                    # Do not wait on a producer Event or read Tensor values.
                    arena.release_sources(tuple(getattr(packet,name) for name in names))
                proof['logical_source_vectors']+=len(names)
                for name in ('m','a','z','ready'):object.__setattr__(packet,name,None)
            proof['packets']+=1

        def finish(self):
            rows,stats=PacketActor.finish(self)
            require(not rows and self.predictor is None and self._active_step is None
                and self._next_target is None and proof['actors']==1,'Capture produced a prediction or incomplete Token')
            tokens=proof['actual_tokens']
            require(proof['packets']==27*tokens and proof['predict_input_packets']==25*tokens
                and proof['finish_packets']==tokens and proof['logical_source_vectors']==53*tokens,
                'Capture input/commit coverage is incomplete')
            inputs=pool.stats();counts=_counts(pool)
            require(counts['d2h_packets']==(26*tokens if mode=='copy' else 0)
                and counts['d2h_logical_vectors']==(53*tokens if mode=='copy' else 0),
                'Capture D2H omission/original-copy accounting differs')
            proof['actual_D2H_logical_vectors']=counts['d2h_logical_vectors']
            proof['actor_closed']=True
            stats.update(inputs=inputs,capture=proof,forecasts=None,
                retained_snapshot_bytes_scope='Original conservative branch-byte admission accounting, not retained online history')
            return rows,stats

    return CaptureActor


@contextmanager
def installed(ctx,mode,*,prepared=None):
    """Inside original direct/Event scopes, before the capture-only request.

    The caller reuses the original observer, native-route capture and LRU,
    but constructs no CPU history request and passes predictor=None. Both
    modes must finish, retire the original pool and BorrowedArena, then exit.
    On failure the normal outer owner drains CUDA and terminates the worker;
    this scope never pretends an unknown lifetime has safely completed.
    """
    from . import cpu_background_actor as background,prefetch_direct_inputs as direct,prefetch_input_event as event
    require(mode in ('hooks','copy') and isinstance(ctx.arena,direct.BorrowedArena),
            'Capture requires a named omission mode and the original BorrowedArena')
    pool=ctx.background_pool
    require(not ctx.active and not pool.active and ctx.arena.request_id is None and not ctx.arena._live
        and pool.stream is ctx.prediction_stream and pool.stream.query(),
        'Install capture only between fully drained requests')
    require(Path(background.InputSlots.prepare.__code__.co_filename).resolve()==Path(event.__file__).resolve(),
            'Capture requires the unchanged original blocking-Event prepare')
    value=_prepared(prepared if prepared is not None else prepare())
    proof=dict(mode=mode,intentional_omission=True,no_prediction=True,forecasts=None,native_core_calls=None,
        no_online_key_or_value_commit=True,actors=0,actual_tokens=0,packets=0,predict_input_packets=0,
        finish_packets=0,logical_source_vectors=0,actual_D2H_logical_vectors=None,actor_closed=False,drained=False,
        no_GPU_input_consumer=mode=='hooks',no_CPU_tensor_read=mode=='hooks',no_producer_wait=mode=='hooks',
        hooks_lifetime='Exact borrowed independent M-stream allocations, only original model M consumer; no P or CPU data reader',
        original_FIFO_capacity=8192,original_producer_Events_and_slots=True,
        original_CachedLease_before_and_after_prepare=True,original_Event_copy=mode=='copy',
        new_tensor_payload_bytes=0,new_data_queues=0,new_threads=0,source_AST_reversion_verified=True,
        actor_binding_restored=False)
    before=background.BackgroundActor
    capture=actor_type(ctx,mode,proof,prepared=value)
    background.BackgroundActor=capture
    try:
        yield proof
        actor=ctx.last_gpu_actor
        require(type(actor) is capture and actor.capture_state is proof and actor.closed
            and not actor.worker.is_alive() and actor.error is None and not ctx.active and not pool.active
            and ctx.arena.request_id is None and not ctx.arena._live and pool.stream.query()
            and proof['actor_closed'],'Capture request/input/consumer lifecycle did not drain')
        proof['drained']=True
    finally:
        background.BackgroundActor=before;proof['actor_binding_restored']=True
