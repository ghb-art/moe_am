"""Optional C SimpleQueue backend for the existing Postcopy packet actor.

The one original Queue is replaced at construction, before worker.start.
The original external admission lock,8192-message/64MiB accounting,FIFO,
sentinel,error handling and worker.join stay in place. Only unused task_done
calls disappear. This is not a GIL-free worker or a measured performance win.
Import/prepare create no actor, queue, Tensor, thread, Event or CUDA object.
"""
from contextlib import contextmanager
from types import FunctionType
import _queue
import ast
import inspect
import queue
import textwrap

POSTCOPY_SHA256='4623903ee5f0470d5942c81035d3e26ca19a3a7b8f2950bdd1d8a3d78be1b02e'
PACKET_SHA256='dd24e4af36ffcb89cc5634f9653b42f008bf1fe75a65109cf9bb723606c51179'
TASK_SENTINEL='            self.q.task_done()\n            return'
NO_TASK_SENTINEL='            # SimpleQueue sentinel has no unfinished-task counter.\n            return'
TASK_PACKET='            self.q.task_done()\n'
NO_TASK_PACKET='            # SimpleQueue consumed packet has no unfinished-task counter.\n'


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _sources():
    from . import prefetch_postcopy_live as postcopy,local_single_packet as packet
    from .common import sha_file
    require(sha_file(postcopy.__file__)==POSTCOPY_SHA256 and sha_file(packet.__file__)==PACKET_SHA256,
            'Frozen Postcopy/PacketActor source changed')
    require(queue.SimpleQueue is _queue.SimpleQueue and queue.SimpleQueue.__module__=='_queue',
            'This candidate requires the actual CPython C SimpleQueue backend')
    return postcopy,packet


def _replace(source,before,after):
    require(source.count(before)==1,'Native-queue source rewrite boundary changed')
    return source.replace(before,after,1)


def _ast_equal(left,right):
    return ast.dump(ast.parse(left),include_attributes=False)==ast.dump(ast.parse(right),include_attributes=False)


def actor_loop():
    """Derive actual Postcopy math loop with only its two task_done omitted."""
    postcopy,_=_sources()
    original=textwrap.dedent(inspect.getsource(postcopy.actor_loop))
    before='    changed=original\n'
    after=('    replacements += ((TASK_SENTINEL,NO_TASK_SENTINEL),(TASK_PACKET,NO_TASK_PACKET))\n'
           '    changed=original\n')
    changed=_replace(original,before,after)
    require(_ast_equal(_replace(changed,after,before),original),
            'Native queue changed the original Postcopy factory beyond task accounting')
    namespace=dict(postcopy.actor_loop.__globals__,__file__=__file__,TASK_SENTINEL=TASK_SENTINEL,
        NO_TASK_SENTINEL=NO_TASK_SENTINEL,TASK_PACKET=TASK_PACKET,NO_TASK_PACKET=NO_TASK_PACKET)
    exec(compile(changed,__file__+'<SimpleQueue-actor-factory>','exec'),namespace)
    return namespace['actor_loop']()


def actor_initializer():
    """Construct only the replacement queue, before the original worker starts."""
    _,packet=_sources();original=textwrap.dedent(inspect.getsource(packet.PacketActor.__init__))
    changed=_replace(original,'queue.Queue()','queue.SimpleQueue()')
    require(_ast_equal(_replace(changed,'queue.SimpleQueue()','queue.Queue()'),original),
            'Native queue changed thread start, bounds or actor initialization')
    namespace=dict(packet.PacketActor.__init__.__globals__)
    exec(compile(changed,__file__+'<SimpleQueue-init>','exec'),namespace)
    return namespace['__init__']


def prepare():
    """Explicit worker-init code preparation, no queue allocation or execution."""
    postcopy,_=_sources();value=postcopy.prepare()
    value.update(actor_loop=actor_loop(),actor_initializer=actor_initializer(),
        native_queue_postcopy_sha256=POSTCOPY_SHA256,native_queue_packet_sha256=PACKET_SHA256)
    return value


def _prepared(value):
    postcopy,_=_sources();postcopy._prepared(value)
    require(value.get('native_queue_postcopy_sha256')==POSTCOPY_SHA256
        and value.get('native_queue_packet_sha256')==PACKET_SHA256
        and value['actor_loop'].__code__.co_filename==__file__+'<derived-queue-loop>'
        and callable(value.get('actor_initializer'))
        and value['actor_initializer'].__code__.co_filename==__file__+'<SimpleQueue-init>',
        'Use actual native_queue.prepare(), without forging original function provenance')
    return value


def private_postcopy_scope():
    """Use original generator code with only its prepared validator rebound.

    contextmanager's public wrapper has contextlib globals. Unwrap it before
    copying the scientific generator's environment, preserving package imports,
    helper identities, keyword defaults and every original lifecycle check.
    """
    postcopy,_=_sources();original=inspect.unwrap(postcopy.installed)
    namespace=dict(original.__globals__,_prepared=_prepared)
    selected=FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    selected.__kwdefaults__=dict(original.__kwdefaults__ or {})
    return contextmanager(selected)


@contextmanager
def initializer_scope(prepared):
    """Restore the original class binding after the joined request boundary."""
    _,packet=_sources();value=_prepared(prepared);original=packet.PacketActor.__init__
    require(original.__code__.co_filename==packet.__file__,
            'Native queue must wrap the actual original PacketActor initializer')
    selected=value['actor_initializer'];packet.PacketActor.__init__=selected
    try:yield
    finally:packet.PacketActor.__init__=original


@contextmanager
def installed(ctx,*,prepared=None,enabled=True,**postcopy_options):
    """Replace only Postcopy.installed for the queue candidate arm.

    Enter inside the unchanged direct/Event scopes, before actor construction.
    The original Postcopy generator still constructs its exact actor/sink and
    validates native source/ranked audit, history and retirement. Its prepared
    loop uses this queue backend. Existing request_run uses its same body.
    """
    if type(enabled) is not bool:raise ValueError('Explicit queue-backend flag required')
    if not enabled:yield None;return
    value=_prepared(prepared if prepared is not None else prepare())
    scope=private_postcopy_scope()
    details=dict(enabled=True,backend='_queue.SimpleQueue',replaced_original_queue=True,
        total_packet_queues_per_actor=1,additional_packet_queues=0,unfinished_task_counter=None,
        queue_task_join_used=False,original_worker_join=True,original_external_lock=True,
        external_max_messages=8192,external_max_pending_bytes=64<<20,
        original_fifo_sentinel_errors_and_accounting=True,original_CPU_ready_timestamp=True,
        original_sink_ID_and_policy_checks=True,original_CachedLease_before_and_after_D2H=True,
        original_math_history_Event_and_tensor_storage=True,new_tensor_payload_bytes=0,
        internal_queue_storage_bytes=None,internal_storage_scope='Not measured; C queue allocations differ from Python Queue',
        source_AST_reversion_verified=True,actual_queue_type=None,actor_closed=False,worker_joined=False,
        actual_pending_messages=None,actual_pending_bytes=None,drained=False,initializer_restored=False)
    try:
        with initializer_scope(value):
            with scope(ctx,prepared=value,**postcopy_options) as proof:
                proof['native_queue']=details
                yield proof
                actor=ctx.last_gpu_actor
                require(type(actor.q) is _queue.SimpleQueue and actor.closed and not actor.worker.is_alive()
                    and actor.error is None and actor.pending_count==actor.pending_bytes==0
                    and actor.max_messages==8192 and actor.limit==64<<20,
                    'Native queue backend/external capacity/error/FIFO drain differs')
                details.update(actual_queue_type=type(actor.q).__module__+'.'+type(actor.q).__name__,
                    actor_closed=True,worker_joined=True,actual_pending_messages=actor.pending_count,
                    actual_pending_bytes=actor.pending_bytes)
            details['drained']=proof['drained']
    finally:details['initializer_restored']=True
