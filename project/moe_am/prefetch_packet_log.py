"""Optional compact diagnostic rows for the original Postcopy packet actor.

The ID sink, numerical work, FIFO and CPU-ready timestamp are unchanged.
Only the diagnostic append payload is a tuple while the worker is running.
Actor.finish restores dictionaries in the same list, before returning; this
work remains inside actual request/service timing.  Import and prepare are
source-only and do not create a thread, Tensor, queue or CUDA object.
"""
from contextlib import contextmanager
import ast
import inspect
import textwrap

POSTCOPY_SHA256='4623903ee5f0470d5942c81035d3e26ca19a3a7b8f2950bdd1d8a3d78be1b02e'
FIELDS=('step','layer','stage','enqueued_ns','worker_started_ns',
        'cpu_result_ready_ns','queue_wait_ns','ids','candidate','fallback_reason')

DICT_APPEND="""self.results.append({'step':packet.step,'layer':target,'stage':'first',
                        'enqueued_ns':packet.enqueue_ns,'worker_started_ns':start,
                        'cpu_result_ready_ns':ready,'queue_wait_ns':start-packet.enqueue_ns,
                        'ids':ids,'candidate':value.get('candidate'),
                        'fallback_reason':value.get('fallback_reason')})"""
TUPLE_APPEND="""self.results.append((packet.step,target,'first',
                        packet.enqueue_ns,start,
                        ready,start-packet.enqueue_ns,
                        ids,value.get('candidate'),
                        value.get('fallback_reason')))"""


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _source():
    from . import prefetch_postcopy_live as postcopy
    from .common import sha_file
    require(sha_file(postcopy.__file__)==POSTCOPY_SHA256,'Frozen Postcopy source changed')
    return postcopy


def _replace(source,before,after):
    require(source.count(before)==1,'Packet diagnostic append rewrite boundary changed')
    return source.replace(before,after,1)


def _ast_equal(left,right):
    return ast.dump(ast.parse(left),include_attributes=False)==ast.dump(ast.parse(right),include_attributes=False)


def actor_loop():
    """Retain every sealed Postcopy edit and add only the diagnostic payload edit.

    The sealed factory reverses this additional declaration along with its
    own edits and compares the resulting AST to the original PacketActor.
    Thus ID checks, sink call, ready timestamp, errors and accounting remain.
    """
    postcopy=_source()
    original=textwrap.dedent(inspect.getsource(postcopy.actor_loop))
    before='    changed=original\n'
    after='    replacements += ((DICT_APPEND,TUPLE_APPEND),)\n    changed=original\n'
    changed=_replace(original,before,after)
    require(_ast_equal(_replace(changed,after,before),original),
            'Packet log changed the Postcopy factory beyond its declared append')
    namespace=dict(postcopy.actor_loop.__globals__,DICT_APPEND=DICT_APPEND,TUPLE_APPEND=TUPLE_APPEND,__file__=__file__)
    exec(compile(changed,__file__+'<compact-diagnostic-factory>','exec'),namespace)
    return namespace['actor_loop']()


def prepare():
    """Prepare once per worker, outside request timing; no scientific execution."""
    value=_source().prepare()
    value.update(actor_loop=actor_loop(),packet_log_source_sha256=POSTCOPY_SHA256)
    return value


def _prepared(value):
    _source()._prepared(value)
    require(value.get('packet_log_source_sha256')==POSTCOPY_SHA256
        and value['actor_loop'].__code__.co_filename==__file__+'<derived-queue-loop>',
        'Use packet-log prepare() before entering a request')
    return value


def restore_results(rows):
    """Restore one row at a time without copying or replacing the results list.

    Repeated finish may see already-restored dictionaries.  All fields and
    their insertion order match the original diagnostic literal.  IDs and
    candidate objects retain their original identity and are never copied.
    """
    require(type(rows) is list,'Original packet results must be the same list')
    converted=0
    for index,row in enumerate(rows):
        if type(row) is dict:
            require(tuple(row)==FIELDS,'Restored packet diagnostic fields changed')
            continue
        require(type(row) is tuple and len(row)==len(FIELDS) and row[2]=='first',
                'Invalid compact packet diagnostic row')
        rows[index]=dict(zip(FIELDS,row))
        converted+=1
    return converted


@contextmanager
def actor_finish_scope(actor_type,details):
    """Patch only the fresh request Actor type, after its Postcopy definition.

    This boundary never reads a running worker's results.  An original finish
    error remains the primary exception; once that worker has stopped its
    partial diagnostic rows are also restored for failure evidence.
    """
    require('finish' in actor_type.__dict__,'Expected the request-local Postcopy Actor.finish')
    original=actor_type.finish
    def finish(current):
        try:
            rows,stats=original(current)
        except BaseException as error:
            if not current.worker.is_alive():
                try:
                    details['restored_rows']+=restore_results(current.results)
                    details['failed_finished_requests']+=1
                except BaseException as packing:
                    error.add_note('Partial packet diagnostic restoration failed: '+repr(packing))
            raise
        require(current.closed and not current.worker.is_alive() and rows is current.results,
                'Packet log must be restored only after the original finish joins its worker')
        details['restored_rows']+=restore_results(rows)
        details['successful_finish_calls']+=1
        details['same_result_list']=True
        return rows,stats
    actor_type.finish=finish
    try:yield
    finally:
        actor_type.finish=original
        details['finish_binding_restored']=True


@contextmanager
def installed(ctx,*,prepared=None,enabled=True,**postcopy_options):
    """Replace Postcopy.installed inside the unchanged direct/Event scopes.

    No result reader is permitted before actor.finish.  The current runner
    and post-drain profiler follow that contract; the ID consumer uses the
    unchanged sink instead.  The baseline does not enter this optional scope.
    """
    if type(enabled) is not bool:raise ValueError('Explicit packet-log flag required')
    if not enabled:yield None;return
    postcopy=_source()
    from . import cpu_background_actor as background
    value=_prepared(prepared if prepared is not None else prepare())
    details=dict(enabled=True,mechanism='compact_packet_diagnostic_payload',fields=list(FIELDS),
        restored_rows=0,successful_finish_calls=0,failed_finished_requests=0,same_result_list=False,
        conversion_inside_actor_finish=True,CPU_ready_timestamp_unchanged=True,original_ID_checks=True,
        original_FIFO_and_sink=True,new_result_queues=0,new_result_lists=0,new_tensor_payload_bytes=0,
        original_Postcopy_source_sha256=POSTCOPY_SHA256,append_AST_reversion_verified=True,
        finish_binding_restored=False,drained=False)
    with postcopy.installed(ctx,prepared=value,**postcopy_options) as proof:
        proof['packet_log']=details
        with actor_finish_scope(background.BackgroundActor,details):
            yield proof
            actor=ctx.last_gpu_actor
            require(actor is not None and actor.closed and not actor.worker.is_alive()
                and details['same_result_list'] and details['restored_rows']==len(actor.results),
                'Completed packet log did not restore every original diagnostic row')
    details['drained']=proof['drained']
