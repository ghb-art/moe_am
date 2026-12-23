"""Optional store-ready Postcopy inputs, without unused Python CPU views.

Only the Python publication after the original completed D2H changes.  The
frozen Event Copier, source ownership, lease checks, native Postcopy math and
CPU-ID consumer stay in place.  Import/prepare do not build or run a worker.
Actual pinned/D2H/model validation and paired timing remain separate work.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import inspect
import textwrap

DIRECT_SHA256='c70790823cb9c9900c0b4086f9d76c933001a02d3fd205280274f44f6524be95'
POSTCOPY_SHA256='4623903ee5f0470d5942c81035d3e26ca19a3a7b8f2950bdd1d8a3d78be1b02e'

VIEW_PUBLICATION="""    offset=75 if target==27 else 3*(target-2)
    for i,name in enumerate(names):object.__setattr__(packet,name,pool.storage[packet.step,offset+i])"""
STORE_PUBLICATION="""    # Native Postcopy reads the completed original store directly.  Clearing
    # the four existing fields is the prepared marker and drops GPU owners.
    for name in ('m','a','z','ready'):object.__setattr__(packet,name,None)"""
OLD_PRESENCE="""or target != self._next_target or packet.a is None or packet.m is None
                        or (packet.kind == 'predict' and ((target == 2 and packet.z is None) or (target > 2 and packet.z is not None)))
                        or (packet.kind == 'finish' and packet.z is not None)"""
STORE_PRESENCE="""or target != self._next_target or packet.a is not None or packet.m is not None
                        or packet.z is not None or packet.ready is not None"""


def _require(ok,message):
    if not ok:raise RuntimeError(message)


def _replace(source,before,after):
    _require(source.count(before)==1,'Frozen store-ready rewrite boundary changed')
    return source.replace(before,after,1)


def _ast_equal(left,right):
    return ast.dump(ast.parse(left),include_attributes=False)==ast.dump(ast.parse(right),include_attributes=False)


def _sources():
    from . import prefetch_direct_inputs as direct,prefetch_postcopy_live as postcopy
    from .common import sha_file
    _require(sha_file(direct.__file__)==DIRECT_SHA256 and sha_file(postcopy.__file__)==POSTCOPY_SHA256,
             'Frozen direct/Postcopy sources changed')
    return direct,postcopy


def direct_prepare():
    """Exact old D2H path, replacing only its unused CPU-view publication."""
    direct,_=_sources()
    original=textwrap.dedent(inspect.getsource(direct.prepare))
    changed=_replace(original,VIEW_PUBLICATION,STORE_PUBLICATION)
    _require(_ast_equal(_replace(changed,STORE_PUBLICATION,VIEW_PUBLICATION),original),
             'Store-ready changed original copy/source/accounting logic')
    namespace=dict(direct.prepare.__globals__)
    exec(compile(changed,__file__+'<store-ready-direct-prepare>','exec'),namespace)
    return namespace['prepare']


def actor_loop():
    """Reuse every old Postcopy edit; change only its input-presence guard."""
    _,postcopy=_sources()
    original=textwrap.dedent(inspect.getsource(postcopy.actor_loop))
    before='    changed=original\n'
    after='    replacements += ((OLD_PRESENCE,STORE_PRESENCE),)\n    changed=original\n'
    changed=_replace(original,before,after)
    _require(_ast_equal(_replace(changed,after,before),original),
             'Store-ready changed Postcopy FIFO derivation beyond one guard')
    namespace=dict(postcopy.actor_loop.__globals__)
    namespace.update(OLD_PRESENCE=OLD_PRESENCE,STORE_PRESENCE=STORE_PRESENCE,__file__=__file__)
    exec(compile(changed,__file__+'<store-ready-actor-factory>','exec'),namespace)
    return namespace['actor_loop']()


def prepare():
    """Worker-init only: code preparation, no Tensor, build, thread or Event."""
    _,postcopy=_sources()
    value=postcopy.prepare()
    value.update(actor_loop=actor_loop(),direct_prepare=direct_prepare(),
                 store_ready_direct_sha256=DIRECT_SHA256,store_ready_postcopy_sha256=POSTCOPY_SHA256)
    return value


def _prepared(value):
    _,postcopy=_sources()
    postcopy._prepared(value)
    _require(value.get('store_ready_direct_sha256')==DIRECT_SHA256
        and value.get('store_ready_postcopy_sha256')==POSTCOPY_SHA256
        and callable(value.get('direct_prepare'))
        and value['direct_prepare'].__code__.co_filename==__file__+'<store-ready-direct-prepare>'
        and value['actor_loop'].__code__.co_filename==__file__+'<derived-queue-loop>',
        'Use store-ready prepare() outside request timing')
    return value


@contextmanager
def installed(ctx,*,prepared=None,enabled=True,**postcopy_options):
    """Replace postcopy_live.installed inside the original direct/Event scopes.

    The Event prepare closure still invokes the same Copier/factory/handle and
    the original Postcopy Actor still performs both CachedLease checks.  Its
    one changed presence guard accepts only cleared, completed input packets.
    All failures retain the original outer drain-and-terminate requirement.
    """
    if type(enabled) is not bool:raise ValueError('Explicit store-ready enable flag required')
    if not enabled:yield None;return
    direct,postcopy=_sources()
    from .cpu_background_actor import InputSlots
    from . import prefetch_input_event as event
    value=_prepared(prepared if prepared is not None else prepare())
    pool=ctx.background_pool
    _require(Path(InputSlots.prepare.__code__.co_filename).resolve()==Path(event.__file__).resolve(),
             'Store-ready requires the unchanged Event prepare binding')
    original_direct=direct.prepare
    _require(original_direct.__code__.co_filename==direct.__file__,'Store-ready direct input is already replaced')
    original_stats=InputSlots.stats
    details=dict(input_publication='original_completed_store_ready',packet_prepared_marker='m_a_z_ready_all_None',
        actual_CPU_views_created=0,
        CPU_view_count_scope='Only Python direct.prepare publication of CPU vector views into Packet fields; native52 true-value Tensor handles still exist unchanged.',
        original_CPU_view_publication_removed=True,
        actual_D2H_packets=None,actual_D2H_logical_vectors=None,original_Copier_and_Event=True,
        original_CachedLease_before_and_after_D2H=True,new_tensor_payload_bytes=0,new_state_tables=0,
        new_queues=0,new_threads=0,source_AST_reversion_verified=True,binding_restored=False,drained=False)
    def stats(current):
        if current is not pool:raise RuntimeError('Foreign store-ready input pool')
        result=original_stats(current)
        result.update(d2h_cpu_view_publication='none_store_ready',d2h_cpu_views_created=0,
                      d2h_packet_prepared_marker='m_a_z_ready_all_None')
        return result
    # Enter first: the frozen scope verifies the unchanged Event path.  The
    # Event closure resolves direct.prepare dynamically, preserving its exact
    # completion handle/factory without copying or reconstructing that closure.
    with postcopy.installed(ctx,prepared=value,**postcopy_options) as proof:
        proof['no_cpu_views']=details
        direct.prepare=value['direct_prepare'];InputSlots.stats=stats
        try:
            yield proof
            _require(direct.prepare is value['direct_prepare'] and InputSlots.stats is stats,
                     'Store-ready input binding changed during the request')
            current=stats(pool)
            details['actual_D2H_packets']=current.get('d2h_packets')
            details['actual_D2H_logical_vectors']=current.get('d2h_logical_vectors')
        finally:
            direct.prepare=original_direct;InputSlots.stats=original_stats
            details['binding_restored']=True
    details['drained']=proof['drained']
