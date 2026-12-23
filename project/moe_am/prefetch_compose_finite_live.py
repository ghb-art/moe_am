"""Thin DirectComplete first() bridge for D1; retain old D2/D3 adapter.

The caller owns history/module preparation and smoke counters. D1 only uses
source1..25, the existing IncrementalActor/CpuSinkRequest, and original53 real
D2H inputs. Its original packet loop is extended only to retain actual Direct
metadata in the existing diagnostic row; no second result queue is created.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import inspect
import textwrap
from .prefetch_direct_lookahead_live import decorate

PACKET_SHA256 = 'dd24e4af36ffcb89cc5634f9653b42f008bf1fe75a65109cf9bb723606c51179'
OLD_TAIL = """                            'ids':ids,'candidate':value.get('candidate'),
                            'fallback_reason':value.get('fallback_reason')})"""
NEW_TAIL = """                            'ids':ids,'candidate':value.get('candidate'),
                            'fallback_reason':value.get('fallback_reason'),
                            'source_layer':value['source_layer'],'distance':value['distance'],
                            'max_lead':value['max_lead'],'hop_records':value['hop_records'],
                            'hop_candidates':tuple(row['candidate'] for row in value['hop_records']),
                            'hop_fallbacks':tuple(row['fallback_reason'] for row in value['hop_records']),
                            'intermediate_candidate':value.get('intermediate_candidate'),
                            'intermediate_fallback_reason':value.get('intermediate_fallback_reason'),
                            'failed_hop':value.get('failed_hop')})"""
_PREPARED = None


def require(ok, why):
    if not ok: raise RuntimeError(why)


def _ast(value):
    return ast.dump(ast.parse(value), include_attributes=False)


def prepare():
    """Once per worker: Python code objects only, no history build or Tensor."""
    global _PREPARED
    if _PREPARED is not None: return _PREPARED
    from .local_single_packet import PacketActor
    from .common import sha_file
    require(sha_file(Path(__file__).with_name('local_single_packet.py')) == PACKET_SHA256,
        'Frozen original packet loop changed')
    original = PacketActor._run
    require(Path(original.__code__.co_filename).resolve() == Path(__file__).with_name('local_single_packet.py'),
        'Prepare D1 metadata against the original packet loop')
    source = inspect.getsource(original)
    require(source.count(OLD_TAIL) == 1, 'Expected the one original prediction-result dictionary')
    changed = source.replace(OLD_TAIL, NEW_TAIL, 1)
    require(_ast(textwrap.dedent(changed.replace(NEW_TAIL, OLD_TAIL, 1))) == _ast(textwrap.dedent(source)),
        'D1 logging changed prediction, CPU-ready timing, FIFO, lease, error or cleanup control flow')
    namespace = dict(original.__globals__)
    exec(compile(textwrap.dedent(changed), __file__ + '<actual-direct-D1-row-fields>', 'exec'), namespace)
    loop = namespace.pop('_run')
    _PREPARED = dict(loop=loop, original=original, source_AST_reversion_verified=True,
        packet_source_sha256=PACKET_SHA256, helper_source_sha256=sha_file(__file__),
        new_tensor_or_GPU_storage_bytes=0,
        scope='One code object/globals and small metadata, not zero CPU metadata bytes')
    return _PREPARED


class _Request:
    def __init__(self, inner, owner): self.inner, self.owner = inner, owner
    def __getattr__(self, name): return getattr(self.inner, name)
    def first(self, target, z):
        # Calls actual DirectRequest.first -> advance -> DirectComplete._one.
        # No old matcher or Postcopy implementation is substituted.
        return decorate(self.inner.first(target, z), source=target-1, lead=1)
    predict = first
    def end_request(self):
        require(self.owner is not None, 'D1 Direct request was retired twice')
        result = self.inner.end_request()
        self.owner.retired += 1; self.owner = None
        return result


class _History:
    def __init__(self, history): self.history, self.requests, self.retired = history, 0, 0
    def __getattr__(self, name): return getattr(self.history, name)
    def for_request(self, record, *, audit=False):
        require(self.requests == self.retired == 0, 'One real D1 request per installation required')
        result = self.history.for_request(record, audit=audit)
        self.requests += 1
        return _Request(result, self)


@contextmanager
def installed(ctx, history):
    """Use a caller-prepared history after ordinary input/Event scopes.

    D2/D3 delegate the original bridge unchanged. D1 requires prepare() at
    worker setup and installs only a history view and actual row-field loop.
    The original caller must finish/join the actor and retire the request.
    """
    lead = history.lead
    require(type(lead) is int and lead in (1, 2, 3), 'Direct lead1/2/3 required')
    if lead != 1:
        from .prefetch_direct_lookahead_live import installed as old_live
        with old_live(ctx, history) as result: yield result
        return
    from .local_single_packet import PacketActor
    from .cpu_incremental_actor import IncrementalActor
    from . import cpu_background_actor as background
    base, original = ctx.cpu_history, PacketActor._run
    value = _PREPARED
    require(value is not None and value['original'] is original
        and value['source_AST_reversion_verified'], 'Call D1 prepare() once before real request timing')
    require(history.base is base and getattr(base, '_direct_key_lead', None) == 1
        and not getattr(base, '_direct_active_requests', 0) and not ctx.active and not ctx.background_pool.active,
        'D1 Direct must own its inactive prepared base/key plan')
    require(issubclass(background.BackgroundActor, IncrementalActor)
        and background.BackgroundActor._run is IncrementalActor._run,
        'D1 Direct requires the actual original incremental first() actor')
    wrapped = _History(history)
    proof = dict(mechanism='same_row_direct_path', lead=1, predictions_per_token=25,
        matcher_calls_per_prediction=1, intermediate_gate_calls=0,
        new_GPU_history_storage_bytes=0, requests=0, retired=0, drained=False,
        source0_enabled=False, ordinary_D2H_vectors_per_token=53,
        real_value_publication_vectors_per_token=52, finite_vectors_per_noninitial_commit=50,
        old_postcopy_core_enabled=False, actual_entry='DirectRequest.first -> native.direct_complete',
        source_AST_reversion_verified=True, packet_source_sha256=value['packet_source_sha256'],
        helper_source_sha256=value['helper_source_sha256'], actual_result_row_fields_preserved=True,
        history_restored=False, packet_loop_restored=False)
    ctx.cpu_history, PacketActor._run = wrapped, value['loop']
    error = None
    try:
        yield proof
        actor = getattr(ctx, 'last_gpu_actor', None)
        require(wrapped.requests == wrapped.retired == 1 and not getattr(base, '_direct_active_requests', 0)
            and not ctx.active and not ctx.background_pool.active and actor is not None
            and actor.closed and actor.error is None and not actor.worker.is_alive(),
            'D1 Direct request/actor/input did not actually drain')
        require(PacketActor._run is value['loop'], 'D1 actual row loop changed during its request')
        proof['drained'] = True
    except BaseException as caught:
        error = caught; raise
    finally:
        ctx.cpu_history, PacketActor._run = base, original
        proof.update(requests=wrapped.requests, retired=wrapped.retired,
            history_restored=ctx.cpu_history is base, packet_loop_restored=PacketActor._run is original)
        if not proof['drained'] and (wrapped.requests != wrapped.retired
                or getattr(base, '_direct_active_requests', 0) or ctx.active or ctx.background_pool.active):
            message = 'Unknown D1 request/input/actor drain; terminate this worker, do not reuse state'
            if error is not None: error.add_note(message)
            else: raise RuntimeError(message)
