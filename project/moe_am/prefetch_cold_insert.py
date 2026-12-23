"""Optional cold insertion for the existing *layer-local* concurrent cache.

Prepare the one-function derivative once outside request timing. Enter
``installed(cache, prepared=...)`` on the actual existing cache after the
ranked two-copy policy is installed, before its producer starts; stop and
drain that producer and every consumer before exit. For the real persistent
engine, use ``persistent_installed(engine, prepared=...)`` around ONE request:
it enters just after original begin_request creates new metadata and before
the caller starts its arbiter, and exits after original end_request retires
that metadata. Only physical slots persist across requests. Neither scope
changes a cache type, physical slot, expert payload, history, queue or Event.

A successful speculative submission inherits the destination's old ``touched``
stamp. Real demand still uses the original touch/promotion path. Full-six
protection remains the scheduler's responsibility even for a Top4 budget.
This is a new replacement policy, not an equivalence/speedup claim. It cannot
undo the immediate eviction required to admit a missing expert.
"""
from contextlib import contextmanager
from functools import partial
import ast
import hashlib
import inspect
from pathlib import Path
import sys
import textwrap
import weakref


REFERENCE_SHA256 = {
    'prefetch_two_copy.py': '7c8d5321be37ba494a41db233b3e42ec80bdc43c5a88c66df54bb8b57f5e7100',
    'cpu_background_cache.py': '5ee7cf2e5b98cf98d6e423627a9943f41ef3880ebbd771efffb104aa9eff9e3b',
    'layer_lru_13g_cache.py': 'd6b559f9c1b4ca82d40c42a2c1ffcacf502de32f7524d9fde299cb0dcfe3a52c',
    'prefetch_fused_grid_cache.py': '6aa104c4991662b19f64ee90a6833b21ffba88af85d617b03b6d6e7f7e98df4c',
    'persistent_expert_slots.py': '73e7c0d5ff0f7af3987d2c0ff36d48b3e61cdab1fe23763925f8efc7cb1c23e2',
}
OLD_TOUCH = '            self._touch(slot)'
NEW_TOUCH = '            if not ticket.speculative:\n                self._touch(slot)'


def _dump(node):
    return ast.dump(node, include_attributes=False)


def prepare():
    """Build a derivative whose only AST difference is the conditional touch."""
    from .prefetch_two_copy import submit_reserved
    for name, wanted in REFERENCE_SHA256.items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != wanted:
            raise RuntimeError('Cold-insertion frozen reference changed: ' + name)
    source = textwrap.dedent(inspect.getsource(submit_reserved))
    if source.count(OLD_TOUCH) != 1:
        raise RuntimeError('Expected exactly one committed-slot touch')
    changed = source.replace(OLD_TOUCH, NEW_TOUCH)
    old_tree, new_tree = ast.parse(source), ast.parse(changed)
    wanted = ast.parse('if not ticket.speculative:\n    self._touch(slot)').body[0]
    class UndoTouch(ast.NodeTransformer):
        count = 0
        def visit_If(self, node):
            if _dump(node) == _dump(wanted):
                self.count += 1
                return node.body[0]
            return self.generic_visit(node)
    undo = UndoTouch()
    if _dump(undo.visit(new_tree)) != _dump(old_tree) or undo.count != 1:
        raise RuntimeError('Cold insertion changed more than one speculative touch condition')
    namespace = dict(submit_reserved.__globals__)
    exec(compile(changed, str(Path(__file__)) + '<one-conditional-touch>', 'exec'), namespace)
    # Do not leave the new function as a reverse alias in its own globals.
    function = namespace.pop('submit_reserved')
    function._cold_insert_reference = submit_reserved
    return function


def _require_layer_cache(cache):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .layer_lru_13g_cache import LayerScopedLRU
    from .prefetch_two_copy import submit_reserved
    cls = type(cache)
    if (not isinstance(cache, ConcurrentExpertSlotCache)
            or not isinstance(cache, LayerScopedLRU)
            or cls._best_victims is not LayerScopedLRU._best_victims
            or cls._layer_best_victims is not LayerScopedLRU._layer_best_victims):
        raise ValueError('Cold insertion requires the original layer-local victim selection')
    reservation = cls._reserve_locked
    if reservation is not LayerScopedLRU._reserve_locked:
        # The current resident-prefix wrapper only rejects resident-layer
        # reservations and delegates the remaining selection to LayerScopedLRU.
        from .prefetch_fused_grid_cache import resident_seed_class
        allowed = resident_seed_class(1)._reserve_locked
        if (getattr(reservation, '__code__', None) is not allowed.__code__
                or getattr(cls, 'resident_depth', None) not in (1, 2, 3)):
            raise ValueError('Unreviewed reservation override could bypass layer-local LRU')
    method = cache._submit_reserved
    if ('_submit_reserved' in vars(cache) or getattr(method, '__self__', None) is not cache
            or getattr(method, '__func__', None) is not submit_reserved):
        raise RuntimeError('Expected the actual installed two-copy submission method without an instance override')


def _require_drained(cache, *, allow_closed=False, retired=False):
    """Boundary-only checks. No waits, per-copy diagnostics or new metadata."""
    if not cache._metadata_lock.acquire(blocking=False):
        raise RuntimeError('Cold-insertion boundary has active cache metadata work')
    try:
        worker = getattr(getattr(cache, 'coordinator', None), 'worker', None)
        if ((cache.closed and not allow_closed) or cache.poisoned
                or (cache._closing and not cache.closed) or cache._untracked_transfer or cache._starting
                or cache._busy_slots or cache._demand_active or cache._demand_waiters
                or getattr(cache, '_two_copy_pending', 0)
                or (worker is not None and worker.is_alive())
                or any(slot.pins or not cache._ready_slot(slot) for slot in cache._slots)
                or any(not token.query() for token in getattr(cache, '_two_copy_tokens', ()))):
            raise RuntimeError('Cold-insertion switch requires an open, idle, fully drained cache')
        if cache.closed:
            if any(slot.transfer is not None or slot.fences for slot in cache._slots):
                raise RuntimeError('Closed cache still retains undrained transfer/fence records')
            if not retired and (not cache._slots or cache.transport is None):
                raise RuntimeError('Detached cache requires its actual engine/request retirement proof')
    finally:
        cache._metadata_lock.release()


def _require_retired(cache, retirement):
    """Bind empty metadata to the actual successful persistent-engine retire."""
    from .persistent_expert_slots import ExpertSlotRequest, PersistentExpertSlots
    owner_ref, request = retirement
    owner = owner_ref()
    if (not isinstance(owner, PersistentExpertSlots) or not isinstance(request, ExpertSlotRequest)
            or request._engine_ref() is not owner or request._cache is not None
            or request._generation != owner._generation or owner.active_request is not None
            or owner.closed or owner.poisoned or not owner._safe_to_release
            or not cache.closed or cache._slots or cache._by_key or cache.transport is not None):
        raise RuntimeError('Missing successful retirement of this persistent-engine request')
    _require_drained(cache, allow_closed=True, retired=True)


@contextmanager
def installed(cache, *, prepared=None, enabled=True, _retirement=None):
    """Temporarily switch ONE existing drained cache; the hot arm is untouched.

    The installed partial owns only a weak proxy to the cache, avoiding the
    self -> cached bound method -> self cycle. Installation/restoration cost
    and boundary checks belong to request maintenance, never a free hot path.
    A closed cache with retained, fully cleared drain records is allowed.
    Detached/empty metadata additionally needs the actual engine/request
    retirement supplied only by persistent_installed. An undrained exit
    poisons the cache and restores the method; it does not
    authorize reuse or replace the caller's mandatory abort/drain procedure.
    """
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit cold-insertion flag')
    if not enabled:
        yield None
        return
    _require_layer_cache(cache)
    _require_drained(cache)
    if _retirement is not None:
        owner_ref, request = _retirement
        owner = owner_ref()
        if (owner is None or request._engine_ref() is not owner
                or request._cache is not cache or owner.active_request is not request):
            raise ValueError('Retirement proof must bind this cache to its actual active request')
    function = prepare() if prepared is None else prepared
    from .prefetch_two_copy import submit_reserved
    if getattr(function, '_cold_insert_reference', None) is not submit_reserved:
        raise ValueError('Expected the prepared one-condition two-copy derivative')
    replacement = partial(function, weakref.proxy(cache))
    cache._submit_reserved = replacement
    proof = dict(policy='inherit_physical_slot_stamp_until_real_demand', layer_only=True,
            reference_sources=dict(REFERENCE_SHA256), submission_AST_changed_conditions=1,
            full_six_protection_unchanged=True, new_per_slot_metadata_bytes=0,
            new_GPU_pinned_history_queue_bytes=0, original_cache_type_and_slots_reused=True,
            metadata_lifetime='request', physical_slot_lifetime='engine',
            closed_at_exit=None, engine_request_retirement_verified=False)
    try:
        yield proof
    finally:
        try:
            if vars(cache).get('_submit_reserved') is not replacement:
                raise RuntimeError('Cold-insertion instance method ownership changed')
            if _retirement is None:
                _require_drained(cache, allow_closed=True)
            else:
                _require_retired(cache, _retirement)
                proof['engine_request_retirement_verified'] = True
            proof['closed_at_exit'] = cache.closed
        except BaseException:
            cache.poisoned = True
            raise
        finally:
            if vars(cache).get('_submit_reserved') is replacement:
                delattr(cache, '_submit_reserved')


def _begin_cold_request(owner_ref, original, prepared, holder, request_id):
    """One original metadata construction, then install before arbiter start."""
    owner = owner_ref()
    if owner is None or holder:
        raise RuntimeError('A cold request scope may construct exactly one request')
    request = original(owner, request_id)
    cache = request.cache
    manager = installed(cache, prepared=prepared, _retirement=(owner_ref, request))
    try:
        proof = manager.__enter__()
    except BaseException:
        owner._poisoned = True
        raise
    holder.update(manager=manager, request=request, proof=proof,
                  cache_ref=weakref.ref(cache), cache_type=type(cache))
    return request


@contextmanager
def persistent_installed(engine, *, prepared=None, enabled=True):
    """Wrap ONE real request, preserving the original exact cache metadata type.

    Enter after execution scopes choose the engine's cache class and before
    begin_request; exit after sink.release/engine.end_request has retired it.
    The original begin still allocates fresh metadata over the existing slots.
    One bounded holder owns the cache scope; it is not a history index/queue.
    The engine instance override retains only a weak engine reference.
    """
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit cold-insertion flag')
    if not enabled:
        yield None
        return
    from .persistent_expert_slots import PersistentExpertSlots
    if (not isinstance(engine, PersistentExpertSlots) or engine.closed or engine.poisoned
            or engine.active_request is not None or not engine._safe_to_release
            or 'begin_request' in vars(engine)
            or type(engine).begin_request is not PersistentExpertSlots.begin_request):
        raise RuntimeError('Cold insertion requires the idle original persistent-engine request entry')
    function = prepare() if prepared is None else prepared
    holder = {}
    physical_slots = engine.slots
    replacement = partial(_begin_cold_request, weakref.ref(engine),
                          PersistentExpertSlots.begin_request, function, holder)
    proof = dict(policy='inherit_physical_slot_stamp_until_real_demand',
                 metadata_lifetime='request', physical_slot_lifetime='engine',
                 cache_metadata_instances_created=0, retired_and_drained=False,
                 original_exact_cache_type=True, physical_slot_count=engine.slot_count,
                 physical_slot_tuple_unchanged=None,
                 new_GPU_pinned_history_queue_bytes=0)
    engine.begin_request = replacement
    try:
        yield proof
    finally:
        active_error = sys.exc_info()
        cleanup_error = None
        try:
            if vars(engine).get('begin_request') is not replacement:
                raise RuntimeError('Cold-insertion request entry ownership changed')
            if not holder and active_error[1] is None:
                raise RuntimeError('Cold-insertion scope created no actual request metadata')
            if holder:
                manager = holder['manager']
                try:
                    manager.__exit__(*active_error)
                finally:
                    proof['cache_metadata_instances_created'] = 1
                    proof['cache_proof'] = holder['proof']
                cache = holder['cache_ref']()
                if (cache is not None and ('_submit_reserved' in vars(cache)
                        or type(cache) is not holder['cache_type'])):
                    raise RuntimeError('Cold metadata restoration changed the original cache type/method')
                proof['retired_and_drained'] = holder['proof']['engine_request_retirement_verified']
                if engine.slots is not physical_slots:
                    raise RuntimeError('Cold insertion changed the persistent physical slot tuple')
                proof['physical_slot_tuple_unchanged'] = True
        except BaseException as error:
            engine._poisoned = True
            cleanup_error = error
        finally:
            if vars(engine).get('begin_request') is replacement:
                delattr(engine, 'begin_request')
            holder.clear()
        if cleanup_error is not None:
            if active_error[1] is not None:
                active_error[1].add_note('Cold-insertion cleanup failed: ' + repr(cleanup_error))
            else:
                raise cleanup_error
