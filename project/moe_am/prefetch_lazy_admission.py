"""Opt-in allocation reduction for validated forecast admission only.

Enter AFTER the existing ranked two-copy policy, before constructing request
arbiters; drain them before exit. Public cache.prefetch remains unchanged.
No model/CUDA work, compilation, worker, queue, event or storage is created.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap

from .prefetch_two_copy import CAPACITY, deadline_passed, unfinished

REFERENCE_SHA256 = {
    'prefetch_two_copy.py': '7c8d5321be37ba494a41db233b3e42ec80bdc43c5a88c66df54bb8b57f5e7100',
    'prefetch_full_policy.py': '47bfe049d1c9bac49aaac5698994edeaa724292546f02cda7e5b5026b7c048d3',
}
OLD_CALL = "self.cache.prefetch(key,protected=tuple((target,e) for e in record['predicted_ids']))"
NEW_CALL = 'self.cache.prefetch_forecast(key,record)'
_ABSENT = object()


def _forecast_ids(cache, key, record):
    """Validate the private protocol without constructing expert-pair objects.

    predicted_ids is the existing sorted tuple validated by submit, not a new
    cached representation. Ownership also prevents passing a different event
    record or an expert outside this admitted forecast to the internal entry.
    """
    if type(key) is not tuple or len(key) != 2 or type(record) is not dict:
        raise ValueError('Forecast admission requires an existing expert pair and event record')
    target, expert = key
    ids = record.get('predicted_ids')
    step = record.get('step')
    if (type(target) is not int or not 2 <= target <= 26 or type(expert) is not int
            or not 0 <= expert < 64 or type(step) is not int or step < 0
            or record.get('target') != target or type(ids) is not tuple or len(ids) != 6):
        raise ValueError('Invalid private forecast target, step or full-six tuple')
    previous = -1
    for value in ids:
        if type(value) is not int or not previous < value < 64:
            raise ValueError('Private forecast must retain the validated sorted six unique IDs')
        previous = value
    owner = getattr(cache, 'coordinator', None)
    admitted = None if owner is None else owner._admitted
    if (owner is None or record.get('request_id') != owner.request_id
            or step >= owner.max_steps or target not in owner.targets
            or owner.events.get((step, target)) is not record
            or type(admitted) is not tuple or len(admitted) != 3
            or admitted[0] != step or admitted[1] != target or admitted[2] != expert
            or expert not in ids):
        raise ValueError('Private forecast record does not own the admitted request/target/expert')
    return ids


def _protected_forecast(target, ids):
    # FULL6 remains protected even when only a ranked Top4 prefix may be copied.
    return frozenset((target, expert) for expert in ids)


def prefetch_forecast(self, key, record):
    """Same two-copy admission, delaying protection allocation until needed."""
    ids = _forecast_ids(self, key, record)
    if not self._metadata_lock.acquire(blocking=False):return False
    ticket=None;started=False
    try:
        self._check_open_locked()
        tokens=unfinished(self,'_two_copy_tokens')
        pending=getattr(self,'_two_copy_pending',0)
        if (self._demand_waiters or not self._batch_ready_locked() or deadline_passed(self,key)
                or key in self._starting or key in self._by_key or len(tokens)+pending>=CAPACITY):
            return False
        protected = _protected_forecast(key[0], ids)
        ticket=self._reserve_locked(key,protected|self._active_demand,True)
        if ticket is None:
            self.stats['prefetch_skipped']+=1;return False
        self._two_copy_pending=pending+1
    finally:self._metadata_lock.release()
    try:
        self._drain_victim(ticket)
        started=self._submit_reserved(ticket)
        return started
    except BaseException as error:
        with self._metadata_lock:
            self.poisoned=True
            if self._starting.get(key) is ticket:self._rollback_locked(ticket,error)
        raise
    finally:
        with self._metadata_lock:
            self._two_copy_pending-=1
            if started:
                # Same immutable committed token and original two-copy bound.
                token=getattr(ticket,'_two_copy_token',None)
                if token is None:
                    self.poisoned=True;raise RuntimeError('Committed speculative token disappeared')
                tokens=unfinished(self,'_two_copy_tokens');tokens.append(token)
                if len(tokens)>CAPACITY:
                    self.poisoned=True;raise RuntimeError('More than two speculative transfers')


def _tree(function):
    return ast.parse(textwrap.dedent(inspect.getsource(function)))


def _dump(node):
    return ast.dump(node, include_attributes=False)


def verify_admission_parity():
    """Undo only validation/protection placement; all remaining AST must match."""
    from .prefetch_two_copy import prefetch
    old, new = _tree(prefetch), _tree(prefetch_forecast)
    expected, actual = old.body[0], new.body[0]
    actual.name = expected.name
    actual.args = expected.args
    # Remove documentation, substitute the original two eager assignments.
    actual.body.pop(0)
    actual.body[:1] = expected.body[:2]
    attempt = next(node for node in actual.body if isinstance(node, ast.Try))
    protected = attempt.body
    require_count = sum(isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
        and target.id == 'protected' for target in node.targets) for node in protected)
    if require_count != 1:
        raise RuntimeError('Lazy protection construction no longer has exactly one location')
    attempt.body = [node for node in protected if not (isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'protected' for target in node.targets))]
    if _dump(actual) != _dump(expected):
        raise RuntimeError('Lazy admission changed reservation/submission/cleanup control flow')
    return True


def adapted_score_loop():
    """The ranked scheduler changes one call, with fixed-source and AST proof."""
    from . import prefetch_full_policy as original
    for name, wanted in REFERENCE_SHA256.items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != wanted:
            raise RuntimeError('Lazy-admission frozen reference changed: '+name)
    verify_admission_parity()
    source = textwrap.dedent(inspect.getsource(original._run_score_two))
    if source.count(OLD_CALL) != 1:
        raise RuntimeError('Expected one exact ranked forecast admission call')
    changed = source.replace(OLD_CALL, NEW_CALL)
    original_tree, changed_tree = ast.parse(source), ast.parse(changed)
    new_call = ast.parse(NEW_CALL, mode='eval').body
    old_call = ast.parse(OLD_CALL, mode='eval').body
    class UndoOneCall(ast.NodeTransformer):
        count = 0
        def visit_Call(self, node):
            if _dump(node) == _dump(new_call):
                self.count += 1
                return old_call
            return self.generic_visit(node)
    undo = UndoOneCall();restored = undo.visit(changed_tree)
    if undo.count != 1 or _dump(restored) != _dump(original_tree):
        raise RuntimeError('Ranked scheduler changed more than the forecast admission call')
    namespace = dict(original._run_score_two.__globals__)
    exec(compile(changed, str(Path(__file__))+'<single-call-adapter>', 'exec'), namespace)
    # The function already owns its globals; do not leave a reverse alias that
    # would turn this short-lived installation itself into a reference cycle.
    function = namespace.pop('_run_score_two')
    return function


@contextmanager
def installed(enabled=True):
    """Caller must enter inside ranked policy and leave only after drain."""
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit lazy-admission flag')
    if not enabled:
        yield None
        return
    from . import cpu_background_runtime as runtime
    from . import prefetch_full_policy as full
    from . import prefetch_two_copy as two
    from .cpu_background_cache import ConcurrentExpertSlotCache
    cls = runtime.BackgroundArbiter
    if cls._run is not full._run_score_two or ConcurrentExpertSlotCache.prefetch is not two.prefetch:
        raise RuntimeError('Lazy admission requires the already-installed ranked two-copy policy')
    if hasattr(ConcurrentExpertSlotCache, 'prefetch_forecast'):
        raise RuntimeError('A private forecast admission binding is already installed')
    loop = adapted_score_loop()
    previous = cls.__dict__.get('_run', _ABSENT)
    ConcurrentExpertSlotCache.prefetch_forecast = prefetch_forecast
    cls._run = loop
    try:
        yield dict(enabled=True, full_six_protected=True, original_public_prefetch_unchanged=True,
                   new_GPU_or_pinned_storage_bytes=0, new_history_or_queue_bytes=0,
                   admission_control_flow_AST_equal=True, ranked_loop_changed_calls=1,
                   protected_created_only_after_early_rejection=True,
                   reference_sources=dict(REFERENCE_SHA256))
    finally:
        if previous is _ABSENT:
            delattr(cls, '_run')
        else:
            cls._run = previous
        delattr(ConcurrentExpertSlotCache, 'prefetch_forecast')
