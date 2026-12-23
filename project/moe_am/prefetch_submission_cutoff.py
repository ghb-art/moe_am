"""Optional earlier CPU submission cutoff on the existing ranked pipeline.

This reads only the arbiter's existing previous-layer native-Gate publication.
It adds no hook, timestamp, table, queue or buffer. It does not establish a GPU
deadline and never cancels a copy that the original transport has submitted.
Prepare once per worker; install inside the original budget/full-score policy,
before constructing an arbiter, and exit only after the caller drains it.
"""
import ast
import copy
from contextlib import contextmanager
import inspect
from pathlib import Path
import textwrap


REFERENCES = {
    'prefetch_full_policy.py': '47bfe049d1c9bac49aaac5698994edeaa724292546f02cda7e5b5026b7c048d3',
    'prefetch_two_copy.py': '7c8d5321be37ba494a41db233b3e42ec80bdc43c5a88c66df54bb8b57f5e7100',
}
ACTION = 'previous_gate_submission_cutoff'
_ABSENT = object()
_CLOSED = '(step,target) in self.closed_gates'
_PREVIOUS = 'target > self.cache.resident_depth and (step,target-1) in self.gate_ns'
_NEW_BRANCH = '''if target > self.cache.resident_depth and (step,target-1) in self.gate_ns:
    record['actions'][expert]='previous_gate_submission_cutoff'
    del self.pending[intent]
    continue
'''
_OLD_RETURN = 'return arbiter.stopping or intent[:2] in arbiter.closed_gates'
_NEW_RETURN = '''return (arbiter.stopping or intent[:2] in arbiter.closed_gates
        or (intent[1] > cache.resident_depth and (intent[0],intent[1]-1) in arbiter.gate_ns))'''


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def _dump(node):
    return ast.dump(node, include_attributes=False)


def _tree(function):
    return ast.parse(textwrap.dedent(inspect.getsource(function)))


def _compile(tree, original, suffix):
    """New functions have truthful helper filenames and no reverse self alias."""
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), __file__ + suffix, 'exec'), namespace)
    return namespace.pop(original.__name__)


def _score_loop(original):
    before = _tree(original)
    closed = _dump(ast.parse(_CLOSED, mode='eval').body)
    new_branch = ast.parse(_NEW_BRANCH).body[0]
    closed_body = ast.parse("record['actions'][expert]='deadline_before_start'\n"
        'del self.pending[intent]\ncontinue\n').body

    class Insert(ast.NodeTransformer):
        count = 0
        def visit_If(self, node):
            self.generic_visit(node)
            if _dump(node.test) == closed:
                require(not node.orelse and [_dump(x) for x in node.body] == [_dump(x) for x in closed_body],
                    'Original true-Gate cancellation/action changed')
                self.count += 1
                # Leave the real target Gate check first, with its old action.
                return [node, copy.deepcopy(new_branch)]
            return node

    insertion = Insert(); changed = insertion.visit(copy.deepcopy(before))
    require(insertion.count == 2, 'Expected the two actual score-loop cancellation boundaries')

    class Undo(ast.NodeTransformer):
        count = 0
        def visit_If(self, node):
            if _dump(node) == _dump(new_branch):
                self.count += 1
                return None
            return self.generic_visit(node)

    undo = Undo(); restored = undo.visit(copy.deepcopy(changed))
    require(undo.count == 2 and _dump(restored) == _dump(before),
        'Submission cutoff changed forecast, priority, demand, wait, copy or cleanup control flow')
    return _compile(changed, original, '<two-previous-gate-cancellations>')


def _deadline(original):
    source = textwrap.dedent(inspect.getsource(original))
    require(source.count(_OLD_RETURN) == 1, 'Original shared reserve/start deadline changed')
    changed = source.replace(_OLD_RETURN, _NEW_RETURN, 1)
    restored = changed.replace(_NEW_RETURN, _OLD_RETURN, 1)
    require(_dump(ast.parse(restored)) == _dump(ast.parse(source)),
        'Shared deadline changed stopping/target-Gate/admitted-intent checks')
    return _compile(ast.parse(changed), original, '<previous-gate-reserve-and-start>')


def prepare():
    """Only compile two small Python functions, once outside request timing."""
    from .common import sha_file
    from . import prefetch_full_policy as full, prefetch_two_copy as two
    for name, wanted in REFERENCES.items():
        require(sha_file(Path(__file__).with_name(name)) == wanted,
            'Frozen submission-cutoff reference changed: ' + name)
    require(two.deadline_passed.__name__ == 'deadline_passed'
        and Path(two.deadline_passed.__code__.co_filename).resolve() == Path(two.__file__).resolve(),
        'Prepare against the original shared deadline')
    for function in (two.prefetch, two.submit_reserved):
        calls = [n for n in ast.walk(_tree(function)) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id == 'deadline_passed']
        require(len(calls) == 1 and function.__globals__ is vars(two),
            'Reserve/start must each call the same actual module deadline')
    return dict(loop=_score_loop(full._run_score_two), deadline=_deadline(two.deadline_passed),
        original_loop=full._run_score_two, original_deadline=two.deadline_passed,
        references=dict(REFERENCES), helper_source_sha256=sha_file(__file__),
        source_AST_reversion_verified=True, score_loop_insertions=2, actual_shared_deadline_callsites=2)


def _prepared(value, full, two):
    require(isinstance(value, dict) and value.get('references') == REFERENCES
        and value.get('source_AST_reversion_verified') is True
        and value.get('score_loop_insertions') == value.get('actual_shared_deadline_callsites') == 2
        and value.get('original_loop') is full._run_score_two
        and value.get('original_deadline') is two.deadline_passed
        and callable(value.get('loop')) and callable(value.get('deadline'))
        and value['loop'].__code__.co_filename == __file__ + '<two-previous-gate-cancellations>'
        and value['deadline'].__code__.co_filename == __file__ + '<previous-gate-reserve-and-start>',
        'Use the worker-prepared, unnested submission cutoff')
    return value


@contextmanager
def installed(*, prepared):
    """Bind before arbiter creation; caller retains original drain ownership.

    Both existing physical admission checks resolve deadline_passed through
    prefetch_two_copy's original globals. The copy entry/transport functions
    themselves are untouched. A resident-prefix cache with resident_depth1..3
    is required; this is not a policy for a global or unmarked cache.
    """
    from . import cpu_background_runtime as runtime
    from . import prefetch_full_policy as full, prefetch_two_copy as two
    from .cpu_background_cache import ConcurrentExpertSlotCache
    value = _prepared(prepared, full, two); cls = runtime.BackgroundArbiter
    require(cls._run is full._run_score_two
        and ConcurrentExpertSlotCache.prefetch is two.prefetch
        and ConcurrentExpertSlotCache._submit_reserved is two.submit_reserved,
        'Install only inside the original full-score two-copy budget scope')
    previous = vars(cls).get('_run', _ABSENT)
    proof = dict(enabled=True, action=ACTION, source_AST_reversion_verified=True,
        helper_source_sha256=value['helper_source_sha256'], references=dict(value['references']),
        score_loop_previous_gate_checks=2, actual_shared_deadline_callsites=2,
        previous_gate_source='Existing gate_ns[(same Token,target-1)] native-Gate-pre CPU publication',
        CPU_progress_not_GPU_completion=True,
        nonresident_targets_only=True, real_target_Gate_action_has_priority=True,
        future_Token_Gate_not_used=True, full_forecast_and_ranked_prefix_unchanged=True,
        actual_demand_priority_unchanged=True, already_submitted_copies_unchanged=True,
        new_GPU_or_pinned_storage_bytes=0, new_tensor_payload_bytes=0, new_hooks=0,
        new_tables_or_indices=0, new_queues=0, per_event_wrapper_calls=0,
        GPU_or_actor_drain_verified_by_this_scope=False,
        CPU_metadata='Two worker-prepared Python code objects/globals plus small scope proof; no claim of zero CPU metadata bytes',
        lifecycle='Caller constructs arbiter after entry and closes/drains it before exit',
        scope_restored=False)
    cls._run = value['loop']; two.deadline_passed = value['deadline']
    try:
        yield proof
        require(cls._run is value['loop'] and two.deadline_passed is value['deadline'],
            'Submission-cutoff binding changed before caller-owned drain')
    finally:
        if previous is _ABSENT:
            delattr(cls, '_run')
        else:
            cls._run = previous
        two.deadline_passed = value['original_deadline']
        proof['scope_restored'] = True
