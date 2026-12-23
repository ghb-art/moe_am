"""Bounded GC-only correction to the sealed, diagnostic postcopy profiler.

All GC callbacks are aggregated, including diagnostic export activity. Detailed
records cover only non-export cycles, with a fixed 1024-record ceiling and
priority for generation2. Logging capacity never invalidates a valid trace.
This module does not launch, build, freeze or accept the failed v1 attempt.
"""
from collections import Counter
from pathlib import Path
import ast
import inspect
import textwrap
import threading
import time

ROOT = Path('/opt/moe/data/results/deepseek_postcopy_profile_v2')
EX = Path('/opt/moe/data/execution/deepseek_postcopy_profile_v2')
V1_SHA256 = '8e3a9f1af0009767998400b6cab3020a9c7ea98414f4eb674b2caf80a3b8817e'
CONTEXTS = ('request_setup_model_or_tail', 'diagnostic_Kineto_export', 'unknown_context')


def require(ok, why):
    if not ok:
        raise ValueError(why)


class GCCollector:
    """Scalar GC callback brackets; no frame, Tensor or unbounded event list."""
    def __init__(self, capacity=1024, *, clock=time.perf_counter_ns,
                 python_thread=threading.get_ident, native_thread=threading.get_native_id):
        require(type(capacity) is int and 1 <= capacity <= 1024, 'GC detail capacity must stay within1024')
        self.capacity, self.clock = capacity, clock
        self.python_thread, self.native_thread = python_thread, native_thread
        self.details, self.active = [], {}
        self.rows = {(context, generation): dict(context=context, generation=generation,
            starts=0, stops_observed_here=0, completed=0, duration_valid=0,
            duration_ns_sum=0, duration_ns_max=None, collected=0, uncollectable=0,
            cross_context_stops=0, unmatched_stops=0, overwritten_unclosed_starts=0,
            invalid_duration=0) for context in CONTEXTS for generation in range(3)}
        self.callbacks = 0
        self.dropped = Counter()
        self.errors = Counter()

    def _detail(self, row):
        if 'diagnostic_Kineto_export' in (row['context_started'], row['context_stopped']):
            self.dropped['export_context_not_retained'] += 1
            return
        if len(self.details) < self.capacity:
            self.details.append(row)
            return
        if row['generation'] == 2:
            index = next((i for i, old in enumerate(self.details) if old['generation'] < 2), None)
            if index is not None:
                old = self.details.pop(index)
                self.dropped['evicted_generation'+str(old['generation'])+'_for_generation2'] += 1
                self.details.append(row)
                return
        self.dropped['capacity_generation'+str(row['generation'])] += 1

    def callback(self, phase, info, *, context, step):
        # A callback exception is ignored by CPython, so malformed observations
        # are counted explicitly rather than relying on a raised assertion.
        self.callbacks += 1
        generation = info.get('generation')
        if phase not in ('start', 'stop') or type(generation) is not int or generation not in range(3):
            self.errors['invalid_phase_or_generation'] += 1
            return
        if context not in CONTEXTS:
            context = 'unknown_context'
            self.errors['unknown_context'] += 1
        now, thread = self.clock(), self.python_thread()
        row = self.rows[context, generation]
        key = generation, thread
        if phase == 'start':
            row['starts'] += 1
            previous = self.active.get(key)
            if previous is not None:
                self.rows[previous['context'], generation]['overwritten_unclosed_starts'] += 1
            self.active[key] = dict(at_ns=now, context=context, step=step,
                python_thread=thread, native_thread=self.native_thread())
            return
        row['stops_observed_here'] += 1
        start = self.active.pop(key, None)
        if start is None:
            row['unmatched_stops'] += 1
            return
        own = self.rows[start['context'], generation]
        own['completed'] += 1
        own['cross_context_stops'] += int(context != start['context'])
        elapsed = now-start['at_ns']
        if elapsed < 0:
            own['invalid_duration'] += 1
            self.errors['clock_regression'] += 1
            elapsed = None
        else:
            own['duration_valid'] += 1
            own['duration_ns_sum'] += elapsed
            own['duration_ns_max'] = elapsed if own['duration_ns_max'] is None else max(own['duration_ns_max'], elapsed)
        for field in ('collected', 'uncollectable'):
            value = info.get(field)
            if type(value) is int and value >= 0:
                own[field] += value
        self._detail(dict(generation=generation, context_started=start['context'], context_stopped=context,
            started_ns=start['at_ns'], completed_ns=now, duration_ns=elapsed,
            python_thread=start['python_thread'], native_thread=start['native_thread'],
            model_step_at_start=start['step'], model_step_at_stop=step,
            collected=info.get('collected'), uncollectable=info.get('uncollectable')))

    def summary(self):
        rows = []
        for key, value in self.rows.items():
            row = dict(value)
            row['unclosed_starts_at_end'] = sum(s['context'] == key[0] and generation == key[1]
                for (generation, _), s in self.active.items())
            row['retained_detail_records'] = sum(d['context_started'] == key[0] and d['generation'] == key[1]
                for d in self.details)
            rows.append(row)
        return dict(callbacks_observed=self.callbacks, aggregates=rows,
            detail_capacity_records=self.capacity, retained_detail_records=len(self.details),
            dropped_detail_records=sum(self.dropped.values()), dropped_detail_reasons=dict(self.dropped),
            malformed_observation_counts=dict(self.errors), unclosed_brackets_at_end=len(self.active),
            unclosed_brackets=[dict(generation=generation, **start) for (generation, _), start in sorted(self.active.items())],
            detail_record_schema='One completed GC cycle per record; start and stop retained together',
            duration_scope='Monotonic CPU callback-start to callback-stop bracket, including callback overhead; duration is assigned to start context',
            GC_policy_changed=False, GC_detail_capacity_can_invalidate_trace=False,
            interpretation='Export-context GC is separate diagnostic overhead. All callbacks remain counted; missing detail records are explicit and are not missing GC cycles. Unclosed/invalid brackets are not assigned a fabricated duration.')


def scope_factory():
    """Exact reversible GC-only derivative of the sealed v1 scope."""
    from . import prefetch_postcopy_profile as v1
    from .common import sha_file
    require(sha_file(v1.__file__) == V1_SHA256, 'Frozen v1 profile source changed')
    original = textwrap.dedent(inspect.getsource(v1.profile_scope))
    before_callback = '''    def gc_callback(phase, info):
        if len(gc_rows) >= 1024:
            gc_overflow[0] = True
            return
        gc_rows.append(dict(phase=phase, generation=info['generation'],
            collected=info.get('collected'), uncollectable=info.get('uncollectable'),
            at_ns=time.perf_counter_ns(), python_thread=threading.get_ident(),
            native_thread=threading.get_native_id(), model_step_at_callback=counter.step,
            diagnostic_context=gc_context[0]))'''
    replacements = (
        ('    annotations, gc_rows = [], []\n    gc_overflow = [False]',
         '    annotations = []\n    gc_log = GCCollector(capacity=1024)\n    gc_rows = gc_log.details'),
        (before_callback, '''    def gc_callback(phase, info):
        gc_log.callback(phase, info, context=gc_context[0], step=counter.step)'''),
        ("events = kineto.events()\n        gc_context[0] = 'diagnostic_Kineto_export'",
         "gc_context[0] = 'diagnostic_Kineto_export'\n        events = kineto.events()"),
        ("require(len(exports) == 1 and not gc_overflow[0], 'Incomplete profiler shard or GC timeline capacity')",
         "require(len(exports) == 1, 'Incomplete profiler shard')"),
        ('main_thread=main, operations=numeric.rows, GC_events=gc_rows, GC_state_unchanged=True)',
         'main_thread=main, operations=numeric.rows, GC_events=gc_rows, GC_summary=gc_log.summary(), GC_state_unchanged=True)'),
        ('numeric_summary=numeric.summary(), numeric_rows=len(numeric.rows), gc_events=len(gc_rows),',
         'numeric_summary=numeric.summary(), numeric_rows=len(numeric.rows), gc_events=len(gc_rows), GC_summary=gc_log.summary(),'),
    )
    changed = original
    for before, after in replacements:
        require(changed.count(before) == 1, 'Original GC replacement boundary changed')
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(replacements):
        require(restored.count(after) == 1, 'GC derivative restoration is ambiguous')
        restored = restored.replace(after, before, 1)
    require(ast.dump(ast.parse(restored), include_attributes=False) == ast.dump(ast.parse(original), include_attributes=False),
            'GC correction changed original markers, kernel capture, CPU math or timing work')
    namespace = dict(v1.profile_scope.__globals__, GCCollector=GCCollector)
    exec(compile(changed, __file__+'<same-profile-bounded-GC>', 'exec'), namespace)
    return namespace['profile_scope']


def measure(lease, experiment, contract):
    """Run only a new namespace; v1 failed evidence is never treated as passed."""
    from . import prefetch_postcopy_profile as v1
    require(Path(experiment.ROOT).resolve() == ROOT, 'Use the fresh v2 result namespace, never overwrite v1')
    replacement, original = scope_factory(), v1.profile_scope
    v1.profile_scope = replacement
    try:
        return v1.measure(lease, experiment, contract)
    finally:
        v1.profile_scope = original
