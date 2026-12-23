"""Quiet, bounded CPU-only expert-H2D submission diagnostics.

The older cpu_incremental_profile_runtime already measures
``expert_h2d_submit_cpu``. This narrower scope retains that boundary/name while
separating lookup, existing copy calls, Event wrappers and finalization. It
does not create CUDA Events, wait for GPU work or retain per-copy rows. Run it
only in a separate diagnostic request, never in formal throughput timing.
"""
from contextlib import contextmanager
from functools import wraps
import threading
import time

LABELS = ('expert_h2d_submit_cpu', 'expert_h2d_inner_start_cpu',
          'expert_h2d_source_lookup_cpu', 'expert_h2d_tensor_copy_submit_cpu',
          'expert_h2d_event_record_cpu',
          'expert_h2d_timed_token_synchronize_cpu', 'expert_h2d_inner_token_synchronize_cpu',
          'expert_h2d_event_synchronize_cpu')
ENTRY_COUNTERS = ('submit_attempt_calls', 'successful_submit_calls', 'demand_submit_calls', 'prefetch_submit_calls',
                  'timed_sync_calls', 'timed_sync_already_finished',
                  'timed_sync_shared_end_alias', 'timed_sync_shared_alias_already_finished')


class AggregateProfile:
    """Fixed counters; no Tensor, transfer token, request or traceback fields."""
    def __init__(self, request_id=None, *, max_depth=32):
        if request_id is not None and not isinstance(request_id, str):
            raise ValueError('Diagnostic request identity must be a string')
        if type(max_depth) is not int or not 1 <= max_depth <= 64:
            raise ValueError('Expected bounded diagnostic nesting')
        self.request_id, self.max_depth = request_id, max_depth
        # calls, errors, inclusive ns, exclusive ns, minimum ns, maximum ns.
        self.values = {name: [0, 0, 0, 0, None, 0] for name in LABELS}
        self.counters = dict.fromkeys(ENTRY_COUNTERS, 0)
        self.local = threading.local()
        self.lock = threading.Lock()
        self.active_calls = 0

    def _local(self):
        value = getattr(self.local, 'value', None)
        if value is None:
            value = self.local.value = dict(stack=[], submit=0, finalize=0)
        return value

    def add(self, name):
        with self.lock:
            self.counters[name] += 1

    def wrapper(self, name, function, *, region=None, restricted=None, inspect=None):
        @wraps(function)
        def measured(*args, **kwargs):
            local = self._local()
            if restricted is not None and not local[restricted]:
                return function(*args, **kwargs)
            if len(local['stack']) >= self.max_depth:
                raise RuntimeError('Expert submit diagnostic nesting exceeded')
            if inspect is not None:
                inspect(args, kwargs)
            with self.lock:
                self.active_calls += 1
            if region is not None:
                local[region] += 1
            # Only numeric, short-lived nesting frames; no per-copy event log.
            frame = [time.perf_counter_ns(), 0]
            local['stack'].append(frame)
            error = False
            success = False
            try:
                result = function(*args, **kwargs)
                success = True
                return result
            except BaseException:
                error = True
                raise
            finally:
                ended = time.perf_counter_ns()
                current = local['stack'].pop()
                elapsed = ended-current[0]
                if local['stack']:
                    local['stack'][-1][1] += elapsed
                if region is not None:
                    local[region] -= 1
                with self.lock:
                    row = self.values[name]
                    row[0] += 1; row[1] += int(error)
                    row[2] += elapsed; row[3] += elapsed-current[1]
                    row[4] = elapsed if row[4] is None else min(row[4], elapsed)
                    row[5] = max(row[5], elapsed)
                    self.active_calls -= 1
                    if name == LABELS[0] and success:
                        self.counters['successful_submit_calls'] += 1
        return measured

    def submit_entry(self, args, kwargs):
        kind = args[3] if len(args) > 3 else kwargs.get('kind')
        self.add('submit_attempt_calls')
        if kind == 'demand': self.add('demand_submit_calls')
        elif kind == 'prefetch': self.add('prefetch_submit_calls')

    def timed_sync_entry(self, args, kwargs):
        from .expert_cache_runtime import TorchTransferToken
        from .local_prefetch_13g_pinned import TimedTransferToken
        self.add('timed_sync_calls')
        token = args[0]
        if type(token) is TimedTransferToken:
            finished = token.finished is True
            if finished: self.add('timed_sync_already_finished')
            if type(token.inner) is TorchTransferToken and token.inner.event is token.end:
                self.add('timed_sync_shared_end_alias')
                if finished: self.add('timed_sync_shared_alias_already_finished')

    def summary(self):
        with self.lock:
            rows = {name: list(value) for name, value in self.values.items()}
            counters = dict(self.counters)
            active = self.active_calls
        if active:
            raise RuntimeError('Expert submit diagnostic still has active calls')
        metrics = []
        for name, (calls, errors, inclusive, exclusive, minimum, maximum) in rows.items():
            metrics.append(dict(operation=name, calls=calls, errors=errors,
                inclusive_ns=inclusive, exclusive_ns=exclusive,
                mean_ns=None if not calls else inclusive/calls,
                min_ns=minimum, max_ns=None if not calls else maximum))
        return dict(request_id=self.request_id, diagnostic_only=True,
            timing_clock='CPU perf_counter_ns; inclusive intervals overlap and are not additive',
            retained_per_copy_rows=0, metrics=metrics, counters=counters,
            source_derived=dict(assumption='Current cpu_shared_completion._submit success path, two tensor parts per expert',
                expected_tensor_copy_calls_for_all_successful_submits=2*counters['successful_submit_calls'],
                expected_python_event_creations_for_all_successful_submits=2*counters['successful_submit_calls'],
                note='Expected counts from source, not counts of driver/internal allocator events or physical DMA activities; failures may stop early'),
            scope='Event synchronize calls only inside timed/inner token finalization; scheduler-only and other stream waits excluded')


@contextmanager
def installed(torch_module=None, *, request_id=None):
    """Enter inside execution scopes, outside one drained diagnostic request.

    Tensor/Event methods forward every original argument and preserve results
    and errors. Calls outside a transport submission/finalization are not
    measured. They still pass through a small Python predicate in this
    diagnostic scope; its results must not be used as formal latency claims.
    """
    if torch_module is None:
        import torch as torch_module
    from . import cpu_shared_completion as shared
    from .deepseek_expert_cache_adapter import HostPackedExperts
    from .expert_cache_runtime import TorchTransferToken
    from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken
    state = AggregateProfile(request_id)
    saved = []
    def patch(owner, name, label, **options):
        own = name in vars(owner)
        before = getattr(owner, name)
        after = state.wrapper(label, before, **options)
        saved.append((owner, name, own, before, after))
        setattr(owner, name, after)
    try:
        patch(DirectPinnedTransfer, '_submit', LABELS[0], region='submit', inspect=state.submit_entry)
        patch(shared, '_timed_inner_start', LABELS[1], restricted='submit')
        patch(HostPackedExperts, '__call__', LABELS[2], restricted='submit')
        patch(torch_module.Tensor, 'copy_', LABELS[3], restricted='submit')
        # Keep Event construction untouched: Torch may use an extension-base
        # __new__/__init__ descriptor. Creation count is explicitly source-
        # derived; record/synchronize methods are measured independently.
        patch(torch_module.cuda.Event, 'record', LABELS[4], restricted='submit')
        patch(TimedTransferToken, 'synchronize', LABELS[5], region='finalize', inspect=state.timed_sync_entry)
        patch(TorchTransferToken, 'synchronize', LABELS[6], region='finalize')
        patch(torch_module.cuda.Event, 'synchronize', LABELS[7], restricted='finalize')
        yield state
        state.summary()
    finally:
        for owner, name, own, before, after in reversed(saved):
            if vars(owner).get(name) is not after:
                raise RuntimeError('Expert submit diagnostic method changed inside scope')
            if own: setattr(owner, name, before)
            else: delattr(owner, name)
