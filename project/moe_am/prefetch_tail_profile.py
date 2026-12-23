"""Opt-in, CPU-only diagnosis of completed-request cleanup.

This is deliberately separate from official performance measurements. Wrappers
call the original functions unchanged and retain only integer timestamps,
labels and exception type names; they never keep request, Tensor or traceback
references. No CUDA operation, collection or automatic experiment is added.
"""
from contextlib import contextmanager
from functools import wraps
import threading
import time
import weakref


class TailProfile:
    def __init__(self, capacity=4096, context=None):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError('A positive bounded diagnostic capacity is required')
        self.capacity, self.events = capacity, []
        self.local = threading.local()
        self.context = weakref.ref(context) if context is not None else None

    def _active(self):
        context = self.context() if self.context is not None else None
        return None if context is None else bool(context.active)

    def wrap(self, name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            stack = getattr(self.local, 'stack', None)
            if stack is None:
                stack = self.local.stack = []
            frame = [time.perf_counter_ns(), 0]
            stack.append(frame)
            active = self._active()
            outcome = 'returned'
            try:
                return function(*args, **kwargs)
            except BaseException as error:
                outcome = type(error).__name__
                raise
            finally:
                end = time.perf_counter_ns()
                own = stack.pop()
                wall = end-own[0]
                if stack:
                    stack[-1][1] += wall
                if len(self.events) >= self.capacity:
                    raise RuntimeError('Tail profiling capacity exhausted; diagnostic invalid')
                self.events.append(dict(label=name, thread=threading.get_ident(),
                    started_ns=own[0], completed_ns=end, wall_ns=wall,
                    exclusive_ns=wall-own[1], outcome=outcome,
                    request_active_before=active, request_active_after=self._active()))
        return measured

    def call(self, label, function, *args, **kwargs):
        """Time a caller-owned boundary, e.g. explicit copy-stream sync."""
        return self.wrap(label, function)(*args, **kwargs)

    def summary(self):
        result = {}
        for event in self.events:
            row = result.setdefault(event['label'], dict(calls=0, wall_ns=0, exclusive_ns=0))
            row['calls'] += 1
            row['wall_ns'] += event['wall_ns']
            row['exclusive_ns'] += event['exclusive_ns']
        return result


def default_targets():
    """Resolve current scoped classes rather than importing frozen aliases."""
    from . import cpu_background_actor as actor
    from . import local_prefetch_13g_runtime_v2 as runtime
    from . import persistent_expert_slots as slots
    from . import prefetch_direct_inputs as direct
    from . import cpu_prefetch_core as history
    from . import cpu_prefetch_model as model
    from . import gamma_async_trial as native
    from . import local_single_async as observer
    from . import cpu_background_runtime as background
    from . import gamma_13g_dispatch_v2 as dispatch
    return (
        ('actor.finish', actor.BackgroundActor, 'finish'),
        ('input_pool.end_request', actor.InputSlots, 'end_request'),
        ('borrowed_arena.end_request', direct.BorrowedArena, 'end_request'),
        ('history.end_request', history.CpuRequest, 'end_request'),
        ('context.release', model.Context, 'release'),
        ('sink.release', runtime.EngineBridgeSink, 'release'),
        ('arbiter.finish', background.BackgroundArbiter, 'finish'),
        ('arbiter.stop_background', background.BackgroundArbiter, 'stop_background'),
        ('engine.end_request', slots.PersistentExpertSlots, 'end_request'),
        ('request.detach', runtime.SlotRequestRuntime, '_detach'),
        ('native_capture.remove_hooks', native.NativeGateCapture, '__exit__'),
        ('observer.remove_hooks', observer.SingleDecodeObserver, '__exit__'),
        ('dispatch.remove_hooks', dispatch.LruDispatchHooks, '__exit__'),
    )


@contextmanager
def installed(context=None, *, targets=None, capacity=4096):
    """Install after execution scopes; close all requests before leaving.

    Inclusive and exclusive CPU intervals are diagnostic quantities. They do
    not measure GPU busy time and must not be summed with overlapping stages
    or substituted for the independently measured request wall clock.
    """
    profile = TailProfile(capacity, context)
    saved = []
    try:
        for label, owner, name in default_targets() if targets is None else targets:
            own = name in vars(owner)
            before = getattr(owner, name)
            wrapped = profile.wrap(label, before)
            saved.append((owner, name, own, before, wrapped))
            setattr(owner, name, wrapped)
        yield profile
    finally:
        for owner, name, own, before, wrapped in reversed(saved):
            if vars(owner).get(name) is not wrapped:
                raise RuntimeError('Tail diagnostic wrapper changed inside scope')
            if own:
                setattr(owner, name, before)
            else:
                delattr(owner, name)
