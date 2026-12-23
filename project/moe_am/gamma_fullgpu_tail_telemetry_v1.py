"""Bounded numeric-only telemetry for faithful full-GPU tail diagnosis.

The faithful default installs only a numeric GC callback. It does not wrap
prediction or CUDA APIs, start a sampler, change GC policy, inspect tensor
values, or alter the existing clock/RSS samplers. Serialization is later.
Instrumentation still changes CPU allocation/timing and is not invisible.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
import gc
from pathlib import Path
import threading
import time

MAX_ARENA_BYTES = 8 << 20
EVENT_COLUMNS = ('request', 'trial', 'tid', 'step', 'layer', 'scope',
                 'start_ns', 'end_ns', 'thread_cpu_start_ns', 'thread_cpu_end_ns')
GC_COLUMNS = ('request', 'trial', 'phase', 'generation', 'tid', 'wall_ns',
              'thread_cpu_ns', 'scope', 'step', 'layer', 'collected', 'uncollectable')
RESOURCE_COLUMNS = ('at_ns', 'usage_usec', 'user_usec', 'system_usec', 'nr_periods',
                    'nr_throttled', 'throttled_usec', 'nr_bursts', 'burst_usec',
                    'main_runtime_ns', 'main_runqueue_wait_ns', 'main_timeslices')
API_COLUMNS = ('request', 'trial', 'tid', 'step', 'layer', 'scope', 'api',
               'start_ns', 'end_ns', 'thread_cpu_start_ns', 'thread_cpu_end_ns', 'reserved')
API_NAMES = {1: 'cuda_event_record', 2: 'cuda_stream_wait_event'}
SCOPE_OUTSIDE = 0
SCOPE_FIRST = 1


class _Arena:
    def __init__(self, capacity, width):
        self.capacity = capacity
        self.width = width
        self.data = array('q', [0]) * (capacity * width)
        self.count = 0
        self.lock = threading.Lock()

    @property
    def nbytes(self):
        return self.data.itemsize * len(self.data)

    def rows(self, columns):
        count = self.count
        for index in range(count):
            base = index * self.width
            yield {name: self.data[base + field] for field, name in enumerate(columns)}


class Telemetry:
    """Fixed arenas; callbacks retain no per-record dict, tuple, or exception."""
    def __init__(self, *, event_capacity=4096, gc_capacity=16384,
                 resource_capacity=16384, api_capacity=4096):
        specs = ((event_capacity, len(EVENT_COLUMNS)), (gc_capacity, len(GC_COLUMNS)),
                 (resource_capacity, len(RESOURCE_COLUMNS)), (api_capacity, len(API_COLUMNS)))
        if any(type(cap) is not int or cap < 1 for cap, _ in specs):
            raise ValueError('Positive integer telemetry capacities required')
        requested = sum(cap * width * 8 for cap, width in specs)
        if requested > MAX_ARENA_BYTES:
            raise ValueError('Telemetry numeric arena exceeds 8 MiB')
        self.events = _Arena(event_capacity, len(EVENT_COLUMNS))
        self.collections = _Arena(gc_capacity, len(GC_COLUMNS))
        self.resources = _Arena(resource_capacity, len(RESOURCE_COLUMNS))
        self.api = _Arena(api_capacity, len(API_COLUMNS))
        if sum(a.nbytes for a in (self.events, self.collections, self.resources, self.api)) != requested:
            raise RuntimeError('Unexpected numeric element size')
        self.local = threading.local()
        self.request = -1
        self.trial = -1
        self.main_tid = threading.get_native_id()
        self.fatal = None
        self.active = False
        self.sampler_active = False
        self.cuda_api_spans = False
        self.prediction_spans = False
        # Stable bound method created once outside the measured path.
        self.callback = self.gc_callback

    def _fail(self, message):
        # Exceptional path only: retain a bounded string, never traceback frames.
        if self.fatal is None:
            self.fatal = str(message)[:512]

    def assert_healthy(self):
        if self.fatal is not None:
            raise RuntimeError('Tail telemetry invalid: ' + self.fatal)

    def reset(self, request, trial):
        if self.active or self.sampler_active:
            raise RuntimeError('Cannot reset live telemetry')
        self.assert_healthy()
        if type(request) is not int or request < 0 or type(trial) is not int or trial < 0:
            raise ValueError('Use external request/trial metadata with numeric tags')
        self.request, self.trial = request, trial
        for arena in (self.events, self.collections, self.resources, self.api):
            arena.count = 0
        self.local.scope = SCOPE_OUTSIDE
        self.local.step = -1
        self.local.layer = -1

    def gc_callback(self, phase, info):
        try:
            if phase == 'start':
                phase_id = 0
            elif phase == 'stop':
                phase_id = 1
            else:
                raise ValueError('Unknown GC callback phase')
            generation = info['generation']
            if type(generation) is not int or not 0 <= generation <= 2:
                raise ValueError('Unknown GC generation')
            wall = time.perf_counter_ns()
            cpu = time.thread_time_ns()
            tid = threading.get_native_id()
            arena = self.collections
            arena.lock.acquire()
            try:
                if arena.count >= arena.capacity:
                    self._fail('GC record capacity exhausted')
                    return
                i = arena.count * arena.width
                d = arena.data
                d[i] = self.request
                d[i+1] = self.trial
                d[i+2] = phase_id
                d[i+3] = generation
                d[i+4] = tid
                d[i+5] = wall
                d[i+6] = cpu
                d[i+7] = getattr(self.local, 'scope', SCOPE_OUTSIDE)
                d[i+8] = getattr(self.local, 'step', -1)
                d[i+9] = getattr(self.local, 'layer', -1)
                d[i+10] = info.get('collected', 0) if phase_id else 0
                d[i+11] = info.get('uncollectable', 0) if phase_id else 0
                arena.count += 1
            finally:
                arena.lock.release()
        except BaseException as error:
            self._fail(type(error).__name__ + ': ' + str(error))

    def event_finished(self, step, layer, scope, start, end, cpu_start, cpu_end):
        arena = self.events
        # Sole writer is the real model-owner thread. No per-event lock needed.
        if threading.get_native_id() != self.main_tid:
            self._fail('Prediction timing written by another thread')
            return
        if arena.count >= arena.capacity:
            self._fail('Prediction record capacity exhausted')
            return
        i = arena.count * arena.width
        d = arena.data
        d[i] = self.request
        d[i+1] = self.trial
        d[i+2] = self.main_tid
        d[i+3] = step
        d[i+4] = layer
        d[i+5] = scope
        d[i+6] = start
        d[i+7] = end
        d[i+8] = cpu_start
        d[i+9] = cpu_end
        arena.count += 1

    def api_finished(self, label, start, end, cpu_start, cpu_end):
        arena = self.api
        arena.lock.acquire()
        try:
            if arena.count >= arena.capacity:
                self._fail('Optional CUDA API timing capacity exhausted')
                return
            i = arena.count * arena.width
            d = arena.data
            d[i] = self.request
            d[i+1] = self.trial
            d[i+2] = threading.get_native_id()
            d[i+3] = getattr(self.local, 'step', -1)
            d[i+4] = getattr(self.local, 'layer', -1)
            d[i+5] = getattr(self.local, 'scope', SCOPE_OUTSIDE)
            d[i+6] = label
            d[i+7] = start
            d[i+8] = end
            d[i+9] = cpu_start
            d[i+10] = cpu_end
            d[i+11] = 0
            arena.count += 1
        finally:
            arena.lock.release()

    def inventory(self):
        return {'numeric_bytes': sum(a.nbytes for a in (self.events, self.collections, self.resources, self.api)),
                'max_numeric_bytes': MAX_ARENA_BYTES, 'event_capacity': self.events.capacity,
                'gc_record_capacity': self.collections.capacity,
                'resource_capacity': self.resources.capacity, 'api_capacity': self.api.capacity,
                'cuda_api_spans': self.cuda_api_spans,
                'prediction_spans': self.prediction_spans,
                'resource_sampler_active': self.sampler_active,
                'limitation': 'Scalar callback and numeric writes still perturb CPU timing/allocation; serialization is outside measurement.'}

    def event_rows(self):
        self.assert_healthy()
        return self.events.rows(EVENT_COLUMNS)

    def gc_rows(self):
        self.assert_healthy()
        return self.collections.rows(GC_COLUMNS)

    def resource_rows(self):
        self.assert_healthy()
        return self.resources.rows(RESOURCE_COLUMNS)

    def api_rows(self):
        self.assert_healthy()
        return self.api.rows(API_COLUMNS)


class ResourceSampler:
    """One additional low-frequency CPU observer; existing clock/RSS unchanged."""
    def __init__(self, telemetry, *, interval=.02, cpu_stat='/sys/fs/cgroup/cpu.stat',
                 schedstat=None):
        if interval < .02:
            raise ValueError('Resource poll interval must be at least 20 ms')
        self.telemetry = telemetry
        self.interval = interval
        self.cpu_stat = Path(cpu_stat)
        self.schedstat = Path(schedstat or f'/proc/self/task/{telemetry.main_tid}/schedstat')
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='tail-numeric-resource', daemon=True)

    def sample(self):
        numbers = {}
        for line in self.cpu_stat.read_text().splitlines():
            key, value = line.split()
            numbers[key] = int(value)
        sched = self.schedstat.read_text().split()
        if len(sched) != 3:
            raise ValueError('Unexpected main-thread schedstat shape')
        for required in ('usage_usec', 'user_usec', 'system_usec', 'nr_periods', 'nr_throttled', 'throttled_usec'):
            if required not in numbers:
                raise ValueError('Missing cgroup CPU counter: ' + required)
        arena = self.telemetry.resources
        if arena.count >= arena.capacity:
            raise RuntimeError('Resource record capacity exhausted')
        i = arena.count * arena.width
        d = arena.data
        d[i] = time.perf_counter_ns()
        d[i+1] = numbers['usage_usec']
        d[i+2] = numbers['user_usec']
        d[i+3] = numbers['system_usec']
        d[i+4] = numbers['nr_periods']
        d[i+5] = numbers['nr_throttled']
        d[i+6] = numbers['throttled_usec']
        d[i+7] = numbers.get('nr_bursts', -1)
        d[i+8] = numbers.get('burst_usec', -1)
        d[i+9] = int(sched[0])
        d[i+10] = int(sched[1])
        d[i+11] = int(sched[2])
        arena.count += 1

    def _run(self):
        try:
            while not self.stop.wait(self.interval):
                self.sample()
        except BaseException as error:
            self.telemetry._fail(type(error).__name__ + ': ' + str(error))

    def __enter__(self):
        if self.telemetry.sampler_active:
            raise RuntimeError('Resource sampler already active')
        self.telemetry.assert_healthy()
        self.sample()
        self.telemetry.sampler_active = True
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            self.telemetry._fail('Resource sampler failed to stop')
        else:
            try:
                self.sample()
            except BaseException as error:
                self.telemetry._fail(type(error).__name__ + ': ' + str(error))
        self.telemetry.sampler_active = False
        self.telemetry.assert_healthy()


@contextmanager
def instrument(telemetry, *, trial_module=None, torch_module=None,
               prediction_spans=False, cuda_api_spans=False):
    """Faithful GC-only default; optional diagnosis spans are a separate phase.

    Default reproduction associates GC times with the old saved event times;
    no new prediction wrapper or resource thread changes the allocation phase.
    """
    if prediction_spans and trial_module is None:
        from . import gamma_async_trial as trial_module
    if telemetry.active or telemetry.request < 0:
        raise RuntimeError('Reset unused telemetry before instrumenting')
    telemetry.assert_healthy()
    old_factory = trial_module._cpu_serial_observer_class if prediction_spans else None
    saved_record = saved_wait = None

    def factory(origin, stream):
        base = old_factory(origin, stream)
        class Observed(base):
            def _first(self, layer, z, source_norm=None):
                old_scope = getattr(telemetry.local, 'scope', SCOPE_OUTSIDE)
                old_step = getattr(telemetry.local, 'step', -1)
                old_layer = getattr(telemetry.local, 'layer', -1)
                step = self.step
                telemetry.local.scope = SCOPE_FIRST
                telemetry.local.step = step
                telemetry.local.layer = layer
                start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                try:
                    return super()._first(layer, z, source_norm=source_norm)
                finally:
                    cpu_end = time.thread_time_ns()
                    end = time.perf_counter_ns()
                    telemetry.event_finished(step, layer, SCOPE_FIRST, start, end, cpu_start, cpu_end)
                    telemetry.local.scope = old_scope
                    telemetry.local.step = old_step
                    telemetry.local.layer = old_layer
        return Observed

    try:
        if prediction_spans:
            trial_module._cpu_serial_observer_class = factory
        if cuda_api_spans:
            if torch_module is None:
                import torch as torch_module
            saved_record = torch_module.cuda.Event.record
            saved_wait = torch_module.cuda.Stream.wait_event
            def record(self, *args, **kwargs):
                start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                try:
                    return saved_record(self, *args, **kwargs)
                finally:
                    telemetry.api_finished(1, start, time.perf_counter_ns(), cpu_start, time.thread_time_ns())
            def wait(self, *args, **kwargs):
                start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                try:
                    return saved_wait(self, *args, **kwargs)
                finally:
                    telemetry.api_finished(2, start, time.perf_counter_ns(), cpu_start, time.thread_time_ns())
            torch_module.cuda.Event.record = record
            torch_module.cuda.Stream.wait_event = wait
        telemetry.cuda_api_spans = bool(cuda_api_spans)
        telemetry.prediction_spans = bool(prediction_spans)
        gc.callbacks.append(telemetry.callback)
        telemetry.active = True
        yield telemetry
    finally:
        telemetry.active = False
        if telemetry.callback in gc.callbacks:
            gc.callbacks.remove(telemetry.callback)
        if old_factory is not None:
            trial_module._cpu_serial_observer_class = old_factory
        if saved_record is not None:
            torch_module.cuda.Event.record = saved_record
        if saved_wait is not None:
            torch_module.cuda.Stream.wait_event = saved_wait
        telemetry.assert_healthy()
