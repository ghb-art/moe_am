"""Bounded numeric diagnostics for the fused CPU lookahead grid.

The recorder forwards original calls, keeps no Tensor/token/frame references,
and never belongs to formal timing. GPU rows are eight model-stream Event
brackets, not kernel occupancy or a calibrated CPU/GPU overlap estimate.
"""
from contextlib import contextmanager
from functools import wraps
import statistics
import threading
import time


MAX_ROWS = 24_000
MAX_MODEL_PAIRS = 8


def quantile(values, p):
    if not values:
        return None
    values = sorted(values)
    at = (len(values) - 1) * p
    lo = int(at)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (at - lo)


class NumericProfile:
    def __init__(self, *, capacity=MAX_ROWS, clock=time.perf_counter_ns):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError('Profile row capacity must be positive and bounded')
        self.capacity, self.clock = capacity, clock
        self.rows, self.local = [], threading.local()
        self.lock = threading.Lock()
        self.model_calls = 0
        self.model_step = None
        self.model_pairs, self.pending_model = [], None

    def fields(self, **explicit):
        current = getattr(self.local, 'event', {})
        result = dict(step=current.get('step'), layer=current.get('layer'), phase='decode')
        result.update(explicit)
        return result

    def append(self, row):
        if any(not isinstance(v, (str, int, float, bool, type(None))) for v in row.values()):
            raise ValueError('Diagnostic rows may retain scalar metadata only')
        with self.lock:
            if len(self.rows) >= self.capacity:
                raise RuntimeError('Bounded profile capacity exhausted; diagnostic is invalid')
            self.rows.append(row)

    def duration(self, label, elapsed, **fields):
        if type(elapsed) is not int or elapsed < 0:
            raise ValueError('Native duration counter regressed')
        self.append(dict(operation=label, started_ns=None, completed_ns=None,
            wall_ns=elapsed, exclusive_ns=None, thread=threading.get_ident(),
            outcome='returned', clock='native_duration_only', **self.fields(**fields)))

    def wrap(self, label, function, *, coordinates=None):
        @wraps(function)
        def measured(*args, **kwargs):
            fields = {} if coordinates is None else coordinates(args, kwargs)
            fields = self.fields(**fields)
            if fields.get('phase') not in ('decode', 'request_tail'):
                return function(*args, **kwargs)
            stack = getattr(self.local, 'stack', None)
            if stack is None:
                stack = self.local.stack = []
            frame = [self.clock(), 0]
            stack.append(frame)
            outcome = 'returned'
            try:
                return function(*args, **kwargs)
            except BaseException as error:
                outcome = type(error).__name__
                raise
            finally:
                ended = self.clock()
                started, child = stack.pop()
                elapsed = ended - started
                if stack:
                    stack[-1][1] += elapsed
                self.append(dict(operation=label, started_ns=started, completed_ns=ended,
                    wall_ns=elapsed, exclusive_ns=elapsed-child,
                    thread=threading.get_ident(), outcome=outcome,
                    clock='CPU perf_counter_ns', **fields))
        return measured

    def summary(self):
        if getattr(self.local, 'stack', []):
            raise RuntimeError('Profiling call has not completed')
        result = []
        for label in sorted({r['operation'] for r in self.rows}):
            rows = [r for r in self.rows if r['operation'] == label]
            values = [r['wall_ns'] / 1000 for r in rows]
            exclusive = [r['exclusive_ns'] for r in rows if r['exclusive_ns'] is not None]
            result.append(dict(operation=label, calls=len(rows),
                mean_us=statistics.mean(values), p50_us=quantile(values, .5),
                p95_us=quantile(values, .95), max_us=max(values), sum_ms=sum(values)/1000,
                exclusive_sum_ms=sum(exclusive)/1e6 if len(exclusive) == len(rows) else None,
                errors=sum(r['outcome'] != 'returned' for r in rows)))
        return result


class MatcherProfile:
    """Proxy only; exact matching buffers and native functions remain shared."""
    def __init__(self, native, profile):
        self.native, self.profile = native, profile
        self._match = profile.wrap('query_projection_normalization_search_select_cpu', native.match)
        self._route = profile.wrap('predicted_state_gamma_gate_top6_cpu', native.route)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def add_layer(self, *args, **kwargs):
        return self.native.add_layer(*args, **kwargs)

    def match(self, layer, a, m, step):
        self.profile.local.event = dict(step=step, layer=layer)
        return self._match(layer, a, m, step)

    def route(self, layer, z, m, a, compose):
        self.profile.local.event = dict(step=getattr(self.profile.local, 'event', {}).get('step'), layer=layer)
        return self._route(layer, z, m, a, compose)


class ModuleProfile:
    def __init__(self, module, profile):
        self.module, self.profile = module, profile

    def __getattr__(self, name):
        return getattr(self.module, name)

    def Matcher(self, *args, **kwargs):
        return MatcherProfile(self.module.Matcher(*args, **kwargs), self.profile)


class ResidualProfile:
    def __init__(self, module, profile):
        self.module, self.profile = module, profile
        self._accept = profile.wrap('native_true_BF16_residual_accept_cpu', module.accept)

    def accept(self, target, *args):
        self.profile.local.event = dict(step=getattr(self.profile.local, 'event', {}).get('step'), layer=target)
        return self._accept(target, *args)


@contextmanager
def patched(owner, name, value):
    own = name in vars(owner)
    before = vars(owner)[name] if own else getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield value
    finally:
        if vars(owner).get(name) is not value:
            raise RuntimeError('Diagnostic method binding changed before its restore: ' + name)
        if own:
            setattr(owner, name, before)
        else:
            delattr(owner, name)


def _bind_model(profile, ctx):
    torch = ctx.torch

    def before(_module, args, kwargs):
        profile.model_calls += 1
        ids = kwargs.get('input_ids', args[0] if args else None)
        if profile.model_calls == 1:
            profile.model_step = None
            return
        if ids is None or ids.shape[-1] != 1 or profile.pending_model is not None:
            raise RuntimeError('Independent profile expected one native decode forward')
        step = profile.model_calls - 2
        if step >= MAX_MODEL_PAIRS:
            raise RuntimeError('Independent profile supports at most eight decode forwards')
        profile.model_step = step
        started = profile.clock()
        event = torch.cuda.Event(enable_timing=True)
        event.record(ctx.model_stream)
        profile.pending_model = step, started, event

    def after(_module, _args, _kwargs, _output):
        if profile.model_calls == 1:
            return
        if profile.pending_model is None:
            raise RuntimeError('Missing profile model-stream start')
        step, started, event = profile.pending_model
        end = torch.cuda.Event(enable_timing=True)
        end.record(ctx.model_stream)
        profile.model_pairs.append((step, event, end))
        profile.pending_model = None
        ended = profile.clock()
        profile.append(dict(operation='model_forward_host_interval', started_ns=started,
            completed_ns=ended, wall_ns=ended-started,
            exclusive_ns=None, thread=threading.get_ident(), outcome='returned',
            clock='CPU perf_counter_ns; includes native waits and host submission',
            phase='decode', step=step, layer=None))

    handles = [ctx.model.register_forward_pre_hook(before, with_kwargs=True),
               ctx.model.register_forward_hook(after, with_kwargs=True)]
    return handles


@contextmanager
def installed(ctx, method, *, capacity=MAX_ROWS):
    """Enter through run(profile_scopes=...), outside one drained 8D request.

    This scope creates16 diagnostic CUDA Events, no CUDA Tensor, queue, cache
    or history copy. It forwards all existing transfers/waits and adds none.
    """
    from contextlib import ExitStack
    from . import prefetch_fused_grid_gpu as driver
    from . import prefetch_direct_inputs as direct
    from . import cpu_background_actor as background
    from . import cpu_background_runtime as runtime
    from .cpu_prefetch_core import CpuRequest
    from .first_layer_prefetch_core import FirstLayerRequest
    from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken
    from .local_single_packet import PacketActor
    from .cpu_special_scheduler import CompletionWaitArbiter
    from .local_prefetch_13g_runtime_v2 import EngineBridgeSink

    if ctx.active or ctx.background_pool.active:
        raise RuntimeError('Install independent profiling between requests')
    profile = NumericProfile(capacity=capacity)
    result = dict(diagnostic_only=True, formal_performance=False, passed=False)
    history = ctx.cpu_history
    original_module = history.native_module
    history.native_module = ModuleProfile(original_module, profile)
    handles = _bind_model(profile, ctx)
    failed = False

    def coords_packet(args, _kwargs):
        packet = args[1]
        return dict(step=packet.step, layer=packet.layer, packet_kind=packet.kind)

    def current_input(function, *, source0=False):
        @wraps(function)
        def measured(pool, packet, *args, **kwargs):
            profile.local.event = dict(step=packet.step, layer=packet.layer)
            before = ((pool.submit_ns, pool.wait_ns) if source0 else
                      (pool.copy_submit_ns, pool.wait_ns))
            value = profile.wrap('source0_input_D2H_prepare_cpu' if source0 else 'input_D2H_prepare_cpu',
                function, coordinates=lambda _a, _k: dict(step=packet.step, layer=packet.layer,
                    packet_kind=packet.kind))(pool, packet, *args, **kwargs)
            if packet.kind != 'begin':
                after = ((pool.submit_ns, pool.wait_ns) if source0 else
                         (pool.copy_submit_ns, pool.wait_ns))
                for index, name in enumerate(('submit', 'wait')):
                    profile.duration(('source0_D2H_' if source0 else 'native_D2H_') + name,
                        after[index]-before[index], step=packet.step, layer=packet.layer)
            return value
        return measured

    old_h2d, old_finish = driver.native_h2d, driver.transfer_finish
    old_residual, old_source0 = driver.native_residual, driver.source0_inputs

    @contextmanager
    def h2d(*args, **kwargs):
        with old_h2d(*args, **kwargs) as metrics:
            actual = DirectPinnedTransfer._submit
            def submit(this, values, key, kind):
                started = profile.clock()
                token = actual(this, values, key, kind)
                ended = profile.clock()
                record = token.record
                if record.get('phase') == 'decode':
                    profile.append(dict(operation='actual_expert_H2D_submit_cpu',
                        started_ns=started, completed_ns=ended, wall_ns=ended-started,
                        exclusive_ns=None, thread=threading.get_ident(), outcome='returned',
                        clock='CPU perf_counter_ns', phase='decode', step=record['step'],
                        layer=key[0], expert=key[1], copy_kind=kind))
                return token
            with patched(DirectPinnedTransfer, '_submit', submit):
                yield metrics

    @contextmanager
    def finish(*args, **kwargs):
        with old_finish(*args, **kwargs):
            actual = TimedTransferToken.synchronize
            def synchronize(token):
                if token.record.get('phase') != 'decode':
                    return actual(token)
                record = token.record
                return profile.wrap('actual_expert_H2D_completion_wait_cpu', actual,
                    coordinates=lambda _a, _k: dict(step=record['step'], layer=record['layer'],
                        expert=record['expert'], copy_kind=record['kind']))(token)
            with patched(TimedTransferToken, 'synchronize', synchronize):
                yield

    @contextmanager
    def residual(*args, **kwargs):
        supplied = kwargs.get('module')
        if supplied is None:
            raise RuntimeError('Profile must wrap the actual selected native residual module')
        kwargs['module'] = ResidualProfile(supplied, profile)
        with old_residual(*args, **kwargs) as native:
            yield native

    @contextmanager
    def source0(*args, **kwargs):
        from .first_layer_prefetch_runtime import FirstInputs
        with old_source0(*args, **kwargs) as metrics:
            with patched(FirstInputs, 'prepare', current_input(FirstInputs.prepare, source0=True)):
                yield metrics

    def wrap_method(stack, owner, name, label, coordinates=None):
        stack.enter_context(patched(owner, name, profile.wrap(label, getattr(owner, name),
            coordinates=coordinates)))

    try:
        with ExitStack() as scopes:
            for name, value in (('native_h2d', h2d), ('transfer_finish', finish),
                                ('native_residual', residual), ('source0_inputs', source0)):
                scopes.enter_context(patched(driver, name, value))
            scopes.enter_context(patched(direct, 'prepare', current_input(direct.prepare)))
            for name in ('finish_token', 'commit_token'):
                wrap_method(scopes, CpuRequest, name, 'online_real_history_commit_cpu',
                    lambda a, k: dict(step=a[0].step))
            wrap_method(scopes, FirstLayerRequest, 'finish_token', 'source0_history_commit_cpu',
                lambda a, k: dict(step=a[0].step))
            wrap_method(scopes, PacketActor, 'submit', 'producer_packet_publish_cpu', coords_packet)
            wrap_method(scopes, PacketActor, 'finish', 'CPU_actor_finish_and_join',
                lambda a, k: dict(phase='request_tail'))
            wrap_method(scopes, runtime.BackgroundArbiter, 'submit', 'prefetch_result_queue_publish_cpu',
                lambda a, k: dict(step=a[1]['decode_step'], layer=a[1]['target_layer']))
            wrap_method(scopes, EngineBridgeSink, '__call__', 'CPU_prediction_ID_consumer',
                lambda a, k: dict(step=a[1]['decode_step'], layer=a[1]['target_layer']))
            original_wait = CompletionWaitArbiter._wait_copy_completion
            measured_wait = profile.wrap('prefetch_worker_inflight_wait_cpu', original_wait,
                coordinates=lambda a, k: dict(step=a[0].record.get('step'),
                    layer=a[0].record.get('layer')))
            scopes.enter_context(patched(CompletionWaitArbiter, '_wait_copy_completion', staticmethod(measured_wait)))
            yield result
        if profile.pending_model is not None or len(profile.model_pairs) != 8 or profile.model_calls != 9:
            raise RuntimeError('Independent profiling did not cover exactly eight actual decode forwards')
        gpu_rows = []
        for step, start, end in profile.model_pairs:
            if not end.query():
                raise RuntimeError('Drained model-stream profile event is unexpectedly incomplete')
            gpu_rows.append(dict(step=step, elapsed_ms=float(start.elapsed_time(end)),
                scope='Model-stream CUDA Event bracket; includes waits and host submission gaps, not pure GPU kernel time'))
        actor = getattr(ctx, 'last_gpu_actor', None)
        if actor is None or actor.worker.is_alive():
            raise RuntimeError('Independent profile CPU worker did not drain')
        predictions = actor.results
        for row in predictions:
            profile.duration('prediction_queue_wait_from_actual_actor',
                row['worker_started_ns']-row['enqueued_ns'], step=row['step'], layer=row['layer'])
            profile.append(dict(operation='prediction_input_to_CPU_ID_ready_actual_actor',
                started_ns=row['enqueued_ns'], completed_ns=row['cpu_result_ready_ns'],
                wall_ns=row['cpu_result_ready_ns']-row['enqueued_ns'], exclusive_ns=None,
                thread=None, outcome='returned', clock='CPU perf_counter_ns', phase='decode',
                step=row['step'], layer=row['layer']))
        if len(predictions) != 200:
            raise RuntimeError('Independent profile prediction event count differs')
        summary = profile.summary()
        counts = {row['operation']: row['calls'] for row in summary}
        if (counts.get('native_true_BF16_residual_accept_cpu') != 200
                or counts.get('predicted_state_gamma_gate_top6_cpu') != 200
                or not counts.get('query_projection_normalization_search_select_cpu')):
            raise RuntimeError('Actual residual/matcher/Gate profile interception is incomplete')
        result.update(passed=True, operations=profile.rows, operation_summary=summary,
            model_stream_brackets=gpu_rows, decode_steps=8, prediction_events=200,
            method=dict(method), retained_numeric_rows=len(profile.rows), row_capacity=profile.capacity,
            new_GPU_tensor_bytes=0, added_diagnostic_CUDA_events=16,
            GPU_prediction_kernel_count=None,
            GPU_prediction_kernel_scope='The retained matching/projection/Gate path is CPU-only; this bounded numeric probe does not count CUDA kernels dynamically',
            CPU_GPU_overlap=None,
            CPU_GPU_overlap_reason='No cross-clock calibration or kernel trace in this bounded profile; CPU intervals and GPU bracket durations are reported separately',
            additive_cost_claim=False,
            interpretation='Nested/concurrent inclusive intervals overlap. Native D2H duration counters have no absolute CPU timestamp; do not sum them with their enclosing prepare wall time. Model brackets are not kernel occupancy or isolated stalls.')
    except BaseException:
        failed = True
        raise
    finally:
        for handle in reversed(handles):
            handle.remove()
        history.native_module = original_module
        profile.model_pairs.clear()
        profile.pending_model = None
        if not failed and not result.get('passed'):
            raise RuntimeError('Independent profile did not publish a complete result')


profile_scopes = installed
