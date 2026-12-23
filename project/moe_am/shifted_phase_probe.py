"""Read model-stream phases, observed CPU calls and native CUDA activities."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

from . import deepseek_shifted_timeline as timeline
from . import projected_cause_host, projected_cause_kernels
from . import warm_block_kernel_phases as kernel_phases
from . import warm_block_native_ids as native


class PhaseProbe:
    def __init__(self, trace, host):
        self.trace = trace
        self.host = host
        self.spans = []
        self.dispatch = None
        self.profiler = None

    @contextmanager
    def observe(self, label, step, layer):
        if step is None:
            yield
            return
        start, cpu = perf_counter_ns(), thread_time_ns()
        try:
            yield
        finally:
            self.spans.append((label, step, layer, start, perf_counter_ns(), thread_time_ns()-cpu))

    def model_event(self, label, layer, fn, *args, **kwargs):
        with self.observe(label, self.trace.model.step, layer):
            return fn(*args, **kwargs)

    def capture_class(self, base, control):
        probe = self

        class ObservedRequest(base.request_type):
            def consume(self, step, anchor, buffer, audit=None):
                if control:
                    return super().consume(step, anchor, buffer, audit)
                source = 26 if anchor is None else self.plan.source(anchor)
                label = 'history_prepare' if anchor is None else 'score'
                with probe.observe(label, step, source):
                    return super().consume(step, anchor, buffer, audit)

            def commit_prepared(self, step):
                if control:
                    return super().commit_prepared(step)
                with probe.observe('history_commit', step, 26):
                    return super().commit_prepared(step)

        class ObservedCapture(base):
            request_type = ObservedRequest

            def _enqueue(self, step, target, source):
                layer = 26 if target is None else self.request.plan.source(target)
                with probe.observe('publish_history' if target is None else 'publish_group', step, layer):
                    return super()._enqueue(step, target, source)

            def _capture(self, field, value, *, residual=False):
                if self.observer.phase != 'decode':
                    return super()._capture(field, value, residual=residual)
                with probe.observe('capture_embedding' if field == 0 else 'capture_branch',
                                   self.observer.calls-2, field):
                    return super()._capture(field, value, residual=residual)

        return ObservedCapture

    def start_after_prefill(self, *_):
        if self.trace.model.calls == 1:
            torch = self.trace.model.ctx.torch
            self.profiler = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.profiler.start()

    def finish(self, result):
        steps = result['decode_steps']
        if self.dispatch is None or len(self.dispatch.stamps) != steps*26:
            raise ValueError('Incomplete original readback timings')
        clocks = ['transfer_start', 'transfer_end', 'ids_ready', 'demand_start', 'demand_registered']
        native_rows = [[step, layer, *(stamps[name] for name in clocks)]
                       for (step, layer), stamps in sorted(self.dispatch.stamps.items())]
        host = self.host.resolve(steps)
        kernel_data = self.profiler.profiler.kineto_results
        events = kernel_data.events() if kernel_data is not None else ()
        cuda = self.trace.model.ctx.torch.autograd.DeviceType.CUDA
        by_stream = defaultdict(lambda: [0, 0])
        for event in events:
            name = event.name()
            if event.device_type() == cuda and name.startswith('Memcpy') and 'DtoH' in name:
                row = by_stream[event.device_resource_id()]
                row[0] += 1
                row[1] += event.end_ns()-event.start_ns()
        try:
            kernels = projected_cause_kernels.coverage(events, cuda)
            kernel_error = None
        except ValueError as error:
            kernels, kernel_error = [], str(error)
        return dict(timeline=self.trace.resolve(result), host_root=host, cpu_spans=self.spans,
                    native_fields=['step', 'layer', *clocks], native_cpu=native_rows,
                    kernels=kernels, kernel_error=kernel_error, d2h_streams=dict(sorted(by_stream.items())))


@contextmanager
def installed(ctx):
    from .cpu_background_cache import ConcurrentExpertSlotCache
    from .cpu_background_runtime import BackgroundArbiter
    from .deepseek_segmented_cache_adapter import _GroupedDemandView

    with ExitStack() as stack:
        trace = stack.enter_context(timeline.capture(ctx))
        trace.model.annotate = True
        host = stack.enter_context(projected_cause_host.capture(ctx))
        probe = PhaseProbe(trace, host)
        stack.enter_context(kernel_phases.markers(ctx, trace.model))
        stack.enter_context(projected_cause_kernels.initial_modules(ctx, trace.model))

        original_dispatch = native.dispatch
        acquire, release = _GroupedDemandView.acquire, _GroupedDemandView.release
        submit = ConcurrentExpertSlotCache._submit_reserved
        cutoff = BackgroundArbiter.close_early

        @contextmanager
        def dispatch(*, reuse=False, get_probe=None):
            if get_probe is not None or probe.dispatch is not None:
                raise ValueError('Unexpected second native dispatcher probe')
            with original_dispatch(reuse=reuse, get_probe=lambda: trace.model) as scope:
                probe.dispatch = scope
                yield scope

        def timed_acquire(view, key):
            return probe.model_event('lease_acquire', key[0], acquire, view, key)

        def timed_release(view, lease, completion):
            return probe.model_event('lease_release', view.order[0][0], release, view, lease, completion)

        def timed_submit(cache, ticket):
            if ticket.speculative:
                return submit(cache, ticket)
            return probe.model_event('demand_submit', ticket.key[0], submit, cache, ticket)

        def timed_cutoff(arbiter, step, layer):
            return probe.model_event('gate_cutoff', layer, cutoff, arbiter, step, layer)

        stack.enter_context(patch.object(native, 'dispatch', dispatch))
        stack.enter_context(patch.object(_GroupedDemandView, 'acquire', timed_acquire))
        stack.enter_context(patch.object(_GroupedDemandView, 'release', timed_release))
        stack.enter_context(patch.object(ConcurrentExpertSlotCache, '_submit_reserved', timed_submit))
        stack.enter_context(patch.object(BackgroundArbiter, 'close_early', timed_cutoff))
        stack.callback(ctx.model.register_forward_hook(probe.start_after_prefill).remove)
        try:
            yield probe
        finally:
            if probe.profiler is not None:
                probe.profiler.stop()
