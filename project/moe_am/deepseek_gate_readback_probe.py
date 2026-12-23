"""Observe native Gate completion and the single real ID copy in separate clocks."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

from . import warm_block_native_ids as native
from .gap80_probe import EVENT_RESOLUTION_NS, EventClock, _offset
from .history_live_clock import GPUClockProbe, take_cuda_anchor


HOST_FIELDS = ('step', 'layer', 'gate_to_host_lo_ns', 'gate_to_host_hi_ns',
               'before_call_lo_ns', 'before_call_hi_ns', 'in_call_lo_ns', 'in_call_hi_ns',
               'host_to_registered_ns', 'call_wall_ns', 'call_thread_cpu_ns',
               'gate_mark_submission_ns', 'id_tensor_to_list_ns')
TRACE_FIELDS = ('step', 'layer', 'last_gate_kernel_to_copy_scope_ns',
                'copy_scope_to_cuda_api_ns', 'cuda_api_to_dma_start_ns', 'dma_ns',
                'dma_end_to_copy_scope_exit_ns', 'copy_api_wall_ns', 'stream_sync_wall_ns')
PREFIX = 'native-expert-ids/'


def host_split(gate, start, end):
    """Return total, pre-call and in-call durations after Gate on one clock."""
    if start > end:
        raise ValueError('Reversed native ID call timestamps')
    return end - gate, max(0, start - gate), end - max(gate, start)


def timestamp(event):
    return event.start_ns(), event.end_ns()


def trace_activities(events, cuda):
    regions, device, runtime = {}, defaultdict(list), defaultdict(list)
    for event in events:
        name = event.name()
        if name.startswith(PREFIX) and event.device_type() != cuda:
            step, layer, role = name[len(PREFIX):].split('/')
            key = int(step), int(layer), role
            if key in regions:
                raise ValueError(f'Duplicate native profiling scope {key}')
            regions[key] = (*timestamp(event), event.start_thread_id())
        elif event.device_type() == cuda:
            device[event.correlation_id()].append(event)
        elif name.startswith(('cudaLaunchKernel', 'cuLaunchKernel', 'cudaGraphLaunch',
                              'cuGraphLaunch', 'cudaMemcpy', 'cuMemcpy',
                              'cudaStreamSynchronize', 'cuStreamSynchronize')):
            runtime[event.start_thread_id()].append(event)
    for entries in runtime.values():
        entries.sort(key=lambda event: event.start_ns())
    return regions, device, runtime


def trace_rows(events, cuda, expected):
    from bisect import bisect_left

    regions, device, runtime = trace_activities(events, cuda)
    starts = {thread: [e.start_ns() for e in entries] for thread, entries in runtime.items()}

    def entries_in(region):
        start, end, thread = region
        xs = starts.get(thread, ())
        return runtime[thread][bisect_left(xs, start):bisect_left(xs, end)]

    rows, unknown = [], {}
    for step, layer in expected:
        gate = regions.get((step, layer, 'gate'))
        call = regions.get((step, layer, 'copy'))
        key = f'{step}/{layer}'
        if gate is None or call is None or gate[2] != call[2]:
            unknown[key] = 'missing_model_thread_scopes'
            continue
        kernel_ends = [timestamp(gpu)[1] for api in entries_in(gate) if 'Launch' in api.name()
                       and api.correlation_id() > 0 for gpu in device[api.correlation_id()]
                       if not gpu.name().startswith(('Memcpy', 'Memset'))]
        copies = [(api, gpu) for api in entries_in(call) if 'Memcpy' in api.name()
                  and api.correlation_id() > 0 for gpu in device[api.correlation_id()]
                  if gpu.name().startswith('Memcpy') and 'DtoH' in gpu.name()]
        if not kernel_ends or len(copies) != 1:
            unknown[key] = f'linked_gate_kernels_{len(kernel_ends)}_dtoh_{len(copies)}'
            continue
        api, gpu = copies[0]
        gate_end, api_start = max(kernel_ends), api.start_ns()
        dma_start, dma_end = timestamp(gpu)
        if (gate_end > dma_start + EVENT_RESOLUTION_NS or api_start > dma_start + EVENT_RESOLUTION_NS
                or dma_end > call[1] + EVENT_RESOLUTION_NS):
            unknown[key] = 'inconsistent_gate_api_dma_order'
            continue
        # API entry can precede Gate completion. Count only the portion from Gate onward.
        points = (gate_end, max(gate_end, call[0]), max(gate_end, call[0], api_start),
                  max(gate_end, call[0], api_start, dma_start),
                  max(gate_end, call[0], api_start, dma_end),
                  max(gate_end, call[0], api_start, dma_end, call[1]))
        sync = sum(e.end_ns() - e.start_ns() for e in entries_in(call) if 'Synchronize' in e.name())
        rows.append([step, layer, *(b - a for a, b in zip(points, points[1:])),
                     api.end_ns() - api.start_ns(), sync])
    return dict(rows=rows, unknown=unknown, gpu_activities=sum(map(len, device.values())))


class GateProbe:
    def __init__(self, ctx, profiling):
        self.ctx = ctx
        self.profiling = profiling
        self.step = None
        self.calls = 0
        self.gate_marks = {}
        self.call_cpu = {}
        self.scopes = {}
        self.dispatch = None
        self.profiler = None
        self.anchors = None

    def enter(self, *_):
        self.step = self.calls - 1 if self.calls else None
        self.calls += 1

    def leave(self, *_):
        if self.profiling and self.calls == 1:
            torch = self.ctx.torch
            self.profiler = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.profiler.start()
        self.step = None

    def region(self, layer, name):
        tag = self.ctx.torch.profiler.record_function(f'{PREFIX}{self.step}/{layer}/{name}')
        self.scopes[layer, name] = tag
        tag.__enter__()

    def gate_enter(self, layer, *_):
        if self.profiling and self.step is not None:
            self.region(layer, 'gate')

    def gate_exit(self, layer, *_):
        if self.step is None:
            return
        if self.profiling:
            self.scopes.pop((layer, 'gate')).__exit__(None, None, None)
        else:
            event = self.ctx.torch.cuda.Event(enable_timing=True)
            before = perf_counter_ns()
            event.record(self.ctx.model_stream)
            self.gate_marks[self.step, layer] = event, before

    def dispatch_stamp(self, scope, layer, name, stamp):
        if self.step is None:
            return
        if self.profiling and name == 'transfer_start':
            self.region(layer, 'copy')
        if name == 'transfer_end':
            self.call_cpu[self.step, layer][1] = thread_time_ns()
        stamp(scope, layer, name)
        if name == 'transfer_start':
            self.call_cpu[self.step, layer] = [thread_time_ns(), None]
        if self.profiling and name == 'transfer_end':
            self.scopes.pop((layer, 'copy')).__exit__(None, None, None)

    def resolve(self, result):
        steps = result['decode_steps']
        keys = [(step, layer) for step in range(steps) for layer in range(1, 27)]
        if self.dispatch is None or sorted(self.dispatch.stamps) != keys:
            raise ValueError('Incomplete native dispatch timing')
        if self.profiling:
            kineto = self.profiler.profiler.kineto_results
            return trace_rows(kineto.events() if kineto else (), self.ctx.torch.autograd.DeviceType.CUDA, keys)
        first = self.anchors[0]['event']
        clock = EventClock([dict(gpu_ns=_offset(first, a['event']), lo_ns=a['low_ns'],
                                hi_ns=a['high_ns']) for a in self.anchors], self.clock_error)
        rows = []
        for step, layer in keys:
            event, issued = self.gate_marks[step, layer]
            marks = self.dispatch.stamps[step, layer]
            start, end = marks['transfer_start'], marks['transfer_end']
            low, high = clock.bounds(_offset(first, event))
            bounds = [None] * 6
            if low is not None:
                low, high = max(low, issued), min(high, end)
                if low <= high:
                    bounds = [n for pair in zip(host_split(high, start, end), host_split(low, start, end))
                              for n in pair]
            cpu_start, cpu_end = self.call_cpu[step, layer]
            rows.append([step, layer, *bounds, marks['demand_registered'] - end, end - start,
                         cpu_end - cpu_start, start - issued, marks['ids_ready'] - end])
        return dict(rows=rows, clock=clock.receipt())


@contextmanager
def capture(ctx, *, profiling):
    from functools import partial

    from paper80_v2.resident import _derive
    from .shared_during_copy import SharedDuringCopies

    ordered = _derive(SharedDuringCopies._decode, (
        ("keys=tuple((layer,e) for e in sorted(cpu_ids));", "keys=view.order;"),
    ))
    probe = GateProbe(ctx, profiling)
    dispatch, stamp = native.dispatch, native.RequestDispatch.stamp

    @contextmanager
    def instrumented_dispatch(*, reuse=False, get_probe=None):
        if get_probe is not None or probe.dispatch is not None:
            raise ValueError('Unexpected second native dispatch observer')
        with dispatch(reuse=reuse, get_probe=lambda: probe) as scope:
            probe.dispatch = scope
            yield scope

    def dispatch_stamp(scope, layer, name):
        probe.dispatch_stamp(scope, layer, name, stamp)

    if not profiling:
        device = ctx.model_stream.device
        stream = ctx.torch.cuda.Stream(device=device)
        first = take_cuda_anchor(ctx.torch, stream)
        sampler = GPUClockProbe(ctx.torch, device, interval_seconds=.20)
        sampler.start()
    try:
        with ExitStack() as stack:
            stack.callback(ctx.model.register_forward_pre_hook(probe.enter, prepend=True).remove)
            stack.callback(ctx.model.register_forward_hook(probe.leave).remove)
            for layer in range(1, 27):
                gate = ctx.modules[layer][2].gate
                if profiling:
                    stack.callback(gate.register_forward_pre_hook(partial(probe.gate_enter, layer)).remove)
                stack.callback(gate.register_forward_hook(partial(probe.gate_exit, layer), prepend=True).remove)
            stack.enter_context(patch.object(SharedDuringCopies, '_decode', ordered))
            stack.enter_context(patch.object(native, 'dispatch', instrumented_dispatch))
            stack.enter_context(patch.object(native.RequestDispatch, 'stamp', dispatch_stamp))
            yield probe
    finally:
        if profiling:
            for scope in probe.scopes.values():
                scope.__exit__(None, None, None)
            if probe.profiler is not None:
                probe.profiler.stop()
        else:
            samples = sampler.close()
            last = take_cuda_anchor(ctx.torch, stream)
            probe.anchors = [first, *samples, last]
            probe.clock_error = sampler.error
