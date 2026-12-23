"""Small native-kernel diagnostics for the projected LRU/6544/6788 comparison."""
from contextlib import ExitStack, contextmanager

from paper80_v2.resident import _derive

from . import warm_block_kernel_phases as phases, warm_block_layer_probe as timeline
from .gap80_probe import EVENT_RESOLUTION_NS


@contextmanager
def initial_modules(ctx, probe):
    # Native dense FFN and post-attention norm are independent module calls.
    # End the annotation before other post-hooks consume their outputs.
    scopes = {}
    def bind(stack, module, role):
        def pre(*_):
            if probe.step is not None:
                if role in scopes:
                    raise RuntimeError(f'Repeated {role} module before returning')
                tag = ctx.torch.profiler.record_function(f'{phases.PREFIX}{role}/{probe.step}/0')
                tag.__enter__()
                scopes[role] = tag
        def post(*_):
            if probe.step is not None:
                scopes.pop(role).__exit__(None, None, None)
        stack.callback(module.register_forward_pre_hook(pre).remove)
        stack.callback(module.register_forward_hook(post, prepend=True).remove)

    with ExitStack() as stack:
        bind(stack, ctx.modules[0][2], 'dense_ffn')
        bind(stack, ctx.modules[0][3], 'dense_norm')
        bind(stack, ctx.model.get_input_embeddings(), 'embedding')
        try:
            yield
            if scopes:
                raise RuntimeError('Unclosed native layer-0 kernel annotation')
        finally:
            for tag in reversed(tuple(scopes.values())):
                tag.__exit__(None, None, None)


@contextmanager
def capture(ctx):
    with ExitStack() as stack:
        probe = stack.enter_context(timeline.capture(ctx, annotate=True))
        stack.enter_context(phases.markers(ctx, probe))
        stack.enter_context(initial_modules(ctx, probe))
        profile = stack.enter_context(ctx.torch.profiler.profile(activities=[
            ctx.torch.profiler.ProfilerActivity.CPU, ctx.torch.profiler.ProfilerActivity.CUDA]))
        yield probe, profile


def launch_metadata(events, cuda, thread):
    starts = {}
    duplicates = set()
    for e in events:
        if e.device_type() == cuda or e.start_thread_id() != thread:
            continue
        if not e.name().startswith(('cudaLaunchKernel', 'cuLaunchKernel', 'cudaGraphLaunch', 'cuGraphLaunch')):
            continue
        key = e.correlation_id()
        if key <= 0:
            continue
        if key in starts:
            duplicates.add(key)
        starts[key] = e.start_ns()
    for key in duplicates:
        del starts[key]
    return starts


def gap_stats(windows, kernel_api):
    windows = sorted(windows)
    envelope = windows[-1][1] - windows[0][0]
    gaps = supported = after = after_ns = 0
    for (_, prev_end), (start, end) in zip(windows, windows[1:]):
        gap = max(0, start - prev_end)
        gaps += gap
        launch = kernel_api.get((start, end))
        # An actual CUDA launch API entry on the model host thread, with identical
        # correlation ID, bounds when the next kernel could have been enqueued.
        if launch is None or launch > start + EVENT_RESOLUTION_NS:
            continue
        supported += 1
        late = max(0, min(start, launch) - prev_end - EVENT_RESOLUTION_NS)
        if late:
            after += 1
            after_ns += late
    return dict(kernel_envelope_ns=envelope, between_kernel_ns=gaps,
                consecutive_pairs=len(windows)-1, launch_timestamp_pairs=supported,
                late_host_launch_pairs=after if supported else None,
                late_host_launch_lower_ns=after_ns if supported else None)


# Keep the existing Kineto mapping of each real model kernel to its decode role.
# Enrich each row in the same traversal, without exporting a full Kineto trace.
coverage = _derive(phases.coverage_rows, (
    ('    streams = set()', '    streams = set()\n    cuda_api = launch_metadata(events, cuda, regions[0][2])\n    kernel_api = {}'),
    ('            work[key].append(window)', '            work[key].append(window)\n            kernel_api[window] = cuda_api.get(event.correlation_id())'),
    ('                           active_ns=sum(end - start for start, end in windows),',
     '                           **gap_stats(windows, kernel_api),\n                           active_ns=sum(end - start for start, end in windows),'),
), launch_metadata=launch_metadata, gap_stats=gap_stats)


def finish(handle, result):
    probe, profile = handle
    steps = result['decode_steps']
    if steps != 8:
        raise ValueError(f'Expected 8 real decode tokens, got {steps}')
    model_timeline = probe.resolve(result, result['shared_copy'])
    torch = probe.ctx.torch
    kineto = profile.profiler.kineto_results
    events = kineto.events() if kineto is not None else []
    cuda = torch.autograd.DeviceType.CUDA
    gpu_activities = sum(e.device_type() == cuda for e in events)
    base = dict(steps=steps, model_timeline=model_timeline, gpu_activities=gpu_activities)
    if not gpu_activities:
        return dict(base, coverage='unmeasured', reason='No CUPTI GPU activities', kernel_rows=[])
    try:
        rows = coverage(events, cuda)
    except ValueError as exc:
        return dict(base, coverage='unmeasured', reason=str(exc), kernel_rows=[])
    expected = {(role, t, layer) for t in range(steps) for role, layers in (
        ('attention', range(27)), ('gate', range(1,27)), ('routed', range(1,27)), ('head', (-1,)),
        ('embedding', (0,)), ('dense_norm', (0,)), ('dense_ffn', (0,))) for layer in layers}
    shared = [r for r in rows if r['role'] in ('shared_early','shared_late')]
    actual = {(r['role'],r['step'],r['layer']) for r in rows if not r['role'].startswith('shared_')}
    missed = sorted(expected-actual)
    extra = sorted(actual-expected)
    shared_ok = (len(shared) == steps*26 == len({(r['step'],r['layer']) for r in shared}) and
                 sum(r['role']=='shared_early' for r in shared) == result['shared_copy']['shared_moved_before_wait'])
    complete = not missed and not extra and shared_ok
    return dict(base, coverage='complete' if complete else 'partial',
                reason=None if complete else 'Incomplete launch coverage, see missing/extra/shared',
                missing=missed, extra=extra, shared_ok=shared_ok, kernel_rows=rows)
