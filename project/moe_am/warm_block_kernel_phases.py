"""Correlate exact DeepSeek decode launches with their actual GPU kernels."""

from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from .warm_block_layer_probe import REGION as ROUTED


PREFIX = 'moe-kernel-phase/'


@contextmanager
def markers(ctx, probe):
    torch = ctx.torch
    spans = {}

    def label(role, layer):
        return f'{PREFIX}{role}/{probe.step}/{layer}'

    def pair(stack, start, end, role, layer):
        def enter(*_):
            if probe.step is not None:
                key = role, probe.step, layer
                if key in spans:
                    raise RuntimeError('Repeated kernel annotation')
                scope = torch.profiler.record_function(label(role, layer))
                scope.__enter__()
                spans[key] = scope

        def leave(*_):
            if probe.step is not None:
                spans.pop((role, probe.step, layer)).__exit__(None, None, None)

        stack.callback(start.register_forward_pre_hook(enter).remove)
        stack.callback(end.register_forward_hook(leave, prepend=True).remove)

    shared = {id(modules[2].shared_experts): layer for layer, modules in ctx.modules.items() if layer}
    call = torch.nn.Module._call_impl

    def invoke(module, *args, **kwargs):
        layer = shared.get(id(module))
        if probe.step is None or layer is None or 'forward' in vars(module):
            return call(module, *args, **kwargs)
        # Early materialization and the native late path both use this call.
        # The one-shot consumer of an already computed result has no kernels.
        placements = probe.layers[probe.step, layer]
        role = 'shared_late' if 'routed_end' in placements else 'shared_early'
        with torch.profiler.record_function(label(role, layer)):
            return call(module, *args, **kwargs)

    with ExitStack() as stack:
        for layer, (block, attention, ffn, _) in ctx.modules.items():
            pair(stack, block, attention, 'attention', layer)
            if layer:
                pair(stack, ffn.gate, ffn.gate, 'gate', layer)
        pair(stack, ctx.model.lm_head, ctx.model.lm_head, 'head', -1)
        stack.enter_context(patch.object(torch.nn.Module, '_call_impl', invoke))
        try:
            yield
            if spans:
                raise RuntimeError('Unclosed GPU kernel annotations')
        finally:
            for value in reversed(tuple(spans.values())):
                value.__exit__(None, None, None)


def role_key(name):
    if name.startswith(ROUTED):
        step, layer = name.removeprefix(ROUTED).split('/')
        return 'routed', int(step), int(layer)
    if name.startswith(PREFIX):
        role, step, layer = name.removeprefix(PREFIX).split('/')
        return role, int(step), int(layer)
    return None


def merged_intervals(items):
    out = []
    for start, end in sorted(items):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], end)
        else:
            out.append((start, end))
    return out


def coverage_rows(events, cuda):
    regions = []
    for event in events:
        key = role_key(event.name()) if event.device_type() != cuda else None
        if key is not None:
            regions.append((event.start_ns(), event.end_ns(), event.start_thread_id(), key))
    regions.sort()
    if not regions or len({r[2] for r in regions}) != 1 or len({r[3] for r in regions}) != len(regions):
        raise ValueError('Kernel role annotations do not have unique positions on the model thread')
    if any(a[1] > b[0] for a, b in zip(regions, regions[1:])):
        raise ValueError('Unexpected overlapping host kernel roles')
    starts = [r[0] for r in regions]
    launches = {}
    for event in events:
        if event.device_type() == cuda or event.start_thread_id() != regions[0][2]:
            continue
        start = event.start_ns()
        index = bisect_right(starts, start) - 1
        if index >= 0 and start < regions[index][1] and event.correlation_id() > 0:
            launches[event.correlation_id()] = regions[index][3]

    h2d = defaultdict(list)
    work = defaultdict(list)
    streams = set()
    for event in events:
        if event.device_type() != cuda:
            continue
        name = event.name()
        window = event.start_ns(), event.end_ns()
        if name.startswith('Memcpy') and ('HtoD' in name or 'H2D' in name):
            h2d[event.device_index()].append(window)
        key = launches.get(event.linked_correlation_id())
        if key is not None and not name.startswith(('Memcpy', 'Memset')) and window[1] > window[0]:
            streams.add((event.device_index(), event.device_resource_id()))
            work[key].append(window)
    if len(streams) != 1:
        raise ValueError('Native GPU kernels were not confined to one model stream')
    device, _ = next(iter(streams))
    transfers = merged_intervals(h2d[device])
    ends = [end for _, end in transfers]
    result = []
    for key, windows in sorted(work.items()):
        role, step, layer = key
        overlap = 0
        for start, end in windows:
            index = bisect_right(ends, start)
            while index < len(transfers) and transfers[index][0] < end:
                left, right = transfers[index]
                overlap += max(0, min(end, right) - max(start, left))
                index += 1
        result.append(dict(step=step, layer=layer, role=role, kernels=len(windows),
                           active_ns=sum(end - start for start, end in windows),
                           h2d_overlap_ns=overlap if transfers else None))
    return result


def resolve(profiler, torch, steps, moved_shared):
    events = profiler.profiler.kineto_results.events()
    rows = coverage_rows(events, torch.autograd.DeviceType.CUDA)
    actual = {(r['role'], r['step'], r['layer']) for r in rows}
    expected = {(role, t, layer) for t in range(steps) for role, layers in
                (('attention', range(27)), ('gate', range(1, 27)), ('routed', range(1, 27)), ('head', (-1,)))
                for layer in layers}
    shared = [r for r in rows if r['role'].startswith('shared_')]
    if (actual != expected | {(r['role'], r['step'], r['layer']) for r in shared}
            or len(shared) != steps * 26 or len({(r['step'], r['layer']) for r in shared}) != len(shared)
            or sum(r['role'] == 'shared_early' for r in shared) != moved_shared):
        raise ValueError('GPU kernel trace is missing native or shared branch coverage')
    return rows


def outside(trace):
    """Sum the same model clock's regions outside inclusive physical layers."""
    result = dict(before_first_layer=0, between_layers=0, after_last_layer=0, between_tokens=0)
    previous = None
    for begin, end, layers in trace['tokens']:
        gpu = [layer[0] for layer in layers]
        result['before_first_layer'] += gpu[0][0] - begin[0]
        result['after_last_layer'] += end[0] - gpu[-1][-1]
        result['between_layers'] += sum(b[0] - a[-1] for a, b in zip(gpu, gpu[1:]))
        if previous is not None:
            result['between_tokens'] += begin[0] - previous
        previous = end[0]
    return result
