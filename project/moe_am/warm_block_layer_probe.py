"""Trace matched model-stream boundaries without synchronizing inside decode."""

from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import time
from unittest.mock import patch

from paper80_v2.resident import _derive

from .cache_followup_live import require
from .gap80_probe import _offset, EVENT_RESOLUTION_NS


LAYER_FIELDS = ('enter', 'attention_end', 'gate_start', 'gate_end', 'native_ids',
                'leases', 'routed_start', 'routed_end', 'ffn_end', 'exit')
DENSE_FIELDS = ('enter', 'attention_end', 'ffn_end', 'exit')
REGION = 'moe-layer-timeline/routed/'


def wait_ns(spans, lo, hi):
    """Union of explicit weight dependencies visible in the routed interval."""
    windows = []
    for start, copy_done, model_after in spans:
        require(copy_done <= model_after + EVENT_RESOLUTION_NS, 'Weight fence precedes its copy')
        left, right = max(lo, start), min(hi, model_after, copy_done)
        if right - left > EVENT_RESOLUTION_NS:
            windows.append((left, right))
    total, covered = 0, lo
    for left, right in sorted(windows):
        total += max(0, right - max(covered, left))
        covered = max(covered, right)
    return total


class Probe:
    def __init__(self, ctx, annotate):
        self.ctx, self.annotate = ctx, annotate
        self.calls, self.step = 0, None
        self.layers, self.tokens = {}, {}
        self.waits = defaultdict(list)

    def mark(self):
        wall = time.perf_counter_ns()
        event = self.ctx.torch.cuda.Event(enable_timing=True)
        event.record(self.ctx.model_stream)
        return event, wall

    def root_enter(self, _model, args, kwargs):
        if self.calls:
            ids = kwargs.get('input_ids', args[0] if args else None)
            require(ids is not None and tuple(ids.shape) == (1, 1), 'Unexpected decode input')
            if self.calls == 1:
                stream = self.ctx.model_stream
                require(self.ctx.torch.cuda.current_stream(device=stream.device) == stream,
                        'Decode runs outside the profiled model stream')
            self.step = self.calls - 1
            self.tokens[self.step] = [self.mark()]
        self.calls += 1

    def root_exit(self, *_):
        if self.step is not None:
            self.tokens[self.step].append(self.mark())
        self.step = None

    def stamp(self, layer, stage):
        if self.step is not None:
            stages = self.layers.setdefault((self.step, layer), {})
            require(stage not in stages, 'Repeated model-stream marker')
            stages[stage] = self.mark()

    def hook(self, layer, stage):
        return lambda *_: self.stamp(layer, stage)

    def region(self, layer):
        return self.ctx.torch.profiler.record_function(f'{REGION}{self.step}/{layer}')

    def resolve(self, result, computes):
        steps = result['decode_steps']
        require(steps > 0 and self.calls == steps + 1 and len(self.tokens) == steps
                and len(self.layers) == steps * 27, 'Incomplete real decode marker coverage')
        all_waits = sum(map(len, self.waits.values()))
        require(all_waits == computes['post_shared_dependency_events'],
                'Observed model dependencies differ from actual dispatch')
        copies = Counter((x['step'], x['layer']) for x in result['transfers']
                         if x['phase'] == 'decode' and x['kind'] == 'demand')
        first, first_cpu = self.tokens[0][0]
        def values(edge):
            ev, cpu = edge
            return _offset(first, ev), cpu - first_cpu

        tokens = []
        for step in range(steps):
            begin, finish = (values(v) for v in self.tokens[step])
            layers = []
            previous_end = begin[0]
            for layer in range(27):
                key = (step, layer)
                names = LAYER_FIELDS if layer else DENSE_FIELDS
                row = self.layers[key]
                require(row.keys() == set(names), f'Incomplete boundaries at {key}')
                ordered = [values(row[k]) for k in names]
                gpu, cpu = map(list, zip(*ordered, strict=True))
                require(previous_end <= gpu[0] and gpu == sorted(gpu) and cpu == sorted(cpu)
                        and gpu[-1] <= finish[0], f'Out-of-order model markers at {key}')
                previous_end = gpu[-1]
                explicit = wait_ns(((_offset(first, a), _offset(first, b), _offset(first, c))
                                    for a, b, c in self.waits[key]), gpu[6], gpu[7]) if layer else 0
                layers.append([gpu, cpu, explicit, copies.pop(key, 0),
                               len(self.waits[key])])
            tokens.append([begin, finish, layers])
        require(not copies, 'Unmatched physical demand copies')
        return dict(steps=steps, tokens=tokens)


@contextmanager
def capture(ctx, *, annotate=False):
    from .shared_during_copy import PreparedLeases, SharedDuringCopies

    probe = Probe(ctx, annotate)
    original = PreparedLeases.acquire
    traced = _derive(SharedDuringCopies._decode, (
        ('    if hidden.ndim', "    probe.stamp(layer, 'native_ids')\n    if hidden.ndim"),
        ("        self.stats['prepared_leases']",
         "        probe.stamp(layer, 'leases')\n        self.stats['prepared_leases']"),
        ('        prepared=PreparedLeases',
         "        probe.stamp(layer, 'routed_start')\n        prepared=PreparedLeases"),
        ('        result=original(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)',
         "        if probe.annotate and probe.step is not None:\n"
         "            with probe.region(layer):\n"
         "                result = original(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)\n"
         "        else:\n"
         "            result = original(experts,layer,hidden,ids,weights,prepared,cpu_ids,**kwargs)\n"
         "        probe.stamp(layer, 'routed_end')"),
    ), probe=probe)

    def acquire(leases, key):
        slot = leases.base._slots[leases.leases[leases.offset]._index]
        token = slot.transfer
        if token is None:
            return original(leases, key)
        before = leases.dependency_events
        start, _ = probe.mark()
        value = original(leases, key)
        if leases.dependency_events != before:
            require(probe.step is not None, 'Isolated decode dependency outside decode')
            after, _ = probe.mark()
            probe.waits[probe.step, key[0]].append((start, token.end, after))
        return value

    with ExitStack() as stack:
        def add(register, hook, **options):
            stack.callback(register(hook, **options).remove)

        add(ctx.model.register_forward_pre_hook, probe.root_enter, prepend=True, with_kwargs=True)
        add(ctx.model.register_forward_hook, probe.root_exit)
        for layer in range(27):
            block, attention, ffn, _norm = ctx.modules[layer]
            add(block.register_forward_pre_hook, probe.hook(layer, 'enter'), prepend=True)
            add(attention.register_forward_hook, probe.hook(layer, 'attention_end'), prepend=True)
            add(ffn.register_forward_hook, probe.hook(layer, 'ffn_end'), prepend=True)
            add(block.register_forward_hook, probe.hook(layer, 'exit'))
            if layer:
                add(ffn.gate.register_forward_pre_hook, probe.hook(layer, 'gate_start'))
                add(ffn.gate.register_forward_hook, probe.hook(layer, 'gate_end'), prepend=True)
        stack.enter_context(patch.object(SharedDuringCopies, '_decode', traced))
        stack.enter_context(patch.object(PreparedLeases, 'acquire', acquire))
        yield probe


def kernel_rows(prof, torch, steps):
    """Resolve actual Kineto kernel records back to the routed launch region."""
    from bisect import bisect_right

    events = prof.profiler.kineto_results.events()
    cuda = torch.autograd.DeviceType.CUDA
    regions = sorted((e.start_ns(), e.end_ns(), e.start_thread_id(),
                      tuple(map(int, e.name().removeprefix(REGION).split('/'))))
                     for e in events if e.name().startswith(REGION) and e.device_type() != cuda)
    expected = [(step, layer) for step in range(steps) for layer in range(1, 27)]
    require([row[3] for row in regions] == expected and len({row[2] for row in regions}) == 1,
            'Missing or foreign routed profiler regions')
    starts = [row[0] for row in regions]
    launches = {}
    for event in events:
        if event.device_type() == cuda or event.start_thread_id() != regions[0][2]:
            continue
        index = bisect_right(starts, event.start_ns()) - 1
        if index >= 0 and event.start_ns() <= regions[index][1] and event.correlation_id() > 0:
            launches[event.correlation_id()] = index
    counts = [Counter() for _ in regions]
    streams = set()
    for event in events:
        if event.device_type() != cuda or event.name().startswith(('Memcpy', 'Memset')):
            continue
        index = launches.get(event.linked_correlation_id())
        if index is None:
            continue
        streams.add((event.device_index(), event.device_resource_id()))
        span = event.end_ns() - event.start_ns()
        if span > 0:
            counts[index].update(kernels=1, active_ns=span)
    require(len(streams) == 1 and all(row['kernels'] >= 12 for row in counts),
            'GPU profiler does not verify the routed kernel coverage')
    return [dict(step=step, layer=layer, **row)
            for (step, layer), row in zip(expected, counts, strict=True)]
