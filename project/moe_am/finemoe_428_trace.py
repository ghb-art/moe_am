"""Collect matched CPU submission and GPU stream boundaries for FineMoE decode."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import gzip
import json
from unittest.mock import patch

from .common import sha_file


NODES = ('token_enter', 'token_exit', 'enter', 'attention_end', 'gate_enter', 'gate_end', 'ids_cpu',
         'dispatch_enter', 'first_copies', 'dispatch_end', 'ffn_end', 'exit')
TOKEN_NODES = (0, 1)
DENSE_NODES = (2, 3, 10, 11)
MOE_NODES = tuple(range(2, 12))
TOL_US = 1.5


def rows(payload, width):
    if not payload:
        return []
    data = memoryview(payload).cast('d').tolist()
    if len(data) % width:
        raise ValueError('Incomplete native timeline data')
    return [data[i:i + width] for i in range(0, len(data), width)]


class Trace:
    def __init__(self, engine, max_steps):
        self.engine = engine
        self.native = engine.counters
        self.handle = engine.cache._native
        stream = engine.torch.cuda.current_stream()
        self.native.prepare_trace(self.handle, stream.cuda_stream, max_steps)
        self.calls = 0
        self.step = None

    def root_enter(self, _model, args, kwargs):
        if self.calls:
            ids = kwargs.get('input_ids', args[0] if args else None)
            if ids is None or tuple(ids.shape) != (1, 1):
                raise ValueError('Only real single-Token decode belongs to the timeline')
            if self.calls == 1:
                self.native.begin_trace(self.handle)
            self.step = self.calls - 1
            self.mark(-1, 0)
        self.calls += 1

    def root_exit(self, *_):
        self.mark(-1, 1)
        self.step = None

    def mark(self, layer, stage, *_):
        if self.step is not None:
            self.native.mark_trace(self.handle, self.step, layer, stage)

    @contextmanager
    def installed(self):
        model = self.engine.model
        original = self.engine.readback
        self.calls, self.step = 0, None

        def readback(layer, ids):
            self.mark(layer, 6)
            return original(layer, ids)

        with ExitStack() as stack:
            def hook(register, callback, **kwargs):
                stack.callback(register(callback, **kwargs).remove)

            hook(model.register_forward_pre_hook, self.root_enter, prepend=True, with_kwargs=True)
            hook(model.register_forward_hook, self.root_exit)
            for layer, block in enumerate(model.model.layers):
                hook(block.register_forward_pre_hook, partial(self.mark, layer, 2), prepend=True)
                hook(block.self_attn.register_forward_hook, partial(self.mark, layer, 3), prepend=True)
                if layer:
                    hook(block.mlp.gate.register_forward_pre_hook, partial(self.mark, layer, 4), prepend=True)
                    hook(block.mlp.gate.register_forward_hook, partial(self.mark, layer, 5), prepend=True)
                hook(block.mlp.register_forward_hook, partial(self.mark, layer, 10), prepend=True)
                hook(block.register_forward_hook, partial(self.mark, layer, 11))
            stack.enter_context(patch.object(self.engine, 'readback', readback))
            yield

    def resolve(self, result, decode_copies):
        steps = result['decode_steps']
        if self.calls != steps + 1 or self.step is not None:
            raise ValueError('Incorrect Token trace coverage')
        if steps == 0:
            return dict(steps=0, tokens=[], layers=[], copies=[], waits=[])
        marks, copies, waits = self.native.read_trace(self.handle)
        stamps = {(int(t), int(layer), int(stage)): (gpu, cpu) for t, layer, stage, gpu, cpu in rows(marks, 5)}
        if len(stamps) != steps * (len(TOKEN_NODES) + len(DENSE_NODES) + 26 * len(MOE_NODES)):
            raise ValueError('Decode timeline is missing or repeating layer boundaries')

        def collect(step, layer, stages):
            values = [stamps[step, layer, node] for node in stages]
            for first, second in zip(values, values[1:]):
                if second[0] + TOL_US < first[0] or second[1] < first[1]:
                    raise ValueError(f'Out of order CUDA or CPU layer markers. {step=} {layer=} {stages=}')
            return values

        transfers = rows(copies, 6)
        count = Counter(int(c[3]) for c in transfers)
        if (count[0], count[1]) != decode_copies:
            raise ValueError('Traced decode copies differ from native accounting')
        dependencies = rows(waits, 6)
        for step, layer, expert, index, begin, end in dependencies:
            if not (0 <= step < steps and 1 <= layer <= 26 and begin <= end + TOL_US):
                raise ValueError('Invalid native dependency coordinates')
            if index >= 0:
                copy = transfers[int(index)]
                if (copy[1], copy[2]) != (layer, expert) or copy[5] > end + TOL_US:
                    raise ValueError('The dependency points to a different or unfinished copy')
        return dict(steps=steps, tokens=[collect(t, -1, TOKEN_NODES) for t in range(steps)],
                    layers=[[collect(t, layer, MOE_NODES if layer else DENSE_NODES) for layer in range(27)]
                            for t in range(steps)], copies=transfers, waits=dependencies)


def with_trace(measure, folder):
    """Keep serialization and CUDA event readback outside request timing."""
    trace = None
    index = 0

    def run(engine, row, maximum):
        nonlocal trace, index
        if trace is None:
            trace = Trace(engine, maximum - 1)
        with trace.installed():
            result = measure(engine, row, maximum)
        if result['decode_steps']:
            copies = tuple(end - start for start, end in zip(engine.decode_start_copies, engine.end_copies,
                                                               strict=True))
        else:
            copies = (0, 0)
        payload = trace.resolve(result, copies)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{index:04d}.trace.json.gz'
        with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as stream:
            json.dump(payload, stream, separators=(',', ':'), allow_nan=False)
        index += 1
        result['trace_sha256'] = sha_file(path)
        return result

    return run
