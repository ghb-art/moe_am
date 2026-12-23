"""Read CUDA completion events and save a compact timeline for every request."""

from array import array
from base64 import b64decode, b64encode
from collections import defaultdict
from contextlib import contextmanager
import sys
from time import perf_counter_ns
from unittest.mock import patch
from zlib import compress, decompress

from paper80_v2.resident import _derive

from . import warm_block_layer_probe as model_probe
from .gap80_probe import EVENT_RESOLUTION_NS, _offset


capture_model = _derive(model_probe.capture.__wrapped__, ((
    '    traced = _derive(SharedDuringCopies._decode, (\n',
    '    traced = _derive(SharedDuringCopies._decode, (\n'
    '        ("keys=tuple((layer,e) for e in sorted(cpu_ids));", "keys=view.order;"),\n',
),))


FIELDS = {
    'layers': ('step', 'layer', 'token_enter_gpu_us', 'enter_gpu_us', 'attention_end_gpu_us',
               'gate_enter_gpu_us', 'gate_end_gpu_us', 'native_ids_ready_cpu_us',
               'last_required_copy_end_gpu_us', 'leases_gpu_us', 'routed_start_gpu_us',
               'routed_end_gpu_us', 'ffn_end_gpu_us', 'exit_gpu_us', 'explicit_wait_us',
               'demand_copies', 'observed_copy_experts', 'prediction_ready_cpu_us'),
    'experts': ('step', 'layer', 'expert', 'copy_id', 'copy_end_gpu_us'),
    'copies': ('copy_id', 'step', 'layer', 'expert', 'is_prefetch', 'submit_cpu_us',
               'start_gpu_us', 'end_gpu_us'),
}
MISSING = -1


def pack(kind, rows):
    values = array('i')
    for row in rows:
        if len(row) != len(FIELDS[kind]):
            raise ValueError('Invalid compact timeline row')
        values.extend(row)
    if values.itemsize != 4:
        raise RuntimeError('The timeline codec requires 32-bit native integers')
    if sys.byteorder != 'little':
        values.byteswap()
    return b64encode(compress(values.tobytes(), level=5)).decode('ascii')


def unpack(kind, payload):
    values = array('i')
    values.frombytes(decompress(b64decode(payload, validate=True)))
    if sys.byteorder != 'little':
        values.byteswap()
    width = len(FIELDS[kind])
    return zip(*[iter(values)] * width, strict=True)


class Trace:
    def __init__(self, ctx, model):
        self.model = model
        self.gpu_origin = ctx.torch.cuda.Event(enable_timing=True)
        self.gpu_origin.record(ctx.model_stream)
        self.cpu_origin = perf_counter_ns()
        self.copies = []
        self.copy_by_end = {}
        self.required = defaultdict(list)

    def cpu(self, value):
        return (value - self.cpu_origin) // 1000

    def resolve(self, result):
        # These are the actual borrowed CUDA events after normal request drain.
        physical = []
        for i, ((event_record, start, end), record) in enumerate(
                zip(self.copies, result['transfers'], strict=True)):
            if event_record != record:
                raise ValueError('Expert transfer probe and receipt differ')
            gpu_start, gpu_end = (_offset(self.gpu_origin, event) for event in (start, end))
            if gpu_start > gpu_end + EVENT_RESOLUTION_NS or record['gpu_stream_ms'] is None:
                raise ValueError('Invalid physical expert copy completion')
            physical.append((i, record['step'] if record['phase'] == 'decode' else MISSING,
                             record['layer'], record['expert'], int(record['kind'] == 'prefetch'),
                             self.cpu(record['submit_ns']), gpu_start // 1000, gpu_end // 1000))

        steps = result['decode_steps']
        timed = self.model.resolve(result, result['shared_copy'])
        first_gpu_event, first_cpu_ns = self.model.tokens[0][0]
        shift_gpu_ns = _offset(self.gpu_origin, first_gpu_event)
        published = {(g['step'], g['target']): self.cpu(g['cpu_ready_ns']) for g in result['gate_events']}
        layer_rows, expert_rows = [], []
        for step, (begin, _, layers) in enumerate(timed['tokens']):
            token_start = (begin[0] + shift_gpu_ns) // 1000
            for layer, (gpu_points, cpu_points, wait, demand_copies, _) in enumerate(layers):
                fields = model_probe.LAYER_FIELDS if layer else model_probe.DENSE_FIELDS
                gpu = {name: (ns + shift_gpu_ns) // 1000 for name, ns in zip(fields, gpu_points, strict=True)}
                cpu = {name: self.cpu(ns + first_cpu_ns) for name, ns in zip(fields, cpu_points, strict=True)}
                required = self.required.pop((step, layer), ())
                if layer and (len(required) != 6 or len({expert for expert, _ in required}) != 6):
                    raise ValueError(f'Incomplete real expert uses at Token {step}, layer {layer}')
                ends = []
                for expert, copy_id in required:
                    end = MISSING
                    if copy_id != MISSING:
                        row = physical[copy_id]
                        if row[2:4] != (layer, expert):
                            raise ValueError('Expert-use fence belongs to a different physical copy')
                        end = row[-1]
                        if end > gpu['routed_end'] + EVENT_RESOLUTION_NS // 1000:
                            raise ValueError('Observed expert copy finished after routed computation')
                        ends.append(end)
                    expert_rows.append((step, layer, expert, copy_id, end))
                layer_rows.append((step, layer, token_start, gpu['enter'], gpu['attention_end'],
                                   gpu.get('gate_start', MISSING), gpu.get('gate_end', MISSING),
                                   cpu.get('native_ids', MISSING), max(ends, default=MISSING),
                                   gpu.get('leases', MISSING), gpu.get('routed_start', MISSING),
                                   gpu.get('routed_end', MISSING), gpu['ffn_end'], gpu['exit'],
                                   wait // 1000, demand_copies, len(ends), published.get((step, layer), MISSING)))
        if self.required or len(layer_rows) != 27 * steps or len(expert_rows) != 156 * steps:
            raise ValueError('The complete per-layer timeline does not reconcile')
        return {kind: pack(kind, rows) for kind, rows in
                (('layers', layer_rows), ('experts', expert_rows), ('copies', physical))}


@contextmanager
def capture(ctx):
    from .local_prefetch_13g_pinned import TimedTransferToken
    from .shared_during_copy import PreparedLeases

    with capture_model(ctx) as model:
        trace = Trace(ctx, model)
        original_token = TimedTransferToken.__init__
        original_acquire = PreparedLeases.acquire

        def token_init(token, inner, start, end, record):
            original_token(token, inner, start, end, record)
            trace.copy_by_end[id(end)] = len(trace.copies)
            trace.copies.append((record, start, end))

        def acquire(leases, key):
            slot = leases.base._slots[leases.leases[leases.offset]._index]
            transfer = slot.transfer
            value = original_acquire(leases, key)
            if model.step is not None:
                copy_id = MISSING if transfer is None else trace.copy_by_end[id(transfer.end)]
                trace.required[model.step, key[0]].append((key[1], copy_id))
            return value

        with (patch.object(TimedTransferToken, '__init__', token_init),
              patch.object(PreparedLeases, 'acquire', acquire)):
            yield trace
