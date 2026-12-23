"""Versioned repairs to the local Fate adapters for DeepSeek and Qwen3.6."""

from collections import Counter
from concurrent.futures import Future
import fcntl
from inspect import getsource
from math import isfinite
from pathlib import Path
import sys
from textwrap import dedent, indent
from threading import Lock

from .common import atomic_json, digest, read_json, sha_file


class PendingCopies:
    """Publish a claim before each copy so demand can reuse it at Gate time."""

    def __init__(self):
        self._lock = Lock()
        self._closed = False
        self._tickets = {}

    def is_set(self):
        with self._lock:
            return self._closed

    def claim(self, expert):
        with self._lock:
            if self._closed:
                return None
            ticket = self._tickets[expert] = Future()
            return ticket

    def take(self, needed):
        # Release unrelated GPU tensors outside the lock.
        with self._lock:
            self._closed = True
            tickets, self._tickets = self._tickets, {}
        return {expert: ticket for expert, ticket in tickets.items() if expert in needed}

    def set(self):
        self.take(())


def arrivals(task, missing, retire):
    if task is None:
        return {}
    worker, pending = task
    tickets = pending.take(missing)
    if worker.done():
        worker.result()
    elif not worker.cancel():
        retire(worker)
    return tickets


def copy_ready(ticket, stream):
    # Wait on the host only for this expert's submission, then on its copy event.
    bits, weights, ready = ticket.result()
    stream.wait_event(ready)
    return bits, weights


def forecast(torch, vendor, pool, input_stream, copy_stream, hidden, gate, resident,
             prefill, top_k, limit, copy, inference):
    dest = torch.empty_like(hidden, device='cpu', pin_memory=True)
    source_stream = torch.cuda.current_stream()
    with torch.cuda.stream(input_stream):
        input_stream.wait_stream(source_stream)
        dest.copy_(hidden, non_blocking=True)
        hidden.record_stream(input_stream)
        input_ready = torch.cuda.Event()
        input_ready.record()
    pending = PendingCopies()

    def work():
        if pending.is_set():
            return
        input_ready.synchronize()
        if pending.is_set():
            return
        with inference():
            scores = torch.nn.functional.linear(dest, gate).softmax(-1)
            low_precision = set()
            if prefill:
                counts = Counter(scores.topk(top_k, dim=-1).indices.flatten().tolist())
                order = sorted(counts, key=lambda expert: (-counts[expert], expert))
                budget, used = sum(counts.values()) * vendor.PREFILL_INT2_RATIO, 0
                for expert in reversed(order):
                    if used + counts[expert] > budget:
                        break
                    low_precision.add(expert)
                    used += counts[expert]
            else:
                order = vendor.decode_candidates(scores, limit)

            with torch.cuda.stream(copy_stream):
                for expert in order:
                    if expert in resident:
                        continue
                    ticket = pending.claim(expert)
                    if ticket is None:
                        break
                    try:
                        bits = 2 if expert in low_precision else 4
                        weights = copy(expert, bits)
                        ready = torch.cuda.Event()
                        ready.record()
                    except BaseException as error:
                        ticket.set_exception(error)
                        raise
                    ticket.set_result((bits, weights, ready))

    return pool.submit(work), pending


def profile_once(directory, identity, measure):
    """Reuse a complete calibration record across attempts of the same setup."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{identity["model"]}-{digest(identity)}.json'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new = not path.exists()
        if new:
            limit, costs = measure()
            record = dict(identity=identity, decode_limit=limit, timing_ms=costs)
        else:
            record = read_json(path)
            limit, costs = record['decode_limit'], record['timing_ms']
        if (record['identity'] != identity or type(limit) is not int or limit < 0 or not costs
                or any(not isfinite(value) or value < 0 for value in costs.values())):
            raise ValueError(f'Invalid Fate calibration at {path}')
        if new:
            atomic_json(path, record)
    return limit, costs, str(path)


def calibrator(torch, directory, base, *, name, revision, allocator, reserve):
    def calibrated(slots, measure):
        device = torch.cuda.get_device_properties(0)
        identity = dict(model=name, model_revision=revision, gpu=str(device.uuid),
                        allocator_bytes=allocator, workspace_reserve_bytes=reserve,
                        slots=list(slots), torch=str(torch.__version__), cuda=torch.version.cuda,
                        adapter_sha256=sha_file(__file__), base_sha256=sha_file(base.__file__))

        def sample():
            torch.cuda.synchronize()
            return measure()

        return profile_once(directory, identity, sample)

    return calibrated


def build_deepseek(model, config, calibration_dir):
    """Construct the repaired DeepSeek adapter from the frozen local source."""
    from paper80_v2.resident import _derive

    sys.path.insert(0, str(config['author_path']))
    from . import native_fate_13g as old

    torch = old.torch
    calibrated = calibrator(torch, calibration_dir, old, name='deepseek', revision=config['model_revision'],
                            allocator=config['allocator_bytes'], reserve=config['workspace_reserve_bytes'])

    class Layer(old.FateLayer):
        def forecast(self, hidden, prefill):
            if self.arc.max_size != 64:
                self.pending = forecast(torch, old, self.engine.pool, self.engine.input_stream,
                                        self.engine.copy_stream, hidden, self.cpu_gate, set(self.cache),
                                        prefill, 6, self.engine.limit, self.copy_prefetch, torch.no_grad)

        def copy_prefetch(self, expert, bits):
            weights = self.copy(expert, bits)
            self.engine.prefetch_submitted += 1
            return weights

        def arrivals(self, missing):
            task, self.pending = self.pending, None
            return arrivals(task, missing, self.engine.retired.add)

        forward = _derive(old.FateLayer.forward, (
            ('    staged = self.arrivals()\n', ''),
            ('    previous = self.cache\n',
             '    previous = self.cache\n    staged = self.arrivals(counts.keys() - previous.keys())\n'),
            ('bits, packed = staged[expert]',
             'bits, packed = copy_ready(staged[expert], torch.cuda.current_stream())\n'
             '                self.engine.prefetch_copies += 1'),
        ), copy_ready=copy_ready)

    class DeepSeekFate(old.DeepSeekFate):
        __init__ = _derive(old.DeepSeekFate.__init__.__wrapped__, (
            ('- 1_750_000_000', '- config["workspace_reserve_bytes"]'),
            ('    self.prefetch_copies = 0', '    self.prefetch_submitted = self.prefetch_copies = 0'),
            ('    self.limit, self.profile = profile(model, self.layers[3])',
             '    self.limit, self.profile, self.calibration_file = calibrated(\n'
             '        self.slots, lambda: profile(model, self.layers[3]))'),
        ), FateLayer=Layer, calibrated=calibrated)

        def receipt(self):
            return dict(super().receipt(), prefetch_copies_submitted=self.prefetch_submitted,
                        calibration_file=self.calibration_file)

    return DeepSeekFate(model, config)


def build_qwen(model, modules, guard, calibration_dir):
    """Construct the repaired Qwen adapter, with its original profiling formula."""
    import torch
    from paper80_v2.resident import _derive

    from . import qwen36_spec as spec, qwen36_wildchat_other as old
    from .qwen36_grouped_runtime import ALLOCATOR_LIMIT

    calibrated = calibrator(torch, calibration_dir, old, name='qwen', revision=spec.REVISION,
                            allocator=ALLOCATOR_LIMIT, reserve=old.FATE_RUNTIME_RESERVE_BYTES)
    # Lift the sealed timing block into a lazy callback without changing its formula.
    source = dedent(getsource(old.Fate.__init__))
    timing = source[source.index('    packed = self.cache[3][0]\n'):source.index('    self.setup = dict(')]
    sample = timing.replace('self.limit = min(EXPERTS, int(window/costs[\'transfer\']))',
                            'return min(EXPERTS, int(window/costs[\'transfer\'])), costs')

    class Fate(old.Fate):
        __init__ = _derive(old.Fate.__init__, (
            (timing, '    def sample():\n' + indent(sample, '    ') +
             '\n    self.limit, costs, calibration_file = calibrated(self.widths, sample)\n'),
            ('timing_profile_ms=costs, cache_expert_bits=4',
             'timing_profile_ms=costs, calibration_file=calibration_file, cache_expert_bits=4'),
        ), calibrated=calibrated)

        def forecast(self, target, hidden, prefill):
            if self.widths[target] != spec.EXPERTS:
                self.futures[target] = forecast(
                    torch, self.vendor, self.pool, self.input, self.stream, hidden, self.cpu_gate[target],
                    set(self.cache[target]), prefill, spec.TOP_K, self.limit,
                    lambda expert, bits: self.copy(target, expert, bits, True), torch.inference_mode)

        def arrivals(self, layer, missing):
            task, self.futures[layer] = self.futures[layer], None
            return arrivals(task, missing, self.retired.append)

        forward = _derive(old.Fate.forward, (
            ('    ready = self.arrivals(layer)\n    previous = self.cache[layer]',
             '    previous = self.cache[layer]\n    ready = self.arrivals(layer, counts.keys() - previous.keys())'),
            ('arc.update_list(list(dict.fromkeys(selected.flatten().tolist())))', 'arc.update_list(list(counts))'),
            ('bits, packed = ready[expert]',
             'bits, packed = copy_ready(ready[expert], self.torch.cuda.current_stream())'),
        ), copy_ready=copy_ready)

    backend = Fate(torch, model, modules, guard)
    return old.Standalone(model, modules, backend), None, None, backend.setup
