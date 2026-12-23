"""Bindings to the released ProMoE scheduling, LRU and SepPredictor implementations."""

from collections import Counter
from ctypes import CDLL, POINTER, byref, c_char_p, c_int, c_int64, c_void_p
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Condition, Lock, Thread
from time import monotonic

from .aligned_promoe_native_source import source_hashes, translation_unit
from .aligned_promoe_train import SPECS, layer_mapping


IMPLEMENTATION = 'Upstream C++ scheduling, LRU and SepPredictor with native model adapters'


def runtime_identity(family):
    if family not in SPECS:
        raise ValueError('Unknown ProMoE checkpoint')
    return dict(implementation=IMPLEMENTATION, source_sha256=source_hashes(),
                translation_sha256=sha256(translation_unit().encode()).hexdigest(),
                predictor='C++ SepPredictor::predict_one_job and PredictOutput::rank_experts',
                transfers='PyTorch CUDA stream, fixed BF16 expert arena and slot use events',
                predictor_training='Author split-head training loop on independent WildChat gate logits',
                full_upstream_extension=False)


def _check(error):
    if error:
        raise RuntimeError('ProMoE C++ failure: ' + error.decode(errors='replace'))


def _compile(unit, torch_dir, abi, guard):
    """Build before allocating checkpoint tensors. Keep sampling during compilation."""
    with TemporaryDirectory(prefix='wc-promoe-') as root:
        src, out = Path(root)/'worker.cpp', Path(root)/'worker.so'
        src.write_text(unit)
        lib = torch_dir/'lib'
        command = ['g++', '-std=c++20', '-shared', '-O1', '-g0', '-fPIC', '-fvisibility=hidden',
                   f'-D_GLIBCXX_USE_CXX11_ABI={abi}', '-I'+str(torch_dir/'include'),
                   '-I'+str(torch_dir/'include/torch/csrc/api/include'), str(src),
                   '-L'+str(lib), '-Wl,-rpath,'+str(lib), '-ltorch', '-ltorch_cpu', '-lc10', '-o', str(out)]
        started = monotonic()
        guard()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True) as proc:
            try:
                while True:
                    try:
                        log, _ = proc.communicate(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        guard()
                        if monotonic()-started > 180:
                            raise TimeoutError('ProMoE libtorch build exceeded 180 seconds')
            except BaseException:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)  # also stop cc1plus if the guard rejects work
                    except ProcessLookupError:
                        pass
                raise
        if proc.returncode:
            raise RuntimeError('ProMoE libtorch build failed: ' + log.decode(errors='replace')[:3000])
        guard()
        library = CDLL(str(out))
    buf = POINTER(c_int64)
    library.scheduler.argtypes = (POINTER(c_void_p), c_int, c_int, c_int, buf)
    library.heads.argtypes = (POINTER(c_void_p), c_int, c_int, c_int, c_char_p, buf)
    library.predict.argtypes = (c_void_p, c_int, c_int, c_int, c_int, c_void_p, buf)
    library.layout.argtypes = (c_int, c_int, buf)
    for method in (library.scheduler, library.heads, library.predict, library.layout):
        method.restype = c_char_p
    return library


def _noop():
    pass


_libraries = {}
_build_lock = Lock()


def library(guard=_noop):
    import torch
    unit = translation_unit()
    key = sha256(unit.encode()).digest()
    with _build_lock:
        if key not in _libraries:
            _libraries[key] = _compile(unit, Path(torch.__file__).parent,
                                       int(torch._C._GLIBCXX_USE_CXX11_ABI), guard)
        return _libraries[key]


def training_mapping(lib, family):
    n, experts, *_ = SPECS[family]
    expected = layer_mapping(n, family)
    raw = (c_int64 * (2*(n+1)))()
    _check(lib.heads(byref(c_void_p()), n, experts, expected[n][1], None, raw))
    mapping = {i: (raw[2*i], raw[2*i+1]) for i in range(n+1)}
    if mapping != expected:
        raise ValueError('ProMoE C++ and host-side calibration mappings disagree')
    return mapping


def counts(lib, n, total):
    if n < 2 or total < n:
        raise ValueError('Invalid ProMoE slot layout')
    values = (c_int64*n)()
    _check(lib.layout(n, total, values))
    return list(values)


class Heads:
    """A single CPU predictor owns all TorchScript modules. Inference is ordered by source."""

    def __init__(self, lib, directory, family):
        self.lib, self.handle = lib, c_void_p()
        self.n, self.experts, self.k, _, _ = SPECS[family]
        expected = layer_mapping(self.n, family)
        raw = (c_int64 * ((self.n+1)*2))()
        path = str(Path(directory)/'sep').encode()
        _check(lib.heads(byref(self.handle), self.n, self.experts, expected[self.n][1], path, raw))
        self.mapping = {i: (raw[2*i], raw[2*i+1]) for i in range(self.n + 1)}
        if self.mapping != expected:
            self.close()
            raise ValueError('C++ predictor mapping disagrees with the saved training mapping')
        self.pairs = {(i,j) for i,(lo,hi) in self.mapping.items() for j in range(lo,hi)}

    def __iter__(self):
        return iter(self.pairs)

    def __len__(self):
        return len(self.pairs)

    def close(self):
        if self.handle:
            _check(self.lib.heads(byref(self.handle), 0, 0, 0, None, None))

    def predict(self, src, dst, host):
        import torch
        if (not self.handle or (src, dst) not in self.pairs or host.device.type != 'cpu'
                or host.dtype != torch.bfloat16 or host.shape != (1, 2048) or not host.is_contiguous()):
            raise ValueError('Expected one native BF16 CPU decoder output and a trained head')
        result = (c_int64*self.k)()
        _check(self.lib.predict(self.handle, src, dst-self.mapping[src][0], dst,
                                self.k, host.data_ptr(), result))
        return list(result)


class Scheduler:
    """Serialize upstream control operations while the copy worker issues real DMA independently."""

    def __init__(self, lib, slots, experts, copy):
        if not slots or experts < 1 or any(not 0 < count <= experts for count in slots):
            raise ValueError('Invalid C++ cache layout')
        self.lib, self.slots, self.experts, self.copy = lib, slots, experts, copy
        self.cv = Condition()
        self.closed, self.error = False, None
        self.worker = Thread(target=self._worker, name='promoe-h2d')
        self.handle = c_void_p()
        self.fences = [None]*sum(self.slots)
        self.claimed = set()

    def _call(self, command, a=0, b=0, data=None):
        if self.error:
            raise RuntimeError('ProMoE copy failed') from self.error
        if not self.handle and command != 0:
            raise RuntimeError('ProMoE C++ scheduler is closed')
        _check(self.lib.scheduler(byref(self.handle), command, a, b, data))

    def _status(self):
        # Idle, resident, evictions, precise hit/miss, speculative hit/miss.
        status = (c_int64*7)()
        self._call(7, data=status)
        return list(status)

    def __enter__(self):
        self._call(0, len(self.slots), self.experts, (c_int64*len(self.slots))(*self.slots))
        self.begin_request()
        self.worker.start()
        return self

    def __exit__(self, kind, *_):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join()
        _check(self.lib.scheduler(byref(self.handle), 8, 0, 0, None))
        if self.error and kind is None:
            raise RuntimeError('ProMoE copy failed') from self.error

    def begin_request(self):
        with self.cv:
            self.start = self._status()
            if not self.start[0] or self.claimed:
                raise RuntimeError('Undrained ProMoE request')
            self.stats = Counter(resident_at_start=self.start[1])

    def finish(self, *, complete_prefetch=True):
        if not complete_prefetch:
            raise ValueError('C++ evaluation preserves terminal prefetches')
        with self.cv:
            if self.claimed:
                raise RuntimeError('Unconsumed ProMoE expert')
            self.cv.wait_for(lambda: self._status()[0])
            status = self._status()
            for i, label in enumerate(('evictions', 'precise_hits', 'precise_misses',
                                        'prefetch_cache_hits', 'prefetch_cache_misses'), 2):
                self.stats[label] = status[i] - self.start[i]
            if self.stats['precise_hits']+self.stats['precise_misses'] != self.stats['demand_experts']:
                raise RuntimeError('C++ access accounting does not match native gate')
            return dict(self.stats)

    def _validate(self, layer, ids):
        if (not 0 <= layer < len(self.slots) or not ids or len(set(ids)) != len(ids)
                or min(ids) < 0 or max(ids) >= self.experts):
            raise ValueError('Invalid layer or expert set')

    def predict(self, layer, ids):
        self._validate(layer, ids)
        with self.cv:
            self._call(1, layer, len(ids), (c_int64*len(ids))(*ids))
            self.cv.notify_all()

    def demand(self, layer, ids, stage=None):
        self._validate(layer, ids)
        size = len(ids)
        values = (c_int64*(size+4))(*ids)
        with self.cv:
            if self.claimed:
                raise RuntimeError('Incomplete previous ProMoE layer')
            self.claimed = {(layer,i) for i in ids}
            self._call(2, layer, size, values)
            self.cv.notify_all()
        ordered = values[:size]
        self.stats['demand_experts'] += size
        self.stats['reordered_layers'] += int(ordered != ids)
        for label, value in zip(('ready', 'active', 'partial', 'missing'), values[size:], strict=True):
            self.stats[label+'_at_gate'] += value
        if stage:
            self.stats[stage+'_hits'] += size - values[-1]
            self.stats[stage+'_misses'] += values[-1]
        return ordered

    def acquire(self, layer, expert, stage=None):
        value = (c_int64*1)()
        with self.cv:
            if (layer, expert) not in self.claimed:
                raise RuntimeError('Unscheduled ProMoE expert')
            self._call(5, layer, expert, value)
            if stage:
                self.stats[stage+('_ready' if value[0]>=0 else '_unready')] += 1
            while value[0] < 0:
                self.cv.wait()
                self._call(5, layer, expert, value)
            return value[0]

    def release(self, layer, expert, fence):
        value = (c_int64*1)()
        with self.cv:
            self._call(6, layer, expert, value)
            self.fences[value[0]] = fence
            self.claimed.remove((layer, expert))
            self.cv.notify_all()

    def _worker(self):
        job = (c_int64*6)()
        try:
            while True:
                with self.cv:
                    while not self.closed:
                        self._call(3, data=job)
                        if job[0] >= 0:
                            break
                        self.cv.notify_all()  # a terminal cache hit may complete without DMA
                        self.cv.wait()
                    else:
                        return
                    layer, expert, slot, first, stop, precise = job
                    fence, self.fences[slot] = self.fences[slot], None
                    self.stats['demand_projections' if precise else 'prefetch_projections'] += stop-first
                self.copy(layer, expert, slot, first, stop, fence)
                with self.cv:
                    self._call(4)
                    self.cv.notify_all()
        except BaseException as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
