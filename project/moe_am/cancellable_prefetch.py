"""Opt-in expert prefetch with cooperative cancellation on the GPU."""

from contextlib import contextmanager
import ctypes as c
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from .expert_cache_runtime import TorchTransferToken
from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken


SOURCE = Path(__file__).with_suffix('.cu')
BLOCKS = 8
THREADS = 256


class Copier:
    """Load the two kernels into the PyTorch worker's CUDA context."""

    def __init__(self, ptx):
        self.driver = c.CDLL('libcuda.so.1')
        ptr = c.c_void_p
        uint = c.c_uint
        self.bind('cuCtxGetCurrent', c.POINTER(ptr))
        self.bind('cuCtxSetCurrent', ptr)
        self.bind('cuModuleLoad', c.POINTER(ptr), c.c_char_p)
        self.bind('cuModuleGetFunction', c.POINTER(ptr), ptr, c.c_char_p)
        self.bind('cuMemHostGetDevicePointer_v2', c.POINTER(c.c_uint64), ptr, uint)
        self.bind('cuLaunchKernel', ptr, uint, uint, uint, uint, uint, uint,
                  uint, ptr, c.POINTER(ptr), ptr)
        self.context = ptr()
        self.call('cuCtxGetCurrent', c.byref(self.context))
        if not self.context.value:
            raise RuntimeError('CUDA context must be initialized before loading the copier')
        self.module = ptr()
        self.call('cuModuleLoad', c.byref(self.module), str(ptx).encode())
        self.copy_function = ptr()
        self.stop_function = ptr()
        self.call('cuModuleGetFunction', c.byref(self.copy_function), self.module, b'prefetch_expert')
        self.call('cuModuleGetFunction', c.byref(self.stop_function), self.module, b'stop_prefetch')

    def bind(self, name, *arguments):
        method = getattr(self.driver, name)
        method.argtypes = arguments
        method.restype = c.c_int

    def call(self, name, *arguments):
        code = getattr(self.driver, name)(*arguments)
        if code:
            raise RuntimeError(f'{name} failed with CUDA status {code}')

    def host_view(self, tensor):
        storage = tensor.untyped_storage().data_ptr()
        address = c.c_uint64()
        self.call('cuMemHostGetDevicePointer_v2', c.byref(address), c.c_void_p(storage), 0)
        return address.value + tensor.data_ptr() - storage

    def launch(self, function, stream, blocks, threads, values):
        arguments = (c.c_void_p * len(values))(*(c.addressof(value) for value in values))
        self.call('cuLaunchKernel', function, blocks, 1, 1, threads, 1, 1, 0,
                  c.c_void_p(stream.cuda_stream), arguments, None)

    def copy(self, sources, targets, control, stream):
        if len(sources) != 2 or len(targets) != 2:
            raise ValueError('Expected the two expert weight tensors')
        sizes = tuple(source.nbytes for source in sources)
        for src, dst, size in zip(sources, targets, sizes, strict=True):
            if (src.device.type != 'cpu' or not src.is_pinned() or dst.device != stream.device
                    or src.dtype != dst.dtype or src.shape != dst.shape
                    or not src.is_contiguous() or not dst.is_contiguous()
                    or not size or size % 16 or src.data_ptr() % 16 or dst.data_ptr() % 16):
                raise ValueError('Expected aligned pinned weights and matching GPU slots')
        self.call('cuCtxSetCurrent', self.context)
        pointers = (*map(self.host_view, sources), *(tensor.data_ptr() for tensor in targets))
        values = (*(c.c_uint64(address) for address in pointers),
                  *(c.c_uint(size // 16) for size in sizes), c.c_uint64(control.data_ptr()))
        self.launch(self.copy_function, stream, BLOCKS, THREADS, values)

    def stop(self, control, stream):
        self.launch(self.stop_function, stream, 1, 1, (c.c_uint64(control.data_ptr()),))


@dataclass
class Prefetch:
    origin: tuple
    key: tuple
    token: TimedTransferToken
    control: object
    initialized: object
    payload_bytes: int
    cancelled: bool = False


class Request:
    def __init__(self, torch, ctx, copier):
        self.torch, self.ctx, self.copier = torch, ctx, copier
        self.gate = None
        self.jobs = []
        self.inflight = []
        self.signal = None

    def submit(self, transport, slot, key):
        origin = self.ctx.sink.arbiter._admitted
        if origin is None or tuple(origin[1:]) != key or transport.closed:
            raise RuntimeError('Missing open transport or speculative origin')
        torch, stream = self.torch, transport.stream
        sources, targets = tuple(transport.lookup(key)), tuple(slot)
        record = dict(transport.metadata(), layer=key[0], expert=key[1], kind='prefetch',
                      submit_ns=perf_counter_ns(), gpu_stream_ms=None, completion_event_count=3)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        initialized = torch.cuda.Event()
        with torch.cuda.stream(stream):
            control = torch.zeros(1 + BLOCKS, dtype=torch.int32, device=stream.device)
            initialized.record(stream)
            start.record(stream)
            transport._failed_resources = (sources, targets, control)
            try:
                self.copier.copy(sources, targets, control, stream)
                end.record(stream)
            except BaseException:
                stream.synchronize()
                transport._failed_resources = None
                raise
        transport._failed_resources = None
        token = TimedTransferToken(TorchTransferToken(end, (sources, targets, control)), start, end, record)
        transport.records.append((record, token))
        job = Prefetch(origin[:2], key, token, control, initialized, sum(t.nbytes for t in sources))
        self.jobs.append(job)
        self.inflight.append(job)
        return token

    def reconcile(self, cache):
        gate = self.gate
        if gate is None:
            return
        evicted = []
        # Serializes with cache submission and its metadata commit. Retain
        # slot.transfer until the actual GPU kernel exit, even after unkeying.
        with cache._submission_lock:
            with cache._metadata_lock:
                keys = cache._active_demand
                if any(layer != gate[1] for layer, _ in keys):
                    raise RuntimeError('Actual expert layer differs from the closed gate')
                for job in self.inflight:
                    if job.origin != gate or job.key in keys or job.token.query():
                        continue
                    slot = cache._by_key.get(job.key)
                    if slot is None or slot.transfer is not job.token or slot.pins:
                        continue
                    stream = self.ctx.model_stream
                    stream.wait_event(job.initialized)
                    self.copier.stop(job.control, stream)
                    job.cancelled = True
                    del cache._by_key[job.key]
                    slot.key, slot.touched = None, 0
                    evicted.append((job.key, slot.generation))
                self.gate = None
            self.inflight = [job for job in self.inflight if not job.cancelled and not job.token.query()]
        if cache.eviction_callback is not None:
            for key, generation in evicted:
                cache.eviction_callback(key, generation)

    def accounting(self):
        if not self.jobs:
            return dict(submitted=0, cancelled=0, stopped_early=0, copied_bytes=0, avoided_bytes=0)
        if any(not job.token.query() for job in self.jobs):
            raise RuntimeError('Copy accounting requires a drained request')
        counts = self.torch.stack([job.control for job in self.jobs]).cpu().tolist()
        copied = avoided = stopped = 0
        for job, values in zip(self.jobs, counts, strict=True):
            actual = sum(values[1:])
            if actual > job.payload_bytes or (not job.cancelled and actual != job.payload_bytes):
                raise RuntimeError('An uncancelled expert must receive every byte')
            stopped += actual < job.payload_bytes
            copied += actual
            avoided += job.payload_bytes - actual
        return dict(submitted=len(self.jobs), cancelled=sum(job.cancelled for job in self.jobs),
                    stopped_early=stopped, copied_bytes=copied, avoided_bytes=avoided)

    @contextmanager
    def installed(self):
        from .cpu_background_cache import ConcurrentExpertSlotCache
        from .cpu_background_runtime import BackgroundArbiter

        before_submit = DirectPinnedTransfer._submit
        before_gate = BackgroundArbiter.close_early
        before_demand = ConcurrentExpertSlotCache.begin_demand

        def submit(transport, slot, key, kind):
            if kind == 'prefetch':
                return self.submit(transport, slot, key)
            return before_submit(transport, slot, key, kind)

        def gate(arbiter, step, layer):
            before_gate(arbiter, step, layer)
            self.gate = step, layer

        def begin(cache, keys):
            before_demand(cache, keys)
            self.reconcile(cache)

        with (patch.object(DirectPinnedTransfer, '_submit', submit),
              patch.object(BackgroundArbiter, 'close_early', gate),
              patch.object(ConcurrentExpertSlotCache, 'begin_demand', begin)):
            yield


@contextmanager
def request_transport(ctx, torch, copier):
    from . import prefetch_native_h2d

    original = prefetch_native_h2d.installed
    request = Request(torch, ctx, copier)

    @contextmanager
    def native(*args, **kwargs):
        with original(*args, **kwargs) as metrics, request.installed():
            yield metrics

    with patch.object(prefetch_native_h2d, 'installed', native):
        yield request
