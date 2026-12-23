"""Additive binding adapter for the native CPU worker's stream-cache variant.

Use outside the existing ``cpu_fast_runtime.installed('cache', mode, torch)``
context. It changes only that module's three cache-class references. The common
runner, ordered compute recorder, exact dispatch audits and background lifecycle
continue through the existing integration. No Torch import or CUDA call occurs
on module import or on entering this context.
"""
from contextlib import contextmanager

from .cpu_stream_cache import StreamConcurrentExpertSlotCache, StreamExpertSlotCache
from .local_prefetch_13g_pinned import DirectPinnedTransfer


class StreamManagedCache(StreamConcurrentExpertSlotCache):
    """Join speculative submission before draining the shared physical slots."""
    def close(self):
        if getattr(self, 'coordinator', None) is not None:
            self.coordinator.stop_background()
        return super().close()

    def abort(self):
        if getattr(self, 'coordinator', None) is not None:
            self.coordinator.stop_background(raise_error=False)
        return super().abort()


def _model_stream(transport, torch_module):
    if type(transport) is not DirectPinnedTransfer:
        # CPU contracts and unknown transports retain ordinary blocking
        # semantics, without accidentally importing or initializing CUDA.
        return None
    if torch_module is None:
        import torch as torch_module
    if not torch_module.cuda.is_initialized():
        raise RuntimeError('Model CUDA context must exist before binding expert demand stream')
    return torch_module.cuda.current_stream(device=transport.stream.device)


@contextmanager
def installed(torch=None):
    """Select stream-capable caches for a later existing cache worker context.

    A fresh bound cache captures the actual model owner's stream at request
    cache creation, after model placement. It does not capture a default stream
    early in the host launcher. All three original class bindings are restored
    on success or exception; this scope owns no GPU buffers or worker threads.
    """
    from . import cpu_fast_runtime as runtime

    class BindModelStream:
        def __init__(self, *args, **kwargs):
            if 'consumer_stream' in kwargs:
                raise ValueError('Consumer stream is resolved from the actual model owner')
            consumer = _model_stream(kwargs.get('transport'), torch)
            super().__init__(*args, consumer_stream=consumer, **kwargs)

    class BoundStreamExpertSlotCache(BindModelStream, StreamExpertSlotCache):
        pass

    class BoundStreamConcurrentExpertSlotCache(BindModelStream, StreamConcurrentExpertSlotCache):
        pass

    class BoundStreamManagedCache(BindModelStream, StreamManagedCache):
        pass

    previous = (runtime.FastExpertSlotCache, runtime.FastManagedCache,
                runtime.FastConcurrentExpertSlotCache)
    runtime.FastExpertSlotCache = BoundStreamExpertSlotCache
    runtime.FastManagedCache = BoundStreamManagedCache
    runtime.FastConcurrentExpertSlotCache = BoundStreamConcurrentExpertSlotCache
    try:
        yield
    finally:
        (runtime.FastExpertSlotCache, runtime.FastManagedCache,
         runtime.FastConcurrentExpertSlotCache) = previous
