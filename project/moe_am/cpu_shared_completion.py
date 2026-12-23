"""Opt-in shared completion Event for the existing pinned expert transport.

The frozen transport records three Events per physical transfer: a timing
start, a non-timing inner completion and a timing outer completion. This
candidate records a timing-enabled inner completion and uses that same Event
as the outer end. Both copies, stream scopes, concrete token/transport types,
source retention, error drain and request-close behavior remain unchanged.
No Tensor, weight, staging buffer, stream, Graph or Event pool is added.

The new gpu_stream_ms bracket ends at the inner copy completion. The old
bracket also covered the subsequent Python return/extra Event submission gap.
Neither bracket is pure DMA time; compare actual CPU-ready/request wall for
performance, and independent CUDA activity for physical copy intervals.
Import/install are Torch-lazy and launch no experiments.
"""
from contextlib import contextmanager
from pathlib import Path
import time

from .expert_cache_runtime import TorchTransferToken, _key
from .local_prefetch_13g_pinned import DirectPinnedTransfer, TimedTransferToken

REFERENCE_SHA256 = {
    'expert_cache_runtime.py': '9e19174a32442561cadbbe1033c573477e298ed296f6a05984e1ff8370f955dc',
    'local_prefetch_13g_pinned.py': '5c0c53e83b73901ff687945a626ba25bccbfe0e7ba0785d24ef5ffa9f71ddeb3',
}
TIMING_SCOPE = ('start through shared timing-enabled inner completion; excludes '
                'the former return/extra outer Event submission gap; not pure DMA')


def verify_sources():
    from .common import sha_file
    for name, expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Shared-completion reference source changed: '+name)


def _timed_inner_start(self, slot, key):
    """Frozen TorchExpertTransfer.start; only enable_timing changes to True."""
    import torch
    sources = tuple(self.lookup(_key(key)))
    targets = tuple(slot)
    if not sources or len(sources) != len(targets):
        raise ValueError('Source and preallocated expert tensor counts differ')
    for src, dst in zip(sources, targets):
        if (not isinstance(src, torch.Tensor) or not isinstance(dst, torch.Tensor)
                or src.device.type != 'cpu' or not src.is_pinned()
                or dst.device != self.stream.device or dst.device.type != 'cuda'
                or src.dtype != dst.dtype or src.shape != dst.shape):
            raise ValueError('Expected matching pinned CPU and CUDA slot tensors')
    # Keep both owners until the same real copy completion; including failures.
    self._failed_resources = (sources, targets)
    try:
        with torch.cuda.stream(self.stream):
            for src, dst in zip(sources, targets):
                dst.copy_(src, non_blocking=True)
            event = torch.cuda.Event(enable_timing=True)
            event.record(self.stream)
    except BaseException as error:
        try:
            self.stream.synchronize()
        except BaseException as drain_error:
            error.add_note('Transfer stream failed to drain: ' + repr(drain_error))
        else:
            self._failed_resources = None
        raise
    self._failed_resources = None
    return TorchTransferToken(event, (sources, targets))


def _submit(self, slot, key, kind):
    import torch
    if self.closed:
        raise RuntimeError('Transfer is closed')
    key = _key(key)
    record = {'layer': key[0], 'expert': key[1], 'kind': kind,
              'submit_ns': time.perf_counter_ns(), 'gpu_stream_ms': None,
              'completion_event_count': 2}
    extra = self.metadata()
    if not isinstance(extra, dict) or set(extra) & set(record):
        raise ValueError('Invalid transfer metadata')
    record.update(extra)
    with torch.cuda.stream(self.stream):
        start = torch.cuda.Event(enable_timing=True)
        start.record(self.stream)
        inner = _timed_inner_start(self, slot, key)
        end = inner.event
    token = TimedTransferToken(inner, start, end, record)
    self.records.append((record, token))
    return token


@contextmanager
def installed():
    """Keep exact class identities required by the existing stream handoff.

    Install before constructing/running requests; drain them before leaving.
    No synchronize method is changed: even the two original waits are kept to
    isolate this candidate to completion-Event sharing alone.
    """
    verify_sources()
    previous = DirectPinnedTransfer._submit
    DirectPinnedTransfer._submit = _submit
    try:
        yield
    finally:
        DirectPinnedTransfer._submit = previous
