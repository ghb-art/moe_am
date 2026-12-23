"""Opt-in idempotent finalization for completed expert-transfer tokens.

The existing shared-completion transport uses one Event as both ``end`` and
``inner.event``. Waiting on that exact Event once proves the same completion as
the previous two waits. Explicit ``finished`` is published only after actual
completion and timing readback succeed. No Event, queue, lock, Tensor storage,
stream, source lifetime or transfer admission policy is introduced here.

Concurrent callers may both enter before completion and perform a real wait;
this is safe, and intentionally does not add a per-token lock. Later calls
reuse only a successfully published proof. Unknown concrete types retain the
original implementation. Import and installation do not initialize CUDA.
"""
from contextlib import contextmanager
from pathlib import Path
import time

from .expert_cache_runtime import TorchTransferToken
from .local_prefetch_13g_pinned import TimedTransferToken

REFERENCE_SHA256 = {
    'expert_cache_runtime.py': '9e19174a32442561cadbbe1033c573477e298ed296f6a05984e1ff8370f955dc',
    'local_prefetch_13g_pinned.py': '5c0c53e83b73901ff687945a626ba25bccbfe0e7ba0785d24ef5ffa9f71ddeb3',
    'cpu_shared_completion.py': '98cd6500f11866743f5d3a6f53fefdb57af8cd4483136ca9dad8aa72effb3afe',
}
ORIGINAL_SYNCHRONIZE = TimedTransferToken.synchronize


def verify_sources():
    from .common import sha_file
    for name, expected in REFERENCE_SHA256.items():
        if sha_file(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Transfer finalization reference changed: '+name)


def synchronize(token):
    if type(token) is not TimedTransferToken:
        return ORIGINAL_SYNCHRONIZE(token)
    inner, end = token.inner, token.end
    if type(inner) is not TorchTransferToken or inner.event is not end:
        return ORIGINAL_SYNCHRONIZE(token)
    if token.finished:
        return None
    # Do not release either owner until this real wait has succeeded. Keeping
    # the original concrete types preserves the model-stream dependency path.
    end.synchronize()
    inner.sources = None
    # A concurrent caller can have completed while this one released the GIL
    # in the wait. Never overwrite an already published completion timestamp.
    if not token.finished:
        elapsed = float(token.start.elapsed_time(end))
        # Timing failure leaves finished=False and permits a safe retry. The
        # sources may already be released, because the copy is truly complete.
        observed = time.perf_counter_ns()
        if not token.finished:
            token.record['gpu_stream_ms'] = elapsed
            token.record['observed_complete_ns'] = observed
            token.finished = True


@contextmanager
def installed(enabled=True):
    if type(enabled) is not bool:
        raise ValueError('Expected an explicit transfer-finalization flag')
    if not enabled:
        yield
        return
    verify_sources()
    before = TimedTransferToken.synchronize
    if before not in (ORIGINAL_SYNCHRONIZE, synchronize):
        raise RuntimeError('Unknown active transfer finalization override')
    TimedTransferToken.synchronize = synchronize
    try:
        yield
    finally:
        if TimedTransferToken.synchronize is not synchronize:
            raise RuntimeError('Transfer finalization binding changed inside scope')
        TimedTransferToken.synchronize = before
