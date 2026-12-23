"""Only change: at most one successful speculative copy per token/target.

The original arbiter still checks resident/inflight state and uses its existing
expert-ID priority. Its demand-first cache admission and transfer are untouched.
"""
from contextlib import contextmanager


def cancel_remaining(arbiter,intent):
    step,target,expert=intent
    cancelled=0
    with arbiter.condition:
        for other,record in list(arbiter.pending.items()):
            if other[:2]==(step,target) and other!=intent:
                record['actions'][other[2]]='limit_one'
                del arbiter.pending[other];cancelled+=1
        arbiter.condition.notify_all()
    return cancelled


@contextmanager
def installed(enabled):
    if not enabled:
        yield;return
    from .cpu_background_cache import ConcurrentExpertSlotCache
    original=ConcurrentExpertSlotCache.prefetch
    def prefetch(cache,key,*,protected=()):
        arbiter=cache.coordinator
        with arbiter.condition:
            intent=arbiter._admitted
            if intent is None or tuple(intent[1:])!=tuple(key):raise RuntimeError('Missing admitted prefetch')
            starts=getattr(arbiter,'_one_copy_started',None)
            if starts is None:starts=arbiter._one_copy_started=set()
            if intent[:2]in starts:raise RuntimeError('Second physical prefetch for one target')
        success=original(cache,key,protected=protected)
        if success:
            with arbiter.condition:starts.add(intent[:2])
            cancel_remaining(arbiter,intent)
        return success
    ConcurrentExpertSlotCache.prefetch=prefetch
    try:yield
    finally:ConcurrentExpertSlotCache.prefetch=original
