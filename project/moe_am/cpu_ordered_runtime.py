"""Opt-in exact-LRU links for both arms of the specialized stream runtime.

This adapter is a candidate for a later comparison. Importing it does not
enable it in an existing campaign, alter a manifest, create tensors or import
Torch. It adds CPU metadata described by ``cpu_ordered_lru.metadata_inventory``
and preserves the existing predictor, actor, runner and transfer capacity.
"""
from contextlib import contextmanager

from .cpu_ordered_lru import OrderedLRUTraversal
from .cpu_stream_cache import StreamExpertSlotCache
from .cpu_special_scheduler import (SubmittedStreamConcurrentCache,
                                    SubmittedStreamManagedCache)


class OrderedStreamExpertSlotCache(OrderedLRUTraversal,StreamExpertSlotCache):
    pass


class OrderedSubmittedStreamConcurrentCache(OrderedLRUTraversal,SubmittedStreamConcurrentCache):
    pass


class OrderedSubmittedStreamManagedCache(OrderedLRUTraversal,SubmittedStreamManagedCache):
    pass


@contextmanager
def installed(torch=None):
    """Wrap the existing worker instead of ``cpu_special_scheduler.installed``.

    All three bound cache classes subsequently created by the frozen fast
    runtime inherit the same link policy. Their actual model stream is still
    resolved at construction, after environment configuration and placement.
    This scope owns no worker, slot, queue, event or device allocation.
    """
    from . import cpu_stream_runtime as stream
    from . import cpu_special_scheduler as scheduler
    previous=(stream.StreamExpertSlotCache,scheduler.SubmittedStreamConcurrentCache,
              scheduler.SubmittedStreamManagedCache)
    stream.StreamExpertSlotCache=OrderedStreamExpertSlotCache
    scheduler.SubmittedStreamConcurrentCache=OrderedSubmittedStreamConcurrentCache
    scheduler.SubmittedStreamManagedCache=OrderedSubmittedStreamManagedCache
    try:
        with scheduler.installed(torch):yield
    finally:
        (stream.StreamExpertSlotCache,scheduler.SubmittedStreamConcurrentCache,
         scheduler.SubmittedStreamManagedCache)=previous
