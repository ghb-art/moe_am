"""Singleton batch-protected prefetch proxy shared by LRU and segmented arms."""
from .deepseek_segmented_cache_adapter import protected_prefetch_batch
from .expert_cache_runtime import ExpertSlotCache


class GroupedPrefetchProxy:
    """Expose existing LocalFirst interface while using one shared batch API.

    Actual expert dispatch receives ``cache`` directly, not this proxy. The
    v3 four-arm design allows at most one newly prefetched expert per trigger.
    """
    def __init__(self,cache):
        if not isinstance(cache,ExpertSlotCache):raise TypeError('Expected an expert-slot cache')
        self.cache=cache
    @property
    def _by_key(self):return self.cache._by_key
    def _check(self):return self.cache._check()
    def prefetch(self,key,*,protected=()):
        if protected:raise ValueError('Singleton proxy receives no external protected batch')
        entries=protected_prefetch_batch(self.cache,(key,))
        if len(entries)!=1 or entries[0]['key']!=key:raise RuntimeError('Protected prefetch returned another key')
        status=entries[0]['status']
        if status not in ('present_or_inflight','started_not_proven_complete','skipped'):
            raise RuntimeError('Unknown protected prefetch status')
        return status=='started_not_proven_complete'
