"""Request-local lease reads and causal identity-mask reuse for the paper LRU64 worker."""
from contextlib import contextmanager
from unittest.mock import patch

from moe_am.local_single_cpu_actor import CachedLease
from moe_am.paper1600_local import StreamHistory26


class OptimizedHistory26(StreamHistory26):
    def for_request(self, record, *, audit=False):
        request = super().for_request(record, audit=audit)
        # Preserve every original guard boundary, including the expiry check
        # after an input arrives. Each request gets its own mutable lease cache.
        request.guard = CachedLease(self.lease).check
        return request


@contextmanager
def installed():
    """Select the optimized implementation for this dedicated worker only."""
    from coarse1000_lru64_v1 import policy
    from moe_am import paper1600_model
    from moe_am.coarse1000_layer1_eval import INTERNAL_VALUES, TARGETS
    from moe_am.fine_replacement_policy import ReplacementFineState
    from moe_am.prefetch_net_match import OptimizedFineState

    class CachedLRU64(ReplacementFineState, OptimizedFineState):
        """Keep original LRU hit/eviction order, including hits at resident layer 1."""

    original_factory = policy.make_state

    def make_state(arrays, coordinates, arm, *, bindings=None):
        if arm != 'lru64':
            return original_factory(arrays, coordinates, arm, bindings=bindings)
        victim_policy, capacity = policy.GEOMETRY[arm]
        return CachedLRU64(arrays, coordinates, policy=victim_policy, capacity=capacity,
                           target_layers=TARGETS, value_layers=INTERNAL_VALUES, bindings=bindings)

    with patch.object(policy, 'make_state', make_state), \
         patch.object(paper1600_model, 'StreamHistory26', OptimizedHistory26):
        yield
