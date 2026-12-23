"""Equal-capacity history policies over the existing prediction implementation.

Both arms borrow the same immutable coarse arrays and publish only completed
real Token records. LRU refreshes when the original matcher selects a fine row;
the return quality or subsequent expert correctness never controls refresh.
"""
from __future__ import annotations

from coarse1000_lru256_v1.policy import accuracy_request, quiet_replay


ARMS = ('fifo64', 'lru64')
GEOMETRY = {'fifo64': ('fifo', 64), 'lru64': ('lru', 64)}


def make_state(arrays, coordinates, arm, *, bindings=None):
    """Change only the replacement policy, keeping both capacities at 64."""
    from moe_am import coarse1000_layer1_eval as core
    from moe_am.fine_replacement_policy import make_fine_state

    if arm not in GEOMETRY:
        raise ValueError('Expected fifo64 or lru64')
    policy, capacity = GEOMETRY[arm]
    return make_fine_state(arrays, coordinates, policy=policy, capacity=capacity,
        target_layers=core.TARGETS, value_layers=core.INTERNAL_VALUES,
        bindings=dict(bindings or {}))
