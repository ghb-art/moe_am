"""LocalFirst index with deterministic initialization of the masked row.

The original matching rules intentionally exclude online decode step zero as
historical candidate, but NumPy still multiplies that row before masking. It
must therefore contain ordinary finite values. Only row zero of the existing
preallocated CPU key matrices is changed; candidates, buffers and projections
retain the original implementation and identity.
"""
from .local_cross_layer_index import LocalRequest, SharedLocalIndex


class SafeLocalRequest(LocalRequest):
    """Original request policy; make never-eligible row zero numerically inert."""
    def __init__(self, bank, record, *, capacity, audit=False):
        super().__init__(bank, record, capacity=capacity, audit=audit)
        for layer in bank.layers:
            for name in ('a', 'old', 'new'):
                self.online[layer][name][0][0].fill(0)


class SafeSharedLocalIndex(SharedLocalIndex):
    """Use identical shared history and instantiate the finite-row request."""
    def for_request(self, record, *, capacity=64, audit=False):
        return SafeLocalRequest(self, record, capacity=capacity, audit=audit)
