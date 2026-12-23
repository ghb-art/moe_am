"""Audit-only native score dispatch respecting the caller's NumPy policy.

The frozen native kernel cannot reproduce NumPy's floating-point error
delivery.  Never change the caller's policy: use the original prediction path
whenever any error category is not ignored.  The all-ignore native branch is
still experimental and performs redundant attention work; it is not a live
optimization or a claim of general NumPy/native equivalence.
"""
from __future__ import annotations

from .local_cross_layer_index import LocalRequest
from .local_single_cpu_blas_candidate import NativeSearchRequest, borrow_reference_request


def native_error_policy_allowed():
    """Read NumPy's policy in the calling thread, immediately at dispatch."""
    import numpy as np
    current = np.geterr()
    return set(current) == {'divide', 'over', 'under', 'invalid'} and all(
        mode == 'ignore' for mode in current.values()
    )


class SafeNativeSearchRequest(NativeSearchRequest):
    def _predict(self, layer, z, true_m, q_m, m_valid, m_zero, stage):
        args = (layer, z, true_m, q_m, m_valid, m_zero, stage)
        if not native_error_policy_allowed():
            # LocalRequest.first has already computed the attention scores.
            # Delegate the remaining operations, not a second synthetic
            # reference, so NumPy delivers warnings/errors in its usual order.
            return LocalRequest._predict(self, *args)
        return super()._predict(*args)


def borrow_safe_request(left, engine):
    """Create an independent audit request while sharing the frozen keys."""
    request = borrow_reference_request(left, engine)
    request.__class__ = SafeNativeSearchRequest
    return request
