"""Experimental single-stage CPU predictor with unpublished online keys.

Two-row query projections are written into the already allocated online slot.
That slot is inaccessible to matching until the complete token is committed.
This module is not a validated replacement for the five-row baseline: use
``audit_projection_geometry`` and full event-by-event validation first.
"""
from __future__ import annotations

from .common import check_lease
from .local_single_cpu_core import CpuSingleHistory, CpuSingleRequest


class StagedCpuHistory(CpuSingleHistory):
    def for_request(self, record, *, capacity=64, audit=False):
        return StagedCpuRequest(self, record, capacity=capacity, audit=audit)


class StagedCpuRequest(CpuSingleRequest):
    """Write only to the current, not-yet-published preallocated slot."""

    def _query(self, layer, m, *, attention=None):
        if attention is not None:
            raise ValueError('The staged predictor only supports the first stage')
        vals, valid, zero = super()._query(layer, m, attention=attention)
        if self.step >= 1:
            for name, i in (('a', 0), ('old', 1)):
                destination = self.online[layer][name]
                destination[0][self.step] = vals[i]
                destination[1][self.step] = valid[i]
                destination[2][self.step] = zero[i]
        return vals, valid, zero

    def finish_token(self):
        import torch

        check_lease(self.bank.lease_path)
        if self.step is None:
            raise ValueError('No token to commit')
        required = {('a', l) for l in range(1, max(self.bank.layers)+1)} | {
            ('ffn', l) for l in range(max(self.bank.layers))}
        if not required.issubset(self.current):
            raise ValueError('Cannot publish incomplete token')
        if self.events:
            raise ValueError('Prediction event still active')
        if set(self.bank.layers) != self.predicted:
            raise ValueError('Cannot publish without every target prediction')
        step = self.step
        completed = self.current
        if step >= 1:
            for layer in self.bank.layers:
                self.online[layer]['value_a'][step] = bool(
                    torch.isfinite(completed[('a', layer)]).all())
                self.online[layer]['value_m'][step] = bool(
                    torch.isfinite(completed[('ffn', layer-1)]).all())
        # Matching takes only rows [:self.step], and begin_token requires
        # step == len(completed); publication happens only at this append.
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}


def audit_projection_geometry(request, layer, attention, old_m):
    """Compare raw and normalized query/commit geometry outside the hot path.

    Returns differences; callers must reject the candidate if any element or
    validity bit differs. Equality is bitwise, including NaN bit patterns.
    This diagnostic never mutates the request or publishes an online slot.
    """
    import numpy as np
    import torch

    if attention.shape != old_m.shape:
        raise ValueError('Projection inputs must have equal shapes')
    dummy = torch.zeros_like(attention)
    two = torch.stack([attention.reshape(-1), old_m.reshape(-1)])
    five = torch.stack([dummy.reshape(-1), dummy.reshape(-1),
                        attention.reshape(-1), old_m.reshape(-1), dummy.reshape(-1)])
    with torch.inference_mode():
        raw_two = request.bank.gate.project(layer, two).detach().cpu().float().contiguous().numpy()
        raw_five = request.bank.gate.project(layer, five).detach().cpu().float().contiguous().numpy()[2:4]
    q, q_valid, q_zero = request._project(layer, [attention, old_m])
    h, h_valid, h_zero = request._project(layer, [dummy, dummy, attention, old_m, dummy])
    raw_differences = int(np.count_nonzero(raw_two.view(np.uint32) != raw_five.view(np.uint32)))
    normalized_differences = int(np.count_nonzero(q.view(np.uint32) != h[2:4].view(np.uint32)))
    valid_differences = int(np.count_nonzero(q_valid != h_valid[2:4]))
    zero_differences = int(np.count_nonzero(q_zero != h_zero[2:4]))
    return {'raw_bitwise_differences': raw_differences,
            'normalized_bitwise_differences': normalized_differences,
            'valid_differences': valid_differences, 'zero_differences': zero_differences,
            'passed': not (raw_differences or normalized_differences or valid_differences or zero_differences)}
