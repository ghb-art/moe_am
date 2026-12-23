"""Move, but do not remove, the baseline five-row online-key projection.

The two-row first-stage query and five-row historical key remain separate.
This candidate performs the five-row calculation at the first prediction and
stores it in the existing unpublished slot; it makes no speedup claim.
"""
from __future__ import annotations

from .local_single_cpu_staged import StagedCpuHistory, StagedCpuRequest


class PrestagedCpuHistory(StagedCpuHistory):
    def for_request(self, record, *, capacity=64, audit=False):
        return PrestagedCpuRequest(self, record, capacity=capacity, audit=audit)


class PrestagedCpuRequest(StagedCpuRequest):
    def _query(self, layer, m, *, attention=None):
        import torch
        from .local_cross_layer_index import LocalRequest

        if attention is not None:
            raise ValueError('The prestaged predictor only supports the first stage')
        # Invoke the baseline query implementation, bypassing StagedCpuRequest
        # because its two-row result cannot stand in for the five-row key.
        vals, valid, zero = LocalRequest._query(self, layer, m, attention=attention)
        if self.step >= 1:
            a = self.current[('a', layer-1)]
            dummy = torch.zeros_like(a)
            projected, key_valid, key_zero = self._project(layer, [dummy, dummy, a, m, dummy])
            for name, i in (('a', 2), ('old', 3)):
                destination = self.online[layer][name]
                destination[0][self.step] = projected[i]
                destination[1][self.step] = key_valid[i]
                destination[2][self.step] = key_zero[i]
        return vals, valid, zero
