"""Single-stage local predictor retaining the frozen first-stage arithmetic.

This is an independent reference, not a replacement of the audited two-stage
index.  A real source-layer FFN output is revealed once and can then be used as
the *old* FFN query at the next target layer.  No target is corrected.

Historical key projections deliberately retain the original batch geometry;
changing GEMM shapes or normalization would require a separate numerical audit.
"""
from __future__ import annotations

from . import history_evaluation as old
from .common import check_lease
from .local_cross_layer_index import LocalRequest, SharedLocalIndex


class SingleSharedLocalIndex(SharedLocalIndex):
    """Immutable first-stage history; deliberately omit correction-only keys."""

    def __init__(self, records, gate, *, layers=tuple(range(2, 27)),
                 expert_count=64, top_k=6, lease_path=None):
        import numpy as np
        import torch

        self.records = sorted(records, key=lambda r: str(r['id']))
        if not self.records or len({str(r['id']) for r in self.records}) != len(self.records):
            raise ValueError('Expected unique history request IDs')
        if len({r['dataset'] for r in self.records}) != 1:
            raise ValueError('History pool must belong to one dataset')
        if any(not isinstance(r.get('document_group'), str) or not r['document_group'] for r in self.records):
            raise ValueError('Missing document group')
        self.gate, self.layers = gate, tuple(layers)
        if not self.layers or min(self.layers) < 2 or len(set(self.layers)) != len(self.layers):
            raise ValueError('Invalid target layers')
        self.expert_count, self.top_k, self.lease_path = expert_count, top_k, lease_path
        self.coordinates = [(str(r['id']), u) for r in self.records for u in range(1, r['a'].shape[0])]
        self.record_by_id = {str(r['id']): r for r in self.records}
        self.groups = np.asarray([self.record_by_id[rid]['document_group'] for rid, _ in self.coordinates], dtype=object)
        self.keys = {}
        for layer in self.layers:
            check_lease(lease_path)
            columns = {}
            for name, branch, source in (('a', 'a', layer-1), ('old', 'ffn', layer-2)):
                chunks = [r[branch][:, source, :] for r in self.records]
                matrix = torch.cat(chunks, dim=0)
                values, valid, zero = old._normalized_projected(gate, layer, matrix, expert_count)
                offsets, offset = [], 0
                for chunk in chunks:
                    offsets.extend(range(offset+1, offset+len(chunk)))
                    offset += len(chunk)
                columns[name] = (np.ascontiguousarray(values[offsets]),
                                 np.asarray(valid[offsets], dtype=bool),
                                 np.asarray(zero[offsets], dtype=bool))
            for name, branch, source in (('value_a', 'a', layer), ('value_m', 'ffn', layer-1)):
                flags = []
                for r in self.records:
                    flags.extend(torch.isfinite(r[branch][1:, source, :]).all(dim=-1).cpu().tolist())
                columns[name] = np.asarray(flags, dtype=bool)
            self.keys[layer] = columns

    def for_request(self, record, *, capacity=64, audit=False):
        return SingleLocalRequest(self, record, capacity=capacity, audit=audit)


class SingleLocalRequest(LocalRequest):
    """One first-stage prediction per (token, target), no correction state."""

    def __init__(self, bank, record, *, capacity, audit=False):
        import numpy as np

        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError('Online capacity must be a positive integer')
        self.bank = bank
        self.ref = {'id': str(record['id']), 'document_group': record['document_group']}
        self.capacity, self.audit = capacity, bool(audit)
        allowed = np.asarray([rid != self.ref['id'] and g != self.ref['document_group']
                              for (rid, _), g in zip(bank.coordinates, bank.groups)], dtype=bool)
        self.offline_coordinates = [x for x, keep in zip(bank.coordinates, allowed) if keep]
        self.offline, self.online = {}, {}
        for layer in bank.layers:
            self.offline[layer] = {k: tuple(np.ascontiguousarray(v[allowed]) for v in val)
                                   if isinstance(val, tuple) else np.ascontiguousarray(val[allowed])
                                   for k, val in bank.keys[layer].items()}
            self.online[layer] = {k: (np.empty((capacity, bank.expert_count), np.float32),
                                      np.zeros(capacity, bool), np.zeros(capacity, bool))
                                  for k in ('a', 'old')}
            self.online[layer].update({k: np.zeros(capacity, bool) for k in ('value_a', 'value_m')})
        self.completed, self.current = [], {}
        self.step, self.version, self.events = None, 0, {}
        self.predicted = set()
        self.profile = False

    def begin_token(self, step):
        super().begin_token(step)
        self.predicted.clear()

    def first(self, layer, z):
        if layer in self.predicted:
            raise ValueError('First prediction already triggered')
        # The old implementation uses the attention scores inside its own
        # first-stage calculation. Drop them immediately after that call.
        try:
            result = super().first(layer, z)
        finally:
            self.events.pop(layer, None)
        self.predicted.add(layer)
        return result

    def correct(self, layer, z, true_m):
        raise RuntimeError('Single-stage predictor never recomputes a target')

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
            raise ValueError('Finish or discard all prediction events before commit')
        step = self.step
        completed = {key: value.detach().to('cpu', copy=True) for key, value in self.current.items()}
        if step >= 1:
            for layer in self.bank.layers:
                a, old_m = completed[('a', layer-1)], completed[('ffn', layer-2)]
                dummy = torch.zeros_like(a)
                projected, valid, zero = self._project(layer, [dummy, dummy, a, old_m, dummy])
                for name, i in [('a', 2), ('old', 3)]:
                    dest = self.online[layer][name]
                    dest[0][step] = projected[i]; dest[1][step] = valid[i]; dest[2][step] = zero[i]
                self.online[layer]['value_a'][step] = bool(torch.isfinite(completed[('a', layer)]).all())
                self.online[layer]['value_m'][step] = bool(torch.isfinite(completed[('ffn', layer-1)]).all())
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}
