"""Actual model adapter for the experimental device-resident local index.

The original CPU/NumPy predictor is untouched. This adapter keeps the same
offline rows and native target router, but online key normalisation and
similarity execute on the model device and can differ at floating boundaries.
Its audit mode explicitly reads back the candidate and fallback reason.
"""
from __future__ import annotations

from .common import check_lease
from .local_single_device import DeviceLocalIndex, LayerRows
from .local_single_reference import SingleSharedLocalIndex


class DeviceHistory:
    def __init__(self, records, gate, *, layers=tuple(range(2, 27)),
                 capacity=64, lease_path=None, expert_count=64, top_k=6):
        import torch
        self.gate, self.layers = gate, tuple(layers)
        self.capacity, self.lease_path = capacity, lease_path
        self.expert_count, self.top_k = expert_count, top_k
        # Build offline keys using the already-audited reference geometry.
        source = SingleSharedLocalIndex(records, gate, layers=self.layers,
            expert_count=expert_count, top_k=top_k, lease_path=lease_path)
        device = gate.device
        ordered = source.records
        data = {}
        for layer in self.layers:
            check_lease(lease_path)
            col = source.keys[layer]
            def move(x):
                return torch.as_tensor(x, device=device).contiguous()
            # Each source layer appears once for each value type. Storage is
            # shared across request views; no leave-one-out value copies.
            attention = torch.cat([r['a'][1:, layer] for r in ordered], 0).to(device)
            moe = torch.cat([r['ffn'][1:, layer-1] for r in ordered], 0).to(device)
            data[layer] = LayerRows(move(col['a'][0]), move(col['old'][0]),
                attention, moe, move(col['a'][1]), move(col['old'][1]),
                move(col['value_a']), move(col['value_m']))
        self.index = DeviceLocalIndex(source.coordinates, source.groups.tolist(), data, top_k=top_k)
        self.records = {str(r['id']): r for r in ordered}
        self.offline_bytes = self.index.storage_bytes()
        # Source tensor owners are held by the caller; the temporary CPU key
        # index itself is no longer needed after device construction.
        del source

    def for_request(self, record, *, audit=False):
        return DeviceRequest(self, record, audit=audit)

    def memory_manifest(self):
        return {'index_device': str(self.index.device),
                'offline_device_index_bytes': self.offline_bytes,
                'includes_keys_and_bf16_values': True,
                'candidate_count': len(self.index.coordinates)}


class DeviceRequest:
    """One E0 prediction per target; native source m feeds the next target."""
    def __init__(self, history, record, *, audit=False):
        self.bank, self.audit = history, bool(audit)
        self.inner = history.index.for_request(str(record['id']), record['document_group'],
                                               capacity=history.capacity)
        self.current = {}
        self.step = None

    def begin_token(self, step):
        check_lease(self.bank.lease_path)
        self.inner.begin_token(step)
        self.step, self.current = step, {}

    def reveal(self, branch, layer, value):
        if branch == 'm':
            branch = 'ffn'
        key = (branch, layer)
        if self.step is None or branch not in ('a', 'ffn') or key in self.current:
            raise ValueError('Invalid or duplicate real branch reveal')
        value = value.detach().reshape(-1)
        if value.device != self.bank.index.device or value.numel() != self.bank.index.hidden:
            raise ValueError('Real branch must be on the target index device')
        self.current[key] = value

    def first(self, layer, z, **kwargs):
        import torch
        if kwargs:
            raise ValueError('Only the E0 query is accepted')
        required = (('a', layer-1), ('ffn', layer-2))
        if self.step is None or any(k not in self.current for k in required):
            raise ValueError('Query branch was not revealed')
        q = torch.stack([self.current[k] for k in required])
        projected = self.bank.gate.project(layer, q)
        result = self.inner.first(layer, z.detach().reshape(-1), projected)
        # Consumer is CPU: time this actual transfer and wait as part of the
        # serial baseline. Asynchronous variants must provide their own honest
        # event-based delivery and cannot use this call as GPU-ready timing.
        ids = self.bank.gate.native_details(layer, result.state)[2].detach().reshape(-1).cpu().tolist()
        output = {'ids': ids, 'state': result.state, 'candidate': None,
                  'fallback_reason': None, 'raw_candidates': result.raw_candidates,
                  'valid_candidates': None, 'score': None, 'profile': None,
                  'mode': 'local_device', 'trigger': 'E0'}
        if self.audit:
            area, idx, reason, count = (int(x.item()) for x in
                (result.area, result.index, result.reason, result.valid_candidates))
            reasons = {0: None, 1: 'zero_query', 2: 'nonfinite_query', 3: 'no_history',
                       4: 'no_valid_candidate', 5: 'nonfinite_composed_state'}
            if area == 0:
                rid, u = self.bank.index.coordinates[idx]
                output['candidate'] = {'request_id': rid, 'decode_step': u}
            elif area == 1:
                output['candidate'] = {'request_id': self.inner.request_id, 'decode_step': idx}
            output['fallback_reason'] = reasons[reason]
            output['valid_candidates'] = count
            output['score'] = float(result.score.item()) if reason == 0 else None
        return output

    def finish_token(self):
        check_lease(self.bank.lease_path)
        if self.step is None:
            raise ValueError('No active token')
        values = {}
        for layer in self.bank.layers:
            a, m = ('a', layer), ('ffn', layer-1)
            if a not in self.current or m not in self.current:
                raise ValueError('Cannot commit an incomplete real token')
            values[layer] = (self.current[a], self.current[m])
        self.inner.commit_values(values)
        self.step, self.current = None, {}
