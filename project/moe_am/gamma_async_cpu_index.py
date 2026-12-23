"""Single-copy CPU history for gamma-only single-layer prediction.

This opt-in implementation is isolated from the original LRU/model code. It
keeps the existing CPU history matrices once; each request owns a Boolean
eligibility mask and a bounded online region rather than copying the offline
index. True model branches alone are eligible for eventual publication.
"""
from __future__ import annotations

from .common import check_lease


class CpuGammaGate:
    """Borrow the existing CPU FP32 projection weights and BF16 gamma."""
    __slots__ = ('bank', 'device', 'layers', 'top_k')

    def __init__(self, bank):
        if str(bank.device) != 'cpu' or bank.top_k != 6:
            raise ValueError('Expected the fixed native CPU Top-6 gate')
        self.bank, self.device, self.layers, self.top_k = bank, bank.device, bank.layers, bank.top_k

    def project(self, layer, value):
        return self.bank.project(layer, value)

    def native_details(self, layer, state):
        import torch
        import torch.nn.functional as F
        gamma, weight = self.layers[layer]
        if (state.device.type != 'cpu' or state.dtype != torch.bfloat16
                or state.numel() != gamma.numel() or gamma.dtype != torch.bfloat16
                or weight.dtype != torch.float32):
            raise ValueError('Expected a native CPU BF16 residual and gamma')
        with torch.inference_mode():
            # Native RMSNorm returns gamma * unit.to(BF16).  Remove only the
            # unit calculation, preserving BF16 multiply, FP32 Gate/softmax.
            gate_input = gamma * state.reshape(1, 1, -1)
            logits = F.linear(gate_input.to(torch.float32), weight)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Nonfinite gamma-only router logits')
            probabilities = logits.softmax(dim=-1, dtype=torch.float32)
            selected, ids = torch.topk(probabilities, k=self.top_k, dim=-1, sorted=False)
            selected = selected * self.bank.routed_scaling_factor
        return logits, selected, ids

    def route(self, layer, state, mode):
        if mode != 'native':
            raise ValueError('Only the original LocalFirst gate interface is accepted')
        return self.native_details(layer, state)[2].reshape(-1)


class SharedCpuGammaHistory:
    """One CPU key/value source with request-specific eligibility masks."""
    def __init__(self, records, gate, *, layers=tuple(range(2,27)), capacity=64,
                 lease_path=None):
        from .local_single_reference import SingleSharedLocalIndex
        if type(capacity) is not int or capacity != 64 or str(gate.device) != 'cpu':
            raise ValueError('Expected the fixed 64-token CPU history')
        self.index = SingleSharedLocalIndex(records, gate, layers=layers,
                    expert_count=64, top_k=6, lease_path=lease_path)
        self.gate, self.layers, self.capacity, self.lease_path = gate, tuple(layers), capacity, lease_path
        self.coordinates, self.groups = self.index.coordinates, self.index.groups
        self.keys, self.records = self.index.keys, self.index.record_by_id

    def for_request(self, record, *, audit=False):
        return SharedCpuGammaRequest(self, record, audit=audit)


class SharedCpuGammaRequest:
    """No future token access; request owns online rows and an allowed mask."""
    def __init__(self, history, record, *, audit=False):
        import numpy as np
        self.bank, self.ref, self.audit = history, {'id':str(record['id']),
            'document_group':record['document_group']}, bool(audit)
        self.allowed = np.asarray([rid != self.ref['id'] and group != self.ref['document_group']
                     for (rid, _), group in zip(history.coordinates, history.groups)], dtype=bool)
        self.allowed_count = int(self.allowed.sum())
        self.online = {}
        for layer in history.layers:
            self.online[layer] = {name:(np.empty((history.capacity,64),np.float32),
                      np.zeros(history.capacity,bool),np.zeros(history.capacity,bool))
                      for name in ('a','old')}
            self.online[layer].update(value_a=np.zeros(history.capacity,bool),
                                      value_m=np.zeros(history.capacity,bool))
        self.completed, self.current, self.predicted = [], {}, set()
        self.step, self.version = None, 0

    def begin_token(self, step):
        check_lease(self.bank.lease_path)
        if (self.step is not None or type(step) is not int or step != len(self.completed)
                or step >= self.bank.capacity):
            raise ValueError('Expected consecutive incomplete token')
        self.step, self.current, self.predicted = step, {}, set()

    def reveal(self, branch, layer, value):
        import torch
        branch = 'ffn' if branch == 'm' else branch
        key = (branch, layer)
        if (self.step is None or branch not in ('a','ffn') or type(layer) is not int or layer < 0
                or key in self.current or not isinstance(value, torch.Tensor)
                or value.dtype != torch.bfloat16 or value.numel() != 2048):
            raise ValueError('Expected one new true BF16 branch')
        # Existing D2H actor waits on the input event before calling reveal.
        self.current[key] = value.detach().reshape(-1).to('cpu', copy=True)

    def first(self, layer, z):
        import numpy as np
        import torch
        from .history_evaluation import _finite, _native_ids, _normalized_projected
        required = (('a',layer-1),('ffn',layer-2))
        if (self.step is None or layer not in self.bank.layers or layer in self.predicted
                or any(k not in self.current for k in required)):
            raise ValueError('Expected one causal E0 prediction')
        z = z.detach().reshape(-1).to('cpu',copy=True)
        if z.dtype != torch.bfloat16 or z.numel() != 2048:
            raise ValueError('Expected one true BF16 residual')
        q, qvalid, qzero = _normalized_projected(self.bank.gate, layer,
                      torch.stack([self.current[k] for k in required]), 64)
        reason = None
        for i in (0,1):
            if not bool(qvalid[i]):
                reason = 'zero_query' if bool(qzero[i]) else 'nonfinite_query'; break
        best = None; valid_total = 0
        for area in ('offline','online'):
            part = self.bank.keys[layer] if area == 'offline' else self.online[layer]
            n = len(self.bank.coordinates) if area == 'offline' else self.step
            valid = part['a'][1][:n] & part['old'][1][:n] & part['value_a'][:n] & part['value_m'][:n]
            if area == 'offline': valid &= self.allowed
            elif n: valid[0] = False
            valid_total += int(valid.sum())
            if reason is not None or not n:
                continue
            sa = part['a'][0][:n] @ q[0]; sm = part['old'][0][:n] @ q[1]
            scores = np.float32(.5)*(sa+sm); scores[~valid] = -np.inf
            if not np.isfinite(scores).any():
                continue
            idx = int(np.argmax(scores)); score = float(scores[idx])
            coordinate = self.bank.coordinates[idx] if area == 'offline' else (self.ref['id'],idx)
            if best is None or score > best[0] or (score == best[0] and coordinate < best[1]):
                best = (score, coordinate, area, float(sa[idx]), float(sm[idx]))
        raw = self.allowed_count + max(0,self.step-1)
        if reason is None and best is None:
            reason = 'no_history' if raw == 0 else 'no_valid_candidate'
        candidate = None; state = z
        if best is not None and reason is None:
            rid,u = best[1]; source = self.bank.records[rid] if best[2] == 'offline' else self.completed[u]
            m = source['ffn'][u,layer-1] if best[2] == 'offline' else source[('ffn',layer-1)]
            a = source['a'][u,layer] if best[2] == 'offline' else source[('a',layer)]
            state = (z + m.to('cpu')) + a.to('cpu')
            if state.dtype != torch.bfloat16 or not _finite(state):
                reason, best, state = 'nonfinite_composed_state', None, z
            else:
                candidate = {'request_id':rid, 'decode_step':u}
        ids = _native_ids(self.bank.gate,layer,state,'native',6,64)
        self.predicted.add(layer)
        result = {'ids':ids,'state':state,'candidate':candidate,'fallback_reason':reason,
                  'raw_candidates':raw,'valid_candidates':valid_total,
                  'score':best[0] if best else None,'mode':'local_cpu_gamma','trigger':'E0'}
        if self.audit:
            result['query_keys'] = q.copy()
            result['query_valid'] = qvalid.copy()
            result['query_zero'] = qzero.copy()
        return result

    def finish_token(self):
        import torch
        from .history_evaluation import _normalized_projected
        check_lease(self.bank.lease_path)
        last = max(self.bank.layers)
        required = {('a',i) for i in range(1,last+1)} | {('ffn',i) for i in range(last)}
        if (self.step is None or not required.issubset(self.current)
                or self.predicted != set(self.bank.layers)):
            raise ValueError('Cannot publish incomplete true token')
        step = self.step; completed = self.current
        if step >= 1:
            for layer in self.bank.layers:
                a, m = completed[('a',layer-1)], completed[('ffn',layer-2)]
                dummy = torch.zeros_like(a)
                keys, valid, zero = _normalized_projected(self.bank.gate,layer,
                              torch.stack([dummy,dummy,a,m,dummy]),64)
                for name,i in (('a',2),('old',3)):
                    target=self.online[layer][name]
                    target[0][step]=keys[i];target[1][step]=valid[i];target[2][step]=zero[i]
                self.online[layer]['value_a'][step]=bool(torch.isfinite(completed[('a',layer)]).all())
                self.online[layer]['value_m'][step]=bool(torch.isfinite(completed[('ffn',layer-1)]).all())
        self.completed.append(completed);self.version += 1;self.step,self.current = None,{}

