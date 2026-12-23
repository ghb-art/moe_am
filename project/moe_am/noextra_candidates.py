"""No-extra-storage local-cross-layer candidates.

All variants share the supplied A bank. The original implementation is not
patched and A remains available. B reuses ephemeral score/projection results,
C changes CPU-only ID validation, and D removes the correction dummy row and
uses current GPU branch tensors when building the existing online keys.
"""
from __future__ import annotations

import time
from . import history_evaluation as old
from .common import check_lease
from .local_cross_layer_index import LocalRequest


def _checked_ids_cpu(gate, layer, state, mode, top_k, expert_count):
    """Keep CPU-ready delivery and A's range/uniqueness contract."""
    import torch
    ids = gate.route(layer, state, mode).reshape(-1).cpu().to(torch.int64).tolist()
    if len(ids) != top_k or len(set(ids)) != top_k or any(x < 0 or x >= expert_count for x in ids):
        raise ValueError('Prediction routing returned invalid Top-K')
    return [int(x) for x in ids]


def _normalized_projected_inplace(gate, layer, values, expert_count):
    """Normalize the dedicated FP32 CPU projection output in its own storage."""
    import numpy as np
    import torch
    if values.shape[0] == 0:
        return np.empty((0,expert_count),np.float32), np.empty((0,),bool), np.empty((0,),bool)
    with torch.inference_mode():
        projected = gate.project(layer,values).detach().to(device='cpu',dtype=torch.float32).numpy()
    if projected.shape != (values.shape[0],expert_count):
        raise ValueError('Gate projection shape differs from expert registry')
    finite = np.isfinite(projected).all(axis=1)
    projected -= projected.mean(axis=1,keepdims=True,dtype=np.float32)
    lengths = np.linalg.norm(projected,axis=1)
    finite &= np.isfinite(lengths)
    zero = finite & (lengths == 0)
    valid = finite & ~zero
    np.divide(projected, lengths[:,None], out=projected, where=valid[:,None])
    projected[~valid] = 0
    return projected, valid, zero


class NoExtraLocalRequest(LocalRequest):
    def __init__(self, bank, record, *, capacity, audit, enabled):
        self.enabled = frozenset(enabled)
        super().__init__(bank, record, capacity=capacity, audit=audit)

    def _project(self, layer, values):
        import torch
        project = _normalized_projected_inplace if 'B' in self.enabled else old._normalized_projected
        return project(self.bank.gate, layer, torch.stack([x.reshape(-1) for x in values]), self.bank.expert_count)

    def _query(self, layer, m, *, attention=None):
        if 'D' in self.enabled and attention is not None:
            return self._project(layer, [m])
        return super()._query(layer, m, attention=attention)


    def correct(self, layer, z, true_m):
        import torch
        started = time.perf_counter_ns() if self.profile else 0
        self._require(layer, [('a', layer-1), ('ffn', layer-1)])
        if layer not in self.events:
            raise ValueError('Corrected event requires its first-stage snapshot')
        event = self.events[layer]
        if self.version != event['version']:
            raise ValueError('Candidate snapshot changed between stages')
        revealed = self.current[('ffn', layer-1)]
        # Matching storage is an inexpensive causal identity check; a detailed
        # bitwise comparison is reserved for audit mode because it synchronizes
        # CUDA with the host and should not enter the measured hot path.
        if (true_m.numel() != revealed.numel() or true_m.device != revealed.device
                or true_m.data_ptr() != revealed.data_ptr()
                or (self.audit and not torch.equal(true_m.reshape(-1), revealed))):
            raise ValueError('Correction must use the revealed true MoE output')
        vals, valid, zero = self._query(layer, revealed, attention=True)
        query_index = 0 if 'D' in self.enabled else 1
        query_ms = (time.perf_counter_ns()-started)/1e6 if self.profile else None
        try:
            result = self._predict(layer, z, revealed, vals[query_index], bool(valid[query_index]), bool(zero[query_index]), 'corrected')
            if self.profile: result['profile']['query_preparation_projection_ms'] = query_ms
            return result
        finally:
            del self.events[layer]

    def _predict(self, layer, z, true_m, q_m, m_valid, m_zero, stage):
        import numpy as np
        import torch
        event = self.events[layer]
        part_started = time.perf_counter_ns() if self.profile else 0
        profile = {} if self.profile else None
        matching_ms = masking_ms = 0.
        reason = None
        if not event['q_a_valid']:
            reason = 'zero_query' if event['q_a_zero'] else 'nonfinite_query'
        elif not m_valid:
            reason = 'zero_query' if m_zero else 'nonfinite_query'
        choice, best_score, best_a, best_m = None, None, None, None
        audit_parts, valid_total = {}, 0
        for area in ('offline', 'online'):
            part = self.offline[layer] if area == 'offline' else self.online[layer]
            n = len(self.offline_coordinates) if area == 'offline' else event['n']
            key = 'old' if stage == 'first' else 'new'
            timer = time.perf_counter_ns() if self.profile else 0
            valid = part['a'][1][:n] & part[key][1][:n] & part['value_a'][:n]
            if stage == 'first': valid &= part['value_m'][:n]
            if area == 'online' and n: valid[0] = False  # u=0 is never eligible
            valid_total += int(valid.sum())
            if self.profile: masking_ms += (time.perf_counter_ns()-timer)/1e6
            scores_a = event['scores_a'].get(area)
            timer = time.perf_counter_ns() if self.profile else 0
            scores_m = part[key][0][:n] @ q_m if m_valid else None
            scores = None
            if reason is None:
                # Reuse the first addition result instead of allocating a second
                # full-length score array; preserve raw sM for audits/results.
                if 'B' in self.enabled:
                    scores = scores_a + scores_m
                    scores *= np.float32(.5)
                else:
                    scores = np.float32(.5) * (scores_a + scores_m)
                if self.profile: matching_ms += (time.perf_counter_ns()-timer)/1e6
                timer = time.perf_counter_ns() if self.profile else 0
                scores[~valid] = -np.inf
                if n and np.isfinite(scores).any():
                    i = int(np.argmax(scores)); score = float(scores[i])
                    coordinate = self.offline_coordinates[i] if area == 'offline' else (self.ref['id'], i)
                    if best_score is None or score > best_score or (score == best_score and coordinate < choice[1]):
                        choice, best_score = (area, coordinate, i), score
                        best_a, best_m = float(scores_a[i]), float(scores_m[i])
                if self.profile: masking_ms += (time.perf_counter_ns()-timer)/1e6
            elif self.profile: matching_ms += (time.perf_counter_ns()-timer)/1e6
            if self.audit:
                start = 0 if area == 'offline' else min(1, n)
                coords = self.offline_coordinates if area == 'offline' else [(self.ref['id'], u) for u in range(start, n)]
                audit_parts[area] = {'row_coordinates': list(coords), 'valid_mask': valid[start:].copy(),
                                     'attention_scores': None if scores_a is None else scores_a[start:].copy(),
                                     'moe_scores': None if scores_m is None else scores_m[start:].copy()}
        raw_count = len(self.offline_coordinates) + max(0, event['n']-1)
        if reason is None and choice is None:
            reason = 'no_history' if raw_count == 0 else 'no_valid_candidate'
        if self.profile:
            profile['matching_ms'] = matching_ms
            profile['mask_select_ms'] = masking_ms
            profile['selection_total_ms'] = (time.perf_counter_ns()-part_started)/1e6
            part_started = time.perf_counter_ns()
        device = self.bank.gate.device
        z = z.detach().reshape(-1).to(device)
        m = None if true_m is None else true_m.detach().reshape(-1).to(device)
        if self.profile:
            profile['state_transfer_ms'] = (time.perf_counter_ns()-part_started)/1e6
            part_started = time.perf_counter_ns()
        state = z if stage == 'first' else z + m
        selected_m = selected_a = candidate = None
        if choice is not None:
            area, (rid, u), _ = choice
            history = self.bank.record_by_id[rid] if area == 'offline' else self.completed[u]
            if area == 'offline':
                selected_a = history['a'][u, layer]
                if stage == 'first': selected_m = history['ffn'][u, layer-1]
            else:
                selected_a = history[('a', layer)]
                if stage == 'first': selected_m = history[('ffn', layer-1)]
            a = selected_a.to(device)
            moved_m = selected_m.to(device) if stage == 'first' else None
            if self.profile:
                profile['value_fetch_transfer_ms'] = (time.perf_counter_ns()-part_started)/1e6
                part_started = time.perf_counter_ns()
            state = (z + moved_m) + a if stage == 'first' else state + a
            if state.dtype != torch.bfloat16 or not old._finite(state):
                reason, choice, selected_m, selected_a = 'nonfinite_composed_state', None, None, None
                state = z if stage == 'first' else z + m
            else:
                candidate = {'request_id': rid, 'decode_step': u}
        if self.profile:
            if 'value_fetch_transfer_ms' not in profile: profile['value_fetch_transfer_ms'] = 0.
            profile['residual_compose_ms'] = (time.perf_counter_ns()-part_started)/1e6
            part_started = time.perf_counter_ns()
        route = _checked_ids_cpu if 'C' in self.enabled else old._native_ids
        ids = route(self.bank.gate, layer, state, 'native', self.bank.top_k, self.bank.expert_count)
        if self.profile: profile['native_route_id_delivery_ms'] = (time.perf_counter_ns()-part_started)/1e6
        return {'ids': ids, 'candidate': candidate, 'fallback_reason': reason,
                'valid_candidates': valid_total, 'raw_candidates': raw_count,
                'score': best_score if candidate else None,
                'attention_score': best_a if candidate else None,
                'moe_score': best_m if candidate else None,
                'state': state, 'selected_m': selected_m, 'selected_a': selected_a,
                'audit': audit_parts if self.audit else None, 'profile': profile}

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
                # Five-row geometry matches the original online implementation;
                # two inert rows avoid constructing unrelated temporal keys.
                # Current live branches remain visible until token commit. D
                # projects those directly when all three are on GPU; CPU value
                # storage and commit boundaries are unchanged.
                source = self.current if ('D' in self.enabled and
                    all(self.current[k].device.type == 'cuda' for k in
                        (('a', layer-1), ('ffn', layer-2), ('ffn', layer-1)))) else completed
                a, old_m, new_m = (source[('a', layer-1)], source[('ffn', layer-2)],
                                   source[('ffn', layer-1)])
                # D's first two projected rows are inert and discarded; reuse
                # the existing branch tensor instead of a new CUDA zero tensor.
                # The three real rows and full batch shape remain unchanged.
                zero_dummy = a if source is self.current else torch.zeros_like(a)
                projected, valid, zero = self._project(layer, [zero_dummy, zero_dummy, a, old_m, new_m])
                for name, i in [('a', 2), ('old', 3), ('new', 4)]:
                    dest = self.online[layer][name]
                    dest[0][step] = projected[i]; dest[1][step] = valid[i]; dest[2][step] = zero[i]
                self.online[layer]['value_a'][step] = bool(torch.isfinite(completed[('a', layer)]).all())
                self.online[layer]['value_m'][step] = bool(torch.isfinite(completed[('ffn', layer-1)]).all())
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}

def candidate_for_request(bank, record, *, version='A', capacity=64, audit=False, enabled=None):
    """Construct one request view over the original single shared index.

    enabled can carry forward only independently accepted B/C/D changes, so
    rejected steps do not contaminate later candidates. No bank is copied.
    """
    if version not in ('A','B','C','D'):
        raise ValueError('Unknown no-extra-storage candidate')
    defaults = {'A':(), 'B':('B',), 'C':('B','C'), 'D':('B','C','D')}
    flags = frozenset(defaults[version] if enabled is None else enabled)
    if not flags.issubset({'B','C','D'}):
        raise ValueError('Unknown candidate feature')
    if version == 'A':
        if flags: raise ValueError('A must remain the frozen baseline')
        return bank.for_request(record, capacity=capacity, audit=audit)
    return NoExtraLocalRequest(bank, record, capacity=capacity, audit=audit, enabled=flags)
