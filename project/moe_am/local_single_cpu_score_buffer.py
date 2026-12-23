"""Single-stage CPU score composition with no extra persistent storage.

Independent candidate: preserve both 64-D GEMVs and unmasked scores; only
reuse the fresh sum as the multiply output. Row-zero semantics remain intact.
"""
from __future__ import annotations

import time
from . import history_evaluation as old
from .local_single_cpu_prestage import PrestagedCpuHistory, PrestagedCpuRequest


class InPlaceScoreRequest(PrestagedCpuRequest):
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
                scores = np.add(scores_a, scores_m)
                np.multiply(np.float32(.5), scores, out=scores)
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
        ids = old._native_ids(self.bank.gate, layer, state, 'native', self.bank.top_k, self.bank.expert_count)
        if self.profile: profile['native_route_id_delivery_ms'] = (time.perf_counter_ns()-part_started)/1e6
        return {'ids': ids, 'candidate': candidate, 'fallback_reason': reason,
                'valid_candidates': valid_total, 'raw_candidates': raw_count,
                'score': best_score if candidate else None,
                'attention_score': best_a if candidate else None,
                'moe_score': best_m if candidate else None,
                'state': state, 'selected_m': selected_m, 'selected_a': selected_a,
                'audit': audit_parts if self.audit else None, 'profile': profile}


class InPlaceScoreHistory(PrestagedCpuHistory):
    def for_request(self, record, *, capacity=64, audit=False):
        return InPlaceScoreRequest(self, record, capacity=capacity, audit=audit)
