"""Causal three-key local-cross-layer index, separate from the old evaluator.

The index owns no model forward and consumes only explicit branch reveals.  A
request view packs its leave-group-out offline region once; the online region
is preallocated and is published only after a complete decode token.
"""
from __future__ import annotations

import time

from . import history_evaluation as old
from .common import check_lease


class SharedLocalIndex:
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
        # Keys use the exact all-record batch arrangement of FeatureBank; no
        # per-event source/target arrays or value matrices are materialized.
        self.keys = {}
        for layer in self.layers:
            check_lease(lease_path)
            columns = {}
            for name, branch, source in (('a', 'a', layer-1), ('old', 'ffn', layer-2),
                                         ('new', 'ffn', layer-1)):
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
            # Check true values once, not while ranking each candidate.
            for name, branch, source in (('value_a', 'a', layer), ('value_m', 'ffn', layer-1)):
                flags = []
                for r in self.records:
                    flags.extend(torch.isfinite(r[branch][1:, source, :]).all(dim=-1).cpu().tolist())
                columns[name] = np.asarray(flags, dtype=bool)
            self.keys[layer] = columns

    def for_request(self, record, *, capacity=64, audit=False):
        return LocalRequest(self, record, capacity=capacity, audit=audit)


class LocalRequest:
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
        self.offline = {}
        self.online = {}
        for layer in bank.layers:
            self.offline[layer] = {k: tuple(np.ascontiguousarray(v[allowed]) for v in val)
                                   if isinstance(val, tuple) else np.ascontiguousarray(val[allowed])
                                   for k, val in bank.keys[layer].items()}
            self.online[layer] = {k: (np.empty((capacity, bank.expert_count), np.float32),
                                      np.zeros(capacity, bool), np.zeros(capacity, bool))
                                  for k in ('a', 'old', 'new')}
            self.online[layer].update({k: np.zeros(capacity, bool) for k in ('value_a', 'value_m')})
        self.completed = []
        self.current = {}
        self.step = None
        self.version = 0
        self.events = {}
        self.profile = False

    def begin_token(self, step):
        check_lease(self.bank.lease_path)
        if self.step is not None or type(step) is not int or step != len(self.completed):
            raise ValueError('Decode tokens must start once in consecutive order')
        if step >= self.capacity:
            raise ValueError('Online history capacity exceeded')
        self.step, self.current, self.events = step, {}, {}

    def reveal(self, branch, layer, value):
        if branch == 'm':
            branch = 'ffn'
        if self.step is None or branch not in ('a', 'ffn') or type(layer) is not int or layer < 0:
            raise ValueError('Invalid branch reveal')
        key = branch, layer
        if key in self.current:
            raise ValueError('Branch revealed more than once')
        self.current[key] = value.detach().reshape(-1)

    def _project(self, layer, values):
        import torch
        return old._normalized_projected(self.bank.gate, layer,
                                         torch.stack([x.reshape(-1) for x in values]),
                                         self.bank.expert_count)

    def _query(self, layer, m, *, attention=None):
        import torch
        # The second row has the same shape and slot as the old two-row
        # projection. In correction the first is a dummy; attention is cached.
        a = self.current[('a', layer-1)] if attention is None else torch.zeros_like(m)
        vals, valid, zero = self._project(layer, [a, m])
        return vals, valid, zero

    def _require(self, layer, required):
        if self.step is None or layer not in self.bank.layers:
            raise ValueError('Invalid prediction trigger')
        if any(k not in self.current for k in required):
            raise ValueError('Query branch has not been revealed')

    def first(self, layer, z):
        started = time.perf_counter_ns() if self.profile else 0
        self._require(layer, [('a', layer-1), ('ffn', layer-2)])
        if layer in self.events:
            raise ValueError('First prediction already triggered')
        vals, valid, zero = self._query(layer, self.current[('ffn', layer-2)])
        query_ms = (time.perf_counter_ns()-started)/1e6 if self.profile else None
        n = self.step
        event = {'version': self.version, 'n': n, 'q_a_valid': bool(valid[0]),
                 'q_a_zero': bool(zero[0]), 'a_query': vals[0], 'scores_a': {}}
        # Preserve the unmasked attention similarity even if the old m query
        # fails; the corrected event must be able to recover independently.
        started = time.perf_counter_ns() if self.profile else 0
        if valid[0]:
            for area in ('offline', 'online'):
                part = self.offline[layer] if area == 'offline' else self.online[layer]
                count = len(self.offline_coordinates) if area == 'offline' else n
                event['scores_a'][area] = part['a'][0][:count] @ vals[0]
        attention_ms = (time.perf_counter_ns()-started)/1e6 if self.profile else None
        self.events[layer] = event
        result = self._predict(layer, z, None, vals[1], bool(valid[1]), bool(zero[1]), 'first')
        if self.profile:
            result['profile']['query_preparation_projection_ms'] = query_ms
            result['profile']['attention_matching_ms'] = attention_ms
        return result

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
        query_ms = (time.perf_counter_ns()-started)/1e6 if self.profile else None
        try:
            result = self._predict(layer, z, revealed, vals[1], bool(valid[1]), bool(zero[1]), 'corrected')
            if self.profile: result['profile']['query_preparation_projection_ms'] = query_ms
            return result
        finally:
            del self.events[layer]

    def discard(self, layer):
        self.events.pop(layer, None)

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
        ids = old._native_ids(self.bank.gate, layer, state, 'native', self.bank.top_k, self.bank.expert_count)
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
                a, old_m, new_m = (completed[('a', layer-1)], completed[('ffn', layer-2)],
                                   completed[('ffn', layer-1)])
                zero_dummy = torch.zeros_like(a)
                projected, valid, zero = self._project(layer, [zero_dummy, zero_dummy, a, old_m, new_m])
                for name, i in [('a', 2), ('old', 3), ('new', 4)]:
                    dest = self.online[layer][name]
                    dest[0][step] = projected[i]; dest[1][step] = valid[i]; dest[2][step] = zero[i]
                self.online[layer]['value_a'][step] = bool(torch.isfinite(completed[('a', layer)]).all())
                self.online[layer]['value_m'][step] = bool(torch.isfinite(completed[('ffn', layer-1)]).all())
        self.completed.append(completed)
        self.version += 1
        self.step, self.current = None, {}
