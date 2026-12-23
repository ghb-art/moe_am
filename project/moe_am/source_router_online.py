"""Storage-bounded source-router NN1/NN3 over one original A request view.

This module creates no model, shared index, projected feature table or tensor
storage. The supplied request view is exclusively consumed: its private a key
matrices become source-router keys, old is normalization/selection workspace,
and new is cached-score/mean workspace. Original bank keys and traces are
borrowed read-only. The caller owns admission, causal hooks and all timings,
including constructor packing and native source Norm/Gate/query delivery.
"""
from __future__ import annotations

import math

from . import history_evaluation as old
from .common import check_lease
from .simple_early_methods import CausalContractError
from .simple_early_online import LAYERS, _RAW_KEYS, _storage


class SourceRouterRequest:
    """Serial observer interface, with a fixed one- or three-neighbor rule.

    Returned state tensors are borrowed or temporary, never retained here.
    ``candidate`` is a rank-ordered list of historical row dictionaries (or
    None on fallback); equal averaging weights are included for audit.
    """
    needs_native_ids = False

    def __init__(self, existing_view, neighbors=1):
        if type(neighbors) is not int or neighbors not in (1, 3):
            raise ValueError('Only preregistered NN1 and NN3 are supported')
        if (tuple(existing_view.bank.layers) != LAYERS or existing_view.bank.expert_count != 64
                or existing_view.bank.top_k != 6 or existing_view.capacity != 64):
            raise ValueError('Expected one original 25-layer, Top-6 A request view')
        if existing_view.step is not None or existing_view.current or existing_view.completed or existing_view.events:
            raise ValueError('A fresh, exclusively owned request view is required')
        self.view, self.neighbors = existing_view, neighbors
        self.hidden_size = 2048
        self._rekey_offline()

    def __getattr__(self, name):
        return getattr(self.view, name)

    def _matrix(self, part, name, rows):
        import numpy as np
        value = part[name][0]
        if value.dtype != np.float32 or value.shape != (rows, 64) or not value.flags.c_contiguous:
            raise CausalContractError('Original private FP32 matrix capacity/layout changed')
        return value

    def _normalize(self, part, start, stop):
        """FP32 row normalization, entirely within original private storage."""
        import numpy as np
        n = stop-start
        if not n:
            return
        values = part['a'][0][start:stop]
        valid, zero = part['a'][1][start:stop], part['a'][2][start:stop]
        means_norms = part['old'][0][start:stop, 0]
        scratch_valid, scratch_bad = part['old'][1][start:stop], part['old'][2][start:stop]
        # A bool view header reuses new's bytes; it is not a new bool table.
        finite_words = part['new'][0].view(np.bool_).reshape(-1)[:n*64].reshape(n, 64)
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            np.isfinite(values, out=finite_words)
            np.all(finite_words, axis=1, out=valid)
            np.mean(values, axis=1, dtype=np.float32, out=means_norms)
            np.subtract(values, means_norms[:, None], out=values)
            np.einsum('ij,ij->i', values, values, out=means_norms, dtype=np.float32, optimize=False)
            np.sqrt(means_norms, out=means_norms)
            np.isfinite(means_norms, out=scratch_valid)
            np.logical_and(valid, scratch_valid, out=valid)
            np.equal(means_norms, np.float32(0), out=zero)
            np.logical_and(zero, valid, out=zero)
            np.logical_not(zero, out=scratch_bad)
            np.logical_and(valid, scratch_bad, out=valid)
            np.divide(values, means_norms[:, None], out=values, where=valid[:, None])
            np.logical_not(valid, out=scratch_bad)
            np.copyto(values, np.float32(0), where=scratch_bad[:, None])

    def _rekey_offline(self):
        import numpy as np
        import torch
        n = len(self.view.offline_coordinates)
        for layer in LAYERS:
            check_lease(self.view.bank.lease_path)
            part = self.view.offline[layer]
            for name in ('a', 'old', 'new'):
                self._matrix(part, name, n)
                self._matrix(self.view.online[layer], name, self.view.capacity)
            for area in (part, self.view.online[layer]):
                for index, name in enumerate(('a', 'old', 'new')):
                    matrix = area[name][0]
                    if any(np.shares_memory(matrix, self.view.bank.keys[layer][source][0])
                           for source in ('a', 'old', 'new')):
                        raise CausalContractError('Request workspace must not alias shared source keys')
                    if any(np.shares_memory(matrix, area[other][0])
                           for other in ('a', 'old', 'new')[index+1:]):
                        raise CausalContractError('Private key/workspace storage must be disjoint')
            # Mean/staging and the last capacity FP32 score slots do not overlap.
            if 3*self.hidden_size > 2*(self.view.online[layer]['new'][0].size-self.view.capacity):
                raise CausalContractError('Existing online workspace cannot hold the fixed BF16 staging layout')
            position = 0
            for record in self.view.bank.records:
                rid = str(record['id'])
                if rid == self.view.ref['id'] or record['document_group'] == self.view.ref['document_group']:
                    continue
                source = record['router_logits']
                if (source.device.type != 'cpu' or source.dtype != torch.float32
                        or source.ndim != 3 or source.shape[1:] != (26, 64)
                        or source.shape[0] != record['a'].shape[0]
                        or record['a'].shape[-1] != self.hidden_size):
                    raise CausalContractError('Expected original CPU FP32 native router logits and BF16-width traces')
                count = max(0, source.shape[0]-1)
                for offset in range(count):
                    if (position+offset >= n or self.view.offline_coordinates[position+offset] != (rid, offset+1)):
                        raise CausalContractError('A leave-group-out candidate order changed')
                # Only a source NumPy header is made. Assignment copies directly
                # into the already allocated, private destination rows.
                self.view.offline[layer]['a'][0][position:position+count] = source[1:, layer-2, :].detach().numpy()
                position += count
            if position != n:
                raise CausalContractError('A candidate pool is incomplete')
            self._normalize(part, 0, n)

    def begin_token(self, step):
        return self.view.begin_token(step)

    def reveal(self, branch, layer, value):
        canonical = 'ffn' if branch == 'm' else branch
        if (canonical, layer) not in _RAW_KEYS:
            raise CausalContractError('Unexpected raw branch reveal')
        return self.view.reveal(canonical, layer, value)

    def _require(self, layer, keys):
        if (self.view.step is None or type(layer) is not int or layer not in LAYERS
                or self.view.step != len(self.view.completed)):
            raise CausalContractError('An active consecutive decode token is required')
        if any(key not in self.view.current for key in keys):
            raise CausalContractError('Required current branch has not been revealed')

    def _cached(self, layer, area, n):
        matrix = self.view.offline[layer]['new'][0] if area == 'offline' else self.view.online[layer]['new'][0]
        # Online mean occupies FP32 [0:H], BF16 staging [2H:3H].
        # Its last 64 FP32 words are reserved for immutable online scores.
        return matrix.reshape(-1)[:n] if area == 'offline' else matrix.reshape(-1)[-self.view.capacity:][:n]

    def _query(self, layer, z):
        import torch
        part, step = self.view.online[layer], self.view.step
        details = self.view.bank.gate.native_details(layer-1, z)
        if not isinstance(details, tuple) or len(details) != 3:
            raise CausalContractError('Native source Gate output changed')
        logits = details[0].detach().reshape(-1)
        if logits.numel() != 64 or logits.dtype != torch.float32:
            raise CausalContractError('Native source Gate must return 64 FP32 logits')
        # copy_ blocks for this ordinary CPU destination: CPU query availability
        # and the necessary GPU->CPU wait are included in the first call.
        torch.from_numpy(part['a'][0][step]).copy_(logits, non_blocking=False)
        del logits, details
        self._normalize(part, step, step+1)
        valid, zero = bool(part['a'][1][step]), bool(part['a'][2][step])
        if step == 0:
            part['a'][1][step] = False  # old A's online u>=1 candidate policy
        return valid, zero, part['a'][0][step]

    def _score(self, layer, query, valid):
        import numpy as np
        cached = {}
        for area in ('offline', 'online'):
            n = len(self.view.offline_coordinates) if area == 'offline' else len(self.view.completed)
            part = self.view.offline[layer] if area == 'offline' else self.view.online[layer]
            destination = self._cached(layer, area, n)
            if valid and n:
                np.matmul(part['a'][0][:n], query, out=destination)
            else:
                destination.fill(0)
            cached[area] = destination
        return cached

    def _choose(self, layer, stage, event):
        import numpy as np
        work = {}
        valid_total = 0
        for area in ('offline', 'online'):
            part = self.view.offline[layer] if area == 'offline' else self.view.online[layer]
            n = len(self.view.offline_coordinates) if area == 'offline' else event['n']
            valid, bad = part['old'][1][:n], part['old'][2][:n]
            np.logical_and(part['a'][1][:n], part['value_a'][:n], out=valid)
            if stage == 'first':
                np.logical_and(valid, part['value_m'][:n], out=valid)
            if area == 'online' and n:
                valid[0] = False
            valid_total += int(np.count_nonzero(valid))
            score = part['old'][0].reshape(-1)[:n]
            np.copyto(score, event['scores_a'][area])
            np.logical_not(valid, out=bad)
            np.copyto(score, -np.inf, where=bad)
            work[area] = score
        chosen = []
        if event['query_valid']:
            for _ in range(self.neighbors):
                best = None
                for area, scores in work.items():
                    if not scores.size:
                        continue
                    index = int(np.argmax(scores))
                    score = float(scores[index])
                    if not math.isfinite(score):
                        continue
                    rid, step = (self.view.offline_coordinates[index] if area == 'offline'
                                 else (self.view.ref['id'], index))
                    key = (-score, rid, step)
                    if best is None or key < best[0]:
                        best = (key, area, rid, step, index, score)
                if best is None:
                    break
                _, area, rid, step, index, score = best
                chosen.append((area, rid, step, index, score))
                work[area][index] = -np.inf
        return chosen, valid_total

    def _raw(self, row, branch, layer):
        area, rid, step, _, _ = row
        if area == 'offline':
            source = self.view.bank.record_by_id[rid]
            return source[branch][step, layer]
        return self.view.completed[step][(branch, layer)]

    def _value(self, rows, branch, layer, target):
        import torch
        device = self.view.bank.gate.device
        if self.neighbors == 1:
            value = self._raw(rows[0], branch, layer).detach().reshape(-1)
            if value.dtype != torch.bfloat16 or value.numel() != self.hidden_size or value.device.type != 'cpu':
                raise CausalContractError('Historical values must remain native CPU BF16')
            return value.to(device=device, non_blocking=False)
        original = torch.from_numpy(self.view.online[target]['new'][0]).reshape(-1)
        mean = original[:self.hidden_size]
        staging = original.view(torch.bfloat16)[2*self.hidden_size:3*self.hidden_size]
        mean.zero_()
        weight = 1.0/len(rows)
        for row in rows:
            value = self._raw(row, branch, layer).detach().reshape(-1)
            if value.dtype != torch.bfloat16 or value.numel() != self.hidden_size or value.device.type != 'cpu':
                raise CausalContractError('Historical values must remain native CPU BF16')
            mean.add_(value, alpha=weight)
        staging.copy_(mean)
        # Do not change to non_blocking=True: the shared staging may be reused
        # for the attention mean after this necessary H2D transfer completes.
        return staging.to(device=device, non_blocking=False)

    def _predict(self, layer, z, true_m, stage, event):
        import torch
        chosen, valid_count = self._choose(layer, stage, event)
        reason = None
        if not event['query_valid']:
            reason = 'zero_query' if event['query_zero'] else 'nonfinite_query'
        raw_count = len(self.view.offline_coordinates)+max(0, event['n']-1)
        if reason is None and not chosen:
            reason = 'no_history' if raw_count == 0 else 'no_valid_candidate'
        known = z.detach().reshape(-1).to(self.view.bank.gate.device)
        if known.dtype != torch.bfloat16 or known.numel() != self.hidden_size:
            raise CausalContractError('Expected one native BF16 known residual')
        if stage == 'first':
            baseline = known
        else:
            real_m = true_m.detach().reshape(-1).to(known.device)
            if real_m.dtype != torch.bfloat16 or real_m.numel() != self.hidden_size:
                raise CausalContractError('Correction requires native BF16 true MoE output')
            baseline = known+real_m
            del real_m
        state = baseline
        if chosen:
            if stage == 'first':
                m = self._value(chosen, 'ffn', layer-1, layer)
                state = known+m
                del m  # m is consumed before shared CPU staging is overwritten.
            a = self._value(chosen, 'a', layer, layer)
            state = state+a
            del a
        finite = state.dtype == torch.bfloat16 and old._finite(state)
        if not finite:
            if chosen:
                reason, chosen, state = 'nonfinite_composed_state', [], baseline
                finite = baseline.dtype == torch.bfloat16 and old._finite(baseline)
            if not finite:
                raise CausalContractError('invalid_source: the known native baseline is nonfinite')
        ids = old._native_ids(self.view.bank.gate, layer, state, 'native', 6, 64)
        candidate = ([{'request_id':rid, 'decode_step':step, 'score':score, 'weight':1.0/len(chosen)}
                      for _, rid, step, _, score in chosen] if chosen else None)
        return {'ids':ids, 'state':state, 'fallback_reason':reason, 'candidate':candidate,
                'neighbors_requested':self.neighbors, 'neighbors_effective':len(chosen),
                'valid_candidates':valid_count, 'raw_candidates':raw_count,
                'source_gate_layer':layer-1, 'stage':stage}

    def first(self, layer, z):
        self._require(layer, (('a', layer-1), ('ffn', layer-2)))
        if layer in self.view.events:
            raise CausalContractError('First prediction already triggered')
        if ('ffn', layer-1) in self.view.current or ('a', layer) in self.view.current:
            raise CausalContractError('First trigger occurred after an unknown branch')
        fingerprint = _storage(z)
        valid, zero, query = self._query(layer, z)
        event = {'version':self.view.version, 'n':len(self.view.completed), 'z_storage':fingerprint,
                 'query_valid':valid, 'query_zero':zero, 'scores_a':self._score(layer, query, valid),
                 'stage':'first'}
        self.view.events[layer] = event
        return self._predict(layer, z, None, 'first', event)

    def correct(self, layer, z, true_m):
        self._require(layer, (('a', layer-1), ('ffn', layer-1)))
        event = self.view.events.get(layer)
        if event is None or event['stage'] != 'first':
            raise CausalContractError('Correction requires one first event')
        if (event['version'] != self.view.version or event['n'] != len(self.view.completed)
                or event['z_storage'] != _storage(z)):
            raise CausalContractError('Correction must retain the first known-z storage and token')
        if ('a', layer) in self.view.current:
            raise CausalContractError('Correction must precede target attention')
        if _storage(true_m) != _storage(self.view.current[('ffn', layer-1)]):
            raise CausalContractError('Correction must use the revealed true MoE storage')
        result = self._predict(layer, z, true_m, 'corrected', event)
        event['stage'] = 'corrected'
        return result

    def finish_token(self):
        check_lease(self.view.bank.lease_path)
        if self.view.step is None or self.view.step != len(self.view.completed):
            raise CausalContractError('No active token can be committed')
        if not _RAW_KEYS.issubset(self.view.current):
            raise CausalContractError('Cannot publish incomplete raw branches')
        if (set(self.view.events) != set(LAYERS)
                or any(event['stage'] != 'corrected' or event['version'] != self.view.version
                       or event['n'] != self.view.step for event in self.view.events.values())):
            raise CausalContractError('All 25 first/corrected pairs must complete exactly once')
        if self.view.step >= self.view.capacity:
            raise CausalContractError('Online capacity exceeded')
        import torch
        step = self.view.step
        completed = {key:value.detach().to('cpu', copy=True) for key,value in self.view.current.items()}
        for layer in LAYERS:
            online = self.view.online[layer]
            online['value_a'][step] = bool(torch.isfinite(completed[('a', layer)]).all())
            online['value_m'][step] = bool(torch.isfinite(completed[('ffn', layer-1)]).all())
            if step == 0:
                online['a'][1][step] = False
        self.view.completed.append(completed)
        self.view.version += 1
        self.view.step, self.view.current, self.view.events = None, {}, {}
