"""CPU local retrieval rolled exactly two layers ahead, without future truth.

The existing native matcher, history eligibility, BF16 additions and final
gamma-only router are reused. Only real packet queries publish online keys.
Intermediate estimates live in local variables and never enter true history.
"""
from .cpu_native_core import NativeCpuHistory, NativeCpuRequest


class TwoAheadCpuHistory(NativeCpuHistory):
    def for_request(self, record, *, audit=False):
        return TwoAheadCpuRequest(self, record, audit=audit)


class TwoAheadCpuRequest(NativeCpuRequest):
    def _values(self, layer, candidate):
        rid, step = candidate['request_id'], candidate['decode_step']
        if rid == self.ref['id']:
            if not 1 <= step < self.step:
                raise ValueError('Two-ahead online value crossed the causal cutoff')
            source = self.completed[step]
            return source['ffn', layer-1], source['a', layer]
        source = self.bank.records[rid]
        if step < 1 or source['document_group'] == self.ref['document_group']:
            raise ValueError('Two-ahead offline value crossed request/group isolation')
        return source['ffn'][step, layer-1], source['a'][step, layer]

    def _publish_real_keys(self, layer, matched):
        if layer in self.predicted:
            raise ValueError('Real packet was processed twice')
        self.predicted.add(layer)
        if self.step >= 1:
            keys = matched.keys.numpy()
            for name, i in (('a', 0), ('old', 1)):
                dest = self.online[layer][name]
                dest[0][self.step] = keys[i]
                dest[1][self.step] = matched.valid[i]
                dest[2][self.step] = matched.zero[i]

    def match_pair(self, layer, z, query_a, query_m, *, route=True, publish_real=False):
        """One stateless match; ``publish_real`` is only for the real packet.

        Return ``(record, estimated_m, estimated_a)``. A missing/illegal pair
        returns None estimates and falls back to the supplied preceding state.
        The caller must not publish an estimated query to the online table.
        """
        import torch
        if self.step is None or layer not in self.bank.layers:
            raise ValueError('An active token and registered target are required')
        for value in (z, query_a, query_m): self._cpu_vector(value)
        matched = self.native.match(layer, query_a, query_m, self.step)
        reason = None
        for i in range(2):
            if not matched.valid[i]:
                reason = 'zero_query' if matched.zero[i] else 'nonfinite_query'
                break
        best = None
        if reason is None:
            for area, winner in zip(('offline', 'online'), matched.winners):
                if winner.index < 0: continue
                coordinate = (self.bank.coordinates[winner.index] if area == 'offline'
                              else (self.ref['id'], winner.index))
                row = float(winner.score), coordinate, area
                if best is None or row[0] > best[0] or (row[0] == best[0] and row[1] < best[1]):
                    best = row
        raw = self.allowed_count + max(0, self.step-1)
        if reason is None and best is None:
            reason = 'no_history' if raw == 0 else 'no_valid_candidate'
        candidate = None; m = a = None
        if best is not None:
            candidate = {'request_id': best[1][0], 'decode_step': best[1][1]}
            m, a = self._values(layer, candidate)
        if route:
            state, ids, finite = self.native.route(layer, z, z if m is None else m,
                                                 z if a is None else a, best is not None)
            ids = ids.tolist()
            if len(ids) != 6 or len(set(ids)) != 6 or any(type(i) is not int or not 0 <= i < 64 for i in ids):
                raise ValueError('Invalid two-ahead final Top-6')
        else:
            # Identical ATen operators and BF16 residual order as native.route;
            # the intermediate router is unnecessary and is not executed.
            with torch.inference_mode():
                state = z if best is None else (z + m) + a
                finite = bool(torch.isfinite(state).all()) if best is not None else True
            ids = None
            if not finite: state = z
        if not finite:
            reason = 'nonfinite_composed_state'; candidate = None; best = None
            m = a = None
        if publish_real: self._publish_real_keys(layer, matched)
        result = {'ids': ids, 'state': state, 'candidate': candidate,
                  'fallback_reason': reason, 'raw_candidates': raw,
                  'valid_candidates': matched.valid_candidates,
                  'score': None if best is None else best[0],
                  'mode': 'local_cpu_gamma_twoahead', 'trigger': 'E0'}
        if self.return_audit:
            import numpy as np
            result.update(query_keys=matched.keys.numpy().copy(),
                          query_valid=np.asarray(matched.valid, dtype=bool),
                          query_zero=np.asarray(matched.zero, dtype=bool))
        return result, m, a

    @staticmethod
    def _delivery(result, target, source, distance, intermediate=None):
        status = ('real' if distance == 1 else
                  'unavailable' if result.get('fallback_stage') == 'first' else 'estimated')
        result.update(target_layer=target, source_layer=source, distance=distance,
                      intermediate_candidate=None if intermediate is None else intermediate['candidate'],
                      intermediate_fallback_reason=None if intermediate is None else intermediate['fallback_reason'],
                      query_a_status=status, query_m_status=status)
        return result

    def advance(self, packet_target, residual):
        """Consume the original real packet and yield final deliveries eagerly.

        Packet2 yields boundary target2 first, then two-ahead target3. Packets
        3..25 each yield target+1; the last packet only maintains real keys.
        The caller must exhaust this generator before consuming another packet.
        """
        if (self.step is None or packet_target not in self.bank.layers
                or packet_target != min(self.bank.layers)+len(self.predicted)):
            raise ValueError('Two-ahead packets must follow the real layer order')
        required = ('a', packet_target-1), ('ffn', packet_target-2)
        if any(key not in self.current for key in required):
            raise ValueError('Missing real source query')
        self._cpu_vector(residual)
        last = max(self.bank.layers)
        if packet_target == min(self.bank.layers):
            # The original function supplies bitwise boundary equivalence and
            # publishes only the true current query keys.
            intermediate = super().first(packet_target, residual)
            self._delivery(intermediate, packet_target, packet_target-1, 1)
            yield intermediate
            if packet_target == last: return
            if intermediate['candidate'] is None: m = a = None
            else: m, a = self._values(packet_target, intermediate['candidate'])
        else:
            if packet_target == last:
                matched = self.native.match(packet_target, self.current[required[0]],
                                            self.current[required[1]], self.step)
                self._publish_real_keys(packet_target, matched)
                return
            z = residual.detach().reshape(-1).to('cpu', copy=True)
            intermediate, m, a = self.match_pair(packet_target, z, self.current[required[0]],
                                                self.current[required[1]], route=False, publish_real=True)
        target, source = packet_target+1, packet_target-1
        if m is None or a is None:
            z = intermediate['state']
            state, ids, _ = self.native.route(target, z, z, z, False)
            result = {'ids': ids.tolist(), 'state': state, 'candidate': None,
                      'fallback_reason': 'first_hop_'+str(intermediate['fallback_reason']),
                      'raw_candidates': intermediate['raw_candidates'], 'valid_candidates': 0,
                      'score': None, 'mode': 'local_cpu_gamma_twoahead', 'trigger': 'E0',
                      'fallback_stage': 'first', 'fallback_input': 'real_source_z'}
        else:
            result, _, _ = self.match_pair(target, intermediate['state'], a, m, route=True)
            if result['fallback_reason'] is not None:
                result.update(fallback_stage='second', fallback_input='intermediate_estimated_z')
        yield self._delivery(result, target, source, 2, intermediate)
