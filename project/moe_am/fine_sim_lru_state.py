"""Bounded CPU state for a fixed coarse bank and a complete-token fine bank.

No model, projection, Gate, CUDA or prior online history is owned here.  Values
are *raw BF16 words* (uint16), keys are the frozen FP32 unit keys.  The caller
finishes every prediction for a token before calling :meth:`commit` exactly
once.  Checkpoints contain immutable source references, not payload copies.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

MODES = ('coarse_only', 'coarse_recent', 'coarse_sim_lru')
SCHEMA = 'wildchat-fine-sim-lru-state-v1'


def coordinate_key(coordinate):
    return str(coordinate['request_id']), int(coordinate['decode_step'])


def _coordinate(value):
    value = deepcopy(dict(value))
    rid, group, step = value.get('request_id'), value.get('document_group'), value.get('decode_step')
    if (not isinstance(rid, str) or not rid or not isinstance(group, str) or not group
            or type(step) is not int or step < 0):
        raise ValueError('Coordinate needs nonempty request/group and original nonnegative decode step')
    # Reject tensors and other hidden payloads rather than retain a request.
    json.dumps(value, allow_nan=False)
    return value


def _flags_valid(flags):
    # Frozen native Matcher permits VALID(1) or ZERO(2) for either value field.
    # The current row_states producer encodes every finite value, including an
    # all-zero BF16 vector, as VALID(1).  Do not change either established path.
    flags = np.asarray(flags)
    va, vm = (flags >> 4) & 3, (flags >> 6) & 3
    return (((flags & 3) == 1) & (((flags >> 2) & 3) == 1)
            & ((va == 1) | (va == 2)) & ((vm == 1) | (vm == 2)))


def _raw_finite(value):
    """BF16 exponent all-ones denotes either infinity or NaN; zero is legal."""
    return np.all((value & np.uint16(0x7f80)) != np.uint16(0x7f80), axis=-1)


def _key_valid(value):
    with np.errstate(over='ignore', invalid='ignore'):
        norm2 = np.sum(value * value, axis=-1, dtype=np.float32)
    return np.isfinite(value).all(axis=-1) & np.isfinite(norm2) & (norm2 > 0)


def _file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def payload_sha(record):
    """Hash actual raw BF16/FP32 bytes, including shapes and flags."""
    h = hashlib.sha256()
    for name in ('a', 'm', 'keys_a', 'keys_m', 'flags'):
        value = np.asarray(record[name])
        h.update(name.encode('ascii'))
        h.update(str((value.shape, value.dtype.str)).encode('ascii'))
        h.update(np.ascontiguousarray(value).view(np.uint8))
    return h.hexdigest()


def _record_fields(record, *, vlayers, hidden, layers, experts, a_indices, m_indices):
    aliases = {'a': ('a', 'values_a'), 'm': ('m', 'ffn', 'values_m'),
               'keys_a': ('keys_a',), 'keys_m': ('keys_m',), 'flags': ('flags',)}
    out = {}
    for name, options in aliases.items():
        found = next((k for k in options if k in record), None)
        if found is None:
            return None, 'missing_fields'
        out[name] = np.asarray(record[found])
    for name in ('a', 'm'):
        if out[name].dtype != np.uint16 or out[name].shape != (vlayers, hidden):
            raise ValueError('Commit needs raw BF16 whole-token values: ' + name)
    for name in ('keys_a', 'keys_m'):
        if out[name].dtype != np.float32 or out[name].shape != (layers, experts):
            raise ValueError('Commit needs the frozen FP32 key geometry: ' + name)
    if out['flags'].dtype != np.uint8 or out['flags'].shape != (layers,):
        raise ValueError('Commit flags do not match target layers')
    if not _flags_valid(out['flags']).all():
        return None, 'invalid_flags'
    if not (_key_valid(out['keys_a']).all() and _key_valid(out['keys_m']).all()):
        return None, 'invalid_keys'
    if not (_raw_finite(out['a'][a_indices]).all() and _raw_finite(out['m'][m_indices]).all()):
        return None, 'nonfinite_value'
    return out, None


def valid_record(record, *, target_layers=tuple(range(2, 27)),
                 value_layers=tuple(range(1, 27)), hidden=2048, experts=64):
    """Admission eligibility without constructing any bank or prediction state."""
    _, reason = _record_fields(record, vlayers=len(value_layers), hidden=hidden,
        layers=len(target_layers), experts=experts,
        a_indices=[value_layers.index(layer) for layer in target_layers],
        m_indices=[value_layers.index(layer - 1) for layer in target_layers])
    return reason is None, reason


def whole_record_scores(keys_a, keys_m, query_a, query_m, *, out=None, work_a=None, work_m=None):
    """Shared calibration/admission CPU FP32 reduction, in physical layer order."""
    n, layers = keys_a.shape[1], keys_a.shape[0]
    if (keys_a.dtype != np.float32 or keys_m.dtype != np.float32
            or keys_a.shape != keys_m.shape or query_a.shape != (layers, keys_a.shape[2])
            or query_m.shape != query_a.shape or query_a.dtype != np.float32 or query_m.dtype != np.float32):
        raise ValueError('Whole-record scores require unchanged FP32 key geometry')
    out = np.empty(n, np.float32) if out is None else out
    work_a = np.empty(n, np.float32) if work_a is None else work_a
    work_m = np.empty(n, np.float32) if work_m is None else work_m
    if any(x.dtype != np.float32 or x.shape != (n,) for x in (out, work_a, work_m)):
        raise ValueError('Whole-record workspaces must retain the fixed row capacity')
    out.fill(0)
    if n:
        for li in range(layers):
            np.dot(keys_a[li], query_a[li], out=work_a)
            np.dot(keys_m[li], query_m[li], out=work_m)
            np.add(out, work_a, out=out)
            np.add(out, work_m, out=out)
        out *= np.float32(1. / (2 * layers))
    return out


class FineState:
    """Fixed payload slots and CPU FP32 exact searches; no joined key library.

    ``arrays`` has keys_a/m[L,N,E], values_a/m[N,V,H] and flags[L,N].  Values
    must be uint16 views of BF16, never numeric uint16 conversions.  Production
    dimensions are L=25, E=64, V=26, H=2048.  Smaller shapes support contracts.
    Prediction ties use (request ID, original decode step), including across
    the two banks.  Whole-record admission ties prefer coarse, then this key.
    """

    def __init__(self, arrays, coordinates, *, mode='coarse_only', capacity=1024,
                 tau=None, target_layers=tuple(range(2, 27)),
                 value_layers=tuple(range(1, 27)), bindings=None):
        if mode not in MODES or type(capacity) is not int or capacity < 1:
            raise ValueError('Unknown mode or nonpositive fine capacity')
        if mode == 'coarse_sim_lru' and (tau is None or not np.isfinite(tau)):
            raise ValueError('SIM-LRU requires a finite frozen threshold')
        self.mode, self.capacity, self.tau = mode, capacity, None if tau is None else float(tau)
        self.target_layers, self.value_layers = tuple(target_layers), tuple(value_layers)
        if (not self.target_layers or len(set(self.target_layers)) != len(self.target_layers)
                or len(set(self.value_layers)) != len(self.value_layers)):
            raise ValueError('Physical layer labels must be nonempty and unique')
        self.bindings = deepcopy(dict(bindings or {}))
        self.coarse = {name: np.asarray(arrays[name]).view() for name in
                       ('keys_a', 'keys_m', 'values_a', 'values_m', 'flags')}
        self.layers, self.n, self.experts = self.coarse['keys_a'].shape
        shape = self.coarse['values_a'].shape
        if len(shape) != 3:
            raise ValueError('Expected raw BF16 whole-record values[N,V,H]')
        _, self.vlayers, self.hidden = shape
        expected = {'keys_a': (np.dtype(np.float32), (self.layers, self.n, self.experts)),
                    'keys_m': (np.dtype(np.float32), (self.layers, self.n, self.experts)),
                    'values_a': (np.dtype(np.uint16), (self.n, self.vlayers, self.hidden)),
                    'values_m': (np.dtype(np.uint16), (self.n, self.vlayers, self.hidden)),
                    'flags': (np.dtype(np.uint8), (self.layers, self.n))}
        for name, (dtype, dimensions) in expected.items():
            if self.coarse[name].dtype != dtype or self.coarse[name].shape != dimensions:
                raise ValueError('Coarse dtype/shape differs: ' + name)
            self.coarse[name].flags.writeable = False
        if self.layers != len(self.target_layers) or self.vlayers != len(self.value_layers):
            raise ValueError('Physical layer labels do not match payload geometry')
        self._a_indices = [self.value_layers.index(layer) for layer in self.target_layers]
        self._m_indices = [self.value_layers.index(layer - 1) for layer in self.target_layers]
        self.coarse_coordinates = tuple(_coordinate(c) for c in coordinates)
        stable = [coordinate_key(c) for c in self.coarse_coordinates]
        if len(stable) != self.n or stable != sorted(set(stable)):
            raise ValueError('Coarse rows must retain unique canonical coordinate order')
        self._coarse_rids = np.asarray([c['request_id'] for c in self.coarse_coordinates], object)
        self._coarse_groups = np.asarray([c['document_group'] for c in self.coarse_coordinates], object)
        self._coarse_valid = _flags_valid(self.coarse['flags'])
        self._coarse_valid &= _key_valid(self.coarse['keys_a']) & _key_valid(self.coarse['keys_m'])
        for li, (ai, mi) in enumerate(zip(self._a_indices, self._m_indices)):
            self._coarse_valid[li] &= _raw_finite(self.coarse['values_a'][:, ai])
            self._coarse_valid[li] &= _raw_finite(self.coarse['values_m'][:, mi])
        self._coarse_complete = self._coarse_valid.all(axis=0)

        # coarse_only really has no dynamic payload or fine-key capacity.
        slots = capacity if mode != 'coarse_only' else 0
        self.fine = {'keys_a': np.zeros((self.layers, slots, self.experts), np.float32),
                     'keys_m': np.zeros((self.layers, slots, self.experts), np.float32),
                     'values_a': np.empty((slots, self.vlayers, self.hidden), np.uint16),
                     'values_m': np.empty((slots, self.vlayers, self.hidden), np.uint16),
                     'flags': np.zeros((self.layers, slots), np.uint8)}
        self.coordinates = [None] * slots
        self.source_refs = [None] * slots
        self._active = np.zeros(slots, bool)
        self._rids = np.empty(slots, object); self._rids[:] = None
        self._groups = np.empty(slots, object); self._groups[:] = None
        self._steps = np.full(slots, -1, np.int64)
        self._published = np.zeros(slots, np.int64)
        self._generation = np.zeros(slots, np.int64)
        self._prediction_uses = np.zeros(slots, np.int64)
        self._similarity_refreshes = np.zeros(slots, np.int64)
        self._lru = OrderedDict()       # oldest -> newest, never changed by match
        self._last_seen = {}
        self.sequence = 0
        self.counters = Counter()
        self._work = {area: {name: np.empty(count, np.float32) for name in ('a', 'm', 'score')}
                      for area, count in (('coarse', self.n), ('fine', slots))}

    @property
    def size(self):
        return len(self._lru)

    @property
    def lru_slots(self):
        return tuple(self._lru)

    def _legal(self, source, request_id, group, step, cutoff):
        if source == 'coarse':
            return (self._coarse_rids != request_id) & (self._coarse_groups != group)
        same_request = self._rids == request_id
        return (self._active & (self._published <= cutoff)
                & ((same_request & (self._steps < step))
                   | (~same_request & (self._groups != group))))

    def _row_coordinate(self, source, row):
        return self.coarse_coordinates[row] if source == 'coarse' else self.coordinates[row]

    def _score_layer(self, source, li, qa, qm):
        area, work = (self.coarse if source == 'coarse' else self.fine), self._work[source]
        if not len(work['score']):
            return work['score']
        # Exactly two SGEMVs, one FP32 add, and one FP32 factor .5.  The full
        # physical matrices are not copied or compacted according to a mask.
        np.dot(area['keys_a'][li], qa, out=work['a'])
        np.dot(area['keys_m'][li], qm, out=work['m'])
        np.add(work['a'], work['m'], out=work['score'])
        work['score'] *= np.float32(.5)
        return work['score']

    def _best(self, source, scores, legal):
        if not len(scores):
            return None
        good = legal & np.isfinite(scores)
        if not good.any():
            return None
        best = np.max(scores, where=good, initial=np.float32(-np.inf))
        tied = np.flatnonzero(good & (scores == best))
        row = int(tied[0]) if len(tied) == 1 else min(map(int, tied),
                    key=lambda i: coordinate_key(self._row_coordinate(source, i)))
        return {'source': source, 'row': row,
                'coordinate': deepcopy(self._row_coordinate(source, row)),
                'score': float(best),
                'publish_seq': 0 if source == 'coarse' else int(self._published[row]),
                'generation': 0 if source == 'coarse' else int(self._generation[row])}

    def match(self, li, qa, qm, *, request_id, group, step, cutoff=None):
        """Match the two legal *already normalized* query keys at one layer."""
        if type(li) is not int or not 0 <= li < self.layers or type(step) is not int or step < 0:
            raise ValueError('Invalid physical layer index or decode step')
        if not isinstance(request_id, str) or not request_id or not isinstance(group, str) or not group:
            raise ValueError('Prediction needs current request and document group')
        cutoff = self.sequence if cutoff is None else cutoff
        if type(cutoff) is not int or not 0 <= cutoff <= self.sequence:
            raise ValueError('A causal cutoff cannot expose future publications')
        qa, qm = np.asarray(qa), np.asarray(qm)
        if any(q.dtype != np.float32 or q.shape != (self.experts,) for q in (qa, qm)):
            raise ValueError('Expected two FP32 query keys without recasting')
        reason = None
        for q in (qa, qm):
            if not np.isfinite(q).all():
                reason = 'nonfinite_query'; break
            if not _key_valid(q):
                reason = 'zero_query' if not np.any(q) else 'nonfinite_query'; break
        winner, raw, valid = None, 0, 0
        for source in ('coarse', 'fine'):
            legal = self._legal(source, request_id, group, step, cutoff)
            raw += int(legal.sum())
            legal &= self._coarse_valid[li] if source == 'coarse' else _flags_valid(self.fine['flags'][li])
            valid += int(legal.sum())
            if reason is not None:
                continue
            value = self._best(source, self._score_layer(source, li, qa, qm), legal)
            if (value is not None and (winner is None or value['score'] > winner['score']
                    or (value['score'] == winner['score'] and coordinate_key(value['coordinate'])
                        < coordinate_key(winner['coordinate'])))):
                winner = value
        if winner is None:
            return {'source': None, 'row': None, 'coordinate': None, 'score': None,
                    'publish_seq': None, 'generation': None, 'raw_candidates': raw,
                    'valid_candidates': valid,
                    'fallback_reason': reason or ('no_history' if raw == 0 else 'no_valid_candidate')}
        self.counters['prediction_' + winner['source']] += 1
        if winner['source'] == 'fine':
            self._prediction_uses[winner['row']] += 1
        return dict(winner, raw_candidates=raw, valid_candidates=valid, fallback_reason=None)

    def values(self, matched, target):
        """Return paired raw-BF16 m[target-1],a[target] views, never a mean."""
        if target not in self.target_layers or matched.get('source') not in ('coarse', 'fine'):
            raise ValueError('No valid paired output for this target/reference')
        source, row = matched['source'], int(matched['row'])
        area = self.coarse if source == 'coarse' else self.fine
        if source == 'fine' and (not self._active[row]
                or self._generation[row] != matched['generation']
                or coordinate_key(self.coordinates[row]) != coordinate_key(matched['coordinate'])):
            raise RuntimeError('Fine slot was replaced before its prediction values were consumed')
        return (area['values_m'][row, self.value_layers.index(target - 1)],
                area['values_a'][row, self.value_layers.index(target)])

    def _record(self, record):
        return _record_fields(record, vlayers=self.vlayers, hidden=self.hidden,
            layers=self.layers, experts=self.experts, a_indices=self._a_indices, m_indices=self._m_indices)

    def _whole_match(self, record, coordinate, cutoff):
        """FP32 reduction in target-layer order, A then M at every layer."""
        winner = None
        for source in ('coarse', 'fine'):
            work = self._work[source]
            area = self.coarse if source == 'coarse' else self.fine
            scores = whole_record_scores(area['keys_a'], area['keys_m'],
                record['keys_a'], record['keys_m'], out=work['score'],
                work_a=work['a'], work_m=work['m'])
            legal = self._legal(source, coordinate['request_id'], coordinate['document_group'],
                                coordinate['decode_step'], cutoff)
            legal &= self._coarse_complete if source == 'coarse' else self._active
            proposed = self._best(source, scores, legal)
            # Coarse is visited first.  Exact cross-bank ties never replace it.
            if proposed is not None and (winner is None or proposed['score'] > winner['score']):
                winner = proposed
        return winner

    def whole_match(self, record, coordinate):
        """Read-only calibration helper; no inserts, LRU updates or counters."""
        coordinate = _coordinate(coordinate)
        value, reason = self._record(record)
        if value is None:
            return {'source': None, 'coordinate': None, 'score': None, 'reason': reason}
        return self._whole_match(value, coordinate, self.sequence)

    def commit(self, record, coordinate, *, source_ref=None):
        """Publish at most one real complete-token record, after prediction reads."""
        coordinate = _coordinate(coordinate)
        rid, step = coordinate_key(coordinate)
        if step <= self._last_seen.get(rid, -1):
            raise ValueError('Duplicate or out-of-order token commit')
        value, reason = self._record(record)
        previous = self.sequence
        self.sequence += 1
        self._last_seen[rid] = step
        self.counters['tokens_submitted'] += 1
        if step == 0:
            reason = 'first_decode_not_candidate'
        result = {'valid': value is not None and reason is None, 'reason': reason,
                  'sequence': self.sequence, 'coordinate': coordinate,
                  'best_source': None, 'best_coordinate': None, 'similarity': None,
                  'slot': None, 'evicted': None, 'evicted_statistics': None}
        if reason is not None:
            self.counters['ineligible'] += 1
            self.counters['ineligible_' + reason] += 1
            result['action'] = 'ineligible'
        elif self.mode == 'coarse_only':
            self.counters['eligible'] += 1
            result['action'] = 'coarse_only'
        else:
            self.counters['eligible'] += 1
            best = self._whole_match(value, coordinate, previous) if self.mode == 'coarse_sim_lru' else None
            if best is not None:
                result.update(best_source=best['source'], best_coordinate=best['coordinate'], similarity=best['score'])
            if best is not None and best['score'] >= self.tau:
                if best['source'] == 'coarse':
                    self.counters['coarse_admission_hits'] += 1
                    result['action'] = 'coarse_hit'
                else:
                    slot = best['row']
                    self._lru.move_to_end(slot)
                    self._similarity_refreshes[slot] += 1
                    self.counters['fine_similarity_hits'] += 1
                    self.counters['lru_refreshes'] += 1
                    result.update(action='fine_hit', slot=slot)
            else:
                if self.size == self.capacity:
                    slot, _ = self._lru.popitem(last=False)
                    result['evicted'] = deepcopy(self.coordinates[slot])
                    result['evicted_statistics'] = {
                        'prediction_uses': int(self._prediction_uses[slot]),
                        'similarity_refreshes': int(self._similarity_refreshes[slot]),
                        'publish_seq': int(self._published[slot]),
                        'generation': int(self._generation[slot])}
                    self.counters['evictions'] += 1
                else:
                    slot = int(np.flatnonzero(~self._active)[0])
                for source_name, target_name in (('a', 'values_a'), ('m', 'values_m')):
                    self.fine[target_name][slot] = value[source_name]
                for name in ('keys_a', 'keys_m'):
                    self.fine[name][:, slot] = value[name]
                self.fine['flags'][:, slot] = value['flags']
                self.coordinates[slot] = coordinate
                self.source_refs[slot] = deepcopy(source_ref if source_ref is not None else record.get('source_ref'))
                self._active[slot] = True
                self._rids[slot], self._groups[slot], self._steps[slot] = rid, coordinate['document_group'], step
                self._published[slot] = self.sequence
                self._generation[slot] += 1
                self._prediction_uses[slot] = self._similarity_refreshes[slot] = 0
                self._lru[slot] = None
                self.counters['insertions'] += 1
                result.update(action='insert', slot=slot)
        result.update(size=self.size, counters=dict(self.counters))
        return result

    def _slot_record(self, slot):
        return {'a': self.fine['values_a'][slot], 'm': self.fine['values_m'][slot],
                'keys_a': self.fine['keys_a'][:, slot], 'keys_m': self.fine['keys_m'][:, slot],
                'flags': self.fine['flags'][:, slot]}

    def snapshot(self, *, stream_position, random_state):
        """JSON recovery state; payload is reconstructed from verified trace refs."""
        for name in ('model_revision', 'source_revision', 'coarse_sha256'):
            if not isinstance(self.bindings.get(name), str) or not self.bindings[name]:
                raise ValueError('Checkpoint needs explicit binding: ' + name)
        slots = []
        for slot in self._lru:
            ref = self.source_refs[slot]
            if (not isinstance(ref, dict) or not isinstance(ref.get('trace_path'), str)
                    or not isinstance(ref.get('trace_sha256'), str) or len(ref['trace_sha256']) != 64
                    or ref.get('decode_step') != self.coordinates[slot]['decode_step']):
                raise ValueError('Checkpoint requires immutable path/SHA/decode source references')
            slots.append({'slot': slot, 'coordinate': deepcopy(self.coordinates[slot]),
                'source_ref': deepcopy(ref), 'payload_sha256': payload_sha(self._slot_record(slot)),
                'publish_seq': int(self._published[slot]), 'generation': int(self._generation[slot]),
                'prediction_uses': int(self._prediction_uses[slot]),
                'similarity_refreshes': int(self._similarity_refreshes[slot])})
        out = {'schema': SCHEMA, 'mode': self.mode, 'capacity': self.capacity, 'tau': self.tau,
            'target_layers': list(self.target_layers), 'value_layers': list(self.value_layers),
            'geometry': [self.layers, self.experts, self.vlayers, self.hidden],
            'bindings': deepcopy(self.bindings), 'sequence': self.sequence,
            'last_seen': dict(self._last_seen), 'counters': dict(self.counters),
            'lru_slots': list(self._lru), 'slots': slots,
            'stream_position': deepcopy(stream_position), 'random_state': deepcopy(random_state),
            'random_state_python_tuple': isinstance(random_state, tuple)}
        # Fail before a checkpoint writer touches disk if any field is unsafe.
        json.dumps(out, allow_nan=False)
        return out

    def restore(self, snapshot, loader):
        """Restore into these same buffers.  Source SHA and all payloads are checked.

        ``loader(source_ref)`` returns one record in commit geometry.  A failed
        restore is fatal to that worker; it must not continue from partial state.
        """
        for name, expected in (('schema', SCHEMA), ('mode', self.mode), ('capacity', self.capacity),
                ('tau', self.tau), ('target_layers', list(self.target_layers)),
                ('value_layers', list(self.value_layers)),
                ('geometry', [self.layers, self.experts, self.vlayers, self.hidden]),
                ('bindings', self.bindings)):
            if snapshot.get(name) != expected:
                raise ValueError('Checkpoint binding changed: ' + name)
        slots, order = snapshot['slots'], snapshot['lru_slots']
        indices = [row['slot'] for row in slots]
        if (indices != order or len(indices) != len(set(indices)) or len(indices) > self.capacity
                or any(type(i) is not int or not 0 <= i < len(self._active) for i in indices)):
            raise ValueError('Checkpoint slots/LRU do not form one bounded state')
        sequence = snapshot['sequence']
        if type(sequence) is not int or sequence < 0:
            raise ValueError('Invalid publication sequence')
        last_seen = snapshot['last_seen']
        counters = snapshot['counters']
        if (not isinstance(last_seen, dict) or any(not isinstance(k, str) or not k
                or type(v) is not int or v < 0 for k, v in last_seen.items())
                or not isinstance(counters, dict) or any(not isinstance(k, str)
                or type(v) is not int or v < 0 for k, v in counters.items())
                or counters.get('tokens_submitted', 0) != sequence
                or counters.get('insertions', 0) - counters.get('evictions', 0) != len(slots)):
            raise ValueError('Checkpoint stream position or counters are inconsistent')
        verified = {}
        delegated_verifier = getattr(loader, 'verify_source', None)
        for row in slots:
            ref = row['source_ref']; path, expected = ref['trace_path'], ref['trace_sha256']
            if path in verified and verified[path] != expected:
                raise ValueError('One source path has conflicting immutable SHAs')
            if path not in verified:
                if callable(delegated_verifier):
                    valid_source = delegated_verifier(deepcopy(ref)) is True
                else:
                    valid_source = _file_sha(path) == expected
                if not valid_source:
                    raise ValueError('Referenced real trajectory changed: ' + path)
                verified[path] = expected
        self._active.fill(False); self.fine['flags'].fill(0); self._lru.clear()
        self.coordinates[:] = [None] * len(self.coordinates)
        self.source_refs[:] = [None] * len(self.source_refs)
        self._rids[:] = self._groups[:] = None
        self._steps.fill(-1); self._published.fill(0); self._generation.fill(0)
        self._prediction_uses.fill(0); self._similarity_refreshes.fill(0)
        seen_coordinates = set()
        for row in slots:
            slot, coordinate = row['slot'], _coordinate(row['coordinate'])
            key = coordinate_key(coordinate)
            if (key in seen_coordinates or coordinate['decode_step'] < 1
                    or type(row['publish_seq']) is not int or not 0 < row['publish_seq'] <= sequence
                    or type(row['generation']) is not int or row['generation'] < 1
                    or last_seen.get(key[0], -1) < key[1]
                    or any(type(row[name]) is not int or row[name] < 0
                           for name in ('prediction_uses', 'similarity_refreshes'))
                    or row['source_ref']['decode_step'] != coordinate['decode_step']):
                raise ValueError('Checkpoint contains an invalid publication')
            seen_coordinates.add(key)
            value, reason = self._record(loader(deepcopy(row['source_ref'])))
            if reason is not None or payload_sha(value) != row['payload_sha256']:
                raise ValueError('Reconstructed fine payload differs from sealed record')
            self.fine['values_a'][slot], self.fine['values_m'][slot] = value['a'], value['m']
            for name in ('keys_a', 'keys_m', 'flags'):
                self.fine[name][:, slot] = value[name]
            self.coordinates[slot], self.source_refs[slot] = coordinate, deepcopy(row['source_ref'])
            self._active[slot] = True
            self._rids[slot], self._groups[slot], self._steps[slot] = key[0], coordinate['document_group'], key[1]
            self._published[slot], self._generation[slot] = row['publish_seq'], row['generation']
            self._prediction_uses[slot], self._similarity_refreshes[slot] = row['prediction_uses'], row['similarity_refreshes']
            self._lru[slot] = None
        self.sequence = sequence
        self._last_seen = dict(last_seen)
        self.counters = Counter(counters)
        random_state = deepcopy(snapshot['random_state'])
        if snapshot.get('random_state_python_tuple'):
            def tuples(value):
                return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
            random_state = tuples(random_state)
        return {'stream_position': deepcopy(snapshot['stream_position']),
                'random_state': random_state,
                'source_files_SHA_checked': len(verified), 'slots_restored': len(slots),
                'source_verification': 'loader.verify_source' if callable(delegated_verifier) else 'state.sha256'}

    def memory_bytes(self):
        """Payload capacity is charged even when slots are empty; RSS is external."""
        metadata_arrays = (self._active, self._rids, self._groups, self._steps,
            self._published, self._generation, self._prediction_uses, self._similarity_refreshes,
            self._coarse_rids, self._coarse_groups, self._coarse_valid, self._coarse_complete)
        seen = set()
        def python_size(value):
            if id(value) in seen:
                return 0
            seen.add(id(value)); size = sys.getsizeof(value)
            if isinstance(value, dict):
                size += sum(python_size(k) + python_size(v) for k, v in value.items())
            elif isinstance(value, (list, tuple)):
                size += sum(map(python_size, value))
            return size
        return {'borrowed_coarse_payload_bytes': sum(v.nbytes for v in self.coarse.values()),
            'fine_preallocated_payload_bytes': sum(v.nbytes for v in self.fine.values()),
            'fine_occupied_payload_bytes': self.size * (self.vlayers * self.hidden * 4
                + self.layers * self.experts * 8 + self.layers),
            'score_workspace_bytes': sum(v.nbytes for area in self._work.values() for v in area.values()),
            'metadata_array_bytes': sum(v.nbytes for v in metadata_arrays),
            'metadata_python_bytes': python_size((self.coarse_coordinates, self.coordinates,
                self.source_refs, self._lru, self._last_seen, self.counters, self.bindings)),
            'fine_records': self.size, 'fine_capacity': 0 if self.mode == 'coarse_only' else self.capacity,
            'no_permanent_concatenated_key_copy': True}
