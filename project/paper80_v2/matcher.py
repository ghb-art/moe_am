"""Exact coarse/LRU lookup and single-pass validation of freshly published BF16 values."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from moe_am.coarse1000_layer1_eval import Request26, TARGETS, _need
from moe_am.fine_sim_lru_state import FineState, _flags_valid, _key_valid, _raw_finite, coordinate_key
from moe_am.history_bitwidth_codec import row_states
from moe_am.prefetch_net_match import OptimizedFineState


def _bank_winner(state, source, li, qa, qm, legal, previous):
    scores = state._score_layer(source, li, qa, qm)
    legal &= np.isfinite(scores)
    best = scores.max(where=legal, initial=np.float32(-np.inf))
    if best == -np.inf or (previous is not None and best < previous[0]):
        return previous
    # Preserve the original coordinate tie order both inside and across banks.
    rows = np.flatnonzero(legal & (scores == best))
    if len(rows) == 1:
        row = int(rows[0])
    else:
        row = min(map(int, rows), key=lambda i: coordinate_key(state._row_coordinate(source, i)))
    coord = state._row_coordinate(source, row)
    if previous is not None and best == previous[0] and coordinate_key(coord) >= coordinate_key(previous[3]):
        return previous
    return float(best), source, row, coord


def _match(self, li, qa, qm, *, request_id, group, step, cutoff=None):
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

    # Any NaN or infinity necessarily makes the sum of squares nonfinite.
    # Use precisely the frozen FP32 sum, including its overflow/underflow behavior.
    reason = None
    with np.errstate(over='ignore', invalid='ignore'):
        for q in (qa, qm):
            norm2 = np.sum(q * q, dtype=np.float32)
            if not (np.isfinite(norm2) and norm2 > 0):
                reason = 'nonfinite_query' if np.any(q) else 'zero_query'
                break

    winner, raw, valid = None, 0, 0
    for source in ('coarse', 'fine'):
        legal = self._legal(source, request_id, group, step, cutoff)
        raw += np.count_nonzero(legal)
        flags = self._coarse_valid[li] if source == 'coarse' else _flags_valid(self.fine['flags'][li])
        legal &= flags
        n = np.count_nonzero(legal)
        valid += n
        if n and reason is None:
            winner = _bank_winner(self, source, li, qa, qm, legal, winner)
    if winner is None:
        return dict(source=None, row=None, coordinate=None, score=None, publish_seq=None,
                    generation=None, raw_candidates=raw, valid_candidates=valid,
                    fallback_reason=reason or ('no_history' if not raw else 'no_valid_candidate'))
    score, source, row, coord = winner
    self.counters['prediction_' + source] += 1
    if source == 'fine':
        self._prediction_uses[row] += 1
    return dict(source=source, row=row, coordinate=deepcopy(coord), score=score,
                publish_seq=int(self._published[row]) if source == 'fine' else 0,
                generation=int(self._generation[row]) if source == 'fine' else 0,
                raw_candidates=raw, valid_candidates=valid, fallback_reason=None)


class _LiveRecord(dict):
    """Internal, synchronously submitted record with flags derived from its own values."""

    def __init__(self, a, m, keys_a, keys_m, valid, zero):
        flags = row_states(valid[:, 0], zero[:, 0], valid[:, 1], zero[:, 1],
                           _raw_finite(a[1:27]), _raw_finite(m[0:26]))
        super().__init__(a=a, m=m, keys_a=keys_a, keys_m=keys_m, flags=flags)


def _record(self, record):
    if type(record) is not _LiveRecord:
        return FineState._record(self, record)
    # All other writers, including checkpoint restore, go through the original
    # geometry and value validation. Internal flags describe precisely the two
    # slices consumed by targets 1..26. Never extend this to caller-supplied flags.
    if (self.target_layers != TARGETS or self.value_layers != tuple(range(27))
            or any(record[k].shape != (27, self.hidden) or record[k].dtype != np.uint16 for k in ('a', 'm'))
            or any(record[k].shape != (26, self.experts) or record[k].dtype != np.float32
                   for k in ('keys_a', 'keys_m'))):
        return FineState._record(self, record)
    if not _flags_valid(record['flags']).all():
        return None, 'invalid_flags'
    if not (_key_valid(record['keys_a']).all() and _key_valid(record['keys_m']).all()):
        return None, 'invalid_keys'
    return record, None


_TARGET_SET = frozenset(TARGETS)
_REQUIRED = frozenset({('e', 0), *(('a', i) for i in range(27)), *(('m', i) for i in range(26))})


def _finish_token(self):
    import torch

    self.guard()
    _need(self.step is not None and self.predicted == _TARGET_SET and _REQUIRED.issubset(self.current),
          'Commit requires every true branch and every prediction')
    aa = self.a.view(torch.uint16).numpy()
    mm = self.m.view(torch.uint16).numpy()
    record = _LiveRecord(aa, mm, self.ka, self.km, self.valid, self.zero)
    coord = dict(request_id=self.id, document_group=self.group, category=self.category, decode_step=self.step)
    result = self.state.commit(record, coord)
    self.last, self.step, self.current, self.predicted = self.step, None, {}, set()
    return result


@contextmanager
def installed():
    """Install inside paper80_optimization.core.installed on the isolated local worker."""
    # ReplacementFineState.match remains outside this dispatch in the MRO; its
    # LRU hit update remains in force, including for a fully resident target.
    with (patch.object(OptimizedFineState, 'match', _match),
          patch.object(OptimizedFineState, '_record', _record),
          patch.object(Request26, 'finish_token', _finish_token)):
        yield
