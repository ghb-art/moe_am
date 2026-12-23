"""CPU contracts for scoped exact matching over the live 26-layer LRU state."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from moe_am.fine_replacement_policy import ReplacementFineState
from moe_am.fine_sim_lru_state import FineState
from moe_am.prefetch_net_match import OptimizedFineState
from . import matcher


class State(ReplacementFineState, OptimizedFineState):
    pass


def coord(rid, step, group=None):
    return dict(request_id=rid, document_group=group or rid, decode_step=step,
                nested={'origin': [rid]})


def make_state():
    ka = np.broadcast_to(np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), (26, 3, 3)).copy()
    data = dict(keys_a=ka, keys_m=ka.copy(), flags=np.full((26, 3), 0x55, np.uint8),
                values_a=np.zeros((3, 27, 4), np.uint16), values_m=np.zeros((3, 27, 4), np.uint16))
    data['flags'][12, 1] = 0
    return State(data, [coord('b', 1), coord('c', 1), coord('d', 1)], policy='lru', capacity=2,
                 target_layers=tuple(range(1, 27)), value_layers=tuple(range(27)),
                 bindings=dict(model_revision='m', source_revision='s', coarse_sha256='h'))


def record(key=(1, 0, 0), *, bad_value=False):
    a, m = np.zeros((27, 4), np.uint16), np.zeros((27, 4), np.uint16)
    if bad_value:
        m[0, 0] = 0x7f80
    keys = np.tile(np.asarray(key, np.float32), (26, 1))
    return matcher._LiveRecord(a, m, keys, keys.copy(), np.ones((26, 2), bool), np.zeros((26, 2), bool))


def episode(state):
    predictions, commits = [], []
    def match(query, **params):
        q = np.asarray(query, np.float32)
        result = state.match(params.pop('li', 0), q, q, request_id='q', group='q',
                             step=params.pop('step', 3), **params)
        predictions.append(deepcopy(result))
        if result['coordinate'] is not None:
            result['coordinate']['nested']['origin'].append('must not change bank')
    def submit(rid, step, row):
        ref = dict(trace_path='trace/' + rid, trace_sha256='0' * 64, decode_step=step)
        commits.append(state.commit(row, coord(rid, step), source_ref=ref))
    submit('a', 0, record())
    submit('a', 1, record())
    submit('z', 1, record((0, 0, 1)))
    match([1, 0, 0])  # equal coarse scores and a lexicographically earlier fine winner
    match([1, 0, 0], cutoff=0)
    match([1, 0, 0], li=12)
    for key in ((0, 0, 0), (np.nan, 1, 0), (np.inf, 0, 0), (np.finfo(np.float32).max, 0, 0),
                (np.finfo(np.float32).tiny, 0, 0)):
        match(key)
    submit('e', 1, record((0, 1, 0)))
    submit('q', 1, record())
    match([1, 0, 0], step=1)
    match([1, 0, 0], step=2)
    submit('q', 2, record(bad_value=True))
    submit('q', 3, record((0, 0, 0)))
    snap = state.snapshot(stream_position=7, random_state={})
    return predictions, commits, snap


class ExactMatcherTests(TestCase):
    def test_full_match_and_lru_snapshot(self):
        reference = episode(make_state())
        with matcher.installed():
            optimized = episode(make_state())
        self.assertEqual(reference, optimized)
        self.assertEqual(optimized[0][0]['source'], 'fine')
        self.assertEqual(optimized[0][1]['source'], 'coarse')

    def test_external_unverified_values_checked_and_live_values_scanned_once(self):
        state = make_state()
        with matcher.installed():
            with (patch.object(matcher, '_raw_finite', wraps=matcher._raw_finite) as first,
                  patch('moe_am.fine_sim_lru_state._raw_finite', wraps=matcher._raw_finite) as second):
                good = record()
                self.assertIsNone(state._record(good)[1])
                self.assertEqual(first.call_count, 2)
                self.assertEqual(second.call_count, 0)
                external = dict(good)
                external['a'][1, 0] = 0x7fc0
                self.assertEqual(state._record(external)[1], 'nonfinite_value')
                self.assertGreater(second.call_count, 0)

    def test_live_geometry_follows_frozen_validation(self):
        with matcher.installed():
            state = make_state()
            r = record()
            r['keys_m'] = r['keys_m'][:, :2]
            with self.assertRaisesRegex(ValueError, 'geometry'):
                state._record(r)

    def test_same_group_exclusion_unknown_inputs_and_patch_cleanup(self):
        original = OptimizedFineState.match
        with matcher.installed():
            state = make_state()
            state.commit(record(), coord('a', 1, 'shared'))
            q = np.array([1, 0, 0], np.float32)
            args = dict(request_id='b', group='shared', step=2)
            result = state.match(0, q, q, **args)
            self.assertEqual((result['raw_candidates'], result['coordinate']['request_id']), (2, 'c'))
            with self.assertRaisesRegex(ValueError, 'cutoff'):
                state.match(0, q, q, cutoff=2, **args)
        self.assertIs(OptimizedFineState.match, original)
        self.assertIs(original, FineState.match)


if __name__ == '__main__':
    main()
