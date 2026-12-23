"""Model-free CPU contracts for the new history-policy adapter and replay."""
from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None

from .policy import ARMS, make_state


class Fixtures:
    H = 4
    E = 64

    def coordinate(self, request='r', step=1, group=None):
        return dict(request_id=request, document_group=group or 'g:' + request,
                    decode_step=step, category='math')

    def record(self, axis=0, value=1):
        key = np.zeros((26, self.E), np.float32)
        key[:, axis] = 1
        return dict(keys_a=key, keys_m=key.copy(),
                    a=np.full((27, self.H), value, np.uint16),
                    m=np.full((27, self.H), value, np.uint16),
                    flags=np.full(26, 0x55, np.uint8))

    def bank(self):
        return dict(keys_a=np.empty((26, 0, self.E), np.float32),
                    keys_m=np.empty((26, 0, self.E), np.float32),
                    values_a=np.empty((0, 27, self.H), np.uint16),
                    values_m=np.empty((0, 27, self.H), np.uint16),
                    flags=np.empty((26, 0), np.uint8))

    def state(self, arm):
        return make_state(self.bank(), [], arm)

    def query(self, state, axis=0, *, request='r', step=300, group=None, cutoff=None):
        q = np.zeros(self.E, np.float32)
        q[axis] = 1
        return state.match(0, q, q, request_id=request, group=group or 'g:' + request,
                           step=step, cutoff=cutoff)


@unittest.skipIf(np is None, 'NumPy is supplied by the experiment image')
class HistoryPolicy(Fixtures, unittest.TestCase):
    def test_capacities_axes_and_no_similarity_admission(self):
        from moe_am.fine_sim_lru_state import FineState
        a, b = self.state('fifo64'), self.state('lru256')
        self.assertIs(type(a), FineState)
        self.assertEqual((a.capacity, b.capacity), (64, 256))
        self.assertEqual(a.target_layers, tuple(range(1, 27)))
        self.assertEqual(a.value_layers, tuple(range(27)))
        for state in (a, b):
            self.assertEqual(state.mode, 'coarse_recent')
            self.assertEqual(state.size, 0)
            self.assertEqual(self.query(state)['fallback_reason'], 'no_history')
        with self.assertRaises(ValueError):
            make_state(self.bank(), [], 'lru64')

    def test_lru_refreshes_selected_record_at_a_layer(self):
        state = self.state('lru256')
        for step in range(1, 257):
            state.commit(self.record(axis=0 if step == 1 else 1), self.coordinate(step=step))
        selected = self.query(state, axis=0, step=257)
        self.assertEqual(selected['coordinate']['decode_step'], 1)
        result = state.commit(self.record(axis=2), self.coordinate(step=257))
        self.assertEqual(result['evicted']['decode_step'], 2)
        self.assertEqual(state.size, 256)
        self.assertEqual(state.coordinates[selected['row']]['decode_step'], 1)

    def test_fifo_match_does_not_refresh(self):
        state = self.state('fifo64')
        for step in range(1, 65):
            state.commit(self.record(axis=0 if step == 1 else 1), self.coordinate(step=step))
        self.assertEqual(self.query(state, axis=0, step=65)['coordinate']['decode_step'], 1)
        result = state.commit(self.record(axis=2), self.coordinate(step=65))
        self.assertEqual(result['evicted']['decode_step'], 1)

    def test_publication_request_group_and_first_decode_boundaries(self):
        for arm in ARMS:
            state = self.state(arm)
            self.assertEqual(self.query(state)['fallback_reason'], 'no_history')
            first = state.commit(self.record(), self.coordinate(step=0))
            self.assertEqual(first['reason'], 'first_decode_not_candidate')
            self.assertEqual(state.size, 0)
            state.commit(self.record(), self.coordinate(step=1))
            self.assertEqual(self.query(state, step=1)['fallback_reason'], 'no_history')
            self.assertEqual(self.query(state, step=2, cutoff=1)['fallback_reason'], 'no_history')
            self.assertEqual(self.query(state, step=2)['source'], 'fine')
            self.assertEqual(self.query(state, request='other', group='g:r')['fallback_reason'], 'no_history')
            self.assertEqual(self.query(state, request='other')['source'], 'fine')
            with self.assertRaises(ValueError):
                state.commit(self.record(), self.coordinate(step=1))


@unittest.skipIf(np is None or torch is None, 'CPU NumPy/Torch are supplied by the experiment image')
class CausalReplay(Fixtures, unittest.TestCase):
    class FakePredictor:
        def __init__(self, state):
            self.state = state
            self.seen = []

        def predict(self, target, z, query_a, query_m, *, request_id, group, step, cutoff):
            self.seen.append((step, target, query_m.clone(), self.state.size))
            keys = np.zeros((2, self.state.experts), np.float32)
            keys[:, 0] = 1
            found = self.state.match(target - 1, keys[0], keys[1],
                    request_id=request_id, group=group, step=step, cutoff=cutoff)
            return dict(ids=list(range(6)), state=z.clone(),
                        candidate=found['coordinate'], source=found['source'],
                        publish_seq=found['publish_seq'], score=found['score'],
                        fallback_reason=found['fallback_reason'],
                        query_keys=torch.from_numpy(keys),
                        query_valid=(True, True), query_zero=(False, False))

    def fixture(self, count=3):
        e = torch.ones((count, self.H), dtype=torch.bfloat16)
        a0 = torch.full_like(e, .25)
        a = torch.full((count, 26, self.H), .125, dtype=torch.bfloat16)
        m = torch.full_like(a, .5)
        dense = torch.full_like(e, 2)
        residual = torch.empty_like(a)
        z = e + a0
        for layer in range(26):
            z = (z + (dense if layer == 0 else m[:, layer - 1])) + a[:, layer]
            residual[:, layer] = z
        trace = dict(a=a, ffn=m, dense_m0=dense, router_residual=residual,
                     expert_ids=torch.arange(6, dtype=torch.int64).expand(count, 26, 6).clone(),
                     decode_steps=torch.arange(count, dtype=torch.int64),
                     input_token_ids=torch.ones(count, dtype=torch.int64))
        supplement = dict(embedding=e, attention_a0=a0, dense_m0=dense,
                          residual_z0=e + a0, attention_a1=a[:, 0], residual_z1=residual[:, 0],
                          decode_steps=trace['decode_steps'], input_token_ids=trace['input_token_ids'])
        row = dict(id='r', document_group='g:r', category='math', n_decode=count)
        return row, trace, supplement

    def test_quiet_matches_audited_events_and_dense0_boundary(self):
        from .policy import accuracy_request, quiet_replay
        for arm in ARMS:
            row, trace, supplement = self.fixture()
            left, right = self.state(arm), self.state(arm)
            p, q = self.FakePredictor(left), self.FakePredictor(right)
            audited = accuracy_request(left, p, row, trace, supplement)
            quiet = quiet_replay(right, q, row, trace, supplement,
                                 capture_events=True, capture_states=True)
            self.assertEqual(len(quiet['events']), 78)
            for x, y in zip(audited['events'], quiet['events']):
                self.assertEqual(x['predicted_experts'], y['ids'])
                for k in ('candidate', 'fallback_reason', 'candidate_source',
                          'candidate_publish_seq', 'legal_publish_cutoff'):
                    self.assertEqual(x[k], y[k])
            self.assertEqual(left.lru_slots, right.lru_slots)
            self.assertEqual(left.counters, right.counters)
            self.assertTrue(torch.equal(q.seen[0][2], supplement['embedding'][0]))
            self.assertTrue(torch.equal(q.seen[1][2], trace['dense_m0'][0]))
            self.assertTrue(all(size == 0 for step, _, _, size in q.seen if step in (0, 1)))
            self.assertTrue(all(size == 1 for step, _, _, size in q.seen if step == 2))
            self.assertTrue(all(x[2] >= 0 for x in quiet['prediction_ns']))
            self.assertTrue(all(total >= commit >= 0 for _, total, commit in quiet['token_ns']))

    def test_unfinished_request_cannot_publish(self):
        from moe_am.coarse1000_layer1_eval import Request26
        state = self.state('lru256')
        row, _, supplement = self.fixture(1)
        request = Request26(state, self.FakePredictor(state), row)
        request.begin_token(0)
        request.reveal('e', 0, supplement['embedding'][0])
        request.reveal('a', 0, supplement['attention_a0'][0])
        with self.assertRaises(ValueError):
            request.finish_token()
        self.assertEqual((state.size, state.sequence), (0, 0))
        with self.assertRaises(ValueError):
            request.first(2, supplement['residual_z0'][0])

    def test_empty_eos_request_and_formal_timing_no_event_capture(self):
        from .policy import quiet_replay
        row, trace, supplement = self.fixture(0)
        state = self.state('lru256')
        result = quiet_replay(state, self.FakePredictor(state), row, trace, supplement)
        self.assertTrue(result['empty'])
        self.assertEqual(result['prediction_ns'], [])
        self.assertEqual(result['token_ns'], [])
        self.assertIsNone(result['events'])
        self.assertEqual((state.size, state.sequence), (0, 0))
        with self.assertRaises(ValueError):
            quiet_replay(state, self.FakePredictor(state), row, trace, supplement, capture_states=True)


if __name__ == '__main__':
    unittest.main()
