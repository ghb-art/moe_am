"""Small CPU contracts; no model, GPU, source traces, or data writes."""
from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:
    np = None

from .policy import ARMS, make_state


@unittest.skipIf(np is None, 'NumPy is supplied by the fixed experiment image')
class EqualCapacityPolicy(unittest.TestCase):
    H = 4
    E = 64

    def coordinate(self, request='r', step=1, group=None):
        return dict(request_id=request, document_group=group or 'g:'+request,
                    decode_step=step, category='math')

    def record(self, axis=0):
        keys=np.zeros((26,self.E),np.float32);keys[:,axis]=1
        return dict(keys_a=keys, keys_m=keys.copy(),
                    a=np.full((27,self.H),1,np.uint16),
                    m=np.full((27,self.H),1,np.uint16),
                    flags=np.full(26,0x55,np.uint8))

    def bank(self, nonempty=False):
        n=int(nonempty)
        arrays=dict(keys_a=np.zeros((26,n,self.E),np.float32),
                    keys_m=np.zeros((26,n,self.E),np.float32),
                    values_a=np.full((n,27,self.H),1,np.uint16),
                    values_m=np.full((n,27,self.H),1,np.uint16),
                    flags=np.full((26,n),0x55,np.uint8))
        if n:
            arrays['keys_a'][:,:,2]=1;arrays['keys_m'][:,:,2]=1
        return arrays, [self.coordinate('build')] if n else []

    def state(self, arm, nonempty=False):
        return make_state(*self.bank(nonempty),arm)

    def query(self, state, axis=0, *, request='r', step=65, group=None, cutoff=None):
        query=np.zeros(self.E,np.float32);query[axis]=1
        return state.match(0,query,query,request_id=request,group=group or 'g:'+request,
                           step=step,cutoff=cutoff)

    def fill(self, state):
        for step in range(1,65):
            state.commit(self.record(0 if step==1 else 1),self.coordinate(step=step))

    def test_same_capacity_geometry_and_memory(self):
        fifo,lru=(self.state(arm) for arm in ARMS)
        self.assertEqual((fifo.capacity,lru.capacity),(64,64))
        self.assertEqual(fifo.target_layers,tuple(range(1,27)))
        self.assertEqual(lru.value_layers,tuple(range(27)))
        self.assertEqual(fifo.mode,lru.mode)
        self.assertEqual(fifo.memory_bytes()['fine_preallocated_payload_bytes'],
                         lru.memory_bytes()['fine_preallocated_payload_bytes'])
        with self.assertRaises(ValueError):self.state('lru256')

    def test_selected_fine_row_refreshes_only_lru(self):
        states=[self.state(arm) for arm in ARMS]
        for state in states:
            self.fill(state)
            result=self.query(state)
            self.assertEqual(result['source'],'fine')
            self.assertEqual(result['coordinate']['decode_step'],1)
        self.assertEqual(states[0].lru_slots[0],0)
        self.assertEqual(states[1].lru_slots[-1],0)
        evicted=[s.commit(self.record(3),self.coordinate(step=65))['evicted']['decode_step']
                 for s in states]
        self.assertEqual(evicted,[1,2])

    def test_coarse_match_does_not_refresh_fine_order(self):
        state=self.state('lru64',nonempty=True);self.fill(state)
        before=state.lru_slots
        result=self.query(state,axis=2)
        self.assertEqual(result['source'],'coarse')
        self.assertEqual(state.lru_slots,before)
        self.assertEqual(state.commit(self.record(3),self.coordinate(step=65))['evicted']['decode_step'],1)

    def test_request_group_and_publication_boundaries(self):
        for arm in ARMS:
            state=self.state(arm)
            self.assertEqual(self.query(state)['fallback_reason'],'no_history')
            zero=state.commit(self.record(),self.coordinate(step=0))
            self.assertEqual(zero['reason'],'first_decode_not_candidate')
            state.commit(self.record(),self.coordinate(step=1))
            self.assertEqual(self.query(state,step=1)['fallback_reason'],'no_history')
            self.assertEqual(self.query(state,step=2,cutoff=1)['fallback_reason'],'no_history')
            self.assertEqual(self.query(state,step=2)['source'],'fine')
            self.assertEqual(self.query(state,request='other',group='g:r')['fallback_reason'],'no_history')
            self.assertEqual(self.query(state,request='other')['source'],'fine')
            with self.assertRaises(ValueError):state.commit(self.record(),self.coordinate(step=1))

    def test_coarse_arrays_are_shared_readonly_views(self):
        arrays,coordinates=self.bank(nonempty=True)
        states=[make_state(arrays,coordinates,arm) for arm in ARMS]
        for state in states:
            for name,array in arrays.items():
                self.assertTrue(np.shares_memory(state.coarse[name],array))
                self.assertFalse(state.coarse[name].flags.writeable)
        self.assertFalse(np.shares_memory(states[0].fine['values_a'],states[1].fine['values_a']))


if __name__ == '__main__':
    unittest.main()
