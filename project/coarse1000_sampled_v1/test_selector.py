import copy
import unittest

import numpy as np

from .sampling import CATEGORIES, sample_rows
from .selector import SampledGreedy


def fixture(layers=3, identical=False):
    rows=[]
    for cat in CATEGORIES:
        for request in range(2):
            for step in range(4):
                rows.append({'request_id':f'{cat}-{request}', 'decode_step':step,
                             'category':cat,'document_group':f'{cat}-{request}'})
    rows.sort(key=lambda x:(x['request_id'],x['decode_step']))
    rng=np.random.default_rng(17); n=len(rows)
    keys={}
    for branch in ('a','m'):
        x=rng.normal(size=(layers,n,6)).astype(np.float32)
        if identical: x[:]=np.float32(.25)
        keys[branch]=x
    sample=sample_rows(rows,np.ones(n,bool), layers=layers, minimum_per_class=1,
                       candidate_per_request=3,query_per_request=2)
    return rows,keys,sample


class SampledTests(unittest.TestCase):
    def test_sampling_determinism_exclusion_and_weights(self):
        rows,keys,sample=fixture()
        again=sample_rows(rows,np.ones(len(rows),bool),layers=3,minimum_per_class=1,
                          candidate_per_request=3,query_per_request=2)
        self.assertEqual(sample,again)
        self.assertTrue(all(rows[i]['decode_step']>=1 for i in sample['candidate_indices']))
        self.assertTrue(all(rows[i]['decode_step']>=1 for i in sample['query_indices']))
        self.assertAlmostEqual(sum(sample['query_weights'])*3,1.0)
        self.assertEqual(len(sample['candidate_indices']),48)
        self.assertEqual(len(sample['query_indices']),32)
        broken=copy.deepcopy(rows); broken.append(copy.deepcopy(rows[0]))
        with self.assertRaises(ValueError): sample_rows(broken,[True]*len(broken),minimum_per_class=1)

    def test_gains_match_independent_scalar_reference(self):
        rows,keys,sample=fixture(); engine=SampledGreedy(keys,rows,sample,device='cpu',
                                                         query_block=7,candidate_block=5,batch_size=7)
        chosen=[0,5,12]; values=engine.gains(chosen)
        for p,c in enumerate(chosen):
            ci=sample['candidate_indices'][c]; result=0.0
            for qi,src in enumerate(sample['query_indices']):
                if (rows[src]['request_id']==rows[ci]['request_id'] or
                        rows[src]['document_group']==rows[ci]['document_group']):continue
                for layer in range(3):
                    a=float(np.dot(keys['a'][layer,src],keys['a'][layer,ci]))
                    m=float(np.dot(keys['m'][layer,src],keys['m'][layer,ci]))
                    result+=max(0.,(.5*(a+m)+1)*.5)*sample['query_weights'][qi]
            self.assertAlmostEqual(float(values[p]),result,places=6)

    def test_interrupted_checkpoint_and_category_quota(self):
        rows,keys,sample=fixture()
        def make(): return SampledGreedy(keys,rows,sample,device='cpu',query_block=11,
                                         candidate_block=5,batch_size=7)
        expected=make().run(capacity=24,quota=1)
        saved=[]
        class Interrupted(Exception):pass
        def checkpoint(state):
            if len(state['steps'])==16:
                saved.append(state);raise Interrupted()
        with self.assertRaises(Interrupted): make().run(capacity=24,quota=1,checkpoint=checkpoint)
        actual=make().run(capacity=24,quota=1,resume=saved[0])
        self.assertEqual(actual['steps'],expected['steps'])
        self.assertEqual(actual['candidate_evaluations'],expected['candidate_evaluations'])
        self.assertEqual(len(set(actual['selected_indices'])),len(actual['selected_indices']))
        self.assertTrue(all(actual['selected_by_category'][cat]>=1 for cat in CATEGORIES))

    def test_zero_gain_does_not_skip_class_quota(self):
        rows,keys,sample=fixture(identical=True)
        result=SampledGreedy(keys,rows,sample,device='cpu',query_block=13,
                             candidate_block=5,batch_size=7).run(capacity=24,quota=1)
        self.assertTrue(all(result['selected_by_category'][cat]>=1 for cat in CATEGORIES))
        self.assertGreater(result['zero_discarded'],0)
        self.assertLess(result['selected_count'],24)

    def test_hundredth_result_is_checkpointed_and_processing_continues(self):
        rows=[{'request_id':f'{cat}-{r:02d}','decode_step':1,'category':cat,
               'document_group':f'{cat}-{r:02d}'} for cat in CATEGORIES for r in range(13)]
        rows.sort(key=lambda x:(x['request_id'],x['decode_step']))
        n=len(rows);keys={branch:np.ones((1,n,3),np.float32) for branch in ('a','m')}
        sample=sample_rows(rows,[True]*n,layers=1,minimum_per_class=1)
        engine=SampledGreedy(keys,rows,sample,device='cpu',batch_size=7)
        # Keep this contract test focused on event ordering, not GPU kernels.
        engine.gains=lambda candidates:np.ones(len(candidates),np.float64)
        engine.apply=lambda candidate:None
        checkpoints=[];progress=[]
        result=engine.run(capacity=104,quota=1,progress=progress.append,
                          checkpoint=lambda state:checkpoints.append(len(state['steps'])))
        self.assertEqual(result['selected_count'],104)
        self.assertIn(100,checkpoints)
        self.assertEqual(progress[99]['selected_count'],100)
        self.assertEqual(progress[-1]['selected_count'],104)


if __name__=='__main__':unittest.main()
