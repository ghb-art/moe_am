import unittest
from types import SimpleNamespace
import numpy as np
import torch
from . import oracle_proxy as proxy,scalar_oracle as scalar


class OracleTests(unittest.TestCase):
    def _state(self):
        g=torch.ones(2,dtype=torch.bfloat16)
        w=torch.tensor([[float(i),float(i*i)/64] for i in range(64)],dtype=torch.float32)
        gate=SimpleNamespace(layers={1:(g,w)})
        audit=proxy.Audit(gate,steps=(0,),targets=(1,))
        qa=torch.tensor([1.,0.],dtype=torch.bfloat16);qm=torch.tensor([0.,1.],dtype=torch.bfloat16)
        gamma,weight=audit.parameters(1)
        ka=scalar.project_key(proxy._words(qa),gamma,weight)['key']
        km=scalar.project_key(proxy._words(qm),gamma,weight)['key']
        # The second coarse record is the same group as the current request;
        # the fine record is the same token and is not yet causally legal.
        coords=({'request_id':'a','document_group':'other','decode_step':1},
                {'request_id':'b','document_group':'group','decode_step':1})
        a=np.zeros((2,2,2),np.uint16);m=np.zeros_like(a)
        ka_area=np.asarray([[ka,ka]],np.float32);km_area=np.asarray([[km,km]],np.float32)
        fine={'keys_a':np.asarray([[ka]],np.float32),'keys_m':np.asarray([[km]],np.float32),
              'values_a':np.zeros((1,2,2),np.uint16),'values_m':np.zeros((1,2,2),np.uint16),
              'flags':np.asarray([[0x55]],np.uint8)}
        coarse={'keys_a':ka_area,'keys_m':km_area,'values_a':a,'values_m':m,
                'flags':np.asarray([[0x55,0x55]],np.uint8)}
        state=SimpleNamespace(target_layers=(1,),value_layers=(0,1),coarse=coarse,fine=fine,
            coarse_coordinates=coords,coordinates=[{'request_id':'here','document_group':'group','decode_step':0}],
            _active=np.asarray([True]),_published=np.asarray([1]),sequence=1)
        z=torch.tensor([1.,1.],dtype=torch.bfloat16)
        routed=scalar.route(proxy._words(z),gamma,weight)
        class Inner:
            def predict(self,*args,**kwargs):
                return {'candidate':dict(coords[0]),'source':'coarse','fallback_reason':None,
                        'state':z,'ids':routed['ids'],'query_keys':torch.tensor([ka,km]),
                        'query_valid':(True,True),'query_zero':(False,False)}
        return audit,state,Inner(),z,qa,qm

    def test_legal_snapshot_excludes_same_group_and_unfinished_token(self):
        audit,state,inner,z,qa,qm=self._state()
        got=proxy._legal_candidates(state,1,'here','group',0,1)
        self.assertEqual([(c['source'],c['request_id']) for c in got],[('coarse','a')])
        value=audit.proxy('baseline_coarse_only',inner,state).predict(1,z,qa,qm,
                    request_id='here',group='group',step=0,cutoff=1)
        self.assertEqual(value['candidate']['request_id'],'a')
        summary=audit.summary();self.assertTrue(summary['passed']);self.assertEqual(summary['checked_events'],1)
        self.assertEqual(summary['events'][0]['legal_snapshot_count'],1)

    def test_disagreement_is_not_tolerated(self):
        audit,state,inner,z,qa,qm=self._state()
        original=inner.predict
        def wrong(*args,**kwargs):
            result=original(*args,**kwargs);result['ids']=[0,1,2,3,4,5];return result
        inner.predict=wrong
        audit.proxy('candidate_fifo64',inner,state).predict(1,z,qa,qm,
                    request_id='here',group='group',step=0,cutoff=1)
        self.assertFalse(audit.summary()['passed']);self.assertFalse(audit.events[0]['checks']['top6_set'])

    def test_unselected_step_delegates_without_reference(self):
        audit,state,inner,z,qa,qm=self._state()
        audit.proxy('baseline_fifo64',inner,state).predict(1,z,qa,qm,
                    request_id='here',group='group',step=2,cutoff=1)
        self.assertEqual(audit.events,[])


if __name__=='__main__':unittest.main()
