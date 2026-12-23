import unittest
from unittest.mock import patch
from coarse1000_validation_v2 import evaluator

class ReplayProtocolTests(unittest.TestCase):
    def test_smoke_seals_before_ack_and_scores_all_arms(self):
        import torch
        from moe_am import coarse1000_layer1_eval as core
        from moe_am import coarse1000_layer1_eval_worker as worker
        trace=[]
        rows=[{'id':'a','category':'math','n_decode':1,'trace_sha256':'1'},
              {'id':'b','category':'code','n_decode':1,'trace_sha256':'2'}]
        def recv(row,t,g):
            return 'a0',{'a0_sha256':'ok'},lambda:trace.append(('ack',row['id']))
        def seal(i,row,compact):
            self.assertEqual(len(compact['arms']),4);trace.append(('seal',row['id']))
        def replay(*args,**kwargs):return {'events':[None]*26,'decode_steps':1,'empty':False}
        banks={k:('a','coords',{}) for k in ('baseline','candidate')}
        with patch.object(torch,'__version__','2.11.0+cu130'), patch.object(torch,'get_num_threads',return_value=1), \
             patch.object(torch.cuda,'is_initialized',return_value=False), patch.object(worker,'order_validation',return_value=rows), \
             patch.object(worker,'read_validation_trace',side_effect=lambda row,guard:('trace',None)), \
             patch.object(worker,'validation_supplement',return_value='s'), patch.object(core,'make_state',return_value='state'), \
             patch.object(core,'Predictor26',return_value='predictor'), patch.object(core,'replay_request',side_effect=replay), \
             patch.object(core,'summarize_request',return_value=([],[])):
            result=evaluator.evaluate(bank_data=banks,validation={'traces':rows},embedding=None,gate=None,module=None,
                 provider=None,receive=recv,seal=seal,guard=lambda:None,mode='smoke',smoke_ids=['a','b'])
        self.assertEqual(trace,[('seal','a'),('ack','a'),('seal','b'),('ack','b')]);self.assertEqual(result['n_requests'],2)
        self.assertEqual(result['paired'],{})

if __name__=='__main__':unittest.main()
