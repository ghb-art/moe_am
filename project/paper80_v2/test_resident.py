import queue
import sys
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as S
from unittest.mock import Mock, patch

from . import resident


class Keys:
    shape = (2, 2)

    def __init__(self):
        self.rows = [[0.6, 0.8], [0.0, 1.0]]

    def __getitem__(self, i):
        return self.rows[i]

    def numpy(self):
        return self


def request(*, valid=(True, True), zero=(False, False), fallback=None):
    features = S(keys=Keys(), valid=valid, zero=zero)
    selected = dict(fallback_reason=fallback, coordinate=None if fallback else {'request_id':'h','decode_step':2},
                    source='fine', publish_seq=19, score=0.75)
    def match(li, qa, qm, *, request_id, group, step, cutoff):
        assert (li, request_id, group, step, cutoff) == (0, 'r', 'g', 0, 20)
        assert qa == features.keys[0] and qm == features.keys[1]
        state.touches += 1
        return selected
    state = S(sequence=20, experts=2, touches=0, match=match)
    native = S(match=Mock(return_value=features))
    return S(current={('e',0):'input',('a',0):'attention'}, predicted=set(), step=0,
             predictor=S(native=native), guard=Mock(), state=state, id='r', group='g',
             ka=[None], km=[None], valid=[None], zero=[None])


class ResidentTests(unittest.TestCase):
    def test_fine_winner_keys_and_touch_without_route_or_values(self):
        req = request()
        row = resident.resident_match(req)
        req.predictor.native.match.assert_called_once_with(1, 'attention','input',0)
        self.assertEqual(req.state.touches, 1)
        self.assertEqual((req.ka[0], req.km[0]), ([.6,.8],[0.,1.]))
        self.assertEqual((req.valid[0],req.zero[0]), ((True,True),(False,False)))
        self.assertEqual((row['candidate_source'],row['candidate_publish_seq'],row['score']), ('fine',19,.75))
        self.assertNotIn('ids',row)
        with self.assertRaises(ValueError):
            resident.resident_match(req)
        self.assertEqual(req.state.touches, 1)

    def test_invalid_key_and_unavailable_history(self):
        for req, reason in [(request(valid=(False,True), zero=(True,False)), 'zero_query'),
                            (request(valid=(True,False)), 'nonfinite_query'),
                            (request(fallback='no_history'), 'no_history')]:
            row = resident.resident_match(req)
            self.assertEqual(row['fallback_reason'],reason)
            self.assertIsNone(row['candidate'])
            self.assertIsNone(row['score'])
            self.assertEqual(req.predicted,{1})
            self.assertEqual(req.state.touches,1)
        missing = request()
        del missing.current['e',0]
        with self.assertRaises(ValueError):
            resident.resident_match(missing)

    def test_cpu_worker_emits_25_forecasts_and_one_real_lookup(self):
        req = request()
        req.current.clear()
        ready = lambda layer,z: dict(ids=[0,1,2,3,4,5], candidate={'request_id':'h','decode_step':2})
        predictor = S(inner=req, begin_token=Mock(), finish_token=Mock(), first=Mock(side_effect=ready),
                      reveal=lambda b,l,v:req.current.__setitem__((b,l),v))
        actor = S(predictor=predictor, q=queue.Queue(), prepare=Mock(), error=None, lock=threading.Lock(),
                  results=[], maintenance=[], _active_step=None, _next_target=None, _seen=set(),
                  retained_bytes=0,pending_count=28, pending_bytes=28*512, max_observed_bytes=0)
        for kind,layer in [('begin',None),('first1',1)]+[('predict',i) for i in range(2,27)]+[('finish',None)]:
            actor.q.put(S(kind=kind, layer=layer,step=0,enqueue_ns=0,m='input',a='attention',z=None,
                          snapshot_bytes=0,branch_bytes=0))
        actor.q.put(None)
        with patch.dict(sys.modules, torch=S(inference_mode=nullcontext)):
            resident._packet_loop()(actor)
        self.assertIsNone(actor.error)
        self.assertEqual(len(actor.resident_matches),1)
        self.assertEqual([r['layer'] for r in actor.results],list(range(2,27)))
        self.assertEqual([call.args[0] for call in predictor.first.call_args_list],list(range(2,27)))
        self.assertEqual(req.state.touches,1)

    def test_d2h_wait_release_only_two_borrowed_vectors(self):
        log=[]
        class Vec:
            device=S(type='cuda')
            dtype='bf16'
            def numel(self):return 2048
            def is_contiguous(self):return True
            def is_neg(self):return False
            def is_conj(self):return False
            def storage_offset(self):return 0
            def untyped_storage(self):return S(nbytes=lambda:4096)
            def reshape(self,*args):return self
        class Storage:
            def __getitem__(self,index):
                return S(copy_=lambda src,non_blocking:log.append(('copy',index,src,non_blocking)))
        e,a=Vec(),Vec()
        stream=S(wait_event=lambda event:log.append('wait'))
        pool=S(generation=8,stream=stream,torch=S(bfloat16='bf16',cuda=S(stream=lambda s:nullcontext())))
        event=S(record=lambda s:log.append('record'),synchronize=lambda:log.append('sync'))
        p=S(step=0, generation=8, ready=object(), m=e,a=a,z=None)
        base=S(active=True,packets=[p],pool=pool,storage=Storage(),copied=[event],wait_ns=0,submit_ns=0)
        instance=resident.TwoInputs.__new__(resident.TwoInputs)
        instance._base=base
        instance.arena=S(release_sources=lambda sources:log.append(('release',sources)))
        instance.prepare(p)
        self.assertEqual(log,['wait',('copy',(0,0),e,True),('copy',(0,1),a,True),
                              'record','sync',('release',(e,a))])
        self.assertIsNone(p.z)

    def test_validation_detects_missing_or_changed_output_without_scoring_resident(self):
        keys=('candidate','fallback_reason','candidate_source','candidate_publish_seq','legal_publish_cutoff','score')
        base = {k: None for k in keys}
        rows=[dict(base,step=0,layer=l,ids=list(range(6))) for l in range(2,27)]
        ref={(0,l):dict(base,predicted_experts=list(range(6))) for l in range(1,27)}
        resident.verify_resident([dict(base,step=0,layer=1)],ref,1)
        self.assertEqual(resident.verify_operational(rows,ref,1),25)
        rows[0]['ids']=[6,5,4,3,2,1]
        with self.assertRaises(ValueError):
            resident.verify_operational(rows,ref,1)
        with self.assertRaises(ValueError):
            resident.verify_operational(rows[1:],ref,1)
        with self.assertRaises(ValueError):
            resident.verify_resident([],ref,1)
        with self.assertRaises(ValueError):
            resident.verify_resident([dict(base,step=0,layer=1,score=.5)],ref,1)
        self.assertEqual(resident.verify_operational([],{},0),0)

    def test_scope_compiles_and_restores(self):
        from moe_am import paper1600_local, paper1600_live
        before=paper1600_local.DirectFirstInputs, paper1600_live.prepare_local_runner
        with resident.installed():
            self.assertIs(paper1600_local.DirectFirstInputs,resident.TwoInputs)
            self.assertTrue(callable(paper1600_local._adapt_first_layer_scope()))
            self.assertTrue(callable(paper1600_live.prepare_local_runner()))
        self.assertEqual(before,(paper1600_local.DirectFirstInputs,paper1600_live.prepare_local_runner))


if __name__=='__main__':
    unittest.main()
