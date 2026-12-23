import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import paper1600_dataset_verify as subject


def row(cat, index, bin_id=0):
    name=f'{cat}-{index}'
    return {'id':name,'category':cat,'length_bin':bin_id,'document_group':'g-'+name,
            'prompt':'prompt '+name,'text_sha256':'sha-'+name,'input_ids':[index+1]}


def decision(item,status='accept'):
    return {'id':item['id'],'decision':status,'reason':'reviewed input only',
            'reviewer':'reviewer','generated_output_consulted':False,'text_sha256':item['text_sha256']}


class DatasetVerifyTests(unittest.TestCase):
    def setUp(self):
        self.primary=[row(c,i) for c in subject.CATEGORIES for i in range(2)]
        self.reserves=[row(c,2) for c in subject.CATEGORIES]
        self.decisions={r['id']:decision(r) for r in self.primary+self.reserves}

    def test_prior_recall_order_binds_rank_and_all_source_fields(self):
        candidates=[row('chat',i) for i in range(5)]
        ranked=subject.recall_order(candidates)
        recorded=[dict(value,review_order=i) for i,value in enumerate(ranked)]
        self.assertEqual(subject.verify_prior_recall_order(candidates,recorded),recorded)
        failures=[]
        failures.append(recorded[:-1])
        failures.append([recorded[1],recorded[0],*recorded[2:]])
        failures.append([dict(recorded[0],review_order=True),*recorded[1:]])
        failures.append([dict(recorded[0],review_order=1),*recorded[1:]])
        failures.append([dict(recorded[0],prompt='tampered'),*recorded[1:]])
        failures.append([dict(recorded[0],extra='tampered'),*recorded[1:]])
        for bad in failures:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                subject.verify_prior_recall_order(candidates,bad)
        with self.assertRaises(ValueError):
            subject.verify_prior_recall_order([dict(candidates[0],review_order=0)],recorded[:1])

    def test_missing_review_blocks_publication(self):
        self.decisions.pop(self.primary[0]['id'])
        chosen,state=subject.choose(self.primary,self.reserves,[],[],self.decisions,{},required=2)
        self.assertIsNone(chosen);self.assertEqual(state['stage'],'primary_review')
        self.assertIn(self.primary[0]['id'],state['pending_ids'])

    def test_unreviewed_reserve_cannot_be_skipped(self):
        x=self.primary[0];first=self.reserves[0]
        later=row(x['category'],3)
        self.decisions[x['id']]=decision(x,'reject')
        self.decisions.pop(first['id']);self.decisions[later['id']]=decision(later)
        chosen,state=subject.choose(self.primary,self.reserves+[later],[],[],self.decisions,{},required=2)
        self.assertIsNone(chosen);self.assertEqual(state['pending_ids'],[first['id']])

    def test_length_bin_priority_and_class_fallback(self):
        primary=self.primary[0];other=row(primary['category'],3,1)
        self.decisions[primary['id']]=decision(primary,'reject');self.decisions[other['id']]=decision(other)
        chosen,_=subject.choose(self.primary,[other]+self.reserves,[],[],self.decisions,{},required=2)
        ids={r['id'] for r in chosen}
        self.assertIn(self.reserves[0]['id'],ids);self.assertNotIn(other['id'],ids)
        fallback=[r for r in self.reserves if r['id']!=self.reserves[0]['id']]+[other]
        chosen,_=subject.choose(self.primary,fallback,[],[],self.decisions,{},required=2)
        self.assertIn(other['id'],{r['id'] for r in chosen})

    def test_known_task_conflict_with_protected_or_selected(self):
        primary=self.primary[0]; reserve=self.reserves[0]; used=[row('used',90)]
        edges={primary['id']:{used[0]['id']}}
        chosen,state=subject.choose(self.primary,self.reserves,[],used,self.decisions,edges,required=2)
        self.assertIn(reserve['id'],{r['id'] for r in chosen});self.assertNotIn(primary['id'],{r['id'] for r in chosen})
        self.assertIn(primary['id'],state['excluded_ids'])

    def test_review_must_bind_text_and_be_input_only(self):
        item=self.primary[0];lookup={item['id']:item}
        with TemporaryDirectory() as folder:
            path=Path(folder)/'review.jsonl';good=decision(item)
            path.write_text(json.dumps(good)+'\n')
            self.assertEqual(subject._reviews([path],lookup)[item['id']]['decision'],'accept')
            path.write_text(json.dumps(dict(good,generated_output_consulted=True))+'\n')
            with self.assertRaises(ValueError):subject._reviews([path],lookup)
            path.write_text(json.dumps(dict(good,text_sha256='fake'))+'\n')
            with self.assertRaises(ValueError):subject._reviews([path],lookup)

    def test_streams_are_reproducible_grouped_subsets(self):
        chosen=[row(c,i) for c in subject.CATEGORIES for i in range(200)]
        a=subject.make_streams(chosen);b=subject.make_streams(chosen)
        self.assertEqual(a,b)
        self.assertEqual([len(a[x]) for x in ('main','repeat80','ablation16')],[1600,80,16])
        self.assertTrue({r['id'] for r in a['ablation16']} <= {r['id'] for r in a['repeat80']})
        self.assertEqual([r['category'] for r in a['main']], [c for c in subject.CATEGORIES for _ in range(200)])
        self.assertTrue(all(r['semantic_review_status']=='accepted_input_only_review' and r['split']=='paper1600'
                            for r in a['main']))
        self.assertTrue(all('semantic_review_status' not in r for r in chosen))

    def test_incomplete_scan_cannot_publish(self):
        with TemporaryDirectory() as folder, patch.object(subject,'INPUTS',Path(folder)), \
                patch.object(subject,'_verify_original_inputs',return_value=([],[],[])):
            result=subject.publish()
            self.assertFalse(result['ready'])
            self.assertEqual(result['stage'],'extended_recall_scan')
            self.assertFalse((Path(folder)/'frozen_evaluation.json').exists())

    def test_publication_recovers_only_identical_partial_streams(self):
        from . import paper_wildchat_recall
        chosen=[row(c,i) for c in subject.CATEGORIES for i in range(200)]
        streams=subject.make_streams(chosen)
        evidence={'review_files':{},'conflict_files':{},'source_files':{}}
        with TemporaryDirectory() as folder, patch.object(subject,'INPUTS',Path(folder)), \
                patch.object(subject,'evaluate_inputs',return_value=(streams,evidence)), \
                patch.object(paper_wildchat_recall,'budget'):
            partial=Path(folder)/'main.jsonl'
            partial.write_bytes(b'not the approved input')
            with self.assertRaises(ValueError):subject.publish()
            self.assertFalse((Path(folder)/'frozen_evaluation.json').exists())
            partial.write_bytes(subject.rows_body(streams['main']))
            result=subject.publish()
            self.assertTrue(result['ready'])
            self.assertTrue(subject.publish()['already_published'])

    def test_untrusted_caller_cannot_claim_fake_verification(self):
        with self.assertRaises(ValueError):subject.validate_frozen_evaluation({'model_revision':subject.MODEL_REVISION,'passed':True})

    def test_extended_recall_removes_later_bridge_to_protected_source(self):
        from .wildchat_data import GroupPool
        from .coarse_sources import input_ids_sha,normalize_text,text_sha
        def candidate(name,text,turns):
            return {'id':name,'category':'chat','prompt':text,'source':{'turn_identifiers':turns},
                'normalized_text_sha256':text_sha(normalize_text(text)),
                'input_ids_sha256':input_ids_sha([ord(text[0])]),'text_sha256':text_sha(text)}
        old=candidate('protected','protected prompt',['protected-turn'])
        a=candidate('old-recall','earlier recall',['a-turn'])
        bridge=candidate('bridge','bridge prompt',['a-turn','protected-turn'])
        b=candidate('new-recall','fresh addition',['b-turn'])
        base=GroupPool([old])
        prior={'old_count':1,'raw':[a],'review_order':[a],
               'state':{'parents':[0,1],'turn_aliases':{'protected-turn':0,'a-turn':1}}}
        extended={'old_count':1,'raw':[a,bridge,b],'candidates':[b],
                  'state':{'parents':[0,0,0,3],
                           'turn_aliases':{'protected-turn':0,'a-turn':0,'b-turn':3}}}
        first,extra,counts=subject.merge_recall_components(base,prior,extended)
        self.assertEqual(first,[])
        self.assertEqual([r['id'] for r in extra],['new-recall'])
        self.assertEqual(counts['prior_components_after'],0)

    def test_extended_duplicate_cannot_appear_in_new_pool(self):
        from .wildchat_data import GroupPool
        from .coarse_sources import input_ids_sha,normalize_text,text_sha
        def candidate(name,text,turn):
            return {'id':name,'category':'chat','prompt':text,'source':{'turn_identifiers':[turn]},
                'normalized_text_sha256':text_sha(normalize_text(text)),
                'input_ids_sha256':input_ids_sha([ord(text[0])]),'text_sha256':text_sha(text)}
        old=candidate('protected','protected','p');a=candidate('old-recall','earlier','a')
        b=candidate('new-recall','fresh','b');base=GroupPool([old])
        prior={'old_count':1,'raw':[a],'review_order':[a],
               'state':{'parents':[0,1],'turn_aliases':{'p':0,'a':1}}}
        extended={'old_count':1,'raw':[a,b],'candidates':[a,b],
                  'state':{'parents':[0,1,2],'turn_aliases':{'p':0,'a':1,'b':2}}}
        first,extra,_=subject.merge_recall_components(base,prior,extended)
        self.assertEqual([r['id'] for r in first],['old-recall'])
        self.assertEqual([r['id'] for r in extra],['new-recall'])


if __name__=='__main__':unittest.main()
