import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import paper_wildchat_data as subject


def row(i, category='knowledge'):
    ident = f'{category}-{i}'
    return {'id': ident, 'category':category, 'domain':category,
        'document_group':'g-'+ident, 'text_sha256':'t-'+ident,
        'normalized_text_sha256':'n-'+ident, 'input_ids_sha256':'i-'+ident,
        'source':{'turn_identifiers':['turn-'+ident]}, 'topic':'t', 'length_bin':0,
        'prompt':'test '+ident, 'input_ids':[1,2]}


class SamplingTests(unittest.TestCase):
    def test_shortage_fails_without_duplication(self):
        pool=[row(i,c) for c in subject.CATEGORIES for i in range(3 if c!='chat' else 1)]
        selected,reserves,audit=subject.sample(pool,[],per_category=2)
        self.assertEqual(selected,[])
        self.assertEqual(reserves,[])
        self.assertEqual(audit['shortages']['chat'],{'required':2,'available':1})

    def test_deterministic_and_distinct_groups(self):
        pool=[row(i,c) for c in subject.CATEGORIES for i in range(5)]
        a, ar, _=subject.sample(pool,[],per_category=3)
        b, br, _=subject.sample(pool,[],per_category=3)
        self.assertEqual([r['id'] for r in a],[r['id'] for r in b])
        self.assertEqual([r['id'] for r in ar],[r['id'] for r in br])
        self.assertEqual(len({r['document_group'] for r in a}),24)
        self.assertFalse({r['id'] for r in a}&{r['id'] for r in ar})

    def test_no_implicit_review_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            primary=[row(i,c) for c in subject.CATEGORIES for i in range(2)]
            reserves=[row(2,c) for c in subject.CATEGORIES]
            prep={'selection':{'passed':True},'source':{'source_sha256':{}}}
            for k,rows in [('primary',primary),('reserves',reserves),('review',[])]:
                prep[k]=subject._write_jsonl(out/(k+'.jsonl'), rows)
            (out/'preparation.json').write_text(json.dumps(prep))
            with patch.object(subject, 'PER_CATEGORY',2):
                response=subject.finalize([],out)
            self.assertFalse(response['finalized'])
            self.assertEqual(response['pending_count'],16)
            self.assertFalse((out/'evaluation.jsonl').exists())

    def test_review_reject_requires_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.jsonl'
            path.write_text('{"id":"x","decision":"reject","reason":""}\n')
            with self.assertRaises(ValueError):subject._decisions(path)

    def test_review_shortage_uses_only_explicit_evidence(self):
        primary=[row(i,'chat') for i in range(2)]
        reserves=[row(2,'chat')]
        x=primary[0]
        rejected={'id':x['id'],'category':'chat','population':'primary','prompt':x['prompt'],
            'input_sha256':x['input_ids_sha256'],'text_sha256':x['text_sha256'],
            'decision':'reject','reason':'not self-contained'}
        result=subject.review_bounds(primary,reserves,[rejected],required=2)['chat']
        self.assertEqual(result['optimistic_upper_bound'],2)
        self.assertEqual(result['shortage_if_decisions_hold'],0)
        self.assertEqual(result['primary_decisions']['unreviewed'],1)
        y=reserves[0]
        rejected_reserve=dict(rejected,id=y['id'],population='reserve',prompt=y['prompt'],
            input_sha256=y['input_ids_sha256'],text_sha256=y['text_sha256'])
        result=subject.review_bounds(primary,reserves,[rejected,rejected_reserve],required=2)['chat']
        self.assertEqual(result['optimistic_upper_bound'],1)
        self.assertEqual(result['shortage_if_decisions_hold'],1)
        with self.assertRaises(ValueError):subject.review_bounds(primary,reserves,[rejected,rejected])


if __name__=='__main__':unittest.main()
