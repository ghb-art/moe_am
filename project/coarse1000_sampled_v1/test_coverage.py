import unittest
import numpy as np
from .coverage import coverage
from .sampling import CATEGORIES


def source(equal=False):
    rows=[{'request_id':f'{cat}-{r}', 'decode_step':d, 'category':cat,
           'document_group':f'{cat}-{r}'}
          for cat in CATEGORIES for r in range(3) for d in (1,2)]
    rows.sort(key=lambda x:(x['request_id'],x['decode_step']))
    rng=np.random.default_rng(18); keys={}
    for b in ('a','m'):
        x=rng.normal(size=(3,len(rows),7)).astype(np.float32)
        if equal: x[:]=1
        x/=np.linalg.norm(x,axis=-1,keepdims=True)
        keys[b]=x
    return rows,keys


class CoverageTests(unittest.TestCase):
    def test_matches_scalar_reference_and_same_category_group_exclusion(self):
        rows,keys=source(); selected=[i for i,r in enumerate(rows) if r['decode_step']==1]
        actual=coverage(keys,rows,np.ones(len(rows),bool),selected,device='cpu',query_block=7,candidate_block=5)
        joint=[];per_layer=[[] for _ in range(3)]
        for i,q in enumerate(rows):
            legal=[j for j in selected if rows[j]['category']==q['category']
                   and rows[j]['request_id']!=q['request_id'] and rows[j]['document_group']!=q['document_group']]
            scores=[]
            for j in legal:
                values=[]
                for l in range(3):
                    scores2=[]
                    for b in ('a','m'):
                        a=keys[b][l,i].astype(np.float64); c=keys[b][l,j].astype(np.float64)
                        scores2.append(float(a@c/(np.linalg.norm(a)*np.linalg.norm(c))))
                    values.append(sum(scores2)/2)
                scores.append(values)
            joint.append(max(sum(x)/3 for x in scores))
            for l in range(3):per_layer[l].append(max(x[l] for x in scores))
        self.assertAlmostEqual(actual['overall']['mean'],float(np.mean(joint)),places=6)
        for l in range(3):self.assertAlmostEqual(actual['by_layer'][l]['mean'],float(np.mean(per_layer[l])),places=6)
        self.assertEqual(actual['overall']['missing'],0)
        self.assertEqual(sum(x['assigned_queries'] for x in actual['representative_usage']),len(rows))

    def test_tie_uses_first_eligible_and_missing_is_not_zero(self):
        rows,keys=source(equal=True)
        selected=[i for i,r in enumerate(rows) if r['decode_step']==1 and r['request_id'].endswith('-0')]
        result=coverage(keys,rows,np.ones(len(rows),bool),selected,device='cpu',query_block=5,candidate_block=3)
        self.assertEqual(result['overall']['valid'],len(rows)*2//3)
        self.assertEqual(result['overall']['missing'],len(rows)//3)
        self.assertAlmostEqual(result['overall']['mean'],1.,places=6)
        self.assertTrue(all(x['similarity'] is None for x in result['low_coverage']))
        # Two equivalent representatives are resolved by original coordinate order.
        selected=[i for i,r in enumerate(rows) if r['decode_step']==1 and not r['request_id'].endswith('-2')]
        result=coverage(keys,rows,np.ones(len(rows),bool),selected,device='cpu',query_block=5,candidate_block=3)
        usage={x['source_row']:x['assigned_queries'] for x in result['representative_usage']}
        for cat in CATEGORIES:
            first=next(i for i in selected if rows[i]['category']==cat)
            self.assertEqual(usage[first],4)

if __name__=='__main__':unittest.main()
