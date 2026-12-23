import importlib.util
import sys
import unittest
from unittest.mock import patch
import numpy as np

from coarse1000_select_v2 import core as worker


def fixture():
    failure='wildchat:sample-0002'
    items=[]
    for i in range(800):
        rid=f'r{i:03d}' if i!=711 else failure
        count=2 if i in (0,711) else 0
        items.append({'id':rid,'n_decode':count,'category':'chat',
                      'document_group':'group-'+rid,'trace_path':'/trace/'+rid,'trace_sha256':'a'*64})
    rows=[dict(request_id=i['id'],decode_step=1,
               **{k:i[k] for k in ('category','document_group','trace_path','trace_sha256')})
          for i in items if i['n_decode']]
    rows.sort(key=lambda r:(r['request_id'],r['decode_step']))
    n=len(rows);a=np.zeros((25,n,64),np.float32);m=np.zeros_like(a)
    a[:,:,0]=1;m[:,:,1]=1
    sides={}
    for item in items:
        count=item['n_decode'];rid=item['id']
        ids=np.array([185]*count,np.int64)
        aa=np.zeros((count,64),np.float32)
        if count:aa[:,0]=1
        side={'decode_steps':np.arange(count,dtype=np.int64),'input_token_ids':ids,
              'keys_a1':aa,'flags_1':np.full(count,0x55,np.uint8)}
        if item is items[711]:
            ee=np.zeros((count,64),np.float32);ee[:,4]=1;side['keys_e1']=ee
        elif item['id']!=items[0]['id']:
            side['keys_e1']=np.empty((0,64),np.float32)
        sides[rid]=side
    reports=[{'request_id':i['id'],'category':i['category'],'recorded_decode':i['n_decode'],
              'eligible_candidates':int(i['n_decode']>0)} for i in items]
    d=np.zeros(64,np.float32);d[3]=1
    catalog={185:(b'x'*32,d.tobytes())}
    evidence=worker.make_binding(**{name:format(j,'064x') for j,name in enumerate((
        'legacy_identity','legacy_config_sha256','resume_identity','resume_owner_sha256',
        'build_manifest_sha256','validation_manifest_sha256','frozen_select_sha256',
        'mixed_join_sha256','adapter_sha256','smoke_marker_sha256','model_receipt_sha256'))})
    return items,rows,{'a':a,'m':m},sides,reports,catalog,evidence


class SelectAdapterTests(unittest.TestCase):
    def test_mixed_rows_pass_exact_values_to_original_selector(self):
        items,rows,keys,sides,reports,catalog,evidence=fixture();calls=[]
        def loader(item):return sides[item['id']]
        def original_selector(keys26, actual_rows, valid, **kw):
            self.assertEqual(actual_rows,rows)
            self.assertEqual(kw['binding'],evidence['identity'])
            self.assertEqual((kw['capacity'],kw['quota']),(1000,25))
            self.assertEqual(keys26['m'][0,0,3],1)
            self.assertEqual(keys26['m'][0,1,4],1)
            self.assertTrue(valid.all())
            return {'passed':True,'selected_count':1}, {'overall':'fixture'}
        with patch.object(worker,'run_selection',side_effect=original_selector):
            result,coverage=worker.build_and_select(keys25=keys,rows=rows,source_items=items,
                source_counts={'by_request':reports,'total':2},legacy_catalog=catalog,
                load_legacy=loader,load_resumed=loader,load_source_coordinates=loader,
                verified_evidence=evidence,guard=lambda:calls.append('guard'),budget=lambda n:calls.append(('budget',n)))
        self.assertEqual(result['population']['source_requests'],800)
        self.assertEqual(result['population']['final_eligible_requests'],2)
        self.assertEqual(result['join_audit']['legacy_candidates'],1)
        self.assertEqual(result['join_audit']['resumed_candidates'],1)
        self.assertFalse(result['legacy_supplement_marker_created'])
        self.assertEqual(coverage['overall'],'fixture')
        self.assertIn(('budget',2<<20),calls)
    def test_changed_binding_and_capacity_rejected_before_selection(self):
        items,rows,keys,sides,reports,catalog,evidence=fixture()
        kw=dict(keys25=keys,rows=rows,source_items=items,source_counts={'by_request':reports},
                legacy_catalog=catalog,load_legacy=lambda i:sides[i['id']],load_resumed=lambda i:sides[i['id']],
                load_source_coordinates=lambda i:sides[i['id']],verified_evidence=evidence,
                guard=lambda:None,budget=lambda _:None)
        evidence['capacity']=2
        with self.assertRaisesRegex(ValueError,'binding'):
            worker.build_and_select(**kw)
    def test_missing_resumed_key_is_error_not_dictionary_fallback(self):
        items,rows,keys,sides,reports,catalog,evidence=fixture()
        del sides[items[711]['id']]['keys_e1']
        with self.assertRaisesRegex(ValueError,'per-position'):
            worker.build_and_select(keys25=keys,rows=rows,source_items=items,
                source_counts={'by_request':reports},legacy_catalog=catalog,
                load_legacy=lambda i:sides[i['id']],load_resumed=lambda i:sides[i['id']],
                load_source_coordinates=lambda i:sides[i['id']],verified_evidence=evidence,
                guard=lambda:None,budget=lambda _:None)

if __name__=='__main__':unittest.main()
