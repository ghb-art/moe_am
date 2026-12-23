"""Small contracts only; real receipt verification belongs to the caller."""
import copy
import unittest

import numpy as np

from coarse1000_resume_v2.mixed_join import prepare_join_mixed, legacy_arrays_from_catalog
from moe_am.coarse1000_layer1_select import valid_rows


def fixture():
    # The legacy prefix contains a repeated token (185); the suffix reuses it
    # with two different FP32 keys. Only u>=1 appears as a candidate.
    items = [dict(id=rid, n_decode=n, category='cat', document_group='group-'+rid,
                  trace_path='/read-only/'+rid, trace_sha256=('a' if rid=='a' else 'b')*64)
             for rid, n in (('a',3), ('b',3), ('c',0))]
    rows = [dict(request_id=item['id'], decode_step=step,
                 **{k:item[k] for k in ('category','document_group','trace_path','trace_sha256')})
            for item in items for step in range(1,item['n_decode'])]
    n=len(rows)
    # Unit keys make the shared valid_rows filter meaningful.
    a=np.zeros((25,n,64),np.float32); m=np.zeros_like(a)
    a[:,:,0]=1; m[:,:,1]=1
    old={'a':a,'m':m}
    dictionary={'token_ids':np.array([7,185],np.int64),'keys_e1':np.zeros((2,64),np.float32)}
    dictionary['keys_e1'][0,2]=1
    dictionary['keys_e1'][1,3]=1
    side={}
    for item in items:
        rid=item['id']; count=item['n_decode']
        ids=np.array(([7,185,185] if count else []),np.int64)
        side[rid]={'decode_steps':np.arange(count,dtype=np.int64),
                   'input_token_ids':ids,'keys_a1':np.zeros((count,64),np.float32),
                   'flags_1':np.full(count,0x55,np.uint8)}
        if count: side[rid]['keys_a1'][:,0]=1
    e=np.zeros((3,64),np.float32); e[:,4]=1
    # Same token, distinguish exact successive keys by one FP32 bit.
    e[2,4]=np.nextafter(np.float32(1),np.float32(2))
    side['b']['keys_e1']=e
    side['c']['keys_e1']=np.empty((0,64),np.float32)
    source={rid:{'decode_steps':s['decode_steps'].copy(),'input_token_ids':s['input_token_ids'].copy()}
            for rid,s in side.items()}
    return old,rows,items,side,source,dictionary


class MixedJoinTests(unittest.TestCase):
    def setUp(self):
        self.old,self.rows,self.items,self.side,self.source,self.dictionary=fixture()
        self.calls=[]
    def join(self):
        return prepare_join_mixed(self.old,self.rows,self.items,
            load_legacy=lambda item:(self.calls.append(('old',item['id'])) or self.side[item['id']]),
            load_resumed=lambda item:(self.calls.append(('new',item['id'])) or self.side[item['id']]),
            load_source_coordinates=lambda item:self.source[item['id']],
            legacy_dictionary=self.dictionary,prefix_count=1,expected_failure_id='b')
    def test_preserves_exact_position_keys_and_all_physical_layers(self):
        result, valid, info=self.join()
        np.testing.assert_array_equal(result['a'][1:],self.old['a'])
        np.testing.assert_array_equal(result['m'][1:],self.old['m'])
        np.testing.assert_array_equal(result['m'][0,:2],np.tile(self.dictionary['keys_e1'][1],(2,1)))
        np.testing.assert_array_equal(result['m'][0,2:].view(np.uint32),self.side['b']['keys_e1'][1:].view(np.uint32))
        self.assertNotEqual(result['m'][0,2,4].view(np.uint32),result['m'][0,3,4].view(np.uint32))
        self.assertTrue(valid.all())
        self.assertEqual(info['target_axis'],list(range(1,27)))
        self.assertEqual((info['legacy_candidates'],info['resumed_candidates']),(2,2))
        self.assertEqual(self.calls,[('old','a'),('new','b'),('new','c')])
    def test_all_legacy_matches_frozen_join_bitwise(self):
        from tests.test_coarse1000_layer1_select_worker import fixture as old_fixture
        from moe_am.coarse1000_layer1_select_worker import prepare_join as old_join
        old,rows,items,side,source,dictionary=old_fixture()
        expected,valid_expected,_=old_join(old,rows,items,
            load_sidecar=lambda item:side[item['id']],
            load_source_coordinates=lambda item:source[item['id']],dictionary=dictionary)
        actual,valid_actual,_=prepare_join_mixed(old,rows,items,
            load_legacy=lambda item:side[item['id']],
            load_resumed=lambda item:self.fail('Unexpected resumed loader'),
            load_source_coordinates=lambda item:source[item['id']],
            legacy_dictionary=dictionary,prefix_count=len(items),expected_failure_id=None)
        for name in ('a','m'):
            np.testing.assert_array_equal(actual[name].view(np.uint32),expected[name].view(np.uint32))
        np.testing.assert_array_equal(valid_actual,valid_expected)

    def test_verified_catalog_rebuilt_with_exact_fp32_bits(self):
        # Distinct NaN payload and negative zero are not canonicalized.
        words = np.arange(64, dtype=np.uint32)
        words[0] = 0x7fc12345
        words[1] = 0x80000000
        catalog={185:(bytes(range(32)), words.tobytes()),
                 7:(bytes([1])*32, np.zeros(64,np.float32).tobytes())}
        rebuilt=legacy_arrays_from_catalog(catalog)
        self.assertEqual(rebuilt['token_ids'].tolist(),[7,185])
        np.testing.assert_array_equal(rebuilt['keys_e1'][1].view(np.uint32),words)
        np.testing.assert_array_equal(rebuilt['embedding_sha256'][1],np.arange(32,dtype=np.uint8))
        with self.assertRaisesRegex(ValueError,'catalog bytes'):
            legacy_arrays_from_catalog({185:(b'x'*32,b'key')})

    def test_suffix_never_falls_back_to_legacy_dictionary(self):
        del self.side['b']['keys_e1']
        with self.assertRaisesRegex(ValueError,'per-position'):
            self.join()
    def test_no_skipping_empty_requests_and_source_coordinates(self):
        self.side['c']['keys_e1']=np.empty((1,64),np.float32)
        with self.assertRaisesRegex(ValueError,'FP32'):
            self.join()
        self.side['c']['keys_e1']=np.empty((0,64),np.float32)
        self.side['b']['input_token_ids'][1]=7
        with self.assertRaisesRegex(ValueError,'coordinates'):
            self.join()
    def test_flags_zero_value_and_nonfinite_key_filter(self):
        self.side['b']['flags_1'][1]=0x65 # zero value is legitimate
        self.side['b']['flags_1'][2]=0x54 # invalid key flag
        result,valid,_=self.join()
        self.assertEqual(valid.tolist(),[True,True,True,False])
        self.side['b']['keys_e1'][1,0]=np.nan
        result,valid,_=self.join()
        self.assertFalse(valid_rows(result,valid)[2])
    def test_legacy_missing_id_and_prefix_binding_are_rejected(self):
        self.dictionary['token_ids']=np.array([7],np.int64)
        self.dictionary['keys_e1']=self.dictionary['keys_e1'][:1]
        with self.assertRaisesRegex(ValueError,'lacks'):
            self.join()
        with self.assertRaisesRegex(ValueError,'failed request'):
            prepare_join_mixed(self.old,self.rows,self.items,load_legacy=lambda i:None,
                load_resumed=lambda i:None,load_source_coordinates=lambda i:None,
                legacy_dictionary=self.dictionary,prefix_count=1,expected_failure_id='wrong')
    def test_provenance_and_invalid_step_rejected(self):
        self.rows[0]['trace_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'manifest'):
            self.join()
        self.rows[0]['trace_sha256']=self.items[0]['trace_sha256']
        self.rows[0]['decode_step']=1.5
        with self.assertRaisesRegex(ValueError,'decode step'):
            self.join()

if __name__ == '__main__':
    unittest.main()
