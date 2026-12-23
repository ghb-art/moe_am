import unittest
import numpy as np
from coarse1000_validation_v2.bank import gather

class BankTests(unittest.TestCase):
    def fixture(self):
        items=[dict(id='a',n_decode=2,category='math',document_group='ga',trace_path='/a',trace_sha256='a'),
               dict(id='b',n_decode=2,category='code',document_group='gb',trace_path='/b',trace_sha256='b')]
        coords=[dict(request_id=x['id'],decode_step=1,category=x['category'],document_group=x['document_group'],
                     trace_path=x['trace_path'],trace_sha256=x['trace_sha256']) for x in items]
        def side(row):
            return dict(decode_steps=np.arange(2,dtype=np.int64),input_token_ids=np.array([7,7],np.int64),
                keys_a1=np.full((2,64),0.5,np.float32),keys_e1=np.full((2,64),0.9,np.float32),
                flags_1=np.full(2,0x55,np.uint8))
        def values(row):
            return dict(decode_steps=np.array([1],np.int64),input_token_ids=np.array([7],np.int64),
                        dense_m0=np.full((1,2048),11,np.uint16))
        catalog={7:(b'0'*32,np.full(64,0.3,np.float32).tobytes())}
        return items,coords,side,values,catalog
    def test_old_by_id_new_by_position_and_axis(self):
        i,c,s,v,d=self.fixture();r=gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
            load_values=v,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        self.assertTrue(np.array_equal(r['keys_e1'][0],np.full(64,0.3,np.float32)))
        self.assertTrue(np.array_equal(r['keys_e1'][1],np.full(64,0.9,np.float32)))
        self.assertEqual(r['dense_m0'][0,0],11);self.assertEqual(r['target_key_axis'],tuple(range(1,27)))
    def test_assembled_physical_layer_alignment(self):
        from moe_am.coarse1000_layer1_eval import assemble_bank
        i,c,s,v,d=self.fixture();side=gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
            load_values=v,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        legacy={'keys_a':np.full((25,2,64),0.2,np.float32),'keys_m':np.full((25,2,64),0.4,np.float32),
                'values_a':np.full((2,26,2048),22,np.uint16),
                'values_m':np.full((2,26,2048),33,np.uint16),'flags':np.full((25,2),0x55,np.uint8)}
        result,_=assemble_bank(legacy,side,c)
        self.assertEqual(int(result['values_m'][0,0,0]),11)
        self.assertEqual(int(result['values_m'][0,1,0]),33)
        self.assertEqual(int(result['values_a'][0,0,0]),0)
        self.assertEqual(int(result['values_a'][0,1,0]),22)
        self.assertTrue(np.array_equal(result['keys_m'][0,1],np.full(64,0.9,np.float32)))
        self.assertTrue(np.array_equal(result['keys_m'][1],legacy['keys_m'][0]))
    def test_missing_value_and_wrong_tokens_rejected(self):
        i,c,s,v,d=self.fixture()
        with self.assertRaises(ValueError):gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
            load_values=lambda row:dict(decode_steps=np.array([],np.int64),input_token_ids=np.array([],np.int64),dense_m0=np.empty((0,2048),np.uint16)),
            load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        with self.assertRaises(ValueError):gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
            load_values=v,load_source_ids=lambda r:np.array([7,8],np.int64),prefix_count=1)
    def test_zero_value_is_valid_but_nonfinite_value_or_key_is_not(self):
        i,c,s,v,d=self.fixture()
        def zero(row):
            z=v(row);z['dense_m0'][:]=0;return z
        result=gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
                      load_values=zero,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        self.assertEqual(int(result['dense_m0'][0,0]),0)
        def nan(row):
            z=v(row);z['dense_m0'][0,0]=0x7f80;return z
        with self.assertRaises(ValueError):gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=s,
                      load_values=nan,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        def badkey(row):
            z=s(row);z['keys_e1'][1]=0;return z
        with self.assertRaises(ValueError):gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=badkey,
                      load_values=v,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
    def test_missing_new_key_and_uncanonical_rejected(self):
        i,c,s,v,d=self.fixture()
        def missing(row):
            r=s(row);del r['keys_e1'];return r
        with self.assertRaises(ValueError):gather(c,i,legacy_catalog=d,load_legacy=s,load_resumed=missing,
            load_values=v,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
        with self.assertRaises(ValueError):gather(c[::-1],i,legacy_catalog=d,load_legacy=s,load_resumed=s,
            load_values=v,load_source_ids=lambda r:np.array([7,7],np.int64),prefix_count=1)
if __name__=='__main__':unittest.main()
