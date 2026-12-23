"""Real-format sidecar and exact-greedy contracts; no model or GPU work."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from moe_am.common import atomic_json, digest, sha_file
from moe_am import coarse1000_layer1_eval_worker as old_reader
from moe_am.coarse1000_layer1_select_worker import prepare_join, run_selection
from coarse1000_resume_v2.mixed_join import prepare_join_mixed
from tests.test_coarse1000_layer1_select_worker import fixture


class FormatAndGreedyTests(unittest.TestCase):
    def test_real_safetensors_receipt_preserves_position_fp32_bits(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);side_dir=root/'side';side_dir.mkdir();rid='real-format'
            name=hashlib.sha256(rid.encode()).hexdigest()[:24];path=side_dir/(name+'.safetensors')
            identity={'model_revision':old_reader.core.REVISION,'phase':'synthetic-v2'}
            raw=torch.arange(128,dtype=torch.float32).reshape(2,64)
            payload={'decode_steps':torch.tensor([0,1],dtype=torch.int64),
                     'input_token_ids':torch.tensor([185,185],dtype=torch.int64),
                     'keys_a1':raw.clone(),'keys_e1':raw.clone(),
                     'flags_1':torch.tensor([0x55,0x65],dtype=torch.uint8)}
            save_file(payload,str(path))
            atomic_json(side_dir/(name+'.json'),{'passed':True,'request_id':rid,
                'identity':digest(identity),'path':str(path),'sha256':sha_file(path),
                'bytes':path.stat().st_size,'fields':sorted(payload)})
            with patch.object(old_reader,'STUDY_ROOT',root):
                data,_=old_reader.read_sidecar(side_dir,rid,identity,fields=tuple(payload))
                for key in payload:
                    self.assertTrue(torch.equal(data[key].contiguous().view(torch.uint8),
                                                payload[key].contiguous().view(torch.uint8)))
                path.write_bytes(path.read_bytes()+b'corrupt')
                with self.assertRaisesRegex(ValueError,'SHA differs'):
                    old_reader.read_sidecar(side_dir,rid,identity,fields=tuple(payload))
    def test_original_greedy_exactly_matches_all_legacy_mixed_join(self):
        old,rows,items,side,source,dictionary=fixture()
        normal,nvalid,_=prepare_join(old,rows,items,load_sidecar=lambda item:side[item['id']],
                         load_source_coordinates=lambda item:source[item['id']],dictionary=dictionary)
        mixed,mvalid,_=prepare_join_mixed(old,rows,items,load_legacy=lambda item:side[item['id']],
                         load_resumed=lambda _:self.fail('unexpected suffix'),
                         load_source_coordinates=lambda item:source[item['id']],
                         legacy_dictionary=dictionary,prefix_count=len(items),expected_failure_id=None)
        expected,ecover=run_selection(normal,rows,nvalid,source_manifest_sha256='a'*64,
                                      binding='same',capacity=8,quota=1)
        actual,acover=run_selection(mixed,rows,mvalid,source_manifest_sha256='a'*64,
                                    binding='same',capacity=8,quota=1)
        self.assertEqual(actual,expected);self.assertEqual(acover,ecover)

if __name__=='__main__':unittest.main()
