import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moe_am.common import atomic_json, sha_file
from . import runner


class SelectionReceiptTests(unittest.TestCase):
    def fixture(self,root):
        root=Path(root);cfg={'identity':'a'*64,'legacy_identity':'b'*64,
              'continuation_identity':'c'*64,'build_manifest_sha256':'d'*64,
              'evidence':{'source':'fixed'}}
        root.mkdir(exist_ok=True)
        selection={'passed':True,'run_identity':cfg['identity'],'selection_evidence':cfg['evidence'],
                   'source_manifest_sha256':cfg['build_manifest_sha256'],
                   'continuation_identity':cfg['continuation_identity'],'selected_count':1,
                   'representatives':[{'request_id':'r','decode_step':1}]}
        coverage=root/'coverage.json.gz';coverage.write_bytes(gzip.compress(b'{}',mtime=0))
        selection['coverage_sha256']=sha_file(coverage);atomic_json(root/'selection.json',selection)
        attempt='1'*32;proof=root/('worker_complete_'+cfg['identity']+'_'+attempt+'.json')
        atomic_json(proof,{'schema':'coarse1000-select-v2-worker-v1','passed':True,
                          'identity':cfg['identity'],'attempt_id':attempt,
                          'selection_sha256':sha_file(root/'selection.json'),
                          'coverage_sha256':sha_file(coverage),'selected_count':1,'cuda_initialized':False})
        atomic_json(root/('owner_receipt_'+cfg['identity']+'.json'),
                    {'passed':True,'identity':cfg['identity'],'attempt_id':attempt,'proof_sha256':sha_file(proof)})
        return cfg
    def test_receipt_binds_output_and_returns_values_interface(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=self.fixture(root)
            with patch.object(runner,'RESULT',root),patch.object(runner,'verify_snapshot',return_value=True),\
                 patch.object(runner,'contract_receipt',return_value={}),patch.object(runner,'_verify_owner'):
                result=runner.verify_selection_receipt(cfg)
                self.assertEqual(result['selection_path'],str(root/'selection.json'))
                self.assertEqual(result['selection_sha256'],sha_file(root/'selection.json'))
                self.assertEqual(result['continuation_identity'],cfg['continuation_identity'])
                self.assertEqual(result['build_manifest_sha256'],cfg['build_manifest_sha256'])
                (root/'coverage.json.gz').write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError,'output changed'):
                    runner.verify_selection_receipt(cfg)
    def test_uncertified_worker_cannot_publish(self):
        cfg={'identity':'a'*64,'legacy_identity':'b'*64,'source_sha256':{}}
        bad={'kind':'select','stage':'select','identity':'wrong','selection_identity':cfg['identity'],
             'selection_source_sha256':{},'protocol':{},'attempt_id':'1'*32}
        with patch.object(runner.study,'protocol',return_value={}):
            with self.assertRaisesRegex(RuntimeError,'job identity'):
                runner.validate_job(bad,cfg,'select')

if __name__=='__main__':unittest.main()
