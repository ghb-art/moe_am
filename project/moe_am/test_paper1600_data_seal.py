import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from . import paper1600_data_seal as seal


def j(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')
    return seal.sha_file(path)


class DataSealTests(unittest.TestCase):
    def test_data_owner_uses_a_new_directory(self):
        self.assertEqual(seal.OUTPUT, seal.ROOT/'data_verification_v4')
        self.assertNotEqual(seal.OUTPUT, seal.ROOT/'data_verification')
        self.assertNotEqual(seal.OUTPUT, seal.ROOT/'data_verification_v2')

    def fixture(self,base):
        from . import paper1600_dataset_verify as data, paper_wildchat_data as original, wildchat_spec
        from . import paper1600_merge_control_v3 as merge
        inputs=base/'inputs';reviews=base/'reviews';model=base/'model';inputs.mkdir();reviews.mkdir();model.mkdir()
        old=base/'old.json';oldsha=j(old,{'previous':'pool'})
        review=reviews/'review.jsonl';review.write_text('{}\n');revsha=seal.sha_file(review)
        conflict=reviews/'conflict.json';consha=j(conflict,{'pairs':[]})
        gsm={}
        for index in range(3):
            p=base/f'gsm{index}.json';gsm[str(p)]=j(p,{'i':index})
        meta=model/'tokenizer.json';metasha=j(meta,{'tokenizer':'v'})
        receiptsha=j(model/'.moe_am_verified.json',{'verified':True})
        token={'path':str(model),'revision':seal.MODEL_REVISION,'files_sha256':{'tokenizer.json':metasha},
               'receipt_sha256':receiptsha}
        scanfiles={}
        merge_dir=base/'merge';ownerpath=merge_dir/'accepted.json';attempt=base/'attempt';attempt.mkdir()
        attempt_hashes={}
        for name in ('launch.json','terminal.json','complete.json','worker.log'):
            p=attempt/name;p.write_text('{}\n');attempt_hashes[name]=seal.sha_file(p)
        ownersha=j(ownerpath,{'passed':True});scanfiles[str(ownerpath)]=ownersha
        merge_owner={'attempt':str(attempt),'attempt_sha256':attempt_hashes}
        for name in ('chat_recall','chat_recall_extended'):
            p=inputs/name/'config.json'
            scanfiles[str(p)]=j(p,{'source_sha256':{str(old):oldsha},'protected_gsm8k':{'files':gsm},'tokenizer':token})
        prep=inputs/'preparation.json';scanfiles[str(prep)]=j(prep,{'source':{'source_sha256':{str(old):oldsha}}})
        streams={}
        for name in data.SCOPES:
            p=inputs/(name+'.jsonl');p.write_text('{}\n');streams[name]={'path':str(p),'rows_sha256':seal.sha_file(p)}
        manifest={'schema':'paper1600-frozen-evaluation-v1','model_revision':seal.MODEL_REVISION,
                  'source_files':scanfiles,'review_files':{str(review):revsha},
                  'conflict_files':{str(conflict):consha},'streams':streams}
        j(inputs/'frozen_evaluation.json',manifest)
        return (inputs,reviews,model,old,review,conflict,
                [patch.object(seal,'DATA',inputs),patch.object(data,'REVIEW',reviews),
                 patch.object(data,'CONFLICT_FILES',('conflict.json',)),patch.object(data,'_review_files',return_value=[review]),
                 patch.object(original,'source_files',return_value={'pool':old}),patch.object(wildchat_spec,'MODEL',model),
                 patch.object(merge,'CONTROL',merge_dir),patch.object(merge,'verify_owner',return_value=merge_owner)])

    def test_inventory_binds_protected_inputs_review_and_tokenizer(self):
        from contextlib import ExitStack
        with TemporaryDirectory() as tmp:
            inputs,reviews,model,old,review,conflict,patches=self.fixture(Path(tmp))
            with ExitStack() as stack:
                for p in patches:stack.enter_context(p)
                proof=seal.input_inventory()
                self.assertIn(str(old),proof['paths']);self.assertIn(str(model/'tokenizer.json'),proof['paths'])
                self.assertIn(str(review),proof['review_members'])
                artifact=Path(tmp)/'attempt'/'worker.log';artifact.write_text('tampered')
                with self.assertRaisesRegex(ValueError,'SHA differs'):seal.input_inventory()
                artifact.write_text('{}\n')
                old.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError,'SHA differs'):seal.input_inventory()

    def test_added_review_member_is_rejected(self):
        from contextlib import ExitStack
        from . import paper1600_dataset_verify as data
        with TemporaryDirectory() as tmp:
            inputs,reviews,model,old,review,conflict,patches=self.fixture(Path(tmp))
            added=reviews/'additional.jsonl';added.write_text('{}\n')
            with ExitStack() as stack:
                for p in patches:stack.enter_context(p)
                with patch.object(data,'_review_files',return_value=[review,added]):
                    with self.assertRaisesRegex(ValueError,'review membership'):seal.input_inventory()

    def test_lightweight_rejects_source_native_input_or_manifest_change(self):
        from . import paper1600_source_manifest as source
        with TemporaryDirectory() as tmp,patch.object(seal,'OUTPUT',Path(tmp)):
            result={'passed':True,'evaluation_sha256':'manifest','streams':{'main':{},'repeat80':{},'ablation16':{}}}
            nonce='a'*32;inv={'paths':{},'evaluation_sha256':'manifest','streams':result['streams']}
            proof={'schema':'paper1600-fixed-image-data-proof-v1','passed':True,'nonce':nonce,
                   'torch':'2.11.0+cu130','cuda_initialized':False,'source_sha256':{'s':'sha'},
                   'source_identity':seal.digest({'s':'sha'}),'native_artifact_sha256':{'n':'sha'},
                   'input_inventory':inv,'evaluation':result}
            p=Path(tmp)/('worker_'+nonce+'.json');proof_sha=j(p,proof)
            owner={'schema':'paper1600-data-owner-v1','passed':True,'nonce':nonce,'attempt':'attempt',
                   'attempt_sha256':{'terminal.json':'sha'},'worker_sha256':proof_sha}
            cfg={'model_revision':seal.MODEL_REVISION,'evaluation':{'manifest_path':str(seal.DATA/'frozen_evaluation.json'),
                 'manifest_sha256':'manifest'},'source_sha256':{'s':'sha'},'source_identity':seal.digest({'s':'sha'}),
                 'native_artifact_sha256':{'n':'sha'}}
            with patch.object(seal,'_attempt',return_value={'terminal.json':'sha'}), \
                 patch.object(seal,'input_inventory',return_value=inv), \
                 patch.object(source,'current',return_value={'s':'sha'}) as current, \
                 patch.object(source,'native_artifacts',return_value={'n':'sha'}) as native:
                self.assertEqual(seal.verify_receipt(owner,config=cfg),result)
                current.return_value={'s':'changed'}
                with self.assertRaises(ValueError):seal.verify_receipt(owner,config=cfg)
                current.return_value={'s':'sha'};native.return_value={'n':'changed'}
                with self.assertRaises(ValueError):seal.verify_receipt(owner,config=cfg)
                native.return_value={'n':'sha'}
                with self.assertRaises(ValueError):seal.verify_receipt(owner,config=dict(cfg,evaluation={'manifest_path':'x','manifest_sha256':'manifest'}))

    def test_lightweight_requires_frozen_source_config(self):
        with self.assertRaisesRegex(ValueError,'Frozen source'):seal.lightweight_verify({'model_revision':seal.MODEL_REVISION})

    def test_lightweight_requires_config_to_bind_actual_owner_hash(self):
        with TemporaryDirectory() as tmp,patch.object(seal,'OUTPUT',Path(tmp)):
            owner=Path(tmp)/'accept.json';j(owner,{'owner':'real'})
            cfg={'source_sha256':{},'native_artifact_sha256':{},'data_owner_path':str(owner),
                 'data_owner_sha256':'wrong'}
            with patch.object(seal,'verify_receipt',return_value={'passed':True}) as verify:
                with self.assertRaisesRegex(ValueError,'not bound'):seal.lightweight_verify(cfg)
                verify.assert_not_called()
                cfg['data_owner_sha256']=seal.sha_file(owner)
                self.assertEqual(seal.lightweight_verify(cfg),{'passed':True})


if __name__=='__main__':unittest.main()
