"""Read-only owner identity and release checks; no GPU or subprocess."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from moe_am.common import sha_file
from . import validation_owner as v


class ValueOwnerContracts(unittest.TestCase):
    def test_nested_owner_checks_each_proof_and_release(self):
        def write(path,obj):
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj));return sha_file(path)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'results';ex=Path(td)/'execution';attempt=ex/'guard/attempts/x';attempt.mkdir(parents=True)
            config={'identity':'a'*64};result=root/'supplement/values_result.json'
            write(result,{'passed':True,'values_config':config})
            owner={'passed':True,'attempt':str(attempt)}
            for name,body in [('terminal.json',{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False}),
                    ('release.json',{'released':True,'gpu_release':{'verified':True}}),
                    ('complete.json',{'passed':True,'business_revoked':False,'GPU':True})]:
                owner[name+'_sha256']=write(attempt/name,body)
            receipt=root/'supplement/values_owner.json'
            write(receipt,{'schema':'sampled-values-owner-v1','passed':True,'identity':config['identity'],
                           'result_sha256':sha_file(result),'owner':owner})
            with patch.object(v,'ROOT',root),patch.object(v,'EX',ex),\
                 patch.object(v.downstream,'selection_inputs',return_value={}),\
                 patch.object(v.downstream,'values_config',return_value=config):
                self.assertEqual(v.values_owner(),config)
                write(attempt/'release.json',{'released':False})
                with self.assertRaisesRegex(RuntimeError,'evidence differs'):
                    v.values_owner()

    def test_invalid_job_fails_before_lease(self):
        with patch.object(v,'verify_config',return_value=True),\
             patch.object(v,'ROOT',Path('/safe')):
            with self.assertRaisesRegex(RuntimeError,'job differs'):
                v.validate_job({'stage':'invalid','lease_path':'/missing'},
                               {'identity':'a'*64,'mode':'smoke','smoke_ids':['x','y'],
                                'validation_manifest_sha256':'b'*64})


if __name__=='__main__':unittest.main()
