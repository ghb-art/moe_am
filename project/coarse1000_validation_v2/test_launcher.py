import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import launcher


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LauncherTest(unittest.TestCase):
    def test_recovery_binds_owner_and_archived_intent(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);phase=root/'phase';execution=root/'execution';recovery=execution/'recovery'
            phase.mkdir();recovery.mkdir(parents=True)
            identity='a'*64
            owners={kind:{'name':'moe-am-'+kind+'-'+str(i)*32,'attempt_tag':str(i)*32,
                          'container_id':str(i)*64} for i,kind in enumerate(('cpu','gpu'),1)}
            marker={'schema':'coarse1000-dual-intent-v1','identity':identity,'owners':owners}
            archived=recovery/'marker.json';archived_sha=save(archived,marker)
            evidence=recovery/'release.json'
            evidence_sha=save(evidence,{'schema':'coarse1000-dual-recovery-proof-v1','identity':identity,
                'mode':'sealed_success','marker_sha256':archived_sha,'original_marker':str(archived),'owners':owners})
            owner_sha=save(phase/'owner_complete.json',{'owners':owners})
            record={'passed':True,'identity':identity,'owner_sha256':owner_sha,
                    'archived':str(archived),'archived_sha256':archived_sha,
                    'evidence':str(evidence),'evidence_sha256':evidence_sha}
            save(phase/'recovery_complete.json',record)
            with patch.object(launcher.study,'EX',execution), \
                 patch.object(launcher,'verify_snapshot',return_value=True), \
                 patch.object(launcher,'verify_contract',return_value=True):
                self.assertEqual(launcher._verify_recovered({'identity':identity},phase),record)
                record['archived_sha256']='0'*64;save(phase/'recovery_complete.json',record)
                with self.assertRaises(RuntimeError):launcher._verify_recovered({'identity':identity},phase)

    def test_job_preserves_exact_protocol_identity(self):
        config={'identity':'a'*64,'mode':'smoke','legacy_identity':'b'*64,
                'source_sha256':{'file.py':'c'*64},'validation_manifest_sha256':'d'*64,
                'smoke_ids':['r1','r2']}
        job=launcher.make_job(config,'/lease',phase=Path('/phase'))
        self.assertEqual(job['identity'],config['identity'])
        self.assertEqual(job['stage'],'validation_evaluate')
        self.assertEqual(job['smoke_ids'],['r1','r2'])
        self.assertEqual(job['phase_directory'],'/phase')


if __name__=='__main__':unittest.main()
