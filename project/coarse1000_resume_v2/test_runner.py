import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from moe_am.common import atomic_json, digest, sha_file
from coarse1000_resume_v2 import runner


class ContinuationRunnerTests(TestCase):
    def test_old_protocol_and_separate_source_identity_bind_job(self):
        config = {'identity':'new', 'legacy_identity':'old', 'source_sha256':{'a':'b'}}
        job = {'kind':'resume', 'stage':'supplement', 'identity':'old',
               'protocol':runner.study.protocol(), 'continuation_identity':'new',
               'continuation_source_sha256':{'a':'b'}, 'attempt_id':'a'*32}
        with patch.object(runner.old,'validate_job',return_value={}) as validated, \
             patch.object(runner,'verify_snapshot'):
            runner.validate_job(job,config,'resume')
            validated.assert_called_once_with(job)
            for changed in (dict(job,identity='other'), dict(job,kind='contracts'),
                            dict(job,continuation_source_sha256={'a':'wrong'}),
                            dict(job,stage='smoke')):
                with self.assertRaises(RuntimeError):
                    runner.validate_job(changed,config,'resume')

    def test_old_receipt_and_owner_proofs_are_hash_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); ex = root/'exec'; base=ex/'continuation_v2'
            attempt = ex/'guard'/'attempts'/'a'; attempt.mkdir(parents=True)
            job=base/'jobs'/'j.json'; atomic_json(job,{'continuation_identity':'new'})
            proof=base/'contracts_proof_new.json'
            atomic_json(proof,{'schema':'coarse1000-continuation-contracts-v2','identity':'new',
                               'passed':True,'tests':1,'skipped':0,'cuda_initialized':False})
            files={'terminal.json':{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False},
                   'release.json':{'released':True},
                   'complete.json':{'passed':True,'GPU':False,'business_revoked':False}}
            for name,body in files.items(): atomic_json(attempt/name,body)
            receipt={'passed':True,'identity':'new','attempt':str(attempt),
                     'proof_sha256':sha_file(proof),'job_path':str(job),'job_sha256':sha_file(job)}
            for name,field in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                               ('complete.json','complete_sha256')):
                receipt[field]=sha_file(attempt/name)
            path=base/'contracts_receipt_new.json';atomic_json(path,receipt)
            with patch.object(runner,'BASE',base),patch.object(runner.study,'EX',ex):
                self.assertTrue(runner.contract_receipt({'identity':'new'})['passed'])
                atomic_json(attempt/'release.json',{'released':False})
                with self.assertRaises(RuntimeError): runner.contract_receipt({'identity':'new'})

    def test_legacy_supplement_cannot_be_forged_or_overwritten(self):
        config={'identity':'x','legacy_identity':'y','source_sha256':{}}
        bad={'kind':'resume','stage':'supplement','identity':'y',
             'protocol':runner.study.protocol(),'continuation_identity':'different',
             'continuation_source_sha256':{},'attempt_id':'a'*32}
        with patch.object(runner.old,'validate_job') as old:
            with self.assertRaises(RuntimeError):runner.validate_job(bad,config,'resume')
            old.assert_not_called()

    def test_source_identity_digest_changes_on_bits(self):
        self.assertNotEqual(digest({'source_sha256':{'resume.py':'a'}}),
                            digest({'source_sha256':{'resume.py':'b'}}))

    def test_interrupted_worker_proof_is_not_owner_success_and_new_attempt_is_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ex=root/'exec';base=ex/'continuation_v2';result=root/'result'
            result.mkdir();config={'identity':'new'}
            old_id,new_id='a'*32,'b'*32
            def worker(a):
                return {'schema':'coarse1000-continuation-worker-v2','identity':'new',
                        'attempt_id':a,'passed':True,
                        'result':{'new_count':89,'prefix_count':711,'old_supplement_stage_complete':False}}
            oldproof=result/('worker_complete_new_'+old_id+'.json');atomic_json(oldproof,worker(old_id))
            with patch.object(runner,'RESULT',result),patch.object(runner,'BASE',base), \
                 patch.object(runner.study,'EX',ex), patch.object(runner,'verify_saved_sidecars',return_value=True):
                with self.assertRaises(RuntimeError):runner.resume_receipt(config)
                # Retry seals a different proof; old bytes remain untouched.
                previous=sha_file(oldproof);newproof=result/('worker_complete_new_'+new_id+'.json')
                atomic_json(newproof,worker(new_id));self.assertEqual(sha_file(oldproof),previous)
                attempt=ex/'guard'/'attempts'/'b';attempt.mkdir(parents=True)
                job=base/'jobs'/'j.json';atomic_json(job,{'kind':'resume','continuation_identity':'new','attempt_id':new_id})
                for name,body in {'terminal.json':{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False},
                                  'release.json':{'released':True,'gpu_release':{'verified':True}},
                                  'complete.json':{'passed':True,'GPU':True,'business_revoked':False}}.items():
                    atomic_json(attempt/name,body)
                receipt={'passed':True,'identity':'new','attempt_id':new_id,'attempt':str(attempt),
                         'proof_sha256':sha_file(newproof),'job_path':str(job),'job_sha256':sha_file(job)}
                for name,field in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                                   ('complete.json','complete_sha256')):receipt[field]=sha_file(attempt/name)
                atomic_json(result/'owner_receipt_new.json',receipt)
                self.assertTrue(runner.resume_receipt(config)['passed'])
                atomic_json(attempt/'release.json',{'released':False})
                with self.assertRaises(RuntimeError):runner.resume_receipt(config)

    def test_all_saved_receipt_and_payload_shas_rechecked(self):
        from coarse1000_resume_v2 import resume
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);build=root/'build.json';build.write_text('{}')
            rows=[{'id':f'r{i}', 'trace_sha256':'1'*64, 'n_decode':1} for i in range(800)]
            rows[711]['id']=resume.FAILURE_ID
            cfg={'legacy_identity':'old','legacy_config_sha256':'2'*64,
                 'build_manifest_sha256':sha_file(build),'source_sha256':{'runner':'3'*64}}
            binding={'legacy_identity':'old','legacy_config_sha256':'2'*64,
                     'build_manifest_sha256':sha_file(build),'source_binding':cfg['source_sha256']}
            binding['identity']=digest(binding)
            directory=root/'supplement'/'build_keys_v2';directory.mkdir(parents=True)
            index=[]
            for row in rows[711:]:
                stem=hashlib.sha256(row['id'].encode()).hexdigest()[:24]
                tensor=directory/(stem+'.safetensors');tensor.write_bytes(row['id'].encode())
                rec=directory/(stem+'.json')
                rb={**binding,'request_id':row['id'],'source_trace_sha256':row['trace_sha256']}
                atomic_json(rec,{'passed':True,'request_id':row['id'],'identity':digest(rb),
                                 'path':str(tensor.resolve()),'sha256':sha_file(tensor)})
                index.append({'id':row['id'],'source_sha256':row['trace_sha256'],'receipt_sha256':sha_file(rec)})
            output={'passed':True,'prefix_count':711,'new_count':89,'old_supplement_stage_complete':False,
                    'binding':binding,'receipt_index':index,'receipt_ids':[r['id'] for r in rows[711:]]}
            with patch.object(runner.study,'ROOT',root),patch.object(runner.old,'BUILD',build), \
                 patch.object(runner.old,'manifests',return_value=({'traces':rows},{})):
                self.assertTrue(runner.verify_saved_sidecars(cfg,output))
                tensor.write_bytes(b'changed')
                with self.assertRaises(ValueError):runner.verify_saved_sidecars(cfg,output)
