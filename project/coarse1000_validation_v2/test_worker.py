"""Host-only protocol tests; they do not claim a real dual-container run."""
import gzip,hashlib,json,os,tempfile,unittest
from pathlib import Path
from unittest import mock
from . import identity,worker


class WorkerTests(unittest.TestCase):
    def test_sealed_ack_matches_frame_and_order(self):
        rows=[{'id':'r1','trace_sha256':'a'*64,'n_decode':1},
              {'id':'r2','trace_sha256':'b'*64,'n_decode':0}]
        acks=[]
        with tempfile.TemporaryDirectory() as temp:
            for i,row in enumerate(rows):
                ack={'request_id':row['id'],'source_trace_sha256':row['trace_sha256'],
                     'n_decode':row['n_decode'],'transient_a0_sha256':'c'*64,'input_token_sha256':'d'*64}
                doc={'schema':'coarse1000-validation-request-v1','identity':'e'*64,'stream_index':i,
                     'summary':{'request_id':row['id'],'source_trace_sha256':row['trace_sha256'],
                                'transient_a0_sha256':ack['transient_a0_sha256']}}
                name=hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz'
                with gzip.open(Path(temp)/name,'wt') as f:json.dump(doc,f)
                acks.append(ack)
            result=worker.verify_acknowledgments(rows,acks,identity='e'*64,request_dir=temp,guard=lambda:None)
            self.assertEqual(len(result),2)
            bad=[dict(x) for x in acks];bad[0]['transient_a0_sha256']='0'*64
            with self.assertRaises(RuntimeError):
                worker.verify_acknowledgments(rows,bad,identity='e'*64,request_dir=temp,guard=lambda:None)
            with self.assertRaises(RuntimeError):
                worker.verify_acknowledgments(rows,list(reversed(acks)),identity='e'*64,request_dir=temp,guard=lambda:None)

    def test_ready_exclusive_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);endpoint=root/'channel.sock';endpoint.touch();calls=[]
            publish=worker.ready_publisher(root,'a'*64,'b'*64,lambda:calls.append(1))
            publish(endpoint)
            ready=json.loads((root/'cpu_ready.json').read_text())
            self.assertEqual(ready['identity'],'a'*64);self.assertEqual(ready['nonce_sha256'],'b'*64)
            self.assertEqual(os.stat(root/'cpu_ready.json').st_mode & 0o777,0o600)
            self.assertEqual(len(calls),2)
            with self.assertRaises(FileExistsError):publish(endpoint)

    def test_job_requires_identity_mode_and_study_lease(self):
        from moe_am import coarse_1000_layer1 as study
        from moe_am import common
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ex=root/'execution';leases=ex/'guard/leases';leases.mkdir(parents=True)
            lease=leases/'one';lease.touch();out=root/'results';out.mkdir()
            cfg={'identity':'a'*64,'mode':'smoke','legacy_identity':'b'*64,'source_sha256':{'x':'c'*64},
                 'validation_manifest_sha256':'d'*64,'smoke_ids':['a','b']}
            job={'stage':'validation_evaluate','identity':cfg['identity'],'mode':'smoke',
                 'legacy_identity':cfg['legacy_identity'],'source_sha256':cfg['source_sha256'],
                 'validation_manifest_sha256':cfg['validation_manifest_sha256'],
                 'smoke_ids':cfg['smoke_ids'],'lease_path':str(lease),
                 'phase_directory':str(out/'validation_v2/smoke')}
            with mock.patch.object(study,'EX',ex),mock.patch.object(study,'ROOT',out),\
                 mock.patch.object(identity,'verify_config',return_value=cfg),mock.patch.object(common,'check_lease'):
                self.assertIs(identity.validate_job(job,cfg),job)
                for key,value in [('mode','full'),('identity','0'*64),('phase_directory',str(root/'elsewhere'))]:
                    with self.subTest(key=key),self.assertRaises(ValueError):
                        identity.validate_job(dict(job,**{key:value}),cfg)

    def test_runtime_rejects_cpu_cuda_before_cgroup(self):
        with mock.patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}),mock.patch.object(os,'nice',return_value=15):
            with self.assertRaisesRegex(RuntimeError,'hide CUDA'):worker.verify_runtime('cpu')


if __name__=='__main__':unittest.main()
