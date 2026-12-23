import hashlib
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from moe_am import coarse1000_layer1_supplement as supplement
from moe_am import common
from coarse1000_values_v2 import runner


class ValuesTests(TestCase):
    def test_only_selected_union_is_replayed_and_existing_receipt_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'supplement'/'selected_m0_v2';data.mkdir(parents=True)
            rows=[{'id':'r1','trace_sha256':'1'*64,'n_decode':3},
                  {'id':'r2','trace_sha256':'2'*64,'n_decode':3}]
            groups={'r1':[1,2],'r2':[2]};coords=[('r1',1),('r1',2),('r2',2)]
            config={'identity':'a'*64,'legacy_identity':'b'*64,'continuation_identity':'c'*64,
                    'selection_sha256':'d'*64,'baseline_sha256':'e'*64}
            job={'lease_path':'/fake'}
            def coordinates(row,guard):
                guard();return torch.arange(3,dtype=torch.int64),torch.tensor([4,5,6],dtype=torch.int64)
            def redirect(path):
                return root if str(path)=='/opt/moe/data/results/deepseek_coarse1000_layer1_v1' else Path(path)
            out={'decode_steps':torch.arange(3,dtype=torch.int64),'input_token_ids':torch.tensor([4,5,6]),
                 'dense_m0':torch.arange(3*2048,dtype=torch.float32).reshape(3,2048).to(torch.bfloat16)}
            with patch.object(runner,'DATA',data),patch.object(runner,'selected_rows',return_value=(rows,coords,groups)), \
                 patch.object(runner.study,'budget'),patch.object(runner.old,'_source_coordinates',side_effect=coordinates), \
                 patch.object(runner.old,'source_request',return_value=(object(),{})) as source, \
                 patch.object(supplement,'replay_request',return_value=out), \
                 patch.object(supplement,'Path',side_effect=redirect),patch.object(supplement,'check_lease'), \
                 patch.object(common,'check_lease'),patch.object(runner,'check_lease'):
                result=runner.run_values(job,config,None,None,lambda:None)
                self.assertEqual(result['selected_coordinate_count'],3);self.assertEqual(source.call_count,2)
                self.assertTrue(runner.verify_saved(config,result))
                source.reset_mock();runner.run_values(job,config,None,None,lambda:None);source.assert_not_called()
                path=data/(hashlib.sha256(b'r1').hexdigest()[:24]+'.safetensors')
                saved=load_file(str(path));self.assertEqual(saved['decode_steps'].tolist(),[1,2])
                self.assertTrue(torch.equal(saved['dense_m0'],out['dense_m0'][[1,2]]))
                with path.open('ab') as f:f.write(b'x')
                with self.assertRaises(ValueError):runner.verify_saved(config,result)

    def test_binding_changes_with_selection_or_source(self):
        c={'identity':'a','legacy_identity':'b','continuation_identity':'c',
           'selection_sha256':'d','baseline_sha256':'e'}
        r={'id':'r1','trace_sha256':'f'}
        self.assertNotEqual(runner.binding(c,r),runner.binding(dict(c,selection_sha256='other'),r))
        self.assertNotEqual(runner.binding(c,r),runner.binding(c,dict(r,trace_sha256='other')))

    def test_legacy_marker_is_never_accepted_as_values_owner(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'RESULT',Path(tmp)), \
             patch.object(runner,'verify_snapshot'):
            with self.assertRaises(RuntimeError):runner.verify_owner({'identity':'x'},'values')

    def test_new_representatives_union_with_old_first_thousand(self):
        import json
        rows=[{'id':f'r{i:04d}','n_decode':2,'category':'c','document_group':f'g{i}',
               'trace_path':f'/trace/{i}','trace_sha256':f'{i:064x}'} for i in range(2500)]
        def rep(i):
            r=rows[i]
            return {'request_id':r['id'],'decode_step':1,'selection_rank':i,'category':r['category'],
                    'document_group':r['document_group'],'trace_path':r['trace_path'],'trace_sha256':r['trace_sha256']}
        old_reps=[rep(i) for i in range(2500)];new_reps=[dict(rep(1),selection_rank=0),dict(rep(1400),selection_rank=1)]
        baseline={'passed':True,'model_revision':runner.old.REVISION,'source_manifest_sha256':'h',
                  'selected_count':2500,'representatives':old_reps}
        candidate={'passed':True,'model_revision':runner.old.REVISION,'source_manifest_sha256':'h',
                   'selected_count':2,'representatives':new_reps}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'old.json';new=root/'new.json'
            old.write_text(json.dumps(baseline));new.write_text(json.dumps(candidate))
            with patch.object(runner.old,'OLD',old),patch.object(runner.old,'manifests',return_value=({'traces':rows},{})):
                _,coords,groups=runner.selected_rows({'selection_path':str(new),'build_manifest_sha256':'h'})
                self.assertEqual(len(coords),1001);self.assertIn(('r1400',1),coords)
                self.assertNotIn(('r1401',1),coords);self.assertEqual(groups['r1400'],[1])

    def test_worker_proof_requires_exact_gpu_owner_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ex=root/'exec';base=ex/'values_v2';result=root/'result';result.mkdir()
            aid='a'*32;config={'identity':'new'};attempt=ex/'guard'/'attempts'/'a';attempt.mkdir(parents=True)
            job=base/'jobs'/'job.json';common.atomic_json(job,{'values_identity':'new','attempt_id':aid,'kind':'values'})
            proof=result/('worker_complete_new_'+aid+'.json')
            common.atomic_json(proof,{'passed':True,'identity':'new','attempt_id':aid,'result':{'passed':True}})
            for name,value in {'terminal.json':{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False},
                               'release.json':{'released':True,'gpu_release':{'verified':True}},
                               'complete.json':{'passed':True,'GPU':True,'business_revoked':False}}.items():
                common.atomic_json(attempt/name,value)
            receipt={'passed':True,'identity':'new','attempt_id':aid,'attempt':str(attempt),
                     'proof_sha256':common.sha_file(proof),'job_path':str(job),'job_sha256':common.sha_file(job)}
            for name,key in (('terminal.json','terminal_sha256'),('release.json','release_sha256'),
                             ('complete.json','complete_sha256')):receipt[key]=common.sha_file(attempt/name)
            common.atomic_json(result/'owner_receipt_new.json',receipt)
            with patch.object(runner,'BASE',base),patch.object(runner,'RESULT',result), \
                 patch.object(runner.study,'EX',ex),patch.object(runner,'verify_snapshot'), \
                 patch.object(runner,'verify_saved',return_value=True):
                self.assertTrue(runner.verify_owner(config,'values')['passed'])
                common.atomic_json(attempt/'release.json',{'released':False})
                with self.assertRaises(RuntimeError):runner.verify_owner(config,'values')
