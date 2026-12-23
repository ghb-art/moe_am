from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import hashlib
import sys
import types
import unittest

from . import paper1600_run_control as control


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class RunControlTests(unittest.TestCase):
    def setUp(self):
        self.limit_patch=patch.object(control,'require_controller_limits')
        self.limit_patch.start();self.addCleanup(self.limit_patch.stop)

    def test_controller_limits_fail_closed_before_work(self):
        from . import guard,coarse1000_layer1_authorization
        self.limit_patch.stop()
        with patch.object(guard,'kernel_limits',side_effect=RuntimeError('no limit')), \
             patch.object(control,'ensure_preflight') as preflight:
            with self.assertRaisesRegex(RuntimeError,'2 CPU / 4 GiB'):control.run()
            preflight.assert_not_called()
        with patch.object(guard,'kernel_limits',return_value={'values':'ok'}), \
             patch.object(coarse1000_layer1_authorization,'_kernel') as check, \
             patch('os.getpriority',return_value=15):
            self.assertEqual(control.require_controller_limits(),{'values':'ok'})
            check.assert_called_once()
    def test_plan_geometry_and_round_robin(self):
        plan=control.stages()
        spec=control.SCIENTIFIC_CONFIG
        self.assertEqual(sum(spec['expert_slots_by_layer']),895)
        self.assertEqual(spec['expert_slots_by_layer'],[64]+[34]*6+[33]*19)
        self.assertEqual((spec['gpu_sample_target_bytes'],spec['allocator_limit_bytes']),
                         (24_000_000_000,22_000_000_000))
        self.assertEqual((spec['coarse_records'],spec['fine_capacity'],spec['fine_policy']),(1000,64,'LRU'))
        self.assertEqual([x['id'] for x in plan[:6]],['smoke','predictor_smoke_local','predictor_smoke_fate','reference_main','reference_repeat80','reference_ablation16'])
        self.assertEqual(len([x for x in plan if x['kind']=='system' and x['scope']=='main']),3)
        repeat=[x for x in plan if x.get('scope')=='repeat80' and x['kind']=='system']
        self.assertEqual(len(repeat),9)
        for rnd in (1,2,3):
            self.assertEqual({x['arm'] for x in repeat if x['round']==rnd},set(control.ARMS))
        self.assertEqual({x['arm'] for x in repeat[0::3]},set(control.ARMS))
        self.assertEqual({x['arm'] for x in repeat[1::3]},set(control.ARMS))
        self.assertEqual({x['arm'] for x in repeat[2::3]},set(control.ARMS))
        ablation=[x for x in plan if x.get('scope')=='ablation16' and x['kind']=='system']
        self.assertEqual({(x['arm'],x['cold']) for x in ablation},{(a,c) for a in control.ARMS for c in (False,True)})
        self.assertEqual([x['kind'] for x in plan[-7:]],['diagnostic']*3+['profile']*3+['report'])

    def test_failed_preflight_prevents_smoke_and_gpu(self):
        with TemporaryDirectory() as tmp,patch.object(control,'EXECUTION',Path(tmp)),patch.object(control,'budget'), \
                patch.object(control,'ensure_preflight',side_effect=ValueError('unreviewed')), \
                patch.object(control,'_launch') as launch:
            with self.assertRaisesRegex(ValueError,'unreviewed'):control.run()
            launch.assert_not_called()

    def test_stage_limited_run_never_advances_to_next_phase(self):
        plan=[{'id':'reference_main','kind':'reference','scope':'main'},
              {'id':'reference_ablation16','kind':'reference','scope':'ablation16'},
              {'id':'main_demand','kind':'system','scope':'main','arm':'demand'}]
        with TemporaryDirectory() as tmp, patch.object(control,'EXECUTION',Path(tmp)), \
             patch.object(control,'ensure_preflight',return_value={}),patch.object(control,'budget'),patch.object(control,'stages',return_value=plan), \
             patch.object(control,'verify_owner',return_value=True) as verify, \
             patch.object(control,'_launch') as launch,patch('builtins.print'):
            result=control.run(until='accuracy')
            self.assertEqual(result,{'complete':False,'phase_complete':'accuracy','next_stage':'main_demand'})
            self.assertEqual(verify.call_count,2);launch.assert_not_called()

    def test_pending_profile_prevents_report_stage(self):
        with TemporaryDirectory() as tmp,patch.object(control,'EXECUTION',Path(tmp)), \
             patch.object(control,'ensure_preflight',return_value={}),patch.object(control,'budget'), \
             patch.object(control,'stages',return_value=[{'id':'profile','kind':'pending_profile'},
                                                        {'id':'report','kind':'report'}]), \
             patch.object(control,'report_stage') as report,patch('builtins.print'):
            self.assertEqual(control.run(until='report'),{'complete':False,'next_stage':'profile'})
            report.assert_not_called()

    def test_complete_requires_successful_report_stage(self):
        plan=[{'id':'report','kind':'report'}]
        with TemporaryDirectory() as tmp,patch.object(control,'EXECUTION',Path(tmp)), \
             patch.object(control,'ensure_preflight',return_value={}),patch.object(control,'budget'), \
             patch.object(control,'stages',return_value=plan), \
             patch.object(control,'report_stage',return_value={'passed':True}),patch('builtins.print'):
            self.assertTrue(control.run(until='report')['complete'])
        with TemporaryDirectory() as tmp,patch.object(control,'EXECUTION',Path(tmp)), \
             patch.object(control,'ensure_preflight',return_value={}),patch.object(control,'budget'), \
             patch.object(control,'stages',return_value=plan), \
             patch.object(control,'report_stage',side_effect=ValueError('profile missing')),patch('builtins.print'):
            with self.assertRaisesRegex(ValueError,'profile missing'):control.run(until='report')

    def test_attempt_checks_owned_identity_and_actual_terminal(self):
        with TemporaryDirectory() as temporary, patch.object(control,'EXECUTION',Path(temporary)):
            attempt=Path(temporary)/'guard'/'attempts'/'trial';job=Path(temporary)/'jobs'/'job.json'
            name='moe-am-123';tag='a'*32;cid='b'*64
            write(attempt/'launch.json',{'argv':['python','--job',str(job)],'gpu':True,'name':name,'attempt_tag':tag})
            write(attempt/'terminal.json',{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False})
            release={'released':True,'name':name,'attempt_tag':tag,'container_id':cid,
                     'gpu_release':{'verified':True},'creation':{'released':True},'start':{'released':True}}
            write(attempt/'release.json',release)
            complete={'passed':True,'GPU':True,'business_revoked':False,'container':name,'container_id':cid}
            write(attempt/'complete.json',complete)
            proof=control._attempt(attempt,job)
            self.assertEqual(set(proof),{'launch.json','terminal.json','release.json','complete.json'})
            write(attempt/'release.json',dict(release,gpu_release={'verified':False}))
            with self.assertRaises(ValueError):control._attempt(attempt,job)
            write(attempt/'release.json',dict(release,container_id='c'*64))
            with self.assertRaises(ValueError):control._attempt(attempt,job)
            write(attempt/'release.json',release)
            write(attempt/'terminal.json',{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':True})
            with self.assertRaises(ValueError):control._attempt(attempt,job)

    def test_accept_is_idempotent_and_rejects_changed_evidence(self):
        with TemporaryDirectory() as temporary:
            base=Path(temporary);root=base/'results';ex=base/'execution'
            stage={'id':'main_local','kind':'system','scope':'main','arm':'local','run_id':'main_once','cold':False}
            ctx={'config_sha256':'a','source_identity':'b','evaluation':{'evaluation_sha256':'c',
                 'streams':{'main':{'order_sha256':'order'}}}}
            job=ex/'jobs'/'job.json';hint=ex/'tmp'/'hint.json';attempt=ex/'guard'/'attempts'/'t'
            identity=control.digest({'stage':stage,'config':'a','source':'b'})
            write(job,{'controller_stage':stage,'config_sha256':'a','identity':identity,
                       'completion_hint':str(hint),'attempt_nonce':'nonce'})
            write(hint,{'nonce':'nonce','identity':identity,'stage':'main_local','resources_closed':True,
                        'kind':'system','reference_scope':'main','stream_id':'main:order','completed':1600,'arm':'local'})
            attempt.mkdir(parents=True);(attempt/'worker.log').write_text('actual worker')
            with patch.object(control,'ROOT',root),patch.object(control,'EXECUTION',ex), \
                 patch.object(control,'budget'),patch.object(control,'_attempt',return_value={'terminal.json':'t'}), \
                 patch.object(control,'make_job',return_value={'config_sha256':'a'}), \
                 patch.object(control,'_timing_evidence',return_value={'start_position':0}), \
                 patch.object(control,'_artifact',return_value={'requests':1600,'path':str(root/'stream.json')}):
                a=control.accept(stage,ctx,attempt,job)
                self.assertTrue(control.verify_owner(stage,ctx))
                self.assertEqual(control.accept(stage,ctx,attempt,job),a)
                write(hint,{'nonce':'different'})
                with self.assertRaises(ValueError):control.verify_owner(stage,ctx)
                write(job,{'controller_stage':stage,'config_sha256':'changed'})
                with self.assertRaises(ValueError):control.verify_owner(stage,ctx)

    def test_empty_attempt_is_not_accepted(self):
        with TemporaryDirectory() as temporary, patch.object(control,'EXECUTION',Path(temporary)):
            attempt=Path(temporary)/'guard'/'attempts'/'trial';attempt.mkdir(parents=True)
            with self.assertRaises(ValueError):control._attempt(attempt,Path(temporary)/'job')

    def test_not_ready_status_never_claims_completed(self):
        with TemporaryDirectory() as folder, patch.object(control,'ROOT',Path(folder)), \
             patch.object(control,'preflight',side_effect=ValueError('unreviewed')):
            result=control.status()
            self.assertFalse(result['preflight']['passed']);self.assertFalse(result['complete'])
            self.assertIn('unreviewed',result['preflight']['reason'])
            self.assertEqual(next(x for x in result['stages'] if x['id']=='predictor_smoke_local')['state'],'pending')

    def test_freeze_disallowed_before_review(self):
        with TemporaryDirectory() as folder, patch.object(control,'ROOT',Path(folder)):
            with self.assertRaisesRegex(ValueError,'Missing or unsafe file'):
                control.freeze_config()

    def test_missing_review_never_starts_cpu_data_verification(self):
        from . import paper1600_data_seal
        with TemporaryDirectory() as folder,patch.object(control,'ROOT',Path(folder)), \
             patch.object(paper1600_data_seal,'run') as verify:
            with self.assertRaisesRegex(ValueError,'Missing or unsafe file'):control.ensure_preflight()
            verify.assert_not_called()

    def test_verified_data_owner_is_created_before_freeze(self):
        from . import paper1600_data_seal,paper1600_smoke_worker,paper1600_contract_control
        with TemporaryDirectory() as folder,patch.object(control,'ROOT',Path(folder)):
            root=Path(folder);write(root/'inputs'/'frozen_evaluation.json',{'ready':True});events=[]
            with patch.object(paper1600_smoke_worker,'check_old80',side_effect=lambda:events.append('old80')), \
                 patch.object(paper1600_contract_control,'verify_owner',side_effect=lambda:events.append('contracts')), \
                 patch.object(paper1600_data_seal,'run',side_effect=lambda:events.append('data_owner')), \
                 patch.object(control,'freeze_config',side_effect=lambda:events.append('freeze')), \
                 patch.object(control,'preflight',side_effect=lambda:events.append('preflight') or {'ok':True}):
                self.assertEqual(control.ensure_preflight(),{'ok':True})
                self.assertEqual(events,['old80','contracts','data_owner','freeze','preflight'])

    def test_freeze_requires_fixed_image_contract_owner(self):
        from . import paper1600_data_seal, paper1600_smoke_worker, paper1600_contract_control
        from . import paper1600_source_manifest
        with TemporaryDirectory() as folder, patch.object(control,'ROOT',Path(folder)):
            root=Path(folder);write(root/'inputs'/'frozen_evaluation.json',{'fixed':True})
            with patch.object(paper1600_data_seal,'verify_before_freeze',return_value={'passed':True}), \
                 patch.object(paper1600_smoke_worker,'check_old80',return_value={}), \
                 patch.object(paper1600_contract_control,'verify_owner',side_effect=ValueError('contract missing')), \
                 patch.object(paper1600_source_manifest,'freeze') as freeze:
                with self.assertRaisesRegex(ValueError,'contract missing'):control.freeze_config()
                freeze.assert_not_called()
                self.assertFalse((root/'config.json').exists())

    def test_freeze_preserves_full_native_artifact_identity(self):
        from . import paper1600_data_seal, paper1600_smoke_worker, paper1600_contract_control
        from . import paper1600_source_manifest
        with TemporaryDirectory() as folder, patch.object(control,'ROOT',Path(folder)):
            root=Path(folder);write(root/'inputs'/'frozen_evaluation.json',{'fixed':True})
            write(root/'data_verification_v4'/'accept.json',{'passed':True})
            frozen={'source_sha256':{'source':'hash'},'source_identity':'identity',
                    'source_snapshot':'/source/snapshot','native_artifact_sha256':{'native':'binaryhash'}}
            with patch.object(paper1600_data_seal,'verify_before_freeze',return_value={'passed':True}), \
                 patch.object(paper1600_data_seal,'lightweight_verify',return_value={'passed':True}), \
                 patch.object(paper1600_smoke_worker,'check_old80',return_value={}), \
                 patch.object(paper1600_contract_control,'verify_owner',return_value={'passed':True}), \
                 patch.object(paper1600_source_manifest,'freeze',return_value=frozen), \
                 patch.object(paper1600_source_manifest,'verify') as verify,patch.object(control,'budget'):
                control.freeze_config();config=json.loads((root/'config.json').read_text())
                self.assertEqual(config['native_artifact_sha256'],{'native':'binaryhash'})
                self.assertEqual(config['data_owner_sha256'],control.sha_file(root/'data_verification_v4'/'accept.json'))
                self.assertEqual({k:config[k] for k in control.SCIENTIFIC_CONFIG},control.SCIENTIFIC_CONFIG)
                self.assertEqual(verify.call_args.args[0]['native_artifact_sha256'],{'native':'binaryhash'})

    def test_reference_binding_and_cold_scope_match_worker_contracts(self):
        ctx={'config_sha256':'config','old80':{'result_sha256':'old80'},
             'config':{'source_sha256':{'some/path':'source'}}}
        evidence={'rows_sha256':'rows','order_sha256':'order'}
        ref=control._reference_binding('main',ctx,evidence,'smoke')
        self.assertEqual(ref,dict(config_sha256='config',rows_sha256='rows',old80_sha256='old80',
            smoke_sha256='smoke',source_sha256={'some/path':'source'},reference_scope='main',order_sha256='order'))
        stage={'scope':'ablation16','cold':True}
        cold=control._system_binding(stage,ctx,evidence,'ref')
        self.assertEqual(cold['cold_scope'],'expert_slots_only; fine_history_remains_warm')
        self.assertEqual(cold['stream_id'],'ablation16:order')
        self.assertEqual(control._system_binding(dict(stage,cold=False),ctx,evidence,'ref')['cold_scope'],'none')

    def test_reference_acceptance_binds_configuration_and_actual_checkpoint(self):
        from . import paper1600_reference as reference, paper1600_stream as stream
        rows=[dict(id='x',category='math',document_group='g')]
        evidence={'rows_sha256':'rows','order_sha256':'order'}
        ctx={'config_sha256':'config','old80':{'result_sha256':'old80'},
             'config':{'source_sha256':{'some/path':'source'}}}
        with TemporaryDirectory() as tmp, patch.object(control,'ROOT',Path(tmp)), \
             patch.object(control,'_rows',return_value=(rows,evidence)):
            root=Path(tmp);write(root/'smoke'/'complete.json',{'smoke':True})
            bind=control._reference_binding('main',ctx,evidence,control.sha_file(root/'smoke'/'complete.json'))
            identity=stream._identity('local',rows,bind);folder=root/'accuracy'/'main'
            write(folder/'stream.json',dict(schema=stream.SCHEMA,identity=identity,arm='local',binding=bind,
                                           request_count=1,block_size=80))
            done={'stream_id':'main:order'};write(folder/'complete.json',done)
            block=folder/'block-0000-0001';write(block/'commit.json',{'ok':True})
            write(block/'checkpoint'/'checkpoint.json',{'ok':True})
            checkpoint=control.sha_file(block/'checkpoint'/'checkpoint.json')
            with patch.object(stream,'_read_completed',return_value={'checkpoint_manifest_sha256':checkpoint}), \
                 patch.object(reference,'seal_stream',return_value=done) as seal:
                result=control._reference_artifact({'scope':'main'},ctx)
                self.assertEqual(result['stream_identity'],identity)
                self.assertEqual(seal.call_args.kwargs['binding'],bind)
                write(block/'checkpoint'/'checkpoint.json',{'ok':False})
                with self.assertRaisesRegex(ValueError,'checkpoint'):control._reference_artifact({'scope':'main'},ctx)

    def test_system_acceptance_checks_cold_binding_and_generation(self):
        from . import paper1600_reference as reference, paper1600_stream as stream
        from .paper_wildchat_events import pack
        rows=[dict(id='x',category='math',document_group='g')]
        evidence={'rows_sha256':'rows','order_sha256':'order'};ctx={'config_sha256':'config'}
        stage={'scope':'ablation16','cold':True,'run_id':'cold','arm':'demand'}
        with TemporaryDirectory() as tmp,patch.object(control,'ROOT',Path(tmp)), \
             patch.object(control,'_rows',return_value=(rows,evidence)):
            root=Path(tmp);ref=root/'accuracy'/'ablation16';write(ref/'complete.json',{'ok':True})
            bind=control._system_binding(stage,ctx,evidence,control.sha_file(ref/'complete.json'))
            ident=stream._identity('demand',rows,bind);folder=root/'system'/'ablation16'/'cold'/'demand'
            write(folder/'stream.json',dict(schema=stream.SCHEMA,identity=ident,arm='demand',binding=bind,
                                           request_count=1,block_size=80))
            block=folder/'block-0000-0001';write(block/'commit.json',{'ok':True})
            write(block/'checkpoint'/'checkpoint.json',{'ok':True})
            checkpoint=control.sha_file(block/'checkpoint'/'checkpoint.json')
            write(block/'requests'/'0000'/'summary.json',dict(request_id='x',arm='demand',generated_token_ids=[1],
                  stop_reason='eos',native_expert_sha256=hashlib.sha256(b'').hexdigest(),decode_steps=0))
            one=ref/'request';write(one/'metadata.json',dict(generated_token_ids=[1],stop_reason='eos',decode_steps=0))
            (one/'local.pwc').write_bytes(pack('x','math',[]))
            with patch.object(stream,'_read_completed',return_value={'checkpoint_manifest_sha256':checkpoint}), \
                 patch.object(reference,'request_folder',return_value=one):
                self.assertEqual(control._system_artifact(stage,ctx)['stream_identity'],ident)
                write(one/'metadata.json',dict(generated_token_ids=[2],stop_reason='eos'))
                with self.assertRaisesRegex(ValueError,'generation'):control._system_artifact(stage,ctx)

    def test_timing_is_bound_to_current_attempt_and_recovery_position(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder);path=directory/'attempt_timing'/'unique.json'
            setup=directory/'setup'/'unique.json';write(setup,{'model_setup':'actual'})
            timing={'identity':'ident','arm':'local','completed':1600,'reference_scope':'main',
                    'stream_id':'main:order','attempt_setup_path':str(setup),'attempt_setup_sha256':control.sha_file(setup)}
            write(path,timing)
            artifact={'path':str(directory/'stream.json'),'requests':1600,'stream_identity':'ident'}
            stage={'arm':'local','scope':'main'};job={'stream_id':'main:order'}
            hint={'attempt_timing_path':str(path),'attempt_timing_sha256':control.sha_file(path),
                  'start_position':80,'end_position':1600,'checkpoint_restores_this_attempt':1,
                  'prior_attempt_timings':{},'attempt_setup_path':str(setup),
                  'attempt_setup_sha256':control.sha_file(setup)}
            evidence=control._timing_evidence(stage,hint,job,artifact)
            self.assertEqual(evidence['start_position'],80)
            self.assertIn('not measured',evidence['interrupted_unsealed_time'])
            with self.assertRaises(ValueError):
                control._timing_evidence(stage,dict(hint,checkpoint_restores_this_attempt=0),job,artifact)
            write(path,dict(timing,completed=1599))
            with self.assertRaises(ValueError):control._timing_evidence(stage,hint,job,artifact)

    def test_unfinished_setup_can_resume_but_unidentified_block_cannot(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/'stream';(root/'setup').mkdir(parents=True)
            write(root/'setup'/'evidence.json',{'setup':'not complete'})
            self.assertEqual(control._current_sealed_position(root,{}),0)
            (root/'block-0000-0080').mkdir()
            with self.assertRaisesRegex(ValueError,'Unidentified'):
                control._current_sealed_position(root,{})

    def test_real_controller_owner_is_consumable_by_report(self):
        from . import paper1600_report as report
        with TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'results';ex=base/'execution'
            stage={'id':'main_local','kind':'system','scope':'main','arm':'local','run_id':'main_once','cold':False}
            ctx={'config_sha256':'cfg','source_identity':'src','evaluation':{'evaluation_sha256':'eval',
                 'streams':{'main':{'order_sha256':'order'}}}}
            directory=root/'system'/'main'/'main_once'/'local'
            cfg={'identity':'streamid','request_count':1,'binding':{'stream_id':'main:order','config_sha256':'cfg'}}
            write(directory/'stream.json',cfg)
            artifact={'path':str(directory/'stream.json'),'sha256':control.sha_file(directory/'stream.json'),
                      'stream_identity':'streamid','requests':1,'commit_sha256':[]}
            setup=directory/'setup'/'one.json';write(setup,{'model_setup':'actual'})
            timing=directory/'attempt_timing'/'one.json'
            write(timing,{'identity':'streamid','arm':'local','completed':1,'reference_scope':'main',
                          'stream_id':'main:order','attempt_setup_path':str(setup),'attempt_setup_sha256':control.sha_file(setup)})
            ident=control.digest({'stage':stage,'config':'cfg','source':'src'})
            hint=ex/'tmp'/'hint.json';write(hint,{'nonce':'n','identity':ident,'stage':'main_local',
                'resources_closed':True,'kind':'system','reference_scope':'main','stream_id':'main:order',
                'arm':'local','completed':1,'attempt_timing_path':str(timing),
                'attempt_timing_sha256':control.sha_file(timing),'start_position':0,'end_position':1,
                'checkpoint_restores_this_attempt':0,'prior_attempt_timings':{},
                'attempt_setup_path':str(setup),'attempt_setup_sha256':control.sha_file(setup)})
            job=ex/'jobs'/'job.json';write(job,{'controller_stage':stage,'config_sha256':'cfg','identity':ident,
                'completion_hint':str(hint),'attempt_nonce':'n','stream_id':'main:order','reference_scope':'main',
                'arm':'local','run_id':'main_once'})
            attempt=ex/'guard'/'attempts'/'trial';attempt.mkdir(parents=True);(attempt/'worker.log').write_text('worker')
            with patch.object(control,'ROOT',root),patch.object(control,'EXECUTION',ex),patch.object(control,'budget'), \
                 patch.object(control,'make_job',return_value={'config_sha256':'cfg'}), \
                 patch.object(control,'_attempt',return_value={'terminal.json':'terminal'}), \
                 patch.object(control,'_artifact',return_value=artifact):
                owner=control.accept(stage,ctx,attempt,job);path=root/'owners'/'main_local.json'
                observed=report._owner({'owner':str(path),'owner_sha256':control.sha_file(path),
                    'directory':str(directory)},cfg,'main','full','local','src')
                self.assertEqual(observed,owner)

    def test_report_manifest_requires_actual_diagnostic_owners(self):
        from . import paper1600_diagnostic_control
        with TemporaryDirectory() as tmp, patch.object(control,'ROOT',Path(tmp)):
            root=Path(tmp);write(root/'config.json',{'ok':True})
            ctx={'config_sha256':control.sha_file(root/'config.json'),
                 'evaluation':{'streams':{s:{'path':'/unused','rows_sha256':'sha'} for s in control.SCOPES}}}
            for stage in control.stages():
                if stage['kind'] not in ('reference','system'):continue
                d=root/'fake'/stage['id']
                write(root/'owners'/(stage['id']+'.json'),{'stage':stage,'stream_directory':str(d),
                      'artifact':{'sha256':'resultsha'}})
            with patch.object(control,'verify_owner',return_value=True), \
                 patch.object(paper1600_diagnostic_control,'verify_owner',return_value=False) as verify:
                with self.assertRaisesRegex(ValueError,'accepted diagnostic'):control.report_manifest(ctx)
                for arm in control.ARMS:
                    stage={'kind':'diagnostic','scope':'ablation16','arm':arm,'run_id':'diagnostic'}
                    write(root/'owners'/('diagnostic_'+arm+'.json'),{'stage':stage,
                          'stream_directory':str(root/'diag'/arm),'config_sha256':ctx['config_sha256']})
                verify.return_value=True
                manifest=control.report_manifest(ctx)
                self.assertEqual(set(manifest['reference']),set(control.SCOPES))
                self.assertEqual(set(manifest['system']['repeat80']),{'0','1','2'})
                self.assertEqual(set(manifest['system']['repeat80']['1']),set(control.ARMS))
                self.assertEqual(set(manifest['diagnostic']),set(control.ARMS))

    def test_report_cannot_publish_without_profile_verifier(self):
        from . import paper1600_report as report
        with patch.object(control,'profile_manifest',side_effect=RuntimeError('profile unavailable')), \
             patch.object(report,'publish') as publish:
            with self.assertRaisesRegex(RuntimeError,'profile unavailable'):control.report_stage({})
            publish.assert_not_called()

    def test_report_cannot_publish_until_it_can_verify_profile(self):
        from . import paper1600_report as report
        with patch.object(control,'profile_manifest',return_value={'demand':{}}), \
             patch.object(report,'manifest_contract',return_value={'schema':'old'}), \
             patch.object(report,'publish') as publish:
            with self.assertRaisesRegex(ValueError,'does not yet verify profiler'):control.report_stage({})
            publish.assert_not_called()

    def test_system_worker_configures_once_before_torch_then_runs_real_entry(self):
        from . import local_single_thread_worker, paper1600_system_worker
        events=[]
        with TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'results';execution=base/'execution'
            job=execution/'jobs'/'job.json';hint=execution/'tmp'/'done.json'
            stage={'id':'main_local','kind':'system','scope':'main','arm':'local','run_id':'main_once','cold':False}
            value={'controller_stage':stage,'lease_path':'lease','arm':'local','run_id':'main_once',
                   'reference_scope':'main','stream_id':'main:order','identity':'i','attempt_nonce':'n',
                   'completion_hint':str(hint)}
            write(job,value)
            torch=types.ModuleType('torch');torch.set_num_threads=lambda n:events.append(('threads',n))
            torch.cuda=types.SimpleNamespace(synchronize=lambda:events.append(('synchronize',)))
            def configure(value):events.append(('configure',value['threads']))
            def real_entry(actual,guard):
                events.append(('system_run',actual['stream_id']));guard()
                setup=root/'system'/'main'/'main_once'/'local'/'setup'/'one.json'
                write(setup,{'model_setup':'actual'})
                timing=root/'system'/'main'/'main_once'/'local'/'attempt_timing'/'one.json'
                write(timing,{'identity':'stream','completed':1,'attempt_setup_path':str(setup),
                              'attempt_setup_sha256':control.sha_file(setup)})
                return {'arm':'local','reference_scope':'main','stream_id':'main:order','completed':1}
            with patch.object(control,'ROOT',root),patch.object(control,'EXECUTION',execution), \
                 patch.object(control,'check_lease',side_effect=lambda value:events.append(('lease',value))), \
                 patch.object(control,'budget'),patch.object(control,'_current_sealed_position',return_value=0), \
                 patch.object(local_single_thread_worker,'configure_environment',side_effect=configure), \
                 patch.object(paper1600_system_worker,'run',side_effect=real_entry),patch.dict(sys.modules,{'torch':torch}):
                control.worker(job,'system')
            self.assertEqual([x[0] for x in events].count('configure'),1)
            self.assertLess(events.index(('configure',1)),events.index(('threads',1)))
            self.assertLess(events.index(('threads',1)),events.index(('system_run','main:order')))
            self.assertEqual(json.loads(hint.read_text())['completed'],1)

    def test_user_entry_delegates_run_and_reports_unverified_status(self):
        from . import paper_wildchat
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'results';root.mkdir();ex=Path(tmp)/'execution';ex.mkdir()
            science={'complete':False,'stages':[{'id':'main_demand','state':'receipt_present_not_verified'}]}
            inactive=types.SimpleNamespace(stdout='inactive')
            with patch.object(paper_wildchat,'ROOT',root),patch.object(paper_wildchat,'EX',ex), \
                 patch.object(control,'status',return_value=science), \
                 patch('subprocess.run',return_value=inactive):
                value=paper_wildchat.status()
                self.assertEqual(value['scientific_controller'],science)
                self.assertFalse(value['result_complete'])
                self.assertEqual(value['gpu_science'],'receipt_present_not_verified')
            with patch.object(control,'run',return_value={'complete':False,'next_stage':'profile'}) as run, \
                 patch.object(sys,'argv',['paper_wildchat','run']),patch('builtins.print') as output:
                paper_wildchat.main();run.assert_called_once()
                self.assertEqual(json.loads(output.call_args.args[0])['next_stage'],'profile')
            for command in ('smoke','accuracy','system','report'):
                with patch.object(control,'run',return_value={'complete':False}) as run, \
                     patch.object(sys,'argv',['paper_wildchat',command]),patch('builtins.print'):
                    paper_wildchat.main();run.assert_called_once_with(until=command)


if __name__=='__main__':unittest.main()
