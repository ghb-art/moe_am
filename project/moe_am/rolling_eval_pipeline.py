"""Queue protected real-model smoke, count and timing after histories finish."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from .history_prediction import configure
from .local_single_pipeline import MODEL,REVISION
from .rolling_budget import EXECUTION,ROOT,budget
from .rolling_exit import installed
from .rolling_prefetch import guard_namespace,status


def run():
    from .rolling_eval_worker import folder,resume,schedule
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        budget(64<<20)
        input_path=ROOT/'requests.jsonl';sampling=read_json(ROOT/'sampling_audit.json')
        audit=read_json(ROOT/'input_audit.json');parity=read_json(ROOT/'equivalence'/'complete.json')
        if (not audit.get('passed') or audit['input_sha256']!=sha_file(input_path)
                or not parity.get('passed') or parity.get('events')!=80000):
            raise ValueError('Input or 80,000-event parity receipt is missing')
        histories={}
        for domain in ('gsm8k','math','code'):
            path=ROOT/'history'/domain/'release_complete.json';item=read_json(path)
            if not item.get('passed') or item.get('count')!=100:
                raise ValueError('A task history is not released: '+domain)
            histories[domain]=sha_file(path)
        names=('rolling_graph.py','rolling_state.py','rolling_state_live.py','rolling_actor.py','rolling_slots.py',
               'rolling_actor_parity.py','rolling_actor_parity_entry.py',
               'rolling_executor.py','rolling_observer.py','rolling_arbiter.py','rolling_arbiter_live.py',
               'rolling_sink.py','rolling_model.py','rolling_live_trial.py','rolling_eval_worker.py','rolling_eval_pipeline.py',
               'rolling_eval_entry.py','rolling_artifacts.py','rolling_metrics.py','rolling_report.py',
               'rolling_budget.py','rolling_exit.py','rolling_shared_observation.py','local_single_graph.py','local_single_graph_kernels.py',
               'local_single_fused.py','local_single_fused_stage.py','local_single_final_adapter.py',
               'local_prefetch_13g_runtime_v2.py','local_prefetch_13g_pinned.py','gamma_async_lifecycle.py',
               'gamma_13g_dispatch_v2.py','deepseek_segmented_cache_adapter.py','expert_cache_runtime.py',
               'local_single_graph_live.py','local_single_packet.py','noextra_precision.py',
               'history_capture_v2.py','joint_adapters.py','collector.py','persistent_expert_slots.py')
        source_root=Path(__file__).parent
        tests=['tests.test_rolling_data','tests.test_rolling_exit','tests.test_rolling_state',
               'tests.test_rolling_slots','tests.test_rolling_arbiter','tests.test_rolling_live',
               'tests.test_rolling_capture','tests.test_rolling_actor','tests.test_rolling_state_live','tests.test_rolling_metrics',
               'tests.test_rolling_artifacts','tests.test_rolling_schedule','tests.test_rolling_report',
               'tests.test_rolling_shared_observation']
        common={'requests_sha256':sha_file(input_path),'parity_sha256':sha_file(ROOT/'equivalence'/'complete.json'),
                'history_release_sha256':histories,'model_revision':REVISION,'seed':17,
                'history_config_sha256':sha_file(ROOT/'history_run_config.json'),
                'history_observation_sha256':sha_file(ROOT/'history_shared_observation.json'),
                'model_verification_sha256':sha_file(MODEL/'.moe_am_verified.json'),
                'precision_settings_sha256':sha_file(Path('/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json')),
                'sources':{name:sha_file(source_root/name) for name in names},
                'tests':{name:sha_file(source_root.parent/(name.replace('.','/')+'.py')) for name in tests}}
        config=ROOT/'evaluation'/'run_config.json';identity=digest(common)
        if config.exists():
            if read_json(config).get('identity')!=identity:raise ValueError('Frozen evaluation sources changed')
        else:atomic_json(config,{'identity':identity,'binding':common,'created_at':now()})
        result=subprocess.run([sys.executable,'-m','unittest',*tests,'-q'],capture_output=True,text=True,timeout=120)
        atomic_json(ROOT/'evaluation'/'cpu_contracts.json',{'passed':result.returncode==0,
            'stdout':result.stdout,'stderr':result.stderr,'identity':identity,'at':now()})
        if result.returncode:raise RuntimeError('Evaluation CPU contracts failed')
        rows=[json.loads(line) for line in input_path.read_text().splitlines() if line]
        def stage_id(stage,domain):return digest({'experiment':identity,'stage':stage,'dataset':domain})
        def verify_actor_parity(expected_identity):
            path=ROOT/'actor_parity'/'complete.json';value=read_json(path)
            traces=value.get('binding',{}).get('source',{}).get('traces',{})
            items=[read_json(p) for p in sorted((ROOT/'actor_parity'/'requests').glob('*.json'))]
            if (value.get('passed') is not True or value.get('identity')!=expected_identity
                    or value.get('events')!=80000 or value.get('requests')!=50 or len(items)!=50
                    or len(traces)!=50 or {x.get('id') for x in items}!=set(traces)
                    or any(x.get('passed') is not True or x.get('identity')!=expected_identity
                           or x.get('events')!=1600 or x.get('trace_sha256')!=traces.get(x.get('id'))
                           for x in items)):
                raise ValueError('Actor parity request evidence differs')
            return value
        def selected_smoke(expected,details):
            qualified=details.get('smoke_qualified_ids');skipped=details.get('smoke_skipped_ids')
            if (not isinstance(qualified,list) or len(qualified)!=2 or len(set(qualified))!=2
                    or not isinstance(skipped,list) or len(skipped)!=len(set(skipped))
                    or set(qualified)&set(skipped)):
                raise ValueError('Smoke selection receipt is invalid')
            ids=list(dict.fromkeys(row['id'] for row,_,_ in expected))
            if not (set(qualified)|set(skipped))<=set(ids):raise ValueError('Unexpected smoke request')
            wanted=[rid for rid in ids if rid not in set(skipped)][:2]
            if qualified!=wanted or any(ids.index(rid)>ids.index(qualified[-1]) for rid in skipped):
                raise ValueError('Smoke did not use the first two qualifying requests')
            return [(row,mode,rnd) for row,mode,rnd in expected
                    if row['id'] in qualified or (row['id'] in skipped and mode=='demand')]
        with guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            actor_identity=digest({'experiment':identity,'stage':'actor_parity'})
            actor_seal=ROOT/'actor_parity'/'release_complete.json'
            if actor_seal.exists():
                saved=read_json(actor_seal)
                if (saved.get('identity')!=actor_identity or saved.get('passed') is not True
                        or saved.get('events')!=80000):
                    raise ValueError('Prior actor parity has a different identity')
                if sha_file(ROOT/'actor_parity'/'complete.json')!=saved.get('report_sha256'):
                    raise ValueError('Actor parity report hash changed')
                verify_actor_parity(actor_identity)
            else:
                while True:
                    nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('actor_parity_'+nonce+'.json')
                    job={'stage':'actor_parity','identity':actor_identity,'revision':REVISION,
                         'lease_path':str(monitor.path),'model_path':str(MODEL),'output_dir':str(ROOT),
                         'attempt_nonce':nonce,'completion_hint':str(hint)}
                    job_path=EXECUTION/'tmp'/('actor_parity_job_'+nonce+'.json');atomic_json(job_path,job)
                    status('waiting_actor_parity_gpu',identity=actor_identity)
                    try:
                        with installed(guard,EXECUTION/('actor_parity_exit_'+nonce+'.json'),
                            lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                            nonce=nonce,identity=actor_identity,stage='actor_parity'):
                            attempt=guard.run_gpu_container(monitor,
                                ['python3','-m','moe_am.rolling_actor_parity_entry','--job',str(job_path)],
                                label='rolling-actor-parity')
                        release=read_json(attempt/'release.json');finished=read_json(attempt/'complete.json')
                        result=verify_actor_parity(actor_identity)
                        if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                                or not finished.get('passed') or result.get('passed') is not True
                                or result.get('identity')!=actor_identity or result.get('events')!=80000
                                or result.get('mismatches')!=0):
                            raise RuntimeError('Actor parity or GPU release was not verified')
                        atomic_json(actor_seal,{'passed':True,'identity':actor_identity,'events':80000,
                            'attempt':str(attempt),'report_sha256':sha_file(ROOT/'actor_parity'/'complete.json'),
                            'completed_at':now()})
                        break
                    except BusinessBusy:monitor.rearm()
                    except BaseException as error:
                        status('actor_parity_failed',identity=actor_identity,error=repr(error));raise
            for stage in ('smoke','audit','count','timing'):
                for domain in ('gsm8k','math','code'):
                    stage_identity=stage_id(stage,domain)
                    domain_rows=[r for r in rows if r['dataset']==domain and r['role']=='evaluation']
                    expected=schedule(stage,domain_rows,sampling['timing_request_ids'][domain],domain,
                                      audit_ids=sampling['audit_request_ids'][domain])
                    seal=ROOT/'evaluation'/stage/domain/'release_complete.json'
                    if seal.exists():
                        saved=read_json(seal)
                        if stage=='smoke':expected=selected_smoke(expected,saved)
                        if (saved.get('identity')!=stage_identity or saved.get('passed') is not True
                                or saved.get('trials')!=len(expected)):
                            raise ValueError('Prior evaluation stage has a different identity')
                        for row,mode,round_index in expected:
                            item_id=digest([stage_identity,stage,domain,row['id'],mode,round_index])
                            if resume(folder(stage,domain,row['id'],mode,round_index),item_id,row['id'],mode) is None:
                                raise ValueError('Completed stage lost a request receipt')
                        continue
                    while True:
                        nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('eval_'+nonce+'.json')
                        job={'stage':stage,'dataset':domain,'identity':stage_identity,'revision':REVISION,
                             'lease_path':str(monitor.path),'model_path':str(MODEL),'output_dir':str(ROOT),
                             'attempt_nonce':nonce,'completion_hint':str(hint),
                             'count_identity':stage_id('count',domain)}
                        job_path=EXECUTION/'tmp'/('eval_job_'+nonce+'.json');atomic_json(job_path,job)
                        status('waiting_evaluation_gpu',dataset=domain,stage=stage,identity=stage_identity)
                        try:
                            with installed(guard,EXECUTION/('eval_exit_'+nonce+'.json'),
                                lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                                nonce=nonce,identity=stage_identity,stage=stage):
                                attempt=guard.run_gpu_container(monitor,
                                    ['python3','-m','moe_am.rolling_eval_entry','--job',str(job_path)],
                                    label='rolling-eval-'+stage+'-'+domain)
                            release=read_json(attempt/'release.json');finished=read_json(attempt/'complete.json')
                            report=read_json(ROOT/'evaluation'/stage/domain/'complete.json')
                            if stage=='smoke':expected=selected_smoke(expected,report)
                            if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                                    or not finished.get('passed') or not report.get('passed')
                                    or report.get('identity')!=stage_identity or report.get('trials')!=len(expected)):
                                raise RuntimeError('Evaluation or GPU release was not verified')
                            atomic_json(seal,{'passed':True,'identity':stage_identity,'attempt':str(attempt),
                                'trials':len(expected),'report_sha256':sha_file(ROOT/'evaluation'/stage/domain/'complete.json'),
                                'smoke_qualified_ids':report.get('smoke_qualified_ids'),
                                'smoke_skipped_ids':report.get('smoke_skipped_ids'),
                                'completed_at':now()})
                            break
                        except BusinessBusy:monitor.rearm()
                        except BaseException as error:
                            status('evaluation_failed',dataset=domain,stage=stage,identity=stage_identity,error=repr(error))
                            raise
        # Analysis is CPU-only and explicitly restricted to two available CPUs.
        from .rolling_report import run as report
        affinity=os.sched_getaffinity(0)
        try:
            if len(affinity)>2:os.sched_setaffinity(0,set(sorted(affinity)[:2]))
            status('summarizing',identity=identity)
            result=report()
        finally:os.sched_setaffinity(0,affinity)
        status('complete',identity=identity,report=str(ROOT/'report'/'summary.md'))
        return result


if __name__=='__main__':run()
