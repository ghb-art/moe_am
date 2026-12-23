"""Audited entry point for the causal mechanism comparison (in development)."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil

from .common import atomic_json,now,read_json,sha_file,digest,BusinessBusy

ROOT=Path('/opt/moe/data/results/deepseek_mechanism_comparison_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_mechanism_comparison_v1')
PROJECT=Path('/opt/moe/project')
REV='604d5664dddd88a0433dbae533b7fe9472482de0'
SOURCES=('moe_am/mechanism_comparison.py','moe_am/mechanism_audit_worker.py',
         'moe_am/mechanism_preflight.py','moe_am/mechanism_core.py',
         'moe_am/mechanism_reference.py','moe_am/mechanism_metrics.py','tests/test_mechanism_core.py')


def status():
    p=ROOT/'status.json';result=read_json(p) if p.exists() else {'phase':'not_started'}
    result['cpu_contract_receipt']=(ROOT/'cpu_contracts.json').is_file()
    result['data_audit_manifest']=(ROOT/'audit/trace_manifest.json').is_file()
    result['new_m1_reproduction']=(ROOT/'m1_reproduce/complete.json').is_file()
    result['m1_requests_complete']=len(list((ROOT/'m1_reproduce/requests').glob('*.json')))
    result['accuracy_requests_complete']=len(list((ROOT/'accuracy/requests').glob('*/complete.json')))
    result['accuracy_complete']=(ROOT/'accuracy/complete.json').is_file()
    result['benchmark_complete']=(ROOT/'benchmark/complete.json').is_file()
    result['benchmark_trials_complete']=len(list((ROOT/'benchmark/trials').glob('*.json')))
    print(json.dumps(result,ensure_ascii=False))


def audit():
    from . import dali_accuracy
    from .history_prediction import configure
    from .c4_guarded_docker_v1 import run_cpu_container
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    assert_host_io_cap()
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'audit/trace_manifest.json'
    if manifest.exists():raise ValueError('Audit already exists; verify before reuse')
    # Freeze this audit's source identity. The later experiment must separately
    # freeze its complete implementation before writing scientific results.
    snapshots={}
    for name in SOURCES:
        source=PROJECT/name;target=ROOT/'audit/source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        snapshots[name]=sha_file(source)
    atomic_json(ROOT/'audit/source_snapshot.json',{'created_at':now(),'sources':snapshots,
        'note':'Audit-stage snapshot only; not the final scientific code identity.'})
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);guard.run_budget(output=ROOT,execution=EXECUTION,additional=4<<20)
            atomic_json(ROOT/'status.json',{'phase':'waiting_data_audit','updated_at':now()})
            argv=['python3','-m','moe_am.mechanism_audit_worker','--lease',str(monitor.path)]
            attempt=run_cpu_container(monitor,argv,label='mechanism-data-audit')
            release=read_json(attempt/'release.json')
            if not release.get('released') or not manifest.exists():raise RuntimeError('Audit incomplete or resources not released')
            receipt={'passed':True,'manifest_sha256':sha_file(manifest),'attempt':str(attempt),
                     'log_sha256':sha_file(attempt/'worker.log'),'release_sha256':sha_file(attempt/'release.json')}
            atomic_json(ROOT/'audit/complete.json',receipt)
            atomic_json(ROOT/'status.json',{'phase':'data_audit_passed','updated_at':now()})
            print(json.dumps(receipt,ensure_ascii=False))
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'data_audit_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def reproduce_m1():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    aud=read_json(ROOT/'audit/complete.json');manifest=ROOT/'audit/trace_manifest.json'
    if not aud.get('passed') or aud['manifest_sha256']!=sha_file(manifest):raise ValueError('Data audit not valid')
    contracts=read_json(ROOT/'cpu_contracts.json')
    for name,wanted in contracts['sources'].items():
        if sha_file(name)!=wanted:raise ValueError('Contract-tested source changed: '+name)
    if (ROOT/'m1_reproduce/complete.json').exists():raise ValueError('M1 reproduction already committed')
    sources=['/opt/moe/project/moe_am/'+x for x in ('mechanism_m1_worker.py','gamma_gc_worker_v1.py',
        'gamma_fullgpu_tail_v1.py','gamma_async_experiment.py','local_single_graph_serial.py')]
    hashes={path:sha_file(path) for path in sources}
    config={'revision':REV,'data_manifest_sha256':sha_file(manifest),'sources':hashes,
        'source_sha256':hashes,'old_joint_receipt_sha256':sha_file('/opt/moe/data/results/deepseek_local_split_v1/accuracy/complete.json'),
        'scope':'50 requests, 25 layers, gamma-only, old GPU M1', 'events':80000}
    config['identity']=digest(config);path=ROOT/'m1_reproduce/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen M1 configuration changed')
    atomic_json(path,config)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=8<<20)
                atomic_json(ROOT/'status.json',{'phase':'waiting_m1_gpu','updated_at':now(),'identity':config['identity']})
                monitor.wait(gpu=True)
                job={'identity':config['identity'],'stage':'reproduce','model_path':str(MODEL),'model_revision':REV,
                     'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                jobpath=EXECUTION/'jobs/m1_reproduce.json';jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                atomic_json(ROOT/'status.json',{'phase':'m1_reproduce_running','updated_at':now(),'identity':config['identity']})
                try:
                    with installed(guard,EXECUTION/'m1_gpu_release.json',lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_m1_worker','--job',str(jobpath)],label='mechanism-m1')
                    release=read_json(attempt/'release.json')
                    if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                        raise RuntimeError('M1 GPU release not verified')
                    done=read_json(ROOT/'m1_reproduce/complete.json')
                    if not done.get('passed') or done['identity']!=config['identity'] or done['events']!=80000:
                        raise RuntimeError('M1 reproduction not complete')
                    atomic_json(ROOT/'status.json',{'phase':'m1_reproduce_complete','updated_at':now(),'identity':config['identity']})
                    return
                except BusinessBusy:
                    if (ROOT/'m1_reproduce/complete.json').exists():raise RuntimeError('Completed M1 needs manual release audit')
                    monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'m1_reproduce_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def prepare_anchors():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    m1=read_json(ROOT/'m1_reproduce/complete.json')
    if not m1.get('passed') or m1.get('events')!=80000:raise ValueError('M1 reproduction is incomplete')
    sources=['/opt/moe/project/moe_am/'+x for x in ('mechanism_anchor_worker.py','history_capture_v2.py','history_evaluation.py')]
    hashes={path:sha_file(path) for path in sources}
    config={'revision':REV,'seed':17,'layers':list(range(2,27)),'anchors_per_layer':32,
            'data_manifest_sha256':sha_file(ROOT/'audit/trace_manifest.json'),
            'm1_receipt_sha256':sha_file(ROOT/'m1_reproduce/complete.json'),'source_sha256':hashes}
    config['identity']=digest(config);path=ROOT/'anchors/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen anchor configuration changed')
    if (ROOT/'anchors/complete.json').exists():
        done=read_json(ROOT/'anchors/complete.json')
        if (done.get('identity')!=config['identity'] or not done.get('passed')
                or sha_file(ROOT/'anchors/reference.safetensors')!=done['reference_sha256']):
            raise ValueError('Anchor receipt changed')
        return
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    snap=ROOT/'anchors/source_snapshot';snap.mkdir(exist_ok=True)
    for source in sources:
        target=snap/Path(source).name
        if target.exists() and sha_file(target)!=hashes[source]:raise ValueError('Anchor source snapshot changed')
        if not target.exists():shutil.copy2(source,target)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=8<<20)
                atomic_json(ROOT/'status.json',{'phase':'waiting_anchors_gpu','updated_at':now(),'identity':config['identity']})
                monitor.wait(gpu=True)
                job={'identity':config['identity'],'stage':'anchors','model_path':str(MODEL),'model_revision':REV,
                     'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                jobpath=EXECUTION/'jobs/anchors.json';jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                atomic_json(ROOT/'status.json',{'phase':'anchors_running','updated_at':now(),'identity':config['identity']})
                try:
                    with installed(guard,EXECUTION/'anchors_gpu_release.json',lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_anchor_worker','--job',str(jobpath)],label='mechanism-anchors')
                    release=read_json(attempt/'release.json')
                    if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                        raise RuntimeError('Anchor GPU release not verified')
                    done=read_json(ROOT/'anchors/complete.json')
                    if not done.get('passed') or done['identity']!=config['identity'] or sha_file(ROOT/'anchors/reference.safetensors')!=done['reference_sha256']:
                        raise RuntimeError('Anchor preparation not complete')
                    atomic_json(ROOT/'status.json',{'phase':'anchors_complete','updated_at':now(),'identity':config['identity']})
                    return
                except BusinessBusy:
                    if (ROOT/'anchors/complete.json').exists():raise RuntimeError('Completed anchors need manual release audit')
                    monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'anchors_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def smoke():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    anchors=read_json(ROOT/'anchors/complete.json')
    if not anchors.get('passed') or sha_file(ROOT/'anchors/reference.safetensors')!=anchors['reference_sha256']:
        raise ValueError('Anchor reference not verified')
    source_names=('moe_am/mechanism_gpu_smoke_worker.py','moe_am/mechanism_gpu.py','moe_am/mechanism_core.py',
        'moe_am/mechanism_reference.py','moe_am/mechanism_metrics.py','moe_am/mechanism_tables.py',
        'moe_am/mechanism_statistics.py','moe_am/mechanism_window_index.py','moe_am/mechanism_windows_gpu.py',
        'tests/test_mechanism_core.py','tests/test_mechanism_tables.py','tests/test_mechanism_window_index.py',
        'tests/test_mechanism_windows_gpu.py','tests/test_mechanism_statistics.py')
    hashes={str(PROJECT/name):sha_file(PROJECT/name) for name in source_names}
    config={'revision':REV,'m1_receipt_sha256':sha_file(ROOT/'m1_reproduce/complete.json'),
            'anchor_receipt_sha256':sha_file(ROOT/'anchors/complete.json'),'source_sha256':hashes}
    config['identity']=digest(config);path=ROOT/'smoke/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen smoke configuration changed')
    if (ROOT/'smoke/complete.json').exists():
        d=read_json(ROOT/'smoke/complete.json')
        if not d.get('passed') or d['identity']!=config['identity']:raise ValueError('Smoke receipt differs')
        return
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=8<<20)
                atomic_json(ROOT/'status.json',{'phase':'waiting_smoke_gpu','updated_at':now(),'identity':config['identity']})
                monitor.wait(gpu=True)
                job={'identity':config['identity'],'stage':'smoke','model_path':str(MODEL),'model_revision':REV,
                     'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                jobpath=EXECUTION/'jobs/smoke.json';jobpath.parent.mkdir(parents=True,exist_ok=True);atomic_json(jobpath,job)
                atomic_json(ROOT/'status.json',{'phase':'smoke_running','updated_at':now(),'identity':config['identity']})
                try:
                    with installed(guard,EXECUTION/'smoke_gpu_release.json',lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_gpu_smoke_worker','--job',str(jobpath)],label='mechanism-smoke')
                    release=read_json(attempt/'release.json')
                    if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                        raise RuntimeError('Smoke GPU release not verified')
                    done=read_json(ROOT/'smoke/complete.json')
                    if not done.get('passed') or done['identity']!=config['identity']:raise RuntimeError('GPU smoke not complete')
                    atomic_json(ROOT/'status.json',{'phase':'smoke_complete','updated_at':now(),'identity':config['identity']})
                    return
                except BusinessBusy:
                    if (ROOT/'smoke/complete.json').exists():raise RuntimeError('Completed smoke needs release audit')
                    monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'smoke_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def method_smoke():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    first=read_json(ROOT/'smoke/complete.json');oldconfig=read_json(ROOT/'smoke/config.json')
    gpu_path=str(PROJECT/'moe_am/mechanism_gpu.py')
    if (not first.get('passed') or first['identity']!=oldconfig['identity']
            or sha_file(gpu_path)!=oldconfig['source_sha256'][gpu_path]):
        raise ValueError('Numerical projection smoke missing or GPU helper changed')
    source_names=('mechanism_method_smoke_worker.py','mechanism_session.py','mechanism_feature_bank.py',
                  'mechanism_gpu.py','mechanism_core.py','mechanism_reference.py','mechanism_metrics.py',
                  'mechanism_tables.py','mechanism_statistics.py','mechanism_window_index.py',
                  'mechanism_windows_gpu.py','mechanism_strategies.py')
    paths=[PROJECT/'moe_am'/name for name in source_names]
    paths += [PROJECT/'tests'/name for name in ('test_mechanism_core.py','test_mechanism_tables.py',
        'test_mechanism_window_index.py','test_mechanism_windows_gpu.py','test_mechanism_strategies.py','test_mechanism_statistics.py')]
    config={'revision':REV,'m1_receipt_sha256':sha_file(ROOT/'m1_reproduce/complete.json'),
            'anchor_receipt_sha256':sha_file(ROOT/'anchors/complete.json'),
            'projection_smoke_sha256':sha_file(ROOT/'smoke/complete.json'),
            'source_sha256':{str(p):sha_file(p) for p in paths}}
    config['identity']=digest(config);path=ROOT/'method_smoke/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen method smoke configuration changed')
    if (ROOT/'method_smoke/complete.json').exists():
        d=read_json(ROOT/'method_smoke/complete.json')
        if not d.get('passed') or d['identity']!=config['identity']:raise ValueError('Method smoke differs')
        return
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    for source in paths:
        dest=ROOT/'method_smoke/source_snapshot'/source.relative_to(PROJECT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha_file(dest)!=config['source_sha256'][str(source)]:raise ValueError('Snapshot differs')
        if not dest.exists():shutil.copy2(source,dest)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=8<<20)
                atomic_json(ROOT/'status.json',{'phase':'waiting_method_smoke_gpu','updated_at':now(),'identity':config['identity']})
                monitor.wait(gpu=True)
                job={'identity':config['identity'],'stage':'smoke','model_path':str(MODEL),'model_revision':REV,
                     'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                jobpath=EXECUTION/'jobs/method_smoke.json';atomic_json(jobpath,job)
                atomic_json(ROOT/'status.json',{'phase':'method_smoke_running','updated_at':now(),'identity':config['identity']})
                try:
                    with installed(guard,EXECUTION/'method_smoke_gpu_release.json',lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_method_smoke_worker','--job',str(jobpath)],label='mechanism-method-smoke')
                    release=read_json(attempt/'release.json')
                    if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                        raise RuntimeError('Method smoke GPU release not verified')
                    done=read_json(ROOT/'method_smoke/complete.json')
                    if not done.get('passed') or done['identity']!=config['identity']:raise RuntimeError('Method smoke incomplete')
                    atomic_json(ROOT/'status.json',{'phase':'method_smoke_complete','updated_at':now(),'identity':config['identity']})
                    return
                except BusinessBusy:
                    if (ROOT/'method_smoke/complete.json').exists():raise RuntimeError('Completed smoke needs release audit')
                    monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'method_smoke_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def accuracy():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    smoke_data=read_json(ROOT/'method_smoke/complete.json');smoke_config=read_json(ROOT/'method_smoke/config.json')
    if not smoke_data.get('passed') or smoke_data['identity']!=smoke_config['identity']:
        raise ValueError('Full mechanism smoke did not pass')
    for name,wanted in smoke_config['source_sha256'].items():
        if sha_file(name)!=wanted:raise ValueError('Mechanism source changed since smoke: '+name)
    probe=read_json(ROOT/'storage_probe/complete.json');audit=read_json(ROOT/'storage_probe/events.audit.json')
    compact=ROOT/'storage_probe/events.parquet'
    if (not probe.get('passed') or not audit.get('passed') or not audit.get('decoded_event_equality')
            or sha_file(compact)!=audit['output_sha256'] or sha_file(ROOT/'storage_probe/events.audit.json')!=probe['audit_sha256']):
        raise ValueError('Compact storage round-trip not verified')
    from .gamma_gc_budget_guard_v1 import tree_bytes
    current_config=ROOT/'accuracy/config.json'
    compact_run=current_config.exists() and read_json(current_config).get('state_key_recorded') is True
    completed=len(list((ROOT/'accuracy/requests').glob('*/complete.json'))) if compact_run else 0
    projected=tree_bytes(ROOT)+tree_bytes(EXECUTION)+(50-completed)*compact.stat().st_size+(80<<20)
    if projected>512<<20:raise RuntimeError('Projected total including reports and timings exceeds 512 MiB')
    atomic_json(ROOT/'storage_probe/capacity_preflight.json',{'projected_bytes':projected,'completed_compact_requests':completed,
        'per_request_sample_bytes':compact.stat().st_size,'report_timing_reserve_bytes':80<<20,'checked_at':now()})
    paths=[PROJECT/'moe_am/mechanism_accuracy_parquet_worker.py',PROJECT/'moe_am/mechanism_signed_metrics.py',
           PROJECT/'moe_am/mechanism_event_store.py',
           PROJECT/'tests/test_mechanism_signed_metrics.py']
    sources={**smoke_config['source_sha256'],**{str(p):sha_file(p) for p in paths}}
    config={'revision':REV,'seed':17,'targets':list(range(2,27)),
            'methods':['B0','B1','M1','M2H2','M2H4','M3','M4'],
            'm2h4_diagnostic':'all five nonidentity permutations of ages 1,2,3',
            'requests':50,'main_events_per_method':78750,'cold_events_per_method':1250,
            'history':'other document groups plus online committed u>=1',
            'route':'BF16 (z+m)+a then gamma-only target Gate',
            'event_storage':'lossless typed Parquet, original FP32 metric bits, Zstd',
            'state_key_recorded':True,
            'source_sha256':sources,'method_smoke_sha256':sha_file(ROOT/'method_smoke/complete.json'),
            'anchor_sha256':sha_file(ROOT/'anchors/reference.safetensors')}
    # Keep the abandoned text-encoding attempt intact under a separate name.
    old_path=ROOT/'accuracy';archive=ROOT/'accuracy_storage_v1'
    if old_path.exists() and (old_path/'config.json').exists() and not archive.exists():
        previous=read_json(old_path/'config.json')
        if previous.get('event_storage') is None:
            for name,wanted in smoke_config['source_sha256'].items():
                if previous['source_sha256'].get(name)!=wanted:raise ValueError('Previous scientific source differs')
            old_path.rename(archive)
    intermediate=ROOT/'accuracy_compact_before_state_key_v1'
    if old_path.exists() and (old_path/'config.json').exists() and not intermediate.exists():
        previous=read_json(old_path/'config.json')
        if previous.get('event_storage') is not None and not previous.get('state_key_recorded'):
            old_path.rename(intermediate)
    config['identity']=digest(config);path=ROOT/'accuracy/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen accuracy configuration changed')
    if (ROOT/'accuracy/complete.json').exists():
        data=read_json(ROOT/'accuracy/complete.json')
        if not data.get('passed') or data['identity']!=config['identity']:raise ValueError('Accuracy receipt changed')
        return
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    for source in sources:
        source=Path(source);dest=ROOT/'accuracy/source_snapshot'/source.relative_to(PROJECT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha_file(dest)!=sources[str(source)]:raise ValueError('Accuracy snapshot differs')
        if not dest.exists():shutil.copy2(source,dest)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL)
            while True:
                guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
                atomic_json(ROOT/'status.json',{'phase':'waiting_accuracy_gpu','updated_at':now(),'identity':config['identity']})
                monitor.wait(gpu=True)
                job={'identity':config['identity'],'stage':'accuracy','model_path':str(MODEL),'model_revision':REV,
                     'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                jobpath=EXECUTION/'jobs/accuracy.json';atomic_json(jobpath,job)
                atomic_json(ROOT/'status.json',{'phase':'accuracy_running','updated_at':now(),'identity':config['identity']})
                try:
                    with installed(guard,EXECUTION/'accuracy_gpu_release.json',lambda:guard.guard.running_allowed(monitor.state)):
                        attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_accuracy_parquet_worker','--job',str(jobpath)],label='mechanism-accuracy-parquet')
                    release=read_json(attempt/'release.json')
                    if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                        raise RuntimeError('Accuracy GPU release not verified')
                    done=read_json(ROOT/'accuracy/complete.json')
                    if not done.get('passed') or done['identity']!=config['identity'] or done['requests']!=50:
                        raise RuntimeError('Accuracy stage incomplete')
                    atomic_json(ROOT/'status.json',{'phase':'accuracy_complete','updated_at':now(),'identity':config['identity']})
                    return
                except BusinessBusy:
                    if (ROOT/'accuracy/complete.json').exists():raise RuntimeError('Completed accuracy needs release audit')
                    monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'accuracy_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def benchmark():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .gamma_fullgpu_exit_guard_v3 import installed
    assert_host_io_cap()
    accuracy_data=read_json(ROOT/'accuracy/complete.json');accuracy_config=read_json(ROOT/'accuracy/config.json')
    if not accuracy_data.get('passed') or accuracy_data['identity']!=accuracy_config['identity'] or accuracy_data['requests']!=50:
        raise ValueError('All accuracy requests must pass before benchmark')
    receipts=accuracy_data.get('receipts_sha256',{})
    if len(receipts)!=50:raise ValueError('Accuracy request receipts incomplete')
    for rid,wanted in receipts.items():
        base=ROOT/'accuracy/requests'/digest(rid)[:24];receipt=base/'complete.json';row=read_json(receipt)
        if (sha_file(receipt)!=wanted or not row.get('passed') or row['identity']!=accuracy_config['identity']
                or row['request_id']!=rid or sha_file(base/'events.parquet')!=row['events_sha256']):
            raise ValueError('Accuracy request receipt changed: '+rid)
    for name,wanted in accuracy_config['source_sha256'].items():
        if sha_file(name)!=wanted:raise ValueError('Accuracy source changed: '+name)
    worker=PROJECT/'moe_am/mechanism_benchmark_worker.py'
    sources={**accuracy_config['source_sha256'],str(worker):sha_file(worker)}
    config={'revision':REV,'seed':17,'layers':list(range(2,27)),
        'methods':['B0','B1','M1','M2H2','M2H4','M3','M4'],
        'requests':5,'rounds':3,'warmup_tokens':8,'consumer':'CPU',
        'placement':'one shared model and M1 historical index, each request has independent method session',
        'memory_caveat':'all methods include common full model, index and Graphs; not minimum deployment footprint',
        'accuracy_receipt_sha256':sha_file(ROOT/'accuracy/complete.json'),'source_sha256':sources}
    config['identity']=digest(config);path=ROOT/'benchmark/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen benchmark configuration changed')
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    for source in sources:
        source=Path(source);dest=ROOT/'benchmark/source_snapshot'/source.relative_to(PROJECT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and sha_file(dest)!=sources[str(source)]:raise ValueError('Benchmark snapshot differs')
        if not dest.exists():shutil.copy2(source,dest)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        for stage in ('benchmark_smoke','benchmark'):
            done_path=ROOT/stage/'complete.json'
            if done_path.exists():
                data=read_json(done_path)
                if not data.get('passed') or data['identity']!=config['identity']:raise ValueError('Benchmark stage changed')
                continue
            with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
                configure(monitor,ROOT,MODEL)
                while True:
                    guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
                    atomic_json(ROOT/'status.json',{'phase':'waiting_'+stage+'_gpu','updated_at':now(),'identity':config['identity']})
                    monitor.wait(gpu=True)
                    job={'identity':config['identity'],'stage':stage,'model_path':str(MODEL),'model_revision':REV,
                         'lease_path':str(monitor.path),'output_dir':str(ROOT),'execution_dir':str(EXECUTION)}
                    jobpath=EXECUTION/'jobs'/(stage+'.json');atomic_json(jobpath,job)
                    atomic_json(ROOT/'status.json',{'phase':stage+'_running','updated_at':now(),'identity':config['identity']})
                    try:
                        with installed(guard,EXECUTION/(stage+'_gpu_release.json'),lambda:guard.guard.running_allowed(monitor.state)):
                            attempt=guard.run_gpu_container(monitor,['python3','-m','moe_am.mechanism_benchmark_worker','--job',str(jobpath)],label='mechanism-'+stage)
                        release=read_json(attempt/'release.json')
                        if not release.get('released') or not release.get('gpu_release',{}).get('verified'):
                            raise RuntimeError('Benchmark GPU release not verified')
                        done=read_json(done_path)
                        if not done.get('passed') or done['identity']!=config['identity']:raise RuntimeError('Benchmark stage incomplete')
                        atomic_json(ROOT/'status.json',{'phase':stage+'_complete','updated_at':now(),'identity':config['identity']})
                        break
                    except BusinessBusy:
                        if done_path.exists():raise RuntimeError('Completed benchmark needs release audit')
                        monitor.rearm()
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'benchmark_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def report():
    from . import dali_accuracy
    from .history_prediction import configure
    from .local_first_rms_ab_cpu_guard_v1 import assert_host_io_cap
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    assert_host_io_cap()
    ad=read_json(ROOT/'accuracy/complete.json');bd=read_json(ROOT/'benchmark/complete.json')
    if not ad.get('passed') or not bd.get('passed'):raise ValueError('Accuracy and benchmark must complete')
    paths=[PROJECT/'moe_am'/name for name in ('mechanism_report_worker.py','mechanism_final_report.py',
        'mechanism_report_parquet.py','mechanism_event_store.py','mechanism_statistics.py')]
    paths += [PROJECT/'tests/test_mechanism_reporting.py',PROJECT/'tests/test_mechanism_statistics.py']
    config={'revision':REV,'accuracy_sha256':sha_file(ROOT/'accuracy/complete.json'),
            'benchmark_sha256':sha_file(ROOT/'benchmark/complete.json'),'source_sha256':{str(p):sha_file(p) for p in paths}}
    config['identity']=digest(config);path=ROOT/'report/config.json'
    if path.exists() and read_json(path)!=config:raise ValueError('Frozen report configuration changed')
    if (ROOT/'report/complete.json').exists():
        d=read_json(ROOT/'report/complete.json')
        if not d.get('passed') or d.get('identity')!=config['identity']:raise ValueError('Report receipt differs')
        for name,wanted in d['outputs'].items():
            if sha_file(ROOT/'report'/name)!=wanted:raise ValueError('Reported output changed')
        return
    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,config)
    for source in paths:
        target=ROOT/'report/source_snapshot'/source.relative_to(PROJECT)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha_file(target)!=config['source_sha256'][str(source)]:raise ValueError('Report snapshot differs')
        if not target.exists():shutil.copy2(source,target)
    old=dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT
    dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=ROOT,EXECUTION,512<<20
    try:
        with dali_accuracy.guard_namespace() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);guard.run_budget(output=ROOT,execution=EXECUTION,additional=32<<20)
            atomic_json(ROOT/'status.json',{'phase':'waiting_report','updated_at':now(),'identity':config['identity']})
            job={'identity':config['identity'],'lease_path':str(monitor.path)}
            jobpath=EXECUTION/'jobs/report.json';atomic_json(jobpath,job)
            attempt=run_cpu_container(monitor,['python3','-m','moe_am.mechanism_report_worker','--job',str(jobpath)],label='mechanism-report')
            release=read_json(attempt/'release.json');done=read_json(ROOT/'report/complete.json')
            if not release.get('released') or not done.get('passed') or done['identity']!=config['identity']:
                raise RuntimeError('Report stage incomplete')
            atomic_json(ROOT/'status.json',{'phase':'complete','updated_at':now(),'identity':config['identity']})
    except BaseException as exc:
        atomic_json(ROOT/'status.json',{'phase':'report_stopped','updated_at':now(),'error':repr(exc)})
        raise
    finally:dali_accuracy.ROOT,dali_accuracy.EXECUTION,dali_accuracy.LIMIT=old


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('audit','prepare','smoke','accuracy','benchmark','report','run','status'))
    command=p.parse_args().command
    if command=='status':return status()
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if command=='audit':audit()
        elif command=='prepare':
            if not (ROOT/'m1_reproduce/complete.json').exists():reproduce_m1()
            prepare_anchors()
        elif command=='smoke':
            if not (ROOT/'smoke/complete.json').exists():smoke()
            method_smoke()
        elif command=='accuracy':accuracy()
        elif command=='benchmark':benchmark()
        elif command=='report':report()
        else:
            if not (ROOT/'audit/complete.json').exists():audit()
            if not (ROOT/'m1_reproduce/complete.json').exists():reproduce_m1()
            prepare_anchors()
            if not (ROOT/'smoke/complete.json').exists():smoke()
            method_smoke();accuracy();benchmark();report()


if __name__=='__main__':main()
