"""Run raw a/m temporal statistics after the Qwen campaign is fully complete."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import time
import unittest

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file
from . import temporal_spec as s

TESTS=('tests.test_temporal_data','tests.test_temporal_stats','tests.test_temporal_report',
       'tests.test_temporal_pipeline')
FILES=('temporal_spec.py','temporal_data.py','temporal_stats.py','temporal_report.py','deepseek_temporal.py')
DEPENDENCIES=('history_capture_v2.py','history_v2_contract.py','joint_collector.py','joint_adapters.py',
    'collector.py','adapters.py','common.py','history_data.py','history_data_v2.py','prompts.py',
    'gamma_async_guard.py','qwen36_exit_control.py')
FONT=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')


def source_files():
    root=Path('/opt/moe/project')
    return [root/'moe_am'/n for n in (*FILES,*DEPENDENCIES)]+[root/(n.replace('.','/')+'.py') for n in TESTS]


def sources():return {str(p):sha_file(p) for p in source_files()}


def status(phase=None,**fields):
    if phase is not None:
        atomic_json(s.ROOT/'status.json',{'phase':phase,'at':now(),**fields})
    value=read_json(s.ROOT/'status.json') if (s.ROOT/'status.json').exists() else {'phase':'not_started'}
    value['new_requests_collected']=len(list((s.ROOT/'new/trace_metadata').glob('*.json')))
    print(json.dumps(value,ensure_ascii=False),flush=True)
    return value


def wait_predecessor():
    status('queued_after_qwen36',predecessor=str(s.PREDECESSOR))
    last=None
    while True:
        completion=s.PREDECESSOR/'campaign_complete.json'
        if completion.exists():
            record=read_json(completion)
            if not record.get('passed') or sha_file(s.PREDECESSOR/'report/summary.json')!=record['report_sha256']:
                raise ValueError('Qwen completion/report receipt is invalid')
            config=read_json(s.PREDECESSOR/'run_config.json')
            if config['identity']!=record['identity']:raise ValueError('Qwen completion identity differs')
            for phase in ('collect','report'):
                receipt=read_json(s.PREDECESSOR/(phase+'_release.json'))
                if not receipt.get('passed'):raise ValueError('Qwen resource release is unverified')
            units=subprocess.run(['systemctl','list-units','--type=service','--state=active,activating',
                '--plain','--no-legend','moe-qwen36-local-*.service'],capture_output=True,text=True,check=True)
            if not units.stdout.strip():
                atomic_json(s.ROOT/'predecessor_complete.json',{'passed':True,'at':now(),
                    'completion_sha256':sha_file(completion),'science_identity':record['identity'],
                    'collect_release_sha256':sha_file(s.PREDECESSOR/'collect_release.json'),
                    'report_release_sha256':sha_file(s.PREDECESSOR/'report_release.json')})
                return
        state_path=s.PREDECESSOR/'status.json'
        current=read_json(state_path).get('phase') if state_path.exists() else 'unknown'
        if current!=last:
            status('queued_after_qwen36',predecessor_phase=current,
                note='No new sampling, collection, tests or analysis before predecessor completion and release')
            last=current
        time.sleep(15)


@contextmanager
def guarded():
    from . import cpu_fast_pipeline as base
    old=base.ROOT,base.EXECUTION,base.space
    base.ROOT,base.EXECUTION,base.space=s.ROOT,s.EXECUTION,s.budget
    try:
        with base.guarded() as guard:yield guard
    finally:base.ROOT,base.EXECUTION,base.space=old


def stage(command,gpu=False):
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .gamma_async_guard import run_gpu_container
    from .qwen36_exit_control import exit_race_control
    with guarded() as guard:
        parent=guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
        with parent(output=s.ROOT,execution=s.EXECUTION,poll=1) as monitor:
            configure(monitor,s.ROOT,s.MODEL)
            if FONT.exists():monitor.extra_mounts.append((str(FONT),str(FONT),True))
            threads='4' if gpu else '1'
            argv=['env','OMP_NUM_THREADS='+threads,'MKL_NUM_THREADS='+threads,'OPENBLAS_NUM_THREADS='+threads]
            for folder in ('tmp','mplconfig','hf_cache'):(s.EXECUTION/folder).mkdir(exist_ok=True)
            argv+=['TMPDIR='+str(s.EXECUTION/'tmp'),'MPLCONFIGDIR='+str(s.EXECUTION/'mplconfig'),
                   'HF_HOME='+str(s.EXECUTION/'hf_cache')]
            if not gpu:argv+=['CUDA_VISIBLE_DEVICES=']
            argv+=['python3','-m','moe_am.deepseek_temporal',command,'--worker','--lease-path',str(monitor.path)]
            while True:
                try:
                    if gpu:
                        with exit_race_control() as races:
                            try:attempt=run_gpu_container(monitor,argv,label='temporal-'+command)
                            finally:
                                atomic_json(s.EXECUTION/'latest_exit_observation.json',{'at':now(),'observations':races})
                    else:attempt=run_cpu_container(monitor,argv,label='temporal-'+command)
                    return attempt
                except BusinessBusy:monitor.rearm()


def freeze():
    prepared=read_json(s.ROOT/'prepare_complete.json')
    if not prepared.get('passed'):raise ValueError('Prepared and audited requests required')
    checked=read_json(s.ROOT/'cpu_tests.json')
    if not checked.get('passed') or checked.get('sources')!=sources():
        raise ValueError('Current temporal code must pass the fixed-image CPU tests')
    body={'sources':sources(),'model':'deepseek-ai/DeepSeek-V2-Lite','revision':s.REVISION,
        'old_requests':50,'additional_requests':50,'total_requests':100,'layers':s.LAYERS,
        'panels':s.PANELS,'lags':s.LAGS,'seed':s.SEED,'bootstrap_replicates':2000,
        'prepare_sha256':sha_file(s.ROOT/'prepare_complete.json'),
        'cpu_tests_sha256':sha_file(s.ROOT/'cpu_tests.json'),
        'exclude_decode_zero_both_ends':True,'raw_branch_vectors':True,
        'normalization':'Raw cosine, FP32 input conversion and FP64 dot/norm reductions',
        'main_curve':'Same current positions valid for all lags within request/layer/branch',
        'sampling':'Reuse old50; additional50 preserve original >64 full-question eligibility',
        'scope':'Raw output temporal statistics only; no predictor/Gate projection/cache/performance',
        'new_budget_bytes':2<<30,'global_result_bytes':32<<30,'disk_reserve_bytes':20<<30}
    if not FONT.is_file():raise ValueError('Required installed Chinese font is missing')
    body['font']={'path':str(FONT),'sha256':sha_file(FONT)}
    identity=digest(body);path=s.ROOT/'run_config.json'
    if path.exists():
        if read_json(path)['identity']!=identity:raise ValueError('Frozen temporal study source/input changed')
    else:
        atomic_json(path,{'identity':identity,**body,'at':now()})
        destination=s.EXECUTION/'source';destination.mkdir(exist_ok=True)
        for p in source_files():shutil.copyfile(p,destination/p.name)
    return identity


def collected_manifest():
    receipt=read_json(s.ROOT/'collect_complete.json')
    path=Path(receipt['manifest_path'])
    if (not receipt.get('passed') or receipt.get('request_count')!=100
            or path.resolve()!=s.ROOT/'trace_manifest.json'
            or sha_file(path)!=receipt['manifest_sha256']
            or receipt['prepare_complete_sha256']!=sha_file(s.ROOT/'prepare_complete.json')):
        raise ValueError('Committed100-request manifest identity differs')
    return path


def verify_or_recover_release(command,receipt):
    path=s.ROOT/(command+'_release.json')
    if path.exists():
        value=read_json(path)
        if not value.get('passed') or value.get('receipt_sha256')!=sha_file(receipt):
            raise ValueError('Phase release receipt changed: '+command)
        return
    attempts=sorted((s.EXECUTION/'guard/attempts').glob('temporal-'+command+'_*'),
        key=lambda p:p.stat().st_mtime,reverse=True)
    for attempt in attempts:
        try:
            end=read_json(attempt/'complete.json');release=read_json(attempt/'release.json')
            terminal=read_json(attempt/'terminal.json')
        except FileNotFoundError:continue
        if (end.get('exit_code')==0 and not end.get('business_revoked') and release.get('released')
                and terminal.get('Running') is False and terminal.get('ExitCode')==0
                and not terminal.get('OOMKilled')
                and (command!='collect' or release.get('gpu_release',{}).get('verified'))):
            atomic_json(path,{'passed':True,'at':now(),'attempt':str(attempt),
                'receipt_sha256':sha_file(receipt),'warning':'Reused sealed measurement after verified terminal/release',
                'original_complete_sha256':sha_file(attempt/'complete.json'),
                'original_release_sha256':sha_file(attempt/'release.json')})
            return
    raise RuntimeError('Phase is sealed but resource release is unverified; do not repeat measurements: '+command)


def worker(command,lease):
    import torch
    from .common import check_lease
    check_lease(lease);torch.set_num_threads(4 if command=='collect' else 1)
    if command=='prepare':
        if torch.cuda.is_initialized():raise RuntimeError('CPU preparation initializedCUDA')
        tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
        if not tests.wasSuccessful() or tests.skipped:raise ValueError('Temporal analysis contracts failed')
        atomic_json(s.ROOT/'cpu_tests.json',{'passed':True,'tests':tests.testsRun,'sources':sources(),'at':now()})
        from .temporal_data import prepare
        prepare(lease=lease);freeze()
    elif command=='collect':
        freeze()
        from .temporal_data import collect
        collect(lease=lease)
    elif command=='analyze':
        freeze()
        from .temporal_stats import analyze
        analyze(collected_manifest(),s.ROOT,lease=lease,budget=s.budget)
    elif command=='report':
        freeze()
        from .temporal_report import report
        report(s.ROOT)
    if command!='collect' and torch.cuda.is_initialized():raise RuntimeError('CPU-only temporal stage initializedCUDA')


def run(commands=None):
    s.ROOT.mkdir(parents=True,exist_ok=True);s.EXECUTION.mkdir(parents=True,exist_ok=True)
    wait_predecessor();s.budget()
    phases=(('prepare',False,s.ROOT/'prepare_complete.json'),('collect',True,s.ROOT/'collect_complete.json'),
            ('analyze',False,s.ROOT/'analysis_complete.json'),('report',False,s.ROOT/'report/publication.json'))
    for command,gpu,receipt in phases:
        if commands is not None and command not in commands:continue
        if receipt.exists() and read_json(receipt).get('passed'):
            freeze();verify_or_recover_release(command,receipt)
            if command=='collect':collected_manifest()
            continue
        status(command);attempt=stage(command,gpu)
        if not receipt.exists() or not read_json(receipt).get('passed'):raise ValueError('Phase receipt missing: '+command)
        atomic_json(s.ROOT/(command+'_release.json'),{'passed':True,'at':now(),'attempt':str(attempt),
            'receipt_sha256':sha_file(receipt)})
    if commands is None:
        atomic_json(s.ROOT/'complete.json',{'passed':True,'at':now(),'identity':freeze(),
            'publication_sha256':sha_file(s.ROOT/'report/publication.json')})
        status('complete',automatic_resume=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('run','prepare','collect','analyze','report','status'))
    p.add_argument('--worker',action='store_true');p.add_argument('--lease-path');a=p.parse_args()
    if a.worker:worker(a.command,a.lease_path)
    elif a.command=='status':status()
    else:
        try:run(None if a.command=='run' else {a.command})
        except BaseException as error:status('stopped_error',error=repr(error));raise
