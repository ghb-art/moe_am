"""Guarded real-model comparison of the exact native CPU prediction core.

Only the CPU history factory changes. The validated actor, model forward,
256-slot cache, one-layer prediction rule and measurement boundaries are
reused from the frozen execution-optimization campaign.
"""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import random
import shutil
import uuid

from .common import BusinessBusy,atomic_json,digest,now,read_json,sha_file

ROOT=Path('/opt/moe/data/results/deepseek_cpu_native_v1')
EXECUTION=Path('/opt/moe/data/execution/deepseek_cpu_native_v1')
PARENT=Path('/opt/moe/data/results/deepseek_cpu_fast_v1')
PARENT_IDENTITY='85dc9fb8c1060bb958af502c72604c97243a16fd840743c5412e9e9e0130cdd9'
BUILD=Path('/opt/moe/data/execution/deepseek_cpu_fast_v1/native_build')
TEST_MODULES=('tests.test_cpu_native_live','tests.test_cpu_native_core')
NATIVE_FILES=('cpu_native_live.py','cpu_native_core.py','cpu_native_kernel.cpp',
              'cpu_native_replay.py','cpu_native_replay_control.py','cpu_native_control.py')


@contextmanager
def namespace():
    """Reuse only the existing guard/worker with independent result locations."""
    from . import cpu_fast_pipeline as base
    previous=base.ROOT,base.EXECUTION
    base.ROOT,base.EXECUTION=ROOT,EXECUTION
    try:yield base
    finally:base.ROOT,base.EXECUTION=previous


def space(additional=0):
    with namespace() as base:base.space(additional)


def _accepted_attempt(seal):
    attempt=Path(seal['attempt']);complete=read_json(attempt/'complete.json');release=read_json(attempt/'release.json')
    if (complete.get('passed') is not True or complete.get('exit_code')!=0 or release.get('released') is not True):
        raise ValueError('Native CPU validation container exit/release differs')
    return {'attempt':str(attempt),'attempt_complete_sha256':sha_file(attempt/'complete.json'),
            'attempt_release_sha256':sha_file(attempt/'release.json')}


def native_evidence():
    """Bind all80,000 validated events, parent sources and compiled artifact."""
    parent_path=PARENT/'run_config.json';parent=read_json(parent_path)
    if parent.get('identity')!=PARENT_IDENTITY:raise ValueError('Frozen fast-parent identity changed')
    for name,wanted in parent['sources'].items():
        if sha_file(Path(__file__).with_name(name))!=wanted:
            raise ValueError('Frozen fast-parent source changed: '+name)
    folder=PARENT/'native_accuracy';summary_path=folder/'summary.json';summary=read_json(summary_path)
    config=read_json(folder/'config.json');seal=read_json(folder/'release_complete.json')
    if (summary.get('passed') is not True or summary.get('requests')!=50 or summary.get('events')!=80000
            or summary.get('mismatch_events')!=0 or any(summary.get('differences',{}).values())
            or summary.get('max_query_abs_error')!=0 or summary.get('max_selected_score_abs_error')!=0
            or summary.get('top6_order_differences')!=0 or summary.get('identity')!=config.get('identity')
            or len(summary.get('request_receipts',{}))!=50 or seal.get('passed') is not True
            or seal.get('report_sha256')!=sha_file(summary_path)):
        raise ValueError('Complete exact native80,000-event validation is required')
    for name,wanted in config['sources'].items():
        if sha_file(Path(__file__).with_name(name))!=wanted:
            raise ValueError('Native replay source changed: '+name)
    for rid,wanted in summary['request_receipts'].items():
        key=hashlib.sha256(rid.encode()).hexdigest()[:24];marker=folder/'requests'/key/'complete.json'
        receipt=read_json(marker)
        if (sha_file(marker)!=wanted or receipt.get('passed') is not True or receipt.get('events')!=1600
                or receipt.get('mismatch_events')!=0 or receipt.get('request_id')!=rid
                or receipt.get('identity')!=summary['identity']
                or sha_file(marker.parent/'events.jsonl.gz')!=receipt.get('events_sha256')):
            raise ValueError('Native per-request validation evidence changed')
    build=read_json(BUILD/'build.json')
    if (build.get('passed') is not True or build.get('torch')!='2.11.0+cu130'
            or build.get('source_sha256')!=sha_file(Path(__file__).with_name('cpu_native_kernel.cpp'))
            or sha_file(build['extension'])!=build.get('extension_sha256')
            or config.get('extension_sha256')!=build.get('extension_sha256')
            or config.get('build_receipt_sha256')!=sha_file(BUILD/'build.json')):
        raise ValueError('Validated compiled native CPU artifact changed')
    return {'parent_identity':PARENT_IDENTITY,'parent_config_sha256':sha_file(parent_path),
            'parent_sources':parent['sources'],'accuracy_identity':summary['identity'],
            'accuracy_summary_sha256':sha_file(summary_path),'accuracy_config_sha256':sha_file(folder/'config.json'),
            'accuracy_release_sha256':sha_file(folder/'release_complete.json'),
            'build_receipt_sha256':sha_file(BUILD/'build.json'),'extension':build['extension'],
            'extension_sha256':build['extension_sha256'],**_accepted_attempt(seal)}


def test_sources():
    source={name:sha_file(Path(__file__).with_name(name)) for name in NATIVE_FILES}
    source.update({name:sha_file(Path('/opt/moe/project')/(name.replace('.','/')+'.py')) for name in TEST_MODULES})
    return source


def freeze():
    evidence=native_evidence();sources=test_sources()
    content={'sources':sources,'native_evidence':evidence,'threads':1,'slots':256,
             'sample_limit':13_000_000_000,'variant':'cache','modes':['demand','background'],
             'requests':5,'rounds':3,'seed':17,'cpu_history_factory':'NativeCpuHistory'}
    identity=digest(content);config=ROOT/'run_config.json'
    if config.exists():
        if read_json(config).get('identity')!=identity:raise ValueError('Native live identity changed')
    else:
        space(2<<20);ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
        atomic_json(config,{'identity':identity,**content,'at':now()})
        for name in NATIVE_FILES:
            dest=EXECUTION/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(Path(__file__).with_name(name),dest)
    return identity


def tests():
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    ROOT.mkdir(parents=True,exist_ok=True);EXECUTION.mkdir(parents=True,exist_ok=True)
    before=test_sources()
    with namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        while True:
            try:
                attempt=run_cpu_container(monitor,['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1',
                    'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3','-m','unittest','-v',*TEST_MODULES],
                    label='cpu-native-live-contracts');break
            except BusinessBusy:monitor.rearm()
    if test_sources()!=before:raise ValueError('Native live test source changed while running')
    atomic_json(ROOT/'tests.json',{'passed':True,'sources':before,'attempt':str(attempt),
        'log_sha256':sha_file(attempt/'worker.log'),'at':now()})


@contextmanager
def predictor_installed():
    from . import cpu_prefetch_core as core
    from .cpu_native_core import NativeCpuHistory
    previous=core.CpuHistory;core.CpuHistory=NativeCpuHistory
    try:yield
    finally:core.CpuHistory=previous


def worker(job):
    if job.get('variant')!='cache' or job.get('mode') not in ('demand','background'):
        raise ValueError('Native live uses the validated common cache variant')
    frozen=read_json(ROOT/'run_config.json')
    if native_evidence()!=frozen.get('native_evidence'):
        raise ValueError('Native compiled or replay evidence changed before worker')
    with namespace() as base,predictor_installed():base.worker(job)


def _status(phase,**fields):
    value={'phase':phase,'at':now(),**fields};atomic_json(ROOT/'status.json',value);return value


def launch(stages):
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .rolling_exit import installed
    identity=freeze();tested=read_json(ROOT/'tests.json')
    if tested.get('passed') is not True or tested.get('sources')!=test_sources():
        raise ValueError('Current native live CPU contracts required')
    with namespace() as base,base.guarded() as guard,guard.GammaBudgetMonitor(output=ROOT,execution=EXECUTION) as monitor:
        configure(monitor,ROOT,MODEL)
        for stage,mode,rnd in stages:
            group=digest({'identity':identity,'stage':stage,'variant':'cache','mode':mode,'round':rnd})
            seal=ROOT/'cache'/stage/mode/str(rnd)/'release_complete.json'
            if seal.exists():
                prior=read_json(seal)
                if not prior.get('passed') or prior.get('identity')!=group:
                    raise ValueError('Existing native group release differs')
                continue
            while True:
                nonce=uuid.uuid4().hex;hint=EXECUTION/'tmp'/('done_'+nonce+'.json')
                job={'stage':stage,'variant':'cache','mode':mode,'round':rnd,'identity':group,'threads':1,
                     'lease_path':str(monitor.path),'model_path':str(MODEL),'attempt_nonce':nonce,
                     'completion_hint':str(hint)}
                path=EXECUTION/'tmp'/('job_'+nonce+'.json');atomic_json(path,job)
                _status('waiting_gpu',stage=stage,mode=mode,round=rnd)
                try:
                    with installed(guard,EXECUTION/('exit_'+nonce+'.json'),
                        lambda:guard.guard.running_allowed(monitor.state),hint_path=hint,
                        nonce=nonce,identity=group,stage=stage):
                        attempt=guard.run_gpu_container(monitor,
                            ['python3','-m','moe_am.cpu_native_live','worker','--job',str(path)],
                            label='cpu-native-'+stage+'-'+mode)
                    release=read_json(attempt/'release.json');outer=read_json(attempt/'complete.json')
                    report=read_json(seal.parent/'complete.json')
                    if (not release.get('released') or not release.get('gpu_release',{}).get('verified')
                            or not outer.get('passed') or not report.get('passed') or report['identity']!=group):
                        raise RuntimeError('Native live completion or owned GPU release unverified')
                    atomic_json(seal,{'passed':True,'identity':group,'attempt':str(attempt),
                        'report_sha256':sha_file(seal.parent/'complete.json'),'at':now()})
                    _status('stage_complete',stage=stage,mode=mode,round=rnd);break
                except BusinessBusy:monitor.rearm()
                except BaseException as error:_status('failed',stage=stage,mode=mode,round=rnd,error=repr(error));raise
    _status('complete',stages=[list(row) for row in stages])


def smoke():launch([('smoke',mode,0) for mode in ('demand','background')])


def benchmark():
    for mode in ('demand','background'):
        if read_json(ROOT/'cache/smoke'/mode/'0/release_complete.json').get('passed') is not True:
            raise ValueError('Both native real-model smoke arms must pass before timing')
    modes=['demand','background'];random.Random(17).shuffle(modes)
    launch([('timing',mode,rnd) for rnd in range(3) for mode in modes[rnd%2:]+modes[:rnd%2]])


def status():
    value=read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {'phase':'not_started'}
    for stage in ('smoke','timing'):
        value[stage+'_requests']=len(list((ROOT/'cache'/stage).glob('*/*/*/complete.json')))
    return value


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('tests','smoke','benchmark','worker','status'))
    parser.add_argument('--job');args=parser.parse_args()
    result=worker(read_json(args.job)) if args.command=='worker' else globals()[args.command]()
    if result is not None:print(json.dumps(result,ensure_ascii=False),flush=True)
