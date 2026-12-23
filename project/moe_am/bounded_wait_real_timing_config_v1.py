"""Freeze the native-only FP64 prior and real-model comparison inputs."""
from pathlib import Path
from . import bounded_wait_prior_v1 as prior_task
from . import bounded_wait_prior_guard_v1 as prior_guard
from .common import atomic_json,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as OLD_ROOT,STAGE as OLD_STAGE
from .local_single_pipeline import check_stage,check_worker_receipt,validate_config,verify
from .bounded_wait_real_timing_controller_v1 import ROOT,EXECUTION,SMOKE_STAGE,STAGE,MODULE,POLICIES

CONFIG=EXECUTION/'config.json'
PRIOR_RECEIPT=prior_task.EXECUTION/'complete.json'


def validate_prior():
    if PRIOR_RECEIPT.is_symlink() or not PRIOR_RECEIPT.is_file():raise ValueError('CPU prior receipt missing')
    receipt=read_json(PRIOR_RECEIPT);identity=prior_task.input_identity()
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=prior_guard.TEST_COUNT or receipt.get('input_identity')!=identity
            or receipt.get('source_sha256')!=prior_guard.hashes()):
        raise ValueError('Frozen CPU prior receipt or source differs')
    proof=prior_guard.verify_output(identity)
    if any(receipt.get(k)!=v for k,v in proof.items()):raise ValueError('Prior output SHA differs')
    return {'receipt_sha256':sha_file(PRIOR_RECEIPT),'summary_sha256':proof['summary_sha256'],
            'prior_sha256':proof['prior_sha256'],'input_identity':identity}


def build():
    from .bounded_wait_real_timing_tests_v1 import NAMES,PROJECT,TEST_COUNT,RECEIPT
    from .five_core_prepare import MODEL
    tests=read_json(RECEIPT);sources=tests.get('source_sha256')
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False or tests.get('test_count')!=TEST_COUNT
            or not isinstance(sources,dict) or set(sources)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image CPU test receipt differs')
    if any(sha_file(name)!=expected for name,expected in sources.items()):raise ValueError('CPU test source changed')
    log=Path(tests['attempt'])/'worker.log'
    if (log.is_symlink() or not log.is_file() or sha_file(log)!=tests.get('worker_log_sha256')
            or f'Ran {TEST_COUNT} tests' not in log.read_text() or '\nOK\n' not in log.read_text()):
        raise ValueError('CPU test log differs')
    prior=validate_prior();old_path=OLD_ROOT/'run_config.json';old=read_json(old_path);verify(old,OLD_ROOT)
    if not check_stage(OLD_ROOT,OLD_STAGE,old['identity']):raise ValueError('Prior real timing not committed')
    old_receipt=check_worker_receipt(OLD_ROOT,OLD_STAGE,old['identity'])
    paths={Path(p) for p in old['inputs']}
    paths.update((RECEIPT,log,old_path,old_receipt,OLD_ROOT/'stages'/(OLD_STAGE+'.json'),
                  PRIOR_RECEIPT,prior_task.ROOT/'summary.json',prior_task.ROOT/'prior.json'))
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Missing fixed prerequisite')
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':MODULE,'stages':[{'name':SMOKE_STAGE,'gpu':True},{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':{str(p):sha_file(p) for p in paths},
        'worker_options':{'policies':POLICIES,'rounds':3},'model_path':str(MODEL)}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing config differs')
    atomic_json(CONFIG,config);return config,prior

if __name__=='__main__':
    config,prior=build();print('Prepared',CONFIG,'prior',prior['prior_sha256'])
