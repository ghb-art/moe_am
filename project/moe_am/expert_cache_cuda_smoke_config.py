"""Freeze the tiny CUDA smoke job after its guarded fixed-image CPU contracts."""
from .common import atomic_json,read_json,sha_file
from .expert_cache_cuda_smoke import ROOT,STAGE,CONTRACT,verify_contract
from .expert_cache_cuda_smoke_tests import EXECUTION,PROJECT,NAMES,TEST_COUNT
from .local_single_pipeline import validate_config

CONFIG=EXECUTION/'config.json'
RECEIPT=EXECUTION/'tests/complete.json'

def build():
    test=read_json(RECEIPT); verify_contract(read_json(CONTRACT))
    entries=test.get('source_sha256',{})
    if (test.get('passed') is not True or test.get('gpu_requested') is not False
        or test.get('test_count') != TEST_COUNT or test.get('base_contract_sha256') != sha_file(CONTRACT)
        or not {str(PROJECT/x) for x in NAMES}.issubset(entries)):
        raise ValueError('Missing matching CPU contract receipt')
    for path,expected in entries.items():
        if sha_file(path)!=expected: raise ValueError('Source changed since CPU contract: '+path)
    if sha_file(__import__('pathlib').Path(test['attempt'])/'worker.log') != test.get('worker_log_sha256'):
        raise ValueError('CPU contract log changed')
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.expert_cache_cuda_smoke',
        'stages':[{'name':STAGE,'gpu':True}],'sources':list(NAMES),
        'inputs':{str(RECEIPT):sha_file(RECEIPT),str(CONTRACT):sha_file(CONTRACT)},'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config: raise ValueError('Existing config differs')
    atomic_json(CONFIG,config); return config

if __name__=='__main__':
    build(); print('Prepared', CONFIG, flush=True)
