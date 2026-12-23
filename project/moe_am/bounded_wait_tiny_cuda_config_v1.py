"""Prepare tiny CUDA smoke only after CPU and allocator-probe evidence."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .deepseek_13gb_native_smoke_v5 import PROBE_ROOT,PROBE_STAGE,validate_cap_probe_prior
from .local_single_pipeline import validate_config
from .bounded_wait_tiny_cuda_controller_v1 import ROOT,EXECUTION,STAGE,MODULE

SPEC=Path('/opt/moe/project/moe_am/bounded_wait_tiny_cuda_v1.spec.json')
CONFIG=EXECUTION/'config.json'
EXPECTED={'version':1,'gpu_slot_count':8,'pinned_staging_count':2,'scratch_tensor_limit':2,
    'slot_shape':[1024],'slot_dtype':'int32','stream_roles':['owner_compute','delayed_compute','host_to_device'],
    'cuda_sleep_cycles':100000000,'device_wide_limit_bytes':13000000000,'native_batch_size':6,
    'full_model_weights_loaded':False,'timing_claim':False}


def validate_spec(path=SPEC):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or read_json(path)!=EXPECTED:raise ValueError('Tiny CUDA spec differs')
    return sha_file(path)


def build():
    from .bounded_wait_tiny_cuda_tests_v1 import NAMES,PROJECT,TEST_COUNT,RECEIPT
    receipt=read_json(RECEIPT);sources=receipt.get('source_sha256')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT or not isinstance(sources,dict)
            or set(sources)!={str(PROJECT/name) for name in NAMES}):raise ValueError('Tiny CPU receipt differs')
    if any(sha_file(name)!=expected for name,expected in sources.items()):raise ValueError('Tiny CPU-tested sources changed')
    log=Path(receipt['attempt'])/'worker.log'
    if (log.is_symlink() or not log.is_file() or sha_file(log)!=receipt.get('worker_log_sha256')
            or f'Ran {TEST_COUNT} tests' not in log.read_text() or '\nOK\n' not in log.read_text()):
        raise ValueError('Tiny CPU test log differs')
    validate_spec()
    paths=(RECEIPT,log,SPEC,PROBE_ROOT/'run_config.json',PROBE_ROOT/'receipts'/(PROBE_STAGE+'.json'),
           PROBE_ROOT/PROBE_STAGE/'summary.json')
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Tiny prerequisites missing')
    inputs={str(p):sha_file(p) for p in paths};validate_cap_probe_prior({'inputs':inputs})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':MODULE,'stages':[{'name':STAGE,'gpu':True}],'sources':list(NAMES),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing tiny config differs')
    atomic_json(CONFIG,config);return config

if __name__=='__main__':build();print('Prepared',CONFIG)
