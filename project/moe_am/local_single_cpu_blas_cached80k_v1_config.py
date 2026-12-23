"""Bind CPU contracts and original GPU-key score workflow to new audit identity."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_blas_cached80k_v1 import ROOT,STAGE,EXTRA,PRIOR,PRIOR_RECEIPT,PRIOR_CONTRACTS,SAFE_RECEIPT,V5_RECEIPT,prior_gate
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_blas_cached80k_v1_tests import NAMES
from .local_single_pipeline import BASE_SOURCES,validate_config

PROJECT=Path('/opt/moe/project');EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_blas_cached80k_v1')
CPU=EXECUTION/'tests/complete.json'
PREVIOUS=Path('/opt/moe/data/execution/local_single_cpu_score_equivalence_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned CPU candidate contracts missing')
    for name in NAMES:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('Tested candidate source changed: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU contract log differs')
    previous=read_json(PREVIOUS);inputs=dict(previous['inputs'])
    for path in (CPU,PRIOR,PRIOR_RECEIPT,PRIOR_CONTRACTS,SAFE_RECEIPT,V5_RECEIPT,Path(receipt['binary_path'])):
        inputs[str(path)]=sha_file(path)
    if inputs[receipt['binary_path']]!=receipt['binary_sha256']:raise ValueError('Tested binary differs')
    prior_gate({'inputs':inputs})
    names=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(NAMES)
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_cpu_blas_cached80k_v1','stages':[{'name':STAGE,'gpu':True}],
        'sources':sorted(names),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing different config; preserve it')
    atomic_json(CONFIG,config);return config

if __name__=='__main__':build();print('Prepared',CONFIG,flush=True)
