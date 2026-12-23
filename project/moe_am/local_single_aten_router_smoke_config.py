"""Create ATen model-smoke configuration after both guarded CPU receipts."""
from pathlib import Path
import argparse
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_native_ids_benchmark import SMOKE as NATIVE_SMOKE,validate_native_ids_smoke
from .local_single_aten_router_smoke import EXTRA,CPU_EXECUTION,load_aten_backend
from .local_single_aten_router_smoke_cpu_worker import EXECUTION,PROJECT,NAMES
from .local_single_pipeline import BASE_SOURCES,validate_config

PRIOR=Path('/opt/moe/data/execution/local_single_cpu_native_ids_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json';ROOT=Path('/opt/moe/data/results/local_single_aten_router_smoke_v1')
UNIT='moe-local-single-aten-router-smoke-cpu-tests-20261031-v1.service'


def build():
    receipt=read_json(EXECUTION/'tests/complete.json');worker=read_json(EXECUTION/'cpu_worker_complete.json')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or worker.get('passed') is not True or worker.get('tests_run')!=6
            or worker.get('skipped')!=0 or worker.get('cuda_initialized') is not False
            or receipt.get('worker_receipt_sha256')!=sha_file(EXECUTION/'cpu_worker_complete.json')):
        raise ValueError('ATen smoke-wiring CPU test incomplete')
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt['worker_log_sha256']:
        raise ValueError('ATen smoke CPU log changed')
    for name in NAMES:
        if (worker['source_sha256'].get(name)!=sha_file(PROJECT/name)
                or receipt['source_sha256'].get(name)!=sha_file(PROJECT/name)):
            raise ValueError('ATen smoke-wiring CPU source changed: '+name)
    prior=read_json(PRIOR);compiled=read_json(CPU_EXECUTION/'worker_complete.json');so=Path(compiled['extension'])
    sources=set(prior['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(NAMES)|{
        'moe_am/local_single_aten_router_smoke_config.py'}
    inputs=dict(prior['inputs'])
    paths=(EXECUTION/'tests/complete.json',EXECUTION/'cpu_worker_complete.json',
           CPU_EXECUTION/'tests/complete.json',CPU_EXECUTION/'worker_complete.json',so,
           NATIVE_SMOKE/'receipts/cpu_native_ids_smoke.json',
           NATIVE_SMOKE/'cpu_native_ids_smoke/summary.json',NATIVE_SMOKE/'run_config.json')
    for path in paths:inputs[str(path)]=sha_file(path)
    validate_native_ids_smoke({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in sources}})
    # The fixed-image worker rechecks the binary and Torch ABI before loading;
    # the host need not import torch or the extension.
    for name,digest in compiled['source_sha256'].items():
        if sha_file(PROJECT/name)!=digest:raise ValueError('Compiled source changed: '+name)
    if so.is_symlink() or compiled['build_files'][so.name]['sha256']!=sha_file(so):
        raise ValueError('Compiled ATen binary changed')
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_aten_router_smoke',
        'stages':[{'name':'aten_router_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing ATen configuration differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)
