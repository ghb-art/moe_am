"""Bind independent pinned packet GPU smoke to CPU contracts and ATen smoke."""
import argparse
from pathlib import Path
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_aten_router_benchmark import SMOKE as ATEN_SMOKE,validate_aten_smoke
from .local_single_cpu_pinned_packet_smoke import EXTRA
from .local_single_cpu_pinned_packet_smoke_cpu_worker import EXECUTION,PROJECT,NAMES
from .local_single_pipeline import BASE_SOURCES,validate_config

PRIOR=Path('/opt/moe/data/execution/local_single_aten_router_smoke_v1/config.json')
ROOT=Path('/opt/moe/data/results/local_single_cpu_pinned_packet_smoke_v1');CONFIG=EXECUTION/'config.json'
UNIT='moe-local-single-cpu-pinned-packet-smoke-cpu-tests-20261031-v1.service'


def build():
    receipt=read_json(EXECUTION/'tests/complete.json');worker=read_json(EXECUTION/'cpu_worker_complete.json')
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or worker.get('passed') is not True or worker.get('tests_run')!=11
            or worker.get('skipped')!=0 or worker.get('cuda_initialized') is not False
            or receipt.get('worker_receipt_sha256')!=sha_file(EXECUTION/'cpu_worker_complete.json')):
        raise ValueError('Pinned packet CPU contracts incomplete')
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt['worker_log_sha256']:
        raise ValueError('Pinned CPU test log changed')
    for name in NAMES:
        if (worker['source_sha256'].get(name)!=sha_file(PROJECT/name)
                or receipt['source_sha256'].get(name)!=sha_file(PROJECT/name)):
            raise ValueError('Pinned CPU-tested source changed: '+name)
    prior=read_json(PRIOR)
    sources=set(prior['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(NAMES)|{
        'moe_am/local_single_cpu_pinned_packet_smoke_config.py'}
    inputs=dict(prior['inputs'])
    for path in (EXECUTION/'tests/complete.json',EXECUTION/'cpu_worker_complete.json',
                 ATEN_SMOKE/'receipts/aten_router_smoke.json',ATEN_SMOKE/'aten_router_smoke/summary.json',ATEN_SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_aten_smoke({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in sources}})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_cpu_pinned_packet_smoke',
        'stages':[{'name':'cpu_pinned_packet_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing pinned smoke configuration differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)
