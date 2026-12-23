"""Prepare a separate CPU packet benchmark after CPU and GPU smoke pass."""
import argparse
from pathlib import Path
import subprocess
import time

from .common import atomic_json,read_json,sha_file
from .local_single_cpu_packet_benchmark import SMOKE,EXTRA,validate_packet_smoke
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-packet-benchmark-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_packet_benchmark_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_cpu_packet_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('CPU packet benchmark fixed-image tests did not pass')
    required=('moe_am/local_single_cpu_packet_benchmark.py','tests/test_local_single_cpu_packet_benchmark.py',
        'moe_am/local_single_cpu_packet_benchmark_tests.py','moe_am/local_single_cpu_packet.py',
        'moe_am/local_single_cpu_packet_smoke.py','tests/test_local_single_cpu_packet.py',
        'tests/test_local_single_cpu_packet_smoke.py','moe_am/local_single_cpu_benchmark.py',
        'moe_am/local_single_cpu_prestage.py')
    for name in required:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU packet benchmark test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU packet benchmark test log differs')
    previous=read_json(PRIOR)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(required)|{
        'moe_am/local_single_cpu_packet_benchmark_config.py'}
    inputs=dict(previous['inputs'])
    for path in (CPU,SMOKE/'receipts/cpu_packet_smoke.json',
                 SMOKE/'cpu_packet_smoke/summary.json',SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_packet_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_cpu_packet_benchmark_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_packet_benchmark',
        'stages':[{'name':'cpu_packet_benchmark','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{'rounds':3}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing CPU packet benchmark config differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
