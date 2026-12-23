"""Bind four-group CPU packet timing to passing no-clone and CPU contracts."""
import argparse
from pathlib import Path
import subprocess
import time

from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_packet_no_clone_benchmark import EXTRA,NOCLONE_SMOKE,validate_no_clone_smoke
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-packet-no-clone-benchmark-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_packet_no_clone_benchmark_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_cpu_packet_no_clone_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('CPU four-group benchmark contracts did not pass')
    names=('moe_am/local_single_cpu_packet_no_clone_benchmark.py',
        'moe_am/local_single_cpu_packet_no_clone_benchmark_tests.py',
        'tests/test_local_single_cpu_packet_no_clone_benchmark.py',
        'moe_am/local_single_cpu_packet_audited_clone.py','tests/test_local_single_cpu_packet_audited_clone.py',
        'moe_am/local_single_cpu_packet_no_clone.py','tests/test_local_single_cpu_packet_no_clone.py',
        'moe_am/local_single_cpu_packet_no_clone_smoke.py','tests/test_local_single_cpu_packet_no_clone_smoke.py',
        'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py',
        'moe_am/local_single_cpu_benchmark.py','moe_am/local_single_cpu_actor.py')
    for name in names:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU four-group test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU four-group contract log differs')
    previous=read_json(PRIOR)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(names)|{
        'moe_am/local_single_cpu_packet_no_clone_benchmark_config.py'}
    inputs=dict(previous['inputs'])
    for path in (CPU,NOCLONE_SMOKE/'receipts/cpu_packet_no_clone_smoke.json',
                 NOCLONE_SMOKE/'cpu_packet_no_clone_smoke/summary.json',NOCLONE_SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_no_clone_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_cpu_packet_no_clone_benchmark_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_packet_no_clone_benchmark',
        'stages':[{'name':'cpu_packet_audited_clone_smoke','gpu':True},
                  {'name':'cpu_packet_no_clone_benchmark','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing four-group configuration differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
