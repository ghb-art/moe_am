"""Prepare CPU no-clone smoke config only after pinned CPU contracts pass."""
import argparse
from pathlib import Path
import subprocess
import time

from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_packet_benchmark import validate_packet_smoke
from .local_single_cpu_packet_no_clone_smoke import EXTRA,PACKET_SMOKE
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-packet-no-clone-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_packet_no_clone_smoke_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_cpu_packet_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Guarded CPU no-clone contracts did not pass')
    names=('moe_am/local_single_cpu_packet_no_clone.py','moe_am/local_single_cpu_packet_no_clone_smoke.py',
        'tests/test_local_single_cpu_packet_no_clone.py','tests/test_local_single_cpu_packet_no_clone_smoke.py',
        'moe_am/local_single_cpu_packet_no_clone_tests.py','moe_am/local_single_cpu_packet.py',
        'moe_am/local_single_packet.py','moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
        'moe_am/local_single_cpu_actor.py','moe_am/local_single_cpu_packet_smoke.py')
    for name in names:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU no-clone test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU no-clone test log differs')
    previous=read_json(PRIOR)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(names)|{
        'moe_am/local_single_cpu_packet_no_clone_config.py'}
    inputs=dict(previous['inputs'])
    for path in (CPU,PACKET_SMOKE/'receipts/cpu_packet_smoke.json',
                 PACKET_SMOKE/'cpu_packet_smoke/summary.json',PACKET_SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_packet_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_cpu_packet_no_clone_smoke_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_packet_no_clone_smoke',
        'stages':[{'name':'cpu_packet_no_clone_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing CPU no-clone configuration differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
