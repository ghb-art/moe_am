"""Freeze a packet smoke config after its guarded CPU contract receipt exists."""
from pathlib import Path
import argparse
import subprocess
import time

from .common import atomic_json, read_json, sha_file
from .local_single_incremental_async import REQUIRED_SOURCES
from .local_single_packet_smoke import EXTRA, NOCLONE, INCREMENTAL
from .local_single_pipeline import validate_config

UNIT='moe-local-single-packet-tests-20261031-v1.service'
EXECUTION=Path('/opt/moe/data/execution/local_single_packet_v1')
CPU_RECEIPT=EXECUTION/'tests/complete.json'
PRIOR_CONFIG=Path('/opt/moe/data/execution/local_single_incremental_async_v1/config.json')
CONFIG=EXECUTION/'config.json'
PROJECT=Path('/opt/moe/project')


def build():
    receipt=read_json(CPU_RECEIPT)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Guarded fixed-image CPU contracts did not pass')
    names=('moe_am/local_single_packet.py','moe_am/local_single_packet_smoke.py',
           'tests/test_local_single_packet.py','moe_am/local_single_packet_tests.py',
           'moe_am/local_single_no_clone.py','moe_am/local_single_no_clone_v2.py',
           'moe_am/local_single_async.py','moe_am/local_single_incremental.py')
    hashes=receipt.get('source_sha256',{})
    for name in names:
        p=PROJECT/name
        if hashes.get(str(p))!=sha_file(p):
            raise ValueError('CPU receipt source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU contract log differs from receipt')
    evidence=(CPU_RECEIPT,NOCLONE/'receipts/noclone_smoke.json',
              NOCLONE/'noclone_smoke/snapshot_audit.json',NOCLONE/'run_config.json',
              INCREMENTAL/'receipts/incremental_probe.json',
              INCREMENTAL/'incremental_probe/summary.json',INCREMENTAL/'run_config.json')
    inputs={str(path):sha_file(path) for path in evidence}
    prior=read_json(PRIOR_CONFIG)
    sources=set(prior['sources'])|set(REQUIRED_SOURCES)|set(EXTRA)|set(names)|{
        'moe_am/local_single_packet_config.py'}
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_packet_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_packet_smoke',
        'stages':[{'name':'packet_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('An existing packet smoke configuration differs; preserve it')
    atomic_json(CONFIG,config)
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true')
    args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
