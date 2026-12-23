"""Prepare pinned real-model smoke only after guarded CPU contracts pass."""
import argparse
from pathlib import Path
import subprocess
import time

from .common import atomic_json,read_json,sha_file
from .local_single_incremental_async import REQUIRED_SOURCES
from .local_single_pinned_smoke import PACKET,EXTRA
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-pinned-smoke-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_pinned_smoke_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_packet_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned CPU contracts did not pass under guard')
    required=('moe_am/local_single_pinned_smoke.py','moe_am/local_single_pinned_delivery.py',
        'tests/test_local_single_pinned_smoke.py','tests/test_local_single_pinned_delivery.py',
        'moe_am/local_single_pinned_smoke_tests.py','moe_am/local_single_packet.py',
        'moe_am/local_single_packet_smoke.py','moe_am/local_single_incremental_async.py')
    for name in required:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('Pinned CPU receipt source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('Pinned CPU contract log differs')
    packet_receipt=PACKET/'receipts/packet_smoke.json'
    packet_audit=PACKET/'packet_candidate/smoke_audit.json'
    packet_config=PACKET/'run_config.json'
    result=read_json(packet_receipt);audit=read_json(packet_audit);prior_run=read_json(packet_config)
    if (result.get('passed') is not True or result.get('exact_reference_equivalence') is not True
            or result.get('outputs',{}).get('packet_candidate/smoke_audit.json')!=sha_file(packet_audit)
            or audit.get('passed') is not True or audit.get('snapshot_audit_requests')!=2
            or audit.get('snapshot_mismatches')!=0 or audit.get('prediction_mismatches')!=0):
        raise ValueError('Packet smoke evidence is missing or inconsistent')
    for name in ('moe_am/local_single_packet.py','moe_am/local_single_packet_smoke.py'):
        if prior_run.get('sources',{}).get(name)!=sha_file(PROJECT/name):
            raise ValueError('Packet source differs from passing smoke')
    previous=read_json(PRIOR)
    inputs=dict(previous['inputs'])
    for path in (CPU,packet_receipt,packet_audit,packet_config):inputs[str(path)]=sha_file(path)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(required)|{
        'moe_am/local_single_pinned_smoke_config.py'}
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_pinned_smoke_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_pinned_smoke',
        'stages':[{'name':'pinned_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing pinned smoke config differs; preserve it')
    atomic_json(CONFIG,config)
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
