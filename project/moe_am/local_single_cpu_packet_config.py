"""Build independent CPU packet smoke config after guarded CPU contracts pass."""
import argparse
from pathlib import Path
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_packet_smoke import EXTRA
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-packet-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project');EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_packet_smoke_v1')
CPU=EXECUTION/'tests/complete.json'
PREVIOUS=Path('/opt/moe/data/execution/local_single_cpu_isolation_v2/config.json')
PRESTAGE=Path('/opt/moe/data/results/local_single_cpu_prestage_smoke_v1')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('CPU packet contracts did not pass under guard')
    required=('moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py',
        'tests/test_local_single_cpu_packet.py','tests/test_local_single_cpu_packet_smoke.py',
        'moe_am/local_single_cpu_packet_tests.py','moe_am/local_single_packet.py',
        'moe_am/local_single_cpu_benchmark.py','moe_am/local_single_cpu_actor.py',
        'moe_am/local_single_cpu_prestage.py')
    for name in required:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU packet test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU packet contract log differs')
    original=read_json(PRESTAGE/'receipts/cpu_prestage_smoke.json')
    prior=read_json(PRESTAGE/'cpu_prestage_smoke/summary.json')
    if (original.get('passed') is not True or prior.get('passed') is not True
            or prior.get('trials')!=4 or prior.get('prediction_events')!=400
            or prior.get('five_row_keys_and_live_events_match') is not True
            or original.get('outputs',{}).get('cpu_prestage_smoke/summary.json')!=sha_file(PRESTAGE/'cpu_prestage_smoke/summary.json')):
        raise ValueError('Prestage real-model smoke evidence is missing or inconsistent')
    previous=read_json(PREVIOUS);inputs=dict(previous['inputs']);inputs[str(CPU)]=sha_file(CPU)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(required)|{
        'moe_am/local_single_cpu_packet_config.py'}
    config={'schema':'local-single-pipeline-v1','output_dir':'/opt/moe/data/results/local_single_cpu_packet_smoke_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_packet_smoke',
        'stages':[{'name':'cpu_packet_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing CPU packet config differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
