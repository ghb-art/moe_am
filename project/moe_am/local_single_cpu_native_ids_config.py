"""Bind native-ID complete-generation smoke to guarded CPU contracts."""
import argparse
from pathlib import Path
import subprocess
import time

from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_native_ids_smoke import EXTRA
from .local_single_cpu_packet_benchmark import SMOKE,validate_packet_smoke
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-native-ids-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project');EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_native_ids_smoke_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_cpu_packet_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('CPU native ID contracts did not pass')
    names=('moe_am/local_single_cpu_native_ids.py','moe_am/local_single_cpu_native_ids_smoke.py',
        'tests/test_local_single_cpu_native_ids.py','tests/test_local_single_cpu_native_ids_smoke.py',
        'moe_am/local_single_cpu_native_ids_tests.py','moe_am/history_evaluation.py',
        'moe_am/local_cross_layer_index.py','moe_am/local_single_cpu_core.py',
        'moe_am/local_single_cpu_packet.py','moe_am/local_single_cpu_packet_smoke.py')
    for name in names:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('CPU native ID test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU native ID test log differs')
    previous=read_json(PRIOR)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(names)|{
        'moe_am/local_single_cpu_native_ids_config.py'}
    inputs=dict(previous['inputs'])
    for path in (CPU,SMOKE/'receipts/cpu_packet_smoke.json',SMOKE/'cpu_packet_smoke/summary.json',
                 SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_packet_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_cpu_native_ids_smoke_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_native_ids_smoke',
        'stages':[{'name':'cpu_native_ids_smoke','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing CPU native ID configuration differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
