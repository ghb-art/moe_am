"""Bind native-ID paired benchmark to complete real smoke and CPU tests."""
import argparse
from pathlib import Path
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_cpu_native_ids_benchmark import EXTRA,SMOKE,validate_native_ids_smoke
from .local_single_pipeline import BASE_SOURCES,validate_config

UNIT='moe-local-single-cpu-native-ids-benchmark-tests-20261031-v1.service'
PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_native_ids_benchmark_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_cpu_native_ids_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'
NAMES=('moe_am/local_single_cpu_native_ids_benchmark.py',
       'tests/test_local_single_cpu_native_ids_benchmark.py',
       'moe_am/local_single_cpu_native_ids_benchmark_tests.py',
       'moe_am/local_single_cpu_native_ids.py','moe_am/local_single_cpu_native_ids_smoke.py',
       'tests/test_local_single_cpu_native_ids.py','tests/test_local_single_cpu_native_ids_smoke.py',
       'moe_am/local_single_thread_audit.py','moe_am/local_single_cpu_packet.py',
       'moe_am/local_single_cpu_benchmark.py','moe_am/history_evaluation.py')


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Guarded fixed-image benchmark contracts did not pass')
    for name in NAMES:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('Benchmark test source differs: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('Benchmark test log differs')
    previous=read_json(PRIOR)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(NAMES)|{
        'moe_am/local_single_cpu_native_ids_benchmark_config.py'}
    inputs=dict(previous['inputs'])
    for path in (CPU, SMOKE/'receipts/cpu_native_ids_smoke.json',
                 SMOKE/'cpu_native_ids_smoke/summary.json', SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    validate_native_ids_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_cpu_native_ids_benchmark_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_cpu_native_ids_benchmark',
        'stages':[{'name':'cpu_native_ids_benchmark','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:
        raise ValueError('Existing benchmark configuration differs; preserve it')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:
            time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
