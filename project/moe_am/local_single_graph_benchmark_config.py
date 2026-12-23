"""Bind same-worker benchmark to its 25-layer native smoke and CPU contracts."""
from pathlib import Path
import argparse
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_graph_benchmark import SMOKE_ROOT,REQUIRED_SOURCES,validate_smoke
from .local_single_graph_benchmark_tests import NAMES
from .local_single_pipeline import validate_config

UNIT='moe-local-single-graph-benchmark-tests-20261031-v1.service'
EXECUTION=Path('/opt/moe/data/execution/local_single_graph_benchmark_v1')
RECEIPT=EXECUTION/'tests/complete.json'
PRIOR_CONFIG=Path('/opt/moe/data/execution/local_single_graph_live_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'
PROJECT=Path('/opt/moe/project')


def build():
    receipt=read_json(RECEIPT);entries=receipt.get('source_sha256',{})
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=60 or not {str(PROJECT/x) for x in NAMES}.issubset(entries)):
        raise ValueError('Pinned benchmark CPU contracts absent or incomplete')
    for path,digest in entries.items():
        if sha_file(path)!=digest:raise ValueError('CPU-tested source changed: '+path)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU contract log changed')
    prior=read_json(PRIOR_CONFIG);prior_run=read_json(SMOKE_ROOT/'run_config.json')
    names=set(prior['sources']) | set(prior_run['sources']) | set(REQUIRED_SOURCES) | set(NAMES) | {
        'moe_am/local_single_graph_benchmark_config.py'}
    refs=(SMOKE_ROOT/'run_config.json',SMOKE_ROOT/'receipts/graph_live_smoke.json',
          SMOKE_ROOT/'graph_live_smoke/summary.json')
    inputs={str(path):sha_file(path) for path in (RECEIPT,*refs)}
    config={'schema':'local-single-pipeline-v1','output_dir':'/opt/moe/data/results/local_single_graph_benchmark_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_graph_benchmark',
        'stages':[{'name':'graph_benchmark','gpu':True}],'sources':sorted(names),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    validate_smoke({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in names}})
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Preserve existing Graph benchmark config')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)


if __name__=='__main__':main()
