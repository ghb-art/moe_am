"""Bind serial Graph timing to CPU contracts, native smoke and both 80k audits."""
from pathlib import Path
import argparse
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_graph_modelstream_async_benchmark import ROOT,STAGE,REQUIRED_SOURCES,validate_priors,SMOKE_ROOT
from .local_single_graph_serial_pinned_benchmark import SMOKE,FINAL,AUDIT80K,PINNED_SMOKE,OLD_BENCH
from .local_single_graph_modelstream_async_benchmark_tests import NAMES,TEST_COUNT
from .local_single_pipeline import validate_config

UNIT='moe-local-single-graph-modelstream-async-benchmark-tests-20261031-v1.service'
EXECUTION=Path('/opt/moe/data/execution/local_single_graph_modelstream_async_benchmark_v1')
RECEIPT=EXECUTION/'tests/complete.json'
PRIOR_CONFIG=Path('/opt/moe/data/execution/local_single_graph_serial_80k_v1/config.json')
CONFIG=EXECUTION/'config.json'
PROJECT=Path('/opt/moe/project')


def build():
    receipt=read_json(RECEIPT);entries=receipt.get('source_sha256',{})
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT or not {str(PROJECT/x) for x in NAMES}.issubset(entries)):
        raise ValueError('Pinned serial Graph benchmark CPU contracts missing')
    for path,digest in entries.items():
        if sha_file(path)!=digest:raise ValueError('CPU-tested source changed: '+path)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU contract log changed')
    prior=read_json(PRIOR_CONFIG);roots=(SMOKE,AUDIT80K,FINAL,PINNED_SMOKE,OLD_BENCH,SMOKE_ROOT)
    runs=[read_json(root/'run_config.json') for root in roots]
    names=set(prior['sources']) | set(REQUIRED_SOURCES) | set(NAMES) | {'moe_am/local_single_graph_modelstream_async_benchmark_config.py'}
    for run in runs:names.update(run['sources'])
    refs=(SMOKE/'run_config.json',SMOKE/'receipts/serial_graph_smoke.json',SMOKE/'serial_graph_smoke/summary.json',
          AUDIT80K/'run_config.json',AUDIT80K/'receipts/serial_graph_80k.json',AUDIT80K/'serial_graph_80k/summary.json',
          FINAL/'run_config.json',FINAL/'receipts/final_accuracy.json',FINAL/'accuracy/summary.json',
          PINNED_SMOKE/'run_config.json',PINNED_SMOKE/'receipts/serial_graph_pinned_smoke.json',PINNED_SMOKE/'serial_graph_pinned_smoke/summary.json',
          OLD_BENCH/'run_config.json',OLD_BENCH/'receipts/serial_graph_benchmark.json',
          OLD_BENCH/'serial_graph_benchmark'/'attempts'/read_json(OLD_BENCH/'receipts/serial_graph_benchmark.json')['attempt_id']/'summary.json',
          SMOKE_ROOT/'run_config.json',SMOKE_ROOT/'receipts/modelstream_async_smoke.json',SMOKE_ROOT/'modelstream_async_smoke/summary.json')
    inputs={str(path):sha_file(path) for path in (RECEIPT,*refs)}
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_graph_modelstream_async_benchmark',
        'stages':[{'name':STAGE,'gpu':True}],'sources':sorted(names),'inputs':inputs,'worker_options':{}}
    validate_config(config);validate_priors({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in names}})
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Preserve existing serial Graph timing config')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)

if __name__=='__main__':main()
