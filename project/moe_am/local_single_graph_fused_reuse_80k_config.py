"""Bind serial Graph 80k audit to old final and serial live-smoke evidence."""
from pathlib import Path
import argparse
import subprocess
import time
from .common import atomic_json,read_json,sha_file
from .local_single_graph_fused_reuse_80k import ROOT,STAGE,SMOKE,FINAL,FUSED_AUDIT,REUSE_BENCH,REQUIRED_SOURCES,validate_priors
from .local_single_graph_fused_reuse_80k_tests import NAMES,TEST_COUNT
from .local_single_pipeline import validate_config

UNIT='moe-local-single-graph-fused-reuse-80k-tests-20261031-v1.service'
EXECUTION=Path('/opt/moe/data/execution/local_single_graph_fused_reuse_80k_v1')
RECEIPT=EXECUTION/'tests/complete.json'
PRIOR_CONFIG=Path('/opt/moe/data/execution/local_single_graph_serial_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'
PROJECT=Path('/opt/moe/project')


def build():
    receipt=read_json(RECEIPT);entries=receipt.get('source_sha256',{})
    if (TEST_COUNT<=0 or receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('test_count')!=TEST_COUNT or not {str(PROJECT/x) for x in NAMES}.issubset(entries)):
        raise ValueError('Pinned serial Graph 80k CPU contracts missing')
    for path,digest in entries.items():
        if sha_file(path)!=digest:raise ValueError('CPU-tested source changed: '+path)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU contract log changed')
    prior=read_json(PRIOR_CONFIG);runs=[read_json(root/'run_config.json') for root in (SMOKE,FINAL,FUSED_AUDIT,REUSE_BENCH)]
    names=set(prior['sources']) | set(REQUIRED_SOURCES) | set(NAMES) | {'moe_am/local_single_graph_fused_reuse_80k_config.py'}
    for run in runs:names.update(run['sources'])
    reuse_receipt=REUSE_BENCH/'receipts/fused_reuse_benchmark.json';attempt=read_json(reuse_receipt)['attempt_id']
    if not isinstance(attempt,str) or len(attempt)!=32 or any(c not in '0123456789abcdef' for c in attempt):raise ValueError('Invalid reuse benchmark attempt')
    reuse_attempt=REUSE_BENCH/'fused_reuse_benchmark'/'attempts'/attempt
    refs=(SMOKE/'run_config.json',SMOKE/'receipts/serial_graph_smoke.json',SMOKE/'serial_graph_smoke/summary.json',
          FINAL/'run_config.json',FINAL/'receipts/final_accuracy.json',FINAL/'accuracy/summary.json',
          FUSED_AUDIT/'run_config.json',FUSED_AUDIT/'receipts/graph_fused_stage_80k.json',FUSED_AUDIT/'graph_fused_stage_80k/summary.json',
          REUSE_BENCH/'run_config.json',reuse_receipt,reuse_attempt/'smoke.json',reuse_attempt/'summary.json')
    inputs={str(path):sha_file(path) for path in (RECEIPT,*refs)}
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_graph_fused_reuse_80k',
        'stages':[{'name':STAGE,'gpu':True}],'sources':sorted(names),'inputs':inputs,'worker_options':{}}
    validate_config(config);validate_priors({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in names}})
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Preserve existing serial Graph 80k config')
    atomic_json(CONFIG,config);return config


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait-cpu',action='store_true');args=parser.parse_args()
    if args.wait_cpu:
        while subprocess.run(['systemctl','is-active','--quiet',UNIT],check=False).returncode==0:time.sleep(5)
    build();print('Prepared',CONFIG,flush=True)

if __name__=='__main__':main()
