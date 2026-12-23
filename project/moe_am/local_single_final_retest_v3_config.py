"""Bind the isolated serial retest to the original source and evidence."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import BASE_SOURCES,validate_config
from .local_single_final_retest_v3 import ROOT,OLD,OLD_RUN,validate_prior
from .local_single_final_retest_v3_tests import NAMES

PROJECT=Path('/opt/moe/project');EXECUTION=Path('/opt/moe/data/execution/local_single_final_retest_v3')
CPU=EXECUTION/'tests/complete.json';CONFIG=EXECUTION/'config.json'
PREVIOUS=Path('/opt/moe/data/execution/local_single_final_benchmark_v1/config.json')

def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Fixed-image CPU contracts missing')
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('CPU test log differs')
    if any(receipt['source_sha256'].get(str(PROJECT/n))!=sha_file(PROJECT/n) for n in NAMES):
        raise ValueError('Tested source differs')
    previous=read_json(PREVIOUS);inputs=dict(read_json(OLD_RUN)['inputs'])
    for path in [CPU,OLD_RUN]+[OLD/'receipts'/(n+'.json') for n in ('final_smoke','final_accuracy','final_benchmark')]:
        inputs[str(path)]=sha_file(path)
    validate_prior({'inputs':inputs})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_final_retest_v3',
        'stages':[{'name':'retest_smoke','gpu':True},{'name':'retest_benchmark','gpu':True,'rounds':3}],
        'sources':sorted(set(previous['sources'])|set(BASE_SOURCES)|set(NAMES)),
        'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Different configuration already exists')
    atomic_json(CONFIG,config);return config

if __name__=='__main__':build();print('Prepared',CONFIG,flush=True)
