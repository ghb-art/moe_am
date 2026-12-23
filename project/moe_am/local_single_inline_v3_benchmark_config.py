"""Bind successful inline GPU smoke and pinned CPU contracts to benchmark identity."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_inline_v3_benchmark import SMOKE,EXTRA,validate_inline_smoke
from .local_single_inline_v3_benchmark_tests import SOURCES
from .local_single_pipeline import BASE_SOURCES,validate_config

PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_inline_v3_benchmark_v1')
CPU=EXECUTION/'tests/complete.json'
PRIOR=Path('/opt/moe/data/execution/local_single_inline_v3_smoke_v1/config.json')
CONFIG=EXECUTION/'config.json'

def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned benchmark contracts missing')
    for name in SOURCES:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('Benchmark test source changed: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('Benchmark test log differs')
    previous=read_json(PRIOR);inputs=dict(previous['inputs'])
    for path in (CPU,SMOKE/'receipts/inline_v3_smoke.json',
                 SMOKE/'inline_v3_smoke/summary.json',SMOKE/'run_config.json'):
        inputs[str(path)]=sha_file(path)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(SOURCES)
    validate_inline_smoke({'inputs':inputs,'sources':{name:sha_file(PROJECT/name) for name in sources}})
    config={'schema':'local-single-pipeline-v1',
        'output_dir':'/opt/moe/data/results/local_single_inline_v3_benchmark_v1',
        'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_inline_v3_benchmark',
        'stages':[{'name':'inline_v3_benchmark','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing config differs')
    atomic_json(CONFIG,config)
    return config

if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
