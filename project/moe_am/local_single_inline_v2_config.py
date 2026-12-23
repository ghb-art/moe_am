"""Create inline smoke config only after pinned CPU and prior smoke receipts."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_inline_v2_smoke import EXTRA
from .local_single_inline_v2_tests import SOURCES
from .local_single_pipeline import BASE_SOURCES,validate_config

PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_inline_v2_smoke_v1')
CPU=EXECUTION/'tests/complete.json'
PREVIOUS=Path('/opt/moe/data/execution/local_single_cpu_packet_smoke_v1/config.json')
PRIOR=Path('/opt/moe/data/results/local_single_cpu_packet_smoke_v1')
CONFIG=EXECUTION/'config.json'

def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned inline contracts are incomplete')
    for name in SOURCES:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path)) != sha_file(path):
            raise ValueError('Pinned contract source changed: '+name)
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('Pinned contract log differs')
    stage=read_json(PRIOR/'receipts/cpu_packet_smoke.json')
    summary=PRIOR/'cpu_packet_smoke/summary.json'
    if (stage.get('passed') is not True or read_json(summary).get('passed') is not True
            or stage.get('outputs',{}).get('cpu_packet_smoke/summary.json')!=sha_file(summary)):
        raise ValueError('Previous native packet smoke receipt invalid')
    previous=read_json(PREVIOUS)
    inputs=dict(previous['inputs'])
    for p in (CPU,PRIOR/'receipts/cpu_packet_smoke.json',summary,PRIOR/'run_config.json'):
        inputs[str(p)]=sha_file(p)
    sources=set(previous['sources'])|set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(EXTRA)|set(SOURCES)
    config={'schema':'local-single-pipeline-v1','output_dir':'/opt/moe/data/results/local_single_inline_v2_smoke_v1',
            'execution_dir':str(EXECUTION),'worker_module':'moe_am.local_single_inline_v2_smoke',
            'stages':[{'name':'inline_v2_smoke','gpu':True}], 'sources':sorted(sources),
            'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing config differs')
    atomic_json(CONFIG,config)
    return config

if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
