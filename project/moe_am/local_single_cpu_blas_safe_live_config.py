"""Prepare a guard config only after independent cached-search evidence exists."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_blas_safe_live import ROOT,AUDIT,AUDIT_STAGE,CACHED_AUDIT,CACHED_STAGE,CACHED_BUILD,EXTRA
from .local_single_cpu_benchmark import REQUIRED_SOURCES
from .local_single_pipeline import BASE_SOURCES,validate_config

PROJECT=Path('/opt/moe/project')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_blas_safe_live_v1')
CPU=EXECUTION/'tests/complete.json'
CONFIG=EXECUTION/'config.json'
NAMES=frozenset(EXTRA)|frozenset({'moe_am/local_single_cpu_blas_safe_live_config.py',
                                 'moe_am/local_single_cpu_blas_safe_live_tests.py'})


def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Pinned CPU contracts must pass before preparing the job')
    for name in NAMES:
        path=PROJECT/name
        if receipt.get('source_sha256',{}).get(str(path))!=sha_file(path):
            raise ValueError('Source differs from CPU contract receipt: '+name)
    log=Path(receipt['attempt'])/'worker.log'
    if sha_file(log)!=receipt.get('worker_log_sha256'):raise ValueError('CPU contract log changed')
    cached=read_json(CACHED_AUDIT/'run_config.json'); old=read_json(AUDIT/'run_config.json')
    inputs=dict(cached.get('inputs',{}));inputs.update(old.get('inputs',{}))
    artifact_paths=(CPU,AUDIT/'run_config.json',AUDIT/'receipts'/f'{AUDIT_STAGE}.json',
        AUDIT/AUDIT_STAGE/'summary.json',CACHED_AUDIT/'run_config.json',
        CACHED_AUDIT/'receipts'/f'{CACHED_STAGE}.json',CACHED_AUDIT/CACHED_STAGE/'summary.json',CACHED_BUILD)
    build_data=read_json(CACHED_BUILD);binary=Path(build_data['library'])
    if binary.is_symlink() or sha_file(binary)!=build_data['library_sha256']:
        raise ValueError('Cached-search binary differs from its build receipt')
    for path in (*artifact_paths,binary):
        if path.is_symlink() or not path.is_file():raise ValueError('Missing immutable prerequisite: '+str(path))
        inputs[str(path)]=sha_file(path)
    sources=set(BASE_SOURCES)|set(REQUIRED_SOURCES)|set(NAMES)|set(cached['sources'])|set(old['sources'])
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_cpu_blas_safe_live',
        'stages':[{'name':'blas_safe_smoke','gpu':True},{'name':'blas_safe_benchmark','gpu':True}],
        'sources':sorted(sources),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Preserve prior different config')
    atomic_json(CONFIG,config);return config

if __name__=='__main__':build();print('Prepared',CONFIG,flush=True)
