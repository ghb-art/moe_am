"""Build CPU-only thread stages, bound to completed projection reference."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_cpu_microbench import REFERENCE
from .local_single_projection_reference4_config import BASE

ROOT=Path('/opt/moe/data/results/local_single_cpu_microbench_v1')
EXEC=Path('/opt/moe/data/execution/local_single_cpu_microbench_v1')
REFROOT=REFERENCE.parent.parent
TEST=EXEC/'tests/complete.json'

def build():
    prior=read_json(REFROOT/'run_config.json');stage=read_json(REFROOT/'receipts/projection_reference4.json')
    manifest=read_json(REFERENCE)
    if (stage.get('passed') is not True or stage.get('identity')!=prior.get('identity') or
        stage.get('outputs',{}).get('projection_reference4/manifest.json')!=sha_file(REFERENCE) or
        manifest.get('passed') is not True or manifest.get('events')!=400):
        raise ValueError('4-thread reference stage not complete')
    record=read_json(TEST)
    if record.get('passed') is not True or record.get('gpu_requested') is not False:raise ValueError('CPU tests incomplete')
    for name,want in record['source_sha256'].items():
        if sha_file(Path(name))!=want:raise ValueError('CPU-tested source changed')
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log)!=record['worker_log_sha256']:raise ValueError('CPU test log changed')
    paths=[REFROOT/'run_config.json',REFROOT/'receipts/projection_reference4.json',REFERENCE,TEST,log]
    for item in manifest['requests'].values():
        for key in ('artifact','metadata'):
            path=Path(item[key]);expected=item[key+'_sha256']
            if path.is_symlink() or sha_file(path)!=expected:raise ValueError('Reference artifact changed')
            paths.append(path)
    cfg=read_json(BASE);cfg.update(output_dir=str(ROOT),execution_dir=str(EXEC),
        worker_module='moe_am.local_single_cpu_microbench',
        stages=[{'name':f'cpu_microbench_{n}','gpu':False,'threads':n} for n in (1,2,4)],worker_options={})
    cfg['sources']=sorted(set(cfg['sources'])|{'moe_am/local_single_cpu_microbench.py',
        'moe_am/local_single_cpu_microbench_config.py','moe_am/local_single_cpu_microbench_tests.py',
        'tests/test_local_single_cpu_microbench.py','moe_am/local_single_projection_reference4.py'})
    cfg['inputs'].update({str(p):sha_file(p) for p in paths})
    target=EXEC/'config.json'
    if target.exists() and read_json(target)!=cfg:raise ValueError('Existing config differs')
    atomic_json(target,cfg);return target

if __name__=='__main__':print(build())
