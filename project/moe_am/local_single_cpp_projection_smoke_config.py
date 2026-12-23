"""Create real-forward smoke config only after the 80k audit passes."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file

BASE=Path('/opt/moe/data/execution/local_single_cpp_projection_equivalence_v2/config.json')
AUDIT=Path('/opt/moe/data/results/local_single_cpp_projection_equivalence_v2')
TEST=Path('/opt/moe/data/execution/local_single_cpp_projection_smoke_v1/tests/complete.json')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpp_projection_smoke_v1')
OUTPUT=Path('/opt/moe/data/results/local_single_cpp_projection_smoke_v1')


def prerequisites(audit=AUDIT,test=TEST):
    old=read_json(audit/'run_config.json');receipt_path=audit/'receipts/cpp_projection_equivalence_v2.json'
    receipt=read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt.get('stage')!='cpp_projection_equivalence_v2'
            or receipt.get('identity')!=old.get('identity')):raise ValueError('80k projection receipt incomplete')
    outputs=receipt.get('outputs')
    if (not isinstance(outputs,dict) or 'cpp_projection_equivalence_v2/summary.json' not in outputs):
        raise ValueError('80k projection output inventory missing')
    for name,want in outputs.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe audit output path')
        actual=audit/path
        if actual.is_symlink() or not actual.is_file() or sha_file(actual)!=want:
            raise ValueError('80k projection output SHA differs: '+name)
    summary_path=audit/'cpp_projection_equivalence_v2/summary.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('requests')!=50 or summary.get('events')!=80000
            or summary.get('two_row')!=80000 or summary.get('five_row')!=78750 or summary.get('mismatches')!=0):
        raise ValueError('80k projection audit did not pass')
    record=read_json(test)
    if (record.get('passed') is not True or record.get('gpu_requested') is not False
            or not record.get('source_sha256')):raise ValueError('Fixed-image smoke tests incomplete')
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log)!=record.get('worker_log_sha256'):raise ValueError('Smoke test log SHA differs')
    for name,want in record['source_sha256'].items():
        if sha_file(Path(name))!=want:raise ValueError('Tested source changed: '+name)
    return [receipt_path,audit/'run_config.json',summary_path,test,log]


def build():
    paths=prerequisites();config=read_json(BASE)
    config['output_dir']=str(OUTPUT);config['execution_dir']=str(EXECUTION)
    config['worker_module']='moe_am.local_single_cpp_projection_smoke'
    config['stages']=[{'name':'cpp_projection_smoke','gpu':True}];config['worker_options']={}
    config['sources']=sorted(set(config['sources'])|{'moe_am/local_single_cpp_projection_smoke.py',
        'moe_am/local_single_cpp_projection_smoke_tests.py','moe_am/local_single_cpp_projection_smoke_config.py',
        'tests/check_local_single_cpp_projection_smoke.py'})
    for path in paths:config['inputs'][str(path)]=sha_file(path)
    target=EXECUTION/'config.json'
    if target.exists() and read_json(target)!=config:raise ValueError('Existing smoke config differs')
    atomic_json(target,config)
    return target


if __name__=='__main__':print(build())
