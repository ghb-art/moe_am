"""Freeze two-thread work only after four-thread replay and CPU tests pass."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file

BASE=Path('/opt/moe/data/execution/local_single_cpp_projection_benchmark_v1/config.json')
REFERENCE=Path('/opt/moe/data/results/local_single_projection_reference4_v1')
TEST=Path('/opt/moe/data/execution/local_single_cpp_two_thread_v1/tests/complete.json')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpp_two_thread_v1')
OUTPUT=Path('/opt/moe/data/results/local_single_cpp_two_thread_v1')


def prerequisites(reference=REFERENCE,test=TEST):
    old=read_json(reference/'run_config.json');receipt_path=reference/'receipts/projection_reference4.json'
    receipt=read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt.get('stage')!='projection_reference4'
            or receipt.get('identity')!=old.get('identity')):raise ValueError('Four-thread reference receipt incomplete')
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or 'projection_reference4/manifest.json' not in outputs:
        raise ValueError('Four-thread reference output inventory missing')
    paths=[receipt_path,reference/'run_config.json']
    for name,want in outputs.items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe reference output path')
        actual=reference/rel
        if actual.is_symlink() or not actual.is_file() or sha_file(actual)!=want:
            raise ValueError('Four-thread reference output SHA differs: '+name)
        paths.append(actual)
    manifest=read_json(reference/'projection_reference4/manifest.json')
    if (manifest.get('passed') is not True or manifest.get('events')!=400
            or manifest.get('two_row_events')!=400 or manifest.get('five_row_events')!=350
            or len(manifest.get('requests',{}))!=2):raise ValueError('Four-thread reference coverage incomplete')
    record=read_json(test)
    if (record.get('passed') is not True or record.get('gpu_requested') is not False
            or not record.get('source_sha256')):raise ValueError('Two-thread fixed-image tests incomplete')
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log)!=record.get('worker_log_sha256'):raise ValueError('Two-thread test log SHA differs')
    for name,want in record['source_sha256'].items():
        if sha_file(Path(name))!=want:raise ValueError('Tested source changed: '+name)
    return old,paths+[test,log]


def build():
    prior,paths=prerequisites();config=read_json(BASE)
    config['output_dir']=str(OUTPUT);config['execution_dir']=str(EXECUTION)
    config['worker_module']='moe_am.local_single_cpp_two_thread_worker'
    config['stages']=[{'name':'cpp_two_thread_smoke','gpu':True,'threads':2},
                      {'name':'cpp_two_thread_benchmark','gpu':True,'threads':2}]
    config['worker_options']={}
    config['sources']=sorted(set(config['sources'])|set(prior['sources'])|{
        'moe_am/local_single_cpp_two_thread_worker.py','moe_am/local_single_cpp_two_thread_core.py',
        'moe_am/local_single_cpp_four_thread_adapter.py','moe_am/local_single_cpp_two_thread_tests.py',
        'moe_am/local_single_cpp_two_thread_config.py','tests/check_local_single_cpp_two_thread_core.py'})
    for path in paths:config['inputs'][str(path)]=sha_file(path)
    target=EXECUTION/'config.json'
    if target.exists() and read_json(target)!=config:raise ValueError('Existing two-thread config differs')
    atomic_json(target,config)
    return target


if __name__=='__main__':print(build())
