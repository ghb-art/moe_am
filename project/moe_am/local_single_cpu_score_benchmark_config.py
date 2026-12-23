"""Build benchmark config only after 80k audit and fixed-image tests pass."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file

BASE=Path('/opt/moe/data/execution/local_single_cpu_packet_benchmark_v1/config.json')
EQUIVALENCE=Path('/opt/moe/data/results/local_single_cpu_score_equivalence_v1')
TEST=Path('/opt/moe/data/execution/local_single_cpu_score_benchmark_v1/tests/complete.json')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpu_score_benchmark_v1')
OUTPUT=Path('/opt/moe/data/results/local_single_cpu_score_benchmark_v1')


def prerequisites(equivalence=EQUIVALENCE,test=TEST):
    old=read_json(equivalence/'run_config.json')
    marker=equivalence/'receipts/score_buffer_equivalence.json';receipt=read_json(marker)
    if (receipt.get('passed') is not True or receipt.get('stage')!='score_buffer_equivalence'
            or receipt.get('identity')!=old.get('identity')):raise ValueError('80k audit receipt incomplete')
    outputs=receipt.get('outputs')
    if (not isinstance(outputs,dict) or 'score_buffer_equivalence/summary.json' not in outputs):
        raise ValueError('80k audit output inventory missing')
    for name,want in outputs.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe audit output path')
        actual=equivalence/path
        if actual.is_symlink() or not actual.is_file() or sha_file(actual)!=want:
            raise ValueError('80k audit output SHA differs: '+name)
    summary_path=equivalence/'score_buffer_equivalence/summary.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('requests')!=50 or summary.get('events')!=80000
            or summary.get('score_buffer_mismatches')!=0):raise ValueError('80k audit did not pass')
    record=read_json(test)
    if (record.get('passed') is not True or record.get('gpu_requested') is not False
            or not record.get('source_sha256')):
        raise ValueError('Fixed-image benchmark tests incomplete')
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log)!=record.get('worker_log_sha256'):raise ValueError('Benchmark test log SHA differs')
    for name,want in record.get('source_sha256',{}).items():
        if sha_file(Path(name))!=want:raise ValueError('Tested source changed: '+name)
    return [marker,equivalence/'run_config.json',summary_path,test,log]


def build():
    paths=prerequisites()
    config=read_json(BASE)
    config['output_dir']=str(OUTPUT);config['execution_dir']=str(EXECUTION)
    config['worker_module']='moe_am.local_single_cpu_score_benchmark'
    config['stages']=[{'name':'score_packet_benchmark','gpu':True}];config['worker_options']={}
    config['sources']=sorted(set(config['sources'])|{
        'moe_am/local_single_cpu_score_benchmark.py','moe_am/local_single_cpu_score_benchmark_tests.py',
        'moe_am/local_single_cpu_score_benchmark_config.py','moe_am/local_single_cpu_score_buffer.py',
        'moe_am/local_single_cpu_score_equivalence.py','tests/test_local_single_cpu_score_buffer.py',
        'tests/check_local_single_cpu_score_equivalence.py','tests/test_local_single_cpu_score_benchmark.py'})
    for path in paths:config['inputs'][str(path)]=sha_file(path)
    target=EXECUTION/'config.json'
    if target.exists() and read_json(target)!=config:raise ValueError('Existing benchmark config differs')
    atomic_json(target,config)
    return target


if __name__=='__main__':print(build())
