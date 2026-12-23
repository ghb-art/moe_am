"""Build paired projection benchmark config only after real smoke passes."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file

BASE=Path('/opt/moe/data/execution/local_single_cpp_projection_smoke_v1/config.json')
SMOKE=Path('/opt/moe/data/results/local_single_cpp_projection_smoke_v1')
TEST=Path('/opt/moe/data/execution/local_single_cpp_projection_benchmark_v1/tests/complete.json')
BUILD=Path('/opt/moe/data/execution/local_single_cpp_projection_v1/build')
EXECUTION=Path('/opt/moe/data/execution/local_single_cpp_projection_benchmark_v1')
OUTPUT=Path('/opt/moe/data/results/local_single_cpp_projection_benchmark_v1')


def prerequisites(smoke=SMOKE,test=TEST,build=BUILD):
    old=read_json(smoke/'run_config.json');receipt_path=smoke/'receipts/cpp_projection_smoke.json'
    receipt=read_json(receipt_path)
    if (receipt.get('passed') is not True or receipt.get('stage')!='cpp_projection_smoke'
            or receipt.get('identity')!=old.get('identity')):raise ValueError('Projection smoke receipt incomplete')
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or 'cpp_projection_smoke/summary.json' not in outputs:
        raise ValueError('Projection smoke output inventory missing')
    for name,want in outputs.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe smoke output path')
        actual=smoke/path
        if actual.is_symlink() or not actual.is_file() or sha_file(actual)!=want:
            raise ValueError('Projection smoke output SHA differs: '+name)
    summary_path=smoke/'cpp_projection_smoke/summary.json';summary=read_json(summary_path)
    if (summary.get('passed') is not True or summary.get('trials')!=4 or summary.get('requests')!=2
            or summary.get('compared_events')!=400 or summary.get('two_row')!=400 or summary.get('five_row')!=350
            or summary.get('candidate_state_top6_mismatches')!=0
            or summary.get('all_native_branch_gate_and_token_checks_passed') is not True
            or summary.get('all_actors_drained') is not True):raise ValueError('Real projection smoke did not pass')
    record=read_json(test)
    if (record.get('passed') is not True or record.get('gpu_requested') is not False
            or not record.get('source_sha256')):raise ValueError('Fixed-image benchmark tests incomplete')
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log)!=record.get('worker_log_sha256'):raise ValueError('Benchmark test log SHA differs')
    for name,want in record['source_sha256'].items():
        if sha_file(Path(name))!=want:raise ValueError('Tested source changed: '+name)
    cache=[]
    for p in sorted(build.rglob('*')):
        if p.is_symlink():raise ValueError('Build cache must not contain symlinks')
        if p.is_file():cache.append(p)
    if not cache or not any(p.suffix=='.so' for p in cache):raise ValueError('Tested projection build cache missing')
    libs=[p for p in cache if p.suffix=='.so']
    if (len(libs)!=1 or sha_file(libs[0])!=summary.get('projection_binary',{}).get('binary_sha256')
            or not summary.get('router_binary',{}).get('extension_sha256')):
        raise ValueError('Projection/router binary evidence differs')
    return [receipt_path,smoke/'run_config.json',summary_path,test,log]+cache


def build():
    paths=prerequisites();config=read_json(BASE)
    config['output_dir']=str(OUTPUT);config['execution_dir']=str(EXECUTION)
    config['worker_module']='moe_am.local_single_cpp_projection_benchmark'
    config['stages']=[{'name':'cpp_projection_benchmark','gpu':True}];config['worker_options']={}
    config['sources']=sorted(set(config['sources'])|{'moe_am/local_single_cpp_projection_benchmark.py',
        'moe_am/local_single_cpp_projection_benchmark_tests.py','moe_am/local_single_cpp_projection_benchmark_config.py',
        'tests/test_local_single_cpp_projection_benchmark.py'})
    for path in paths:config['inputs'][str(path)]=sha_file(path)
    target=EXECUTION/'config.json'
    if target.exists() and read_json(target)!=config:raise ValueError('Existing projection benchmark config differs')
    atomic_json(target,config)
    return target


if __name__=='__main__':print(build())
