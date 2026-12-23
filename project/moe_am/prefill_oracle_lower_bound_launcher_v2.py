"""Guarded CPU launcher; never starts model inference or a GPU container."""
import fcntl
from . import prefill_oracle_lower_bound_v2 as task
from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_cross_policy_launcher_v1 import FILES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT

FILES=tuple(sorted(set(BASE)|{'moe_am/prefill_oracle_lower_bound_v2.py',
    'moe_am/prefill_oracle_lower_bound_launcher_v2.py','tests/test_prefill_oracle_lower_bound_v2.py',
    'tests/test_prefill_oracle_lower_bound_launcher_v2.py'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_prefill_oracle_lower_bound_v2','tests.test_prefill_oracle_lower_bound_launcher_v2')
TEST_COUNT=30


def hashes():return {str(PROJECT/x):sha_file(PROJECT/x) for x in FILES}


def verify_output(identity,ids):
    root=task.ROOT;summary=read_json(root/'summary.json');outputs=summary.get('outputs_sha256')
    if (summary.get('passed') is not True or summary.get('request_count')!=5
            or summary.get('capacity')!=320 or summary.get('source')!=identity
            or not isinstance(outputs,dict) or set(outputs)!={'per_request.json','per_layer.json','per_token.json'}):
        raise ValueError('Oracle summary identity differs')
    for name,expected in outputs.items():
        p=root/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=expected:raise ValueError('Output SHA differs')
    rows=read_json(root/'per_request.json');layers=read_json(root/'per_layer.json');tokens=read_json(root/'per_token.json')
    if (len(rows)!=5 or {r['request_id'] for r in rows}!=set(ids)
            or len(layers)!=130 or {(r['request_id'],r['layer']) for r in layers}!={(rid,l) for rid in ids for l in range(1,27)}
            or len(tokens)!=320 or {(r['request_id'],r['decode_step']) for r in tokens}!={(rid,t) for rid in ids for t in range(64)}):
        raise ValueError('Oracle row coverage differs')
    for row in rows:
        rid=row['request_id'];n=row['oracle_demand_loads']
        if (type(n) is not int or n<0 or n>row['segmented_real_decode_total_loads']
                or n!=sum(x['oracle_demand_loads'] for x in layers if x['request_id']==rid)
                or n!=sum(x['oracle_demand_loads'] for x in tokens if x['request_id']==rid)):
            raise ValueError('Oracle accounting differs')
    return {'summary_sha256':sha_file(root/'summary.json'),'outputs_sha256':outputs}


def main():
    if (task.ROOT.is_symlink() or task.ROOT.exists() or task.ROOT.with_name(task.ROOT.name+'.partial').is_symlink()
            or task.ROOT.with_name(task.ROOT.name+'.partial').exists() or (task.EXECUTION/'complete.json').exists()):
        raise FileExistsError('Preserve prior oracle audit')
    task.EXECUTION.mkdir(parents=True,exist_ok=True)
    with (task.EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (task.ROOT.is_symlink() or task.ROOT.exists() or task.ROOT.with_name(task.ROOT.name+'.partial').is_symlink()
                or task.ROOT.with_name(task.ROOT.name+'.partial').exists()):
            raise FileExistsError('Output appeared before guard configuration')
        before=hashes();metadata,_,_,identity=task.check_prior();manifest=input_manifest()
        budget(16<<20,execution=task.EXECUTION)
        with BudgetMonitor(directory=task.EXECUTION/'guard',execution=task.EXECUTION) as monitor:
            configure(monitor,task.ROOT,MODEL)
            task.validate_guard_root(task.ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='prefill-oracle-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image synthetic contracts failed')
            if before!=hashes() or identity!=task.check_prior()[3] or manifest!=input_manifest():raise RuntimeError('Identity changed')
            task.validate_guard_root(task.ROOT)
            attempt=run_container(monitor,['python','-m','moe_am.prefill_oracle_lower_bound_v2'],gpu=False,label='prefill-oracle-analysis')
            if before!=hashes() or identity!=task.check_prior()[3] or manifest!=input_manifest():raise RuntimeError('Identity changed')
            audit=verify_output(identity,metadata['request_ids'])
            atomic_json(task.EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'prior_sha256':identity,'input_manifest':manifest,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),
                'scope':'offline future-aware theoretical decode-load lower bound; not a runnable policy or speed estimate',**audit})


if __name__=='__main__':main()
