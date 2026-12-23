"""Guarded CPU-only entry point for exploratory soft-quota replay."""
import fcntl
from . import prefill_layer_quota_exploration_v1 as task
from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_oracle_lower_bound_launcher_v2 import FILES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT
from .prefill_oracle_lower_bound_v2 import validate_guard_root

FILES=tuple(sorted(set(BASE)|{'moe_am/prefill_layer_quota_exploration_v1.py',
    'moe_am/prefill_layer_quota_launcher_v1.py','tests/test_prefill_layer_quota_exploration_v1.py',
    'tests/test_prefill_layer_quota_launcher_v1.py'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_prefill_layer_quota_exploration_v1','tests.test_prefill_layer_quota_launcher_v1')
TEST_COUNT=39


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in FILES}


def verify_output(prior,oracle,ids):
    root=task.ROOT;summary=read_json(root/'summary.json');outputs=summary.get('outputs_sha256')
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('source')!=prior
            or summary.get('oracle')!=oracle or summary.get('arms')!=list(task.ARMS)
            or not isinstance(outputs,dict) or set(outputs)!={'per_request.json','per_layer_token.json','prediction_events.json'}):
        raise ValueError('Quota result identity differs')
    for name,expected in outputs.items():
        file=root/name
        if file.is_symlink() or not file.is_file() or sha_file(file)!=expected:raise ValueError('Quota output SHA differs')
    rows=read_json(root/'per_request.json');detail=read_json(root/'per_layer_token.json');pred=read_json(root/'prediction_events.json')
    if (len(rows)!=15 or {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in task.ARMS}
            or len(detail)!=24960 or {(x['request_id'],x['arm'],x['decode_step'],x['layer']) for x in detail}!=
                {(rid,arm,t,l) for rid in ids for arm in task.ARMS for t in range(64) for l in range(1,27)}
            or len(pred)!=24000 or {(x['request_id'],x['arm'],x['decode_step'],x['target_layer']) for x in pred}!=
                {(rid,arm,t,l) for rid in ids for arm in task.ARMS for t in range(64) for l in range(2,27)}):
        raise ValueError('Quota event coverage differs')
    counters={}
    for x in detail:
        key=(x['request_id'],x['arm']);acc=counters.setdefault(key,[0,0,0])
        for i,name in enumerate(('demand_hits','demand_misses','prefetch_loads')):
            if type(x[name]) is not int or x[name]<0:raise ValueError('Invalid layer/token metric')
            acc[i]+=x[name]
    for x in rows:
        hits,miss,prefetch=counters[(x['request_id'],x['arm'])]
        if (hits+miss!=64*26*6 or miss!=x['demand_misses'] or prefetch!=x['prefetch_loads']
                or miss+prefetch!=x['total_loads'] or x['total_loads']<x['oracle_lower_bound']):
            raise ValueError('Quota aggregate mismatch')
    return {'summary_sha256':sha_file(root/'summary.json'),'outputs_sha256':outputs,
            'request_rows':len(rows),'layer_token_rows':len(detail),'prediction_rows':len(pred)}


def main():
    root=task.ROOT;partial=root.with_name(root.name+'.partial')
    if root.is_symlink() or root.exists() or partial.is_symlink() or partial.exists() or (task.EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve prior results')
    task.EXECUTION.mkdir(parents=True,exist_ok=True)
    with (task.EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.is_symlink() or root.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output exists')
        before=hashes();metadata,_,_,prior=task.check_prior();oracle=task.oracle_identity(prior);manifest=input_manifest()
        budget(32<<20,execution=task.EXECUTION)
        with BudgetMonitor(directory=task.EXECUTION/'guard',execution=task.EXECUTION) as monitor:
            configure(monitor,root,MODEL);validate_guard_root(root)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='quota-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise RuntimeError('Contracts failed')
            if before!=hashes() or prior!=task.check_prior()[3] or oracle!=task.oracle_identity(prior) or manifest!=input_manifest():
                raise RuntimeError('Frozen identities changed')
            validate_guard_root(root)
            attempt=run_container(monitor,['python','-m','moe_am.prefill_layer_quota_exploration_v1'],gpu=False,label='quota-cpu-replay')
            if before!=hashes() or prior!=task.check_prior()[3] or oracle!=task.oracle_identity(prior) or manifest!=input_manifest():
                raise RuntimeError('Frozen identities changed')
            audit=verify_output(prior,oracle,metadata['request_ids'])
            atomic_json(task.EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'prior_sha256':prior,'oracle_sha256':oracle,'input_manifest':manifest,
                'test_count':TEST_COUNT,'test_attempt':str(tests),'test_log_sha256':sha_file(log),
                'analysis_attempt':str(attempt),'analysis_attempt_sha256':sha_file(attempt/'complete.json'),
                'worker_log_sha256':sha_file(attempt/'worker.log'),'scope':'exploratory idealized causal quota replay, not runtime',**audit})


if __name__=='__main__':main()
