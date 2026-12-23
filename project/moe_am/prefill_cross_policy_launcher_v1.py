"""Guarded CPU-only launcher for the frozen cross-prefill diagnostic."""
import fcntl
from pathlib import Path

from . import prefill_cross_policy_diagnostic_v1 as task
from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_cache_snapshot_launcher_v1 import FILES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT

EXECUTION=task.EXECUTION
FILES=tuple(sorted(set(BASE)|{'moe_am/prefill_cross_policy_diagnostic_v1.py',
    'moe_am/prefill_cross_policy_launcher_v1.py','tests/test_prefill_cross_policy_diagnostic_v1.py',
    'tests/test_prefill_cross_policy_launcher_v1.py'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_prefill_cross_policy_diagnostic_v1',
                         'tests.test_prefill_cross_policy_launcher_v1')
TEST_COUNT=21


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in FILES}


def verify_output(prior,ids):
    root=task.OUTPUT;summary=read_json(root/'summary.json');outputs=summary.get('outputs_sha256',{})
    expected={'request_metrics.json','layer_metrics.json','step_metrics.json'}
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('source')!=prior
            or summary.get('variants')!=list(task.VARIANTS) or set(outputs)!=expected):
        raise ValueError('Counterfactual summary identity differs')
    tables={}
    for name in expected:
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=outputs[name]:raise ValueError('Output SHA differs')
        tables[name]=read_json(path)
    rows=tables['request_metrics.json'];layers=tables['layer_metrics.json'];steps=tables['step_metrics.json']
    if (len(rows)!=30 or {(x['request_id'],x['variant']) for x in rows}!={(i,v) for i in ids for v in task.VARIANTS}
            or len(layers)!=780 or {(x['request_id'],x['variant'],x['layer']) for x in layers}!=
                {(i,v,l) for i in ids for v in task.VARIANTS for l in range(1,27)}
            or len(steps)!=1920 or {(x['request_id'],x['variant'],x['decode_step']) for x in steps}!=
                {(i,v,s) for i in ids for v in task.VARIANTS for s in range(64)}):
        raise ValueError('Counterfactual request/layer/token coverage differs')
    for row in rows:
        if (any(type(row.get(k)) is not int or row[k]<0 for k in ('demand_misses','prefetch_loads','total_h2d_loads'))
                or row['total_h2d_loads']!=row['demand_misses']+row['prefetch_loads']):
            raise ValueError('Request transfer accounting differs')
        group=[x for x in layers if x['request_id']==row['request_id'] and x['variant']==row['variant']]
        tokens=[x for x in steps if x['request_id']==row['request_id'] and x['variant']==row['variant']]
        if (sum(x['demand_misses'] for x in group)!=row['demand_misses']
                or sum(x['prefetch_loads'] for x in group)!=row['prefetch_loads']
                or sum(x['total_h2d_loads'] for x in tokens)!=row['total_h2d_loads']):
            raise ValueError('Request/layer/token totals differ')
    return {'summary_sha256':sha_file(root/'summary.json'),'outputs_sha256':outputs,
            'request_rows':len(rows),'layer_rows':len(layers),'token_rows':len(steps)}


def main():
    if (task.OUTPUT.exists() or task.OUTPUT.with_name(task.OUTPUT.name+'.partial').exists()
            or (EXECUTION/'complete.json').exists()):raise FileExistsError('Preserve previous diagnostic')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=hashes();metadata,_,_,prior=task.check_prior();manifest=input_manifest()
        ids=metadata['request_ids'];budget(16<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,task.ROOT,MODEL)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,
                                label='cross-prefill-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image counterfactual contracts failed or skipped')
            if before!=hashes() or prior!=task.check_prior()[3] or manifest!=input_manifest():
                raise RuntimeError('Source or frozen prior changed during contracts')
            attempt=run_container(monitor,['python','-m','moe_am.prefill_cross_policy_diagnostic_v1'],
                                  gpu=False,label='cross-prefill-cpu-replay')
            if before!=hashes() or prior!=task.check_prior()[3] or manifest!=input_manifest():
                raise RuntimeError('Source or frozen prior changed during replay')
            audit=verify_output(prior,ids)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'input_manifest':manifest,'prior_sha256':prior,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),
                **audit,'scope':'cross-policy logical prefill, saved decode routes, immediate prediction and transfer; no GPU timing'})


if __name__=='__main__':main()
