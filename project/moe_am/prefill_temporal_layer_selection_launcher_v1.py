"""Guarded CPU-only launcher for the fixed twelve-layer exploration."""
import fcntl
from . import prefill_temporal_layer_selection_v1 as task
from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_layer_quota_launcher_v1 import FILES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT
from .prefill_oracle_lower_bound_v2 import validate_guard_root

FILES=tuple(sorted(set(BASE)|{'moe_am/prefill_temporal_layer_selection_v1.py',
    'moe_am/prefill_temporal_layer_selection_launcher_v1.py','tests/test_prefill_temporal_layer_selection_v1.py',
    'tests/test_prefill_temporal_layer_selection_launcher_v1.py'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_prefill_temporal_layer_selection_v1','tests.test_prefill_temporal_layer_selection_launcher_v1')
TEST_COUNT=45


def hashes():return {str(PROJECT/name):sha_file(PROJECT/name) for name in FILES}


def verify_output(prior,ids):
    root=task.ROOT;summary=read_json(root/'summary.json');outputs=summary.get('outputs_sha256')
    wanted={'per_request.json','per_layer_token.json','events.json','training_layer_scores.json'}
    if (summary.get('passed') is not True or summary.get('source')!=prior or summary.get('training_request_count')!=45
            or summary.get('evaluation_request_count')!=5 or not isinstance(outputs,dict) or set(outputs)!=wanted):
        raise ValueError('Selection summary differs')
    for name,digest in outputs.items():
        p=root/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=digest:raise ValueError('Selection output SHA differs')
    trained=read_json(root/'training_layer_scores.json');selected=summary['selected_layers']
    if (trained['selected']!=selected or len(selected)!=12 or len(set(selected))!=12
            or len(trained['training_ids'])!=45 or set(trained['training_ids'])&set(ids)):
        raise ValueError('Selected layers or holdout differ')
    rows=read_json(root/'per_request.json');details=read_json(root/'per_layer_token.json');events=read_json(root/'events.json')
    if (len(rows)!=15 or {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in task.ARMS}
            or len(details)!=24960 or {(x['request_id'],x['arm'],x['decode_step'],x['layer']) for x in details}!=
                {(rid,arm,t,l) for rid in ids for arm in task.ARMS for t in range(64) for l in range(1,27)}
            or len(events)!=24000 or {(x['request_id'],x['arm'],x['step'],x['layer']) for x in events}!=
                {(rid,arm,t,l) for rid in ids for arm in task.ARMS for t in range(64) for l in range(2,27)}):
        raise ValueError('Event coverage differs')
    totals={};calls={}
    for x in details:
        c=totals.setdefault((x['request_id'],x['arm']),[0,0]);c[0]+=x['demand_misses'];c[1]+=x['prefetch_loads']
    for x in events:
        enabled=x['arm']=='all25' or (x['arm']=='selected12' and x['layer'] in selected)
        if type(x['enabled']) is not bool or x['enabled']!=enabled:raise ValueError('Prediction mask differs')
        key=(x['request_id'],x['arm']);calls[key]=calls.get(key,0)+enabled
    for row in rows:
        key=(row['request_id'],row['arm']);d,p=totals[key]
        if (d!=row['demand_misses'] or p!=row['prefetch_loads'] or d+p!=row['total_loads']
                or calls[key]!=row['prediction_calls']):raise ValueError('Row totals differ')
    return {'summary_sha256':sha_file(root/'summary.json'),'outputs_sha256':outputs}


def main():
    root=task.ROOT;partial=root.with_name(root.name+'.partial')
    if root.is_symlink() or root.exists() or partial.is_symlink() or partial.exists() or (task.EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve prior outputs')
    task.EXECUTION.mkdir(parents=True,exist_ok=True)
    with (task.EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.is_symlink() or root.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output exists')
        before=hashes();metadata,_,_,prior=task.check_prior();manifest=input_manifest();training_sha=sha_file(task.MANIFEST)
        budget(32<<20,execution=task.EXECUTION)
        with BudgetMonitor(directory=task.EXECUTION/'guard',execution=task.EXECUTION) as monitor:
            configure(monitor,root,MODEL);validate_guard_root(root)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='layer-select-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise RuntimeError('Contracts failed')
            if before!=hashes() or prior!=task.check_prior()[3] or manifest!=input_manifest() or training_sha!=sha_file(task.MANIFEST):
                raise RuntimeError('Frozen identity changed')
            validate_guard_root(root)
            attempt=run_container(monitor,['python','-m','moe_am.prefill_temporal_layer_selection_v1',
                                          '--lease-path',str(monitor.path)],gpu=False,label='layer-select-cpu-replay')
            if before!=hashes() or prior!=task.check_prior()[3] or manifest!=input_manifest() or training_sha!=sha_file(task.MANIFEST):
                raise RuntimeError('Frozen identity changed')
            audit=verify_output(prior,metadata['request_ids'])
            atomic_json(task.EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'prior_sha256':prior,'input_manifest':manifest,'training_manifest_sha256':training_sha,
                'test_count':TEST_COUNT,'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),
                'scope':'non-blind offline causal mask replay; no model inference or latency',**audit})


if __name__=='__main__':main()
