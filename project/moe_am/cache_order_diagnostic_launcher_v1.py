"""One-shot CPU-only guarded five-request cache-order diagnostic launcher."""
import fcntl
from pathlib import Path

from . import cache_order_diagnostic_v1 as diagnostic
from .cache_layer_distance_launcher_v1 import FILES as BASE,CONTRACTS as BASE_CONTRACTS,PROJECT
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget

EXECUTION=Path('/opt/moe/data/execution/cache_order_diagnostic_v1')
FILES=tuple(sorted(set(BASE)|{'moe_am/cache_order_diagnostic_v1.py',
    'moe_am/cache_order_diagnostic_launcher_v1.py','tests/test_cache_order_diagnostic_v1.py',
    'tests/test_cache_order_diagnostic_launcher_v1.py',
    'moe_am/deepseek_layer_distance_timing_v3.py','moe_am/deepseek_layer_distance_analysis_v3.py'}))
CONTRACTS=BASE_CONTRACTS+('tests.test_cache_order_diagnostic_v1','tests.test_cache_order_diagnostic_launcher_v1')
TEST_COUNT=56


def hashes():return {name:sha_file(PROJECT/name) for name in FILES}


def verify_output(prior):
    path=diagnostic.OUTPUT;summary=read_json(path/'summary.json');data=path/'request_metrics.json'
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('prior')!=prior
            or summary.get('policies')!=list(diagnostic.POLICIES) or summary.get('orderings')!=list(diagnostic.ORDERINGS)
            or data.is_symlink() or not data.is_file() or summary.get('outputs_sha256')!={'request_metrics.json':sha_file(data)}):
        raise ValueError('Diagnostic summary or output hash differs')
    rows=read_json(data);keys={(x.get('request_id'),x.get('policy'),x.get('ordering')) for x in rows}
    expected={(rid,p,o) for rid in diagnostic.TIMING_IDS for p in diagnostic.POLICIES for o in diagnostic.ORDERINGS}
    if not isinstance(rows,list) or len(rows)!=30 or keys!=expected:
        raise ValueError('Diagnostic request/policy/order coverage differs')
    for row in rows:
        if (row.get('events')!=1600 or type(row.get('demand_misses')) is not int
                or type(row.get('prefetch_loads')) is not int or row['demand_misses']<0 or row['prefetch_loads']<0
                or row.get('total_h2d_loads')!=row['demand_misses']+row['prefetch_loads']
                or any(type(row.get(x)) is not int or not 0<=row[x]<=1600 for x in
                       ('different_residency_events','different_selected_events'))):
            raise ValueError('Diagnostic metrics or event coverage differs')
    return {'summary_sha256':sha_file(path/'summary.json'),'outputs_sha256':summary['outputs_sha256'],'rows':len(rows)}


def main():
    if (diagnostic.OUTPUT.exists() or diagnostic.OUTPUT.with_name(diagnostic.OUTPUT.name+'.partial').exists()
            or (EXECUTION/'complete.json').exists()):
        raise FileExistsError('Preserve prior or partial diagnostic')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before=hashes();manifest,config,prior=diagnostic.verify_priors()
        budget(16<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,diagnostic.OUTPUT.parent,MODEL)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,
                                label='cache-order-diagnostic-contracts')
            log=tests/'worker.log';value=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in value or '\nOK\n' not in value or 'skipped=' in value:
                raise RuntimeError('Pinned CPU contracts failed or skipped')
            if before!=hashes() or (manifest,config,prior)!=diagnostic.verify_priors():
                raise RuntimeError('Prior or source changed during CPU contracts')
            attempt=run_container(monitor,['python','-m','moe_am.cache_order_diagnostic_v1'],gpu=False,
                                  label='cache-order-diagnostic-replay')
            if before!=hashes() or (manifest,config,prior)!=diagnostic.verify_priors():
                raise RuntimeError('Prior or source changed during replay')
            audit=verify_output(prior)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'source_sha256':before,'input_manifest':manifest,'prior_sha256':prior,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),**audit,
                'scope':'five real saved traces, no prefill, instantaneous prediction and transfer; not GPU time or speedup'})


if __name__=='__main__':main()
