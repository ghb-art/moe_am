"""Guarded CPU-only launcher for prefill-warmed local top1/top2 replay."""
import fcntl
from pathlib import Path

from .cache_replacement_launcher_v1 import input_manifest
from .cache_truncated_layer_eviction_guard_v1 import SOURCES as BASE,PROJECT
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_prefetch_two_ideal_v1 import ROOT,EXECUTION,ARMS
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_cross_policy_diagnostic_v1 import check_prior
from .prefill_oracle_lower_bound_v2 import validate_guard_root

WORKER='moe_am.local_prefetch_two_ideal_v1'
OUTPUTS=('per_request.json','per_layer_token.json','prediction_events.json')
CONTRACTS=('tests.test_local_prefetch_two_ideal_v1','tests.test_local_prefetch_two_ideal_guard_v1')
TEST_COUNT=10
SOURCES=tuple(sorted(set(BASE)|{'moe_am/local_prefetch_two_ideal_v1.py',
    'moe_am/local_prefetch_two_ideal_guard_v1.py','tests/test_local_prefetch_two_ideal_v1.py',
    'tests/test_local_prefetch_two_ideal_guard_v1.py'}))


def source_hashes():
    out={}
    for name in SOURCES:
        p=PROJECT/name
        if p.is_symlink() or not p.is_file():raise ValueError('Missing or unsafe source: '+name)
        out[str(p)]=sha_file(p)
    return out


def validate_records(ids,rows,details,events,prior):
    if len(ids)!=5 or len(set(ids))!=5 or len(rows)!=10 or len(details)!=5*2*64*26 or len(events)!=5*2*64*25:
        raise ValueError('Incomplete paired replay coverage')
    if {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in ARMS}:
        raise ValueError('Unexpected request/arm identity')
    if {(x['request_id'],x['arm'],x['step'],x['layer']) for x in details}!={
        (rid,a,t,l) for rid in ids for a in ARMS for t in range(64) for l in range(1,27)}:
        raise ValueError('Missing native detail coordinates')
    if {(x['request_id'],x['arm'],x['step'],x['layer']) for x in events}!={
        (rid,a,t,l) for rid in ids for a in ARMS for t in range(64) for l in range(2,27)}:
        raise ValueError('Missing prediction coordinates')
    totals={};per_detail={}
    for d in details:
        key=d['request_id'],d['arm'];h,m,p=(d.get(k) for k in ('demand_hits','demand_misses','prefetch_loads'))
        if (any(type(x) is not int or x<0 for x in (h,m,p)) or h+m!=6 or
                p>(1 if d['arm']=='top1' else 2) or d['layer']==1 and p):
            raise ValueError('Invalid native or prefetch counts')
        sums=totals.setdefault(key,[0,0]);sums[0]+=m;sums[1]+=p
        per_detail[(d['request_id'],d['arm'],d['step'],d['layer'])]=p
    for e in events:
        pred=e.get('predicted_ids');present=e.get('present_ids');chosen=e.get('chosen_ids')
        cap=1 if e['arm']=='top1' else 2
        if (not isinstance(pred,list) or len(pred)!=6 or len(set(pred))!=6 or
            any(type(x) is not int or not 0<=x<64 for x in pred) or
            not isinstance(present,list) or len(set(present))!=len(present) or not set(present)<=set(pred) or
            not isinstance(chosen,list) or len(set(chosen))!=len(chosen) or
            len(chosen)!=min(cap,6-len(present)) or not set(chosen)<=set(pred)-set(present) or
            len(chosen)!=per_detail[(e['request_id'],e['arm'],e['step'],e['layer'])]):
            raise ValueError('Invalid predicted batch or prefetch count')
    reference={(x['request_id'],x['policy']):x for x in prior}
    for row in rows:
        key=row['request_id'],row['arm'];m,p=totals[key]
        if row.get('demand_misses')!=m or row.get('prefetch_loads')!=p or row.get('total_loads')!=m+p:
            raise ValueError('Per request counts differ')
        if row['arm']=='top1':
            ref=reference[(row['request_id'],'segmented192_first1')]
            if m!=ref['real_decode_demand_misses'] or p!=ref['real_decode_prefetch_loads']:
                raise ValueError('Top1 source counts differ')
    return True


def verify_output(prior,ids,root=ROOT):
    root=Path(root);path=root/'summary.json'
    if path.is_symlink() or not path.is_file():raise ValueError('Summary missing')
    summary=read_json(path);outputs=summary.get('outputs_sha256')
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('arms')!=list(ARMS)
        or summary.get('source')!=prior or not isinstance(outputs,dict) or set(outputs)!=set(OUTPUTS)):
        raise ValueError('Summary identity mismatch')
    for name in OUTPUTS:
        p=root/name
        if p.is_symlink() or not p.is_file() or sha_file(p)!=outputs[name]:raise ValueError('Output SHA differs')
    validate_records(ids,*(read_json(root/name) for name in OUTPUTS),check_prior()[2])
    return {'summary_sha256':sha_file(path),'outputs_sha256':outputs}


def main():
    partial=ROOT.with_name(ROOT.name+'.partial')
    if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve previous or partial output')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if ROOT.exists() or partial.exists():raise FileExistsError('Output appeared')
        hashes=source_hashes();metadata,_,_,prior=check_prior();manifest=input_manifest()
        budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='top2-ideal-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if hashes!=source_hashes() or prior!=check_prior()[3] or manifest!=input_manifest():
                raise RuntimeError('Source identity changed')
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='top2-ideal-cpu-replay')
            if hashes!=source_hashes() or prior!=check_prior()[3] or manifest!=input_manifest():
                raise RuntimeError('Source identity changed')
            result=verify_output(prior,metadata['request_ids'])
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'CPU logical instantaneous transfers; no inference, staging or latency',
                'source_sha256':hashes,'input_manifest':manifest,'prior':prior,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**result})


if __name__=='__main__':main()
