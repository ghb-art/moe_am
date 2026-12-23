"""Guarded CPU-only launcher for past-16 causal cache eviction replay.

No GPU or model is used. Previously committed prefill, oracle and native
feature diagnostics stay read-only. Incomplete or partial outputs are never
overwritten or silently resumed.
"""
import fcntl
from pathlib import Path

from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_cross_policy_diagnostic_v1 import check_prior
from .prefill_layer_quota_exploration_v1 import oracle_identity,ORACLE as ORACLE_ROOT
from .prefill_oracle_lower_bound_v2 import validate_guard_root
from .cache_temporal_feature_guard_v1 import SOURCES as BASE,PROJECT
from .selected_layer_real_timing_config_v1 import validate_selection

ROOT=Path('/opt/moe/data/results/cache_past16_eviction_replay_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_past16_eviction_replay_v1')
FEATURE_ROOT=Path('/opt/moe/data/results/cache_temporal_feature_diagnostic_v1')
FEATURE_RECEIPT=Path('/opt/moe/data/execution/cache_temporal_feature_diagnostic_v1/complete.json')
WORKER='moe_am.cache_past16_eviction_replay_v1'
ARMS=('segmented_baseline','past16_lru','past16_prior_lru')
OUTPUTS={'per_request.json','per_layer_token.json','prediction_events.json','extra_state.json'}
SOURCES=tuple(sorted(set(BASE)|{'moe_am/cache_past16_eviction_replay_v1.py',
    'moe_am/cache_past16_eviction_guard_v1.py','tests/test_cache_past16_eviction_replay_v1.py',
    'tests/test_cache_past16_eviction_guard_v1.py','moe_am/prefill_layer_quota_exploration_v1.py'}))
CONTRACTS=('tests.test_cache_past16_eviction_replay_v1','tests.test_cache_past16_eviction_guard_v1')
TEST_COUNT=12


def source_hashes():
    out={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        out[str(path)]=sha_file(path)
    return out


def feature_identity(prior,*,root=None,receipt_path=None,selection=None):
    root=Path(root or FEATURE_ROOT);receipt_path=Path(receipt_path or FEATURE_RECEIPT)
    selection=validate_selection() if selection is None else selection
    summary_path=root/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (receipt_path,summary_path)):
        raise ValueError('Missing native feature receipt or summary')
    receipt=read_json(receipt_path);summary=read_json(summary_path);outputs=receipt.get('outputs_sha256')
    expected={'per_request_layer.json','layer_feature_summary.json','folds.json'}
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path) or not isinstance(outputs,dict) or set(outputs)!=expected
            or summary.get('passed') is not True or summary.get('source')!=prior
            or summary.get('selection')!=selection or receipt.get('input_snapshot',{}).get('selection')!=selection
            or receipt.get('input_snapshot',{}).get('training_manifest_sha256')!=summary.get('manifest_sha256')
            or summary.get('training_requests')!=45 or summary.get('exploratory_requests')!=5
            or summary.get('layers')!=26 or summary.get('outputs_sha256')!=outputs
            or receipt.get('input_snapshot',{}).get('source')!=prior):
        raise ValueError('Feature diagnostic prior identity differs')
    for name,want in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('Feature diagnostic output SHA differs')
    sources=receipt.get('source_sha256')
    required={str(PROJECT/'moe_am/cache_temporal_feature_diagnostic_v1.py'),str(PROJECT/'moe_am/cache_temporal_feature_guard_v1.py')}
    if not isinstance(sources,dict) or not required<=set(sources):raise ValueError('Feature source identity incomplete')
    for name,want in sources.items():
        p=Path(name)
        if not p.is_absolute() or p.is_symlink() or not p.is_file() or sha_file(p)!=want:
            raise ValueError('Feature diagnostic source changed: '+name)
    return {'feature_receipt_sha256':sha_file(receipt_path),'feature_summary_sha256':sha_file(summary_path),
        'feature_source_sha256':sources[str(PROJECT/'moe_am/cache_temporal_feature_diagnostic_v1.py')],
        'feature_outputs_sha256':dict(outputs),'manifest_sha256':summary.get('manifest_sha256')}


def verify_output(snapshot,ids,root=ROOT,oracle_root=ORACLE_ROOT):
    root=Path(root);summary_path=root/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('Replay summary missing')
    summary=read_json(summary_path);outputs=summary.get('outputs_sha256');feature=snapshot['feature']
    worker_feature={key:feature[key] for key in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('arms')!=list(ARMS)
            or summary.get('source')!=snapshot['prior'] or summary.get('oracle')!=snapshot['oracle']
            or summary.get('feature')!=worker_feature or summary.get('manifest_sha256')!=feature['manifest_sha256']
            or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('Replay summary, source or output inventory differs')
    for name,want in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('Replay output SHA differs')
    rows=read_json(root/'per_request.json');details=read_json(root/'per_layer_token.json')
    decisions=read_json(root/'prediction_events.json');states=read_json(root/'extra_state.json')
    if (len(ids)!=5 or len(set(ids))!=5 or len(rows)!=15
            or {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in ARMS}
            or len(details)!=24960 or {(x['request_id'],x['arm'],x['decode_step'],x['layer']) for x in details}!=
                {(rid,arm,t,l) for rid in ids for arm in ARMS for t in range(64) for l in range(1,27)}
            or len(decisions)!=24000 or {(x['request_id'],x['arm'],x['step'],x['layer']) for x in decisions}!=
                {(rid,arm,t,l) for rid in ids for arm in ARMS for t in range(64) for l in range(2,27)}
            or len(states)!=15 or {(x['request_id'],x['arm']) for x in states}!={(rid,arm) for rid in ids for arm in ARMS}):
        raise ValueError('Request, layer, Token or prediction coverage differs')
    counters={};per_detail={}
    for item in details:
        rid,arm,step,layer=item['request_id'],item['arm'],item['decode_step'],item['layer']
        h,m,p=(item.get(name) for name in ('demand_hits','demand_misses','prefetch_loads'))
        if any(type(x) is not int or x<0 for x in (h,m,p)) or h+m!=6 or p>1 or (layer==1 and p):
            raise ValueError('Native Top6 or singleton prefetch accounting differs')
        counter=counters.setdefault((rid,arm),[0,0,0]);counter[0]+=h;counter[1]+=m;counter[2]+=p
        per_detail[(rid,arm,step,layer)]=p
    for event in decisions:
        pred=event.get('predicted_ids');present=event.get('present_ids');chosen=event.get('chosen_ids')
        if (not isinstance(pred,list) or len(pred)!=6 or len(set(pred))!=6
                or any(type(x) is not int or not 0<=x<64 for x in pred)
                or not isinstance(present,list) or len(set(present))!=len(present) or not set(present)<=set(pred)
                or not isinstance(chosen,list) or len(chosen)>1 or not set(chosen)<=set(pred)-set(present)
                or len(chosen)!=int(len(present)<6)
                or len(chosen)!=per_detail[(event['request_id'],event['arm'],event['step'],event['layer'])]):
            raise ValueError('Prediction admission differs from per-layer prefetch')
    oracle_path=Path(oracle_root)/'per_request.json'
    if oracle_path.is_symlink() or not oracle_path.is_file() or sha_file(oracle_path)!=snapshot['oracle']['oracle_request_sha256']:
        raise ValueError('Oracle request data SHA differs')
    bounds={row['request_id']:row['oracle_demand_loads'] for row in read_json(oracle_path)}
    if set(bounds)!=set(ids):raise ValueError('Oracle request IDs differ')
    for row in rows:
        h,m,p=counters[(row['request_id'],row['arm'])]
        if (h+m!=64*26*6 or row.get('demand_misses')!=m or row.get('prefetch_loads')!=p
                or row.get('total_loads')!=m+p or row.get('oracle_lower_bound')!=bounds[row['request_id']]
                or m+p<bounds[row['request_id']]):raise ValueError('Request accounting or oracle bound differs')
    for state in states:
        arm=state['arm'];hist=state.get('max_history_tokens');entries=state.get('max_nonzero_count_entries')
        if (state.get('completed_tokens')!=64 or type(hist) is not int or type(entries) is not int
                or not 0<=hist<=16 or not 0<=entries<=26*64
                or state.get('prior_entries')!=(26*64 if arm=='past16_prior_lru' else 0)
                or (arm=='segmented_baseline' and (hist!=0 or entries!=0))
                or (arm!='segmented_baseline' and hist!=16)):
            raise ValueError('Past-16 logical state coverage or bounds differ')
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs,'request_rows':len(rows),
            'layer_token_rows':len(details),'prediction_rows':len(decisions),'state_rows':len(states)}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:raise RuntimeError('Worker/guard contract count not frozen')
    partial=ROOT.with_name(ROOT.name+'.partial')
    if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing or incomplete replay')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output appeared')
        before=source_hashes();metadata,_,_,prior=check_prior();oracle=oracle_identity(prior)
        feature=feature_identity(prior);selection=validate_selection();manifest=input_manifest()
        snapshot={'prior':prior,'oracle':oracle,'feature':feature,'selection':selection,'input_manifest':manifest}
        budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='past16-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection() or manifest!=input_manifest()):
                raise RuntimeError('Frozen source or inputs changed')
            validate_guard_root(ROOT)
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='past16-cpu-replay')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection() or manifest!=input_manifest()):
                raise RuntimeError('Frozen source or inputs changed')
            audit=verify_output(snapshot,metadata['request_ids'])
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'causal eviction simulation from saved routes, instantaneous prefetch and transfer; no runtime',
                'source_sha256':before,'input_snapshot':snapshot,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**audit})

if __name__=='__main__':main()
