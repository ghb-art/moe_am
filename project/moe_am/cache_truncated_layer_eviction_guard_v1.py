"""CPU-only guard for independent causal truncated-layer cache replay.

This launcher does not execute models or touch GPU services. Existing prefill,
native feature, oracle and past16 results stay read-only and are SHA-bound.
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
from .cache_past16_eviction_guard_v1 import SOURCES as BASE,PROJECT,feature_identity
from .selected_layer_real_timing_config_v1 import validate_selection
from .cache_truncated_layer_eviction_v1 import checked_spec

ROOT=Path('/opt/moe/data/results/cache_truncated_layer_eviction_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_truncated_layer_eviction_v1')
PAST_ROOT=Path('/opt/moe/data/results/cache_past16_eviction_replay_v1')
PAST_RECEIPT=Path('/opt/moe/data/execution/cache_past16_eviction_replay_v1/complete.json')
WORKER='moe_am.cache_truncated_layer_eviction_v1'
ARMS=('segmented_baseline','bounded_wait')
OUTPUTS={'per_request.json','per_layer_token.json','prediction_events.json','simulation_cost.json'}
SOURCES=tuple(sorted(set(BASE)|{'moe_am/cache_truncated_layer_eviction_v1.py',
    'moe_am/cache_truncated_layer_eviction_v1.spec.json',
    'moe_am/cache_truncated_layer_eviction_guard_v1.py','tests/test_cache_truncated_layer_eviction_v1.py',
    'tests/test_cache_truncated_layer_eviction_guard_v1.py'}))
CONTRACTS=('tests.test_cache_truncated_layer_eviction_v1','tests.test_cache_truncated_layer_eviction_guard_v1')
TEST_COUNT=12


def source_hashes():
    out={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        out[str(path)]=sha_file(path)
    return out


def past_identity(prior,oracle,feature,selection,*,root=None,receipt_path=None):
    root=Path(root or PAST_ROOT);receipt_path=Path(receipt_path or PAST_RECEIPT);summary_path=root/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (receipt_path,summary_path)):
        raise ValueError('Past16 receipt or summary missing')
    receipt=read_json(receipt_path);summary=read_json(summary_path);outputs=receipt.get('outputs_sha256')
    expected={'per_request.json','per_layer_token.json','prediction_events.json','extra_state.json'}
    snapshot=receipt.get('input_snapshot',{})
    worker_feature={k:feature[k] for k in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path) or not isinstance(outputs,dict) or set(outputs)!=expected
            or summary.get('passed') is not True or summary.get('source')!=prior or summary.get('oracle')!=oracle
            or summary.get('feature')!=worker_feature or summary.get('manifest_sha256')!=feature.get('manifest_sha256')
            or summary.get('requests')!=5 or summary.get('arms')!=['segmented_baseline','past16_lru','past16_prior_lru']
            or summary.get('outputs_sha256')!=outputs or snapshot.get('prior')!=prior or snapshot.get('oracle')!=oracle
            or snapshot.get('feature')!=feature or snapshot.get('selection')!=selection):
        raise ValueError('Past16 committed source identity differs')
    for name,want in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('Past16 output SHA differs')
    sources=receipt.get('source_sha256');required={str(PROJECT/'moe_am/cache_past16_eviction_replay_v1.py'),
                                                     str(PROJECT/'moe_am/cache_past16_eviction_guard_v1.py')}
    if not isinstance(sources,dict) or not required<=set(sources):raise ValueError('Past16 source inventory differs')
    for name,want in sources.items():
        path=Path(name)
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or sha_file(path)!=want:
            raise ValueError('Past16 source SHA changed: '+name)
    return {'past_receipt_sha256':sha_file(receipt_path),'past_summary_sha256':sha_file(summary_path),
            'past_outputs_sha256':dict(outputs)}


def verify_output(snapshot,ids,root=ROOT,oracle_root=ORACLE_ROOT):
    root=Path(root);summary_path=root/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('Replay summary missing')
    summary=read_json(summary_path);outputs=summary.get('outputs_sha256');feature=snapshot['feature']
    worker_feature={k:feature[k] for k in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (summary.get('passed') is not True or summary.get('requests')!=5 or summary.get('arms')!=list(ARMS)
            or summary.get('source')!=snapshot['prior'] or summary.get('oracle')!=snapshot['oracle']
            or summary.get('feature')!=worker_feature or summary.get('past')!=snapshot['past']
            or summary.get('manifest_sha256')!=feature['manifest_sha256'] or summary.get('spec_sha256')!=snapshot['spec_sha256']
            or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('Replay summary, source or output inventory differs')
    for name,want in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('Replay output SHA differs')
    rows=read_json(root/'per_request.json');details=read_json(root/'per_layer_token.json')
    decisions=read_json(root/'prediction_events.json');states=read_json(root/'simulation_cost.json')
    if (len(ids)!=5 or len(set(ids))!=5 or len(rows)!=10
            or {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in ARMS}
            or len(details)!=16640 or {(x['request_id'],x['arm'],x['decode_step'],x['layer']) for x in details}!=
                {(rid,arm,t,l) for rid in ids for arm in ARMS for t in range(64) for l in range(1,27)}
            or len(decisions)!=16000 or {(x['request_id'],x['arm'],x['step'],x['layer']) for x in decisions}!=
                {(rid,arm,t,l) for rid in ids for arm in ARMS for t in range(64) for l in range(2,27)}
            or len(states)!=10 or {(x['request_id'],x['arm']) for x in states}!={(rid,arm) for rid in ids for arm in ARMS}):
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
        calls=state.get('admit_calls')
        cost=[state.get(name) for name in ('admit_calls','admit_wall_ns','replay_wall_ns','replay_process_cpu_ns')]
        if (any(type(x) is not int or x<0 for x in cost) or not isinstance(state.get('timer_scope'),str)
                or not state['timer_scope']):
            raise ValueError('Simulation cost instrumentation differs')
        if state['arm']=='bounded_wait':
            hist=state.get('max_history_tokens');entries=state.get('max_nonzero_count_entries')
            changed=state.get('changed_victims');evictions=state.get('full_evictions');scored=state.get('scored_candidates')
            if (state.get('completed_tokens')!=64 or hist!=16 or type(entries) is not int or not 0<=entries<=26*64
                    or state.get('prior_entries')!=26*64 or any(type(x) is not int or x<0 for x in (changed,evictions,scored))
                    or changed>evictions or evictions>calls or scored>16*evictions):
                raise ValueError('Bounded-wait state or victim accounting differs')
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs,'request_rows':len(rows),
            'layer_token_rows':len(details),'prediction_rows':len(decisions),'state_rows':len(states)}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:raise RuntimeError('Worker and guard contracts not frozen')
    partial=ROOT.with_name(ROOT.name+'.partial')
    if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve prior or incomplete outputs')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output appeared')
        before=source_hashes();metadata,_,_,prior=check_prior();oracle=oracle_identity(prior)
        feature=feature_identity(prior);selection=validate_selection();past=past_identity(prior,oracle,feature,selection)
        manifest=input_manifest();spec_sha=checked_spec()
        snapshot={'prior':prior,'oracle':oracle,'feature':feature,'selection':selection,'past':past,
                  'spec_sha256':spec_sha,'input_manifest':manifest}
        budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='truncated-layer-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection()
                    or past!=past_identity(prior,oracle,feature,selection) or manifest!=input_manifest()
                    or spec_sha!=checked_spec()):
                raise RuntimeError('Frozen source or inputs changed')
            validate_guard_root(ROOT)
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='truncated-layer-cpu-replay')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection()
                    or past!=past_identity(prior,oracle,feature,selection) or manifest!=input_manifest()
                    or spec_sha!=checked_spec()):
                raise RuntimeError('Frozen source or inputs changed')
            audit=verify_output(snapshot,metadata['request_ids'])
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'causal logical cache replay, instantaneous prediction and transfers; no runtime or GPU',
                'source_sha256':before,'input_snapshot':snapshot,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**audit})

if __name__=='__main__':main()
