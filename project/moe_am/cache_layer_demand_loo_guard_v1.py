"""Guarded CPU-only launcher for leave-group-out native-demand diagnostics.

Frozen prior artifacts remain read-only. This module never requests a GPU;
incomplete output is preserved for explicit review rather than overwritten.
"""
import fcntl
from pathlib import Path
from .common import atomic_json,digest,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_cross_policy_diagnostic_v1 import check_prior
from .prefill_layer_quota_exploration_v1 import oracle_identity
from .prefill_oracle_lower_bound_v2 import validate_guard_root
from .cache_past16_eviction_guard_v1 import feature_identity
from .cache_truncated_layer_eviction_guard_v1 import SOURCES as BASE,PROJECT,checked_spec
from .selected_layer_real_timing_config_v1 import validate_selection
from .pinned_hot_trace_audit import MANIFEST
from .deepseek_layer_distance_timing_v3 import ROOT as TIMING_ROOT

ROOT=Path('/opt/moe/data/results/cache_layer_demand_loo_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_layer_demand_loo_v1')
TRUNCATED_ROOT=Path('/opt/moe/data/results/cache_truncated_layer_eviction_v1')
TRUNCATED_RECEIPT=Path('/opt/moe/data/execution/cache_truncated_layer_eviction_v1/complete.json')
WORKER='moe_am.cache_layer_demand_loo_v1'
ARMS=('segmented_demand','bounded_wait_demand')
OUTPUTS={'per_request.json','per_layer.json','per_token.json','folds.json'}
SOURCES=tuple(sorted(set(BASE)|{'moe_am/cache_layer_demand_loo_v1.py',
    'moe_am/cache_layer_demand_loo_guard_v1.py','tests/test_cache_layer_demand_loo_v1.py',
    'tests/test_cache_layer_demand_loo_guard_v1.py'}))
CONTRACTS=('tests.test_cache_layer_demand_loo_v1','tests.test_cache_layer_demand_loo_guard_v1')
TEST_COUNT=10


def native_source_snapshot(prior):
    """Bind native traces only; bulk trace hashing happens inside the worker."""
    config_path=TIMING_ROOT/'run_config.json'
    if any(p.is_symlink() or not p.is_file() for p in (MANIFEST,config_path)):
        raise ValueError('Native source manifest or timing config missing')
    config=read_json(config_path);manifest=read_json(MANIFEST);identity=config.get('identity')
    if (digest({k:v for k,v in config.items() if k!='identity'})!=identity
            or sha_file(config_path)!=prior.get('timing_config_sha256')
            or config.get('inputs',{}).get(str(MANIFEST))!=sha_file(MANIFEST)
            or manifest.get('passed') is not True or manifest.get('request_count')!=50):
        raise ValueError('Frozen native manifest/config binding differs')
    traces=manifest.get('traces');held=manifest.get('timing_request_ids')
    if not isinstance(traces,list) or len(traces)!=50 or not isinstance(held,list) or len(set(held))!=5:
        raise ValueError('Expected exactly 50 native traces and five held-out IDs')
    entries={}
    for row in traces:
        rid=row.get('id');path=Path(row.get('trace_path',''));meta=Path(row.get('metadata_path',''))
        if (not isinstance(rid,str) or not rid or rid in entries or not isinstance(row.get('document_group'),str)
                or not row['document_group'] or not path.is_absolute() or not meta.is_absolute()
                or path.is_symlink() or meta.is_symlink() or not path.is_file() or not meta.is_file()
                or config['inputs'].get(str(path))!=row.get('trace_sha256')
                or config['inputs'].get(str(meta))!=row.get('metadata_sha256') or sha_file(meta)!=row.get('metadata_sha256')):
            raise ValueError('Native trace/metadata binding differs: '+str(rid))
        info=path.stat()
        entries[rid]={'trace_path':str(path),'trace_sha256':row['trace_sha256'],'metadata_sha256':row['metadata_sha256'],
            'document_group':row['document_group'],'device':info.st_dev,'inode':info.st_ino,
            'bytes':info.st_size,'mtime_ns':info.st_mtime_ns}
    if not set(held)<=set(entries):raise ValueError('Held-out native IDs missing')
    groups={entries[r]['document_group'] for r in held}
    training=[r for r in entries if r not in held and entries[r]['document_group'] not in groups]
    if len(training)!=45 or len(entries)!=50:raise ValueError('Native group exclusion differs')
    return {'manifest_sha256':sha_file(MANIFEST),'timing_config_sha256':sha_file(config_path),
            'training_ids':sorted(training),'heldout_ids':sorted(held),'traces':entries}


def past_header_identity(prior,oracle,feature,selection):
    """Verify committed headers only; never read past prediction event bodies."""
    from .cache_truncated_layer_eviction_guard_v1 import PAST_ROOT,PAST_RECEIPT
    root=PAST_ROOT;receipt=PAST_RECEIPT;summary=root/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (receipt,summary)):raise ValueError('Past16 headers missing')
    r=read_json(receipt);s=read_json(summary);outputs=r.get('outputs_sha256');snap=r.get('input_snapshot',{})
    wanted={'per_request.json','per_layer_token.json','prediction_events.json','extra_state.json'}
    subset={k:feature[k] for k in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (r.get('passed') is not True or r.get('gpu_requested') is not False or r.get('summary_sha256')!=sha_file(summary)
            or not isinstance(outputs,dict) or set(outputs)!=wanted or outputs!=s.get('outputs_sha256')
            or s.get('passed') is not True or s.get('source')!=prior or s.get('oracle')!=oracle or s.get('feature')!=subset
            or snap.get('prior')!=prior or snap.get('oracle')!=oracle or snap.get('feature')!=feature
            or snap.get('selection')!=selection):raise ValueError('Past16 header identity differs')
    return {'past_receipt_sha256':sha_file(receipt),'past_summary_sha256':sha_file(summary),'past_outputs_sha256':dict(outputs)}


def source_hashes():
    result={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        result[str(path)]=sha_file(path)
    return result


def truncated_identity(prior,oracle,feature,selection,past,spec_sha,*,root=None,receipt_path=None):
    root=Path(root or TRUNCATED_ROOT);receipt_path=Path(receipt_path or TRUNCATED_RECEIPT);summary_path=root/'summary.json'
    if any(p.is_symlink() or not p.is_file() for p in (receipt_path,summary_path)):
        raise ValueError('Missing truncated-layer receipt or summary')
    receipt=read_json(receipt_path);summary=read_json(summary_path);outputs=receipt.get('outputs_sha256')
    wanted={'per_request.json','per_layer_token.json','prediction_events.json','simulation_cost.json'}
    snapshot=receipt.get('input_snapshot',{})
    subset={key:feature[key] for key in ('feature_receipt_sha256','feature_summary_sha256','feature_source_sha256')}
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path) or not isinstance(outputs,dict) or set(outputs)!=wanted
            or summary.get('passed') is not True or summary.get('requests')!=5
            or summary.get('arms')!=['segmented_baseline','bounded_wait'] or summary.get('outputs_sha256')!=outputs
            or summary.get('source')!=prior or summary.get('oracle')!=oracle or summary.get('feature')!=subset
            or summary.get('manifest_sha256')!=feature.get('manifest_sha256') or summary.get('past')!=past
            or summary.get('spec_sha256')!=spec_sha or snapshot.get('prior')!=prior or snapshot.get('oracle')!=oracle
            or snapshot.get('feature')!=feature or snapshot.get('selection')!=selection or snapshot.get('past')!=past
            or snapshot.get('spec_sha256')!=spec_sha):
        raise ValueError('Truncated-layer committed identity differs')
    if any(not isinstance(want,str) or len(want)!=64 for want in outputs.values()):
        raise ValueError('Truncated committed output digest malformed')
    sources=receipt.get('source_sha256')
    required={str(PROJECT/'moe_am/cache_truncated_layer_eviction_v1.py'),
              str(PROJECT/'moe_am/cache_truncated_layer_eviction_guard_v1.py'),
              str(PROJECT/'moe_am/cache_truncated_layer_eviction_v1.spec.json')}
    if not isinstance(sources,dict) or not required<=set(sources):raise ValueError('Truncated source inventory missing')
    if sources[str(PROJECT/'moe_am/cache_truncated_layer_eviction_v1.spec.json')]!=spec_sha:
        raise ValueError('Frozen truncated spec differs')
    for name,want in sources.items():
        path=Path(name)
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or sha_file(path)!=want:
            raise ValueError('Truncated source SHA changed: '+name)
    return {'truncated_receipt_sha256':sha_file(receipt_path),'truncated_summary_sha256':sha_file(summary_path),
            'truncated_outputs_sha256':dict(outputs),'spec_sha256':spec_sha}


def verify_output(snapshot,ids,root=ROOT):
    root=Path(root);summary_path=root/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('LOO summary missing')
    summary=read_json(summary_path);outputs=summary.get('outputs_sha256');source=summary.get('source')
    if (summary.get('passed') is not True or summary.get('requests')!=45 or summary.get('arms')!=list(ARMS)
            or summary.get('spec_sha256')!=snapshot['spec_sha256'] or not isinstance(source,dict)
            or source.get('truncated')!=snapshot['truncated'] or source.get('selection')!=snapshot['selection']
            or source.get('training_manifest_sha256')!=snapshot['native']['manifest_sha256']
            or source.get('timing_config_sha256')!=snapshot['native']['timing_config_sha256']
            or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('LOO summary, source or output inventory differs')
    for name,want in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=want:raise ValueError('LOO output SHA differs')
    rows=read_json(root/'per_request.json');layers=read_json(root/'per_layer.json')
    tokens=read_json(root/'per_token.json');folds=read_json(root/'folds.json')
    if (len(ids)!=45 or len(set(ids))!=45 or len(rows)!=90
            or {(x['request_id'],x['arm']) for x in rows}!={(rid,arm) for rid in ids for arm in ARMS}
            or len(layers)!=2340 or {(x['request_id'],x['arm'],x['layer']) for x in layers}!=
                {(rid,arm,layer) for rid in ids for arm in ARMS for layer in range(1,27)}
            or len(folds)!=45 or {x['request_id'] for x in folds}!=set(ids)):
        raise ValueError('LOO request, layer or fold coverage differs')
    row_map={(x['request_id'],x['arm']):x for x in rows};expected_tokens=set()
    for rid in ids:
        a=row_map[(rid,ARMS[0])];b=row_map[(rid,ARMS[1])];n=a.get('decode_steps')
        if type(n) is not int or n<1 or n>64 or b.get('decode_steps')!=n:
            raise ValueError('LOO decode length differs between arms')
        expected_tokens.update((rid,arm,step) for arm in ARMS for step in range(n))
    if len(tokens)!=len(expected_tokens) or {(x['request_id'],x['arm'],x['decode_step']) for x in tokens}!=expected_tokens:
        raise ValueError('LOO Token coverage differs')
    per_layer={};per_token={}
    for item in layers:
        key=(item['request_id'],item['arm']);h=item.get('demand_hits');m=item.get('demand_misses')
        n=row_map[key]['decode_steps']
        if any(type(x) is not int or x<0 for x in (h,m)) or h+m!=6*n:raise ValueError('LOO layer demand differs')
        v=per_layer.setdefault(key,[0,0]);v[0]+=h;v[1]+=m
    for item in tokens:
        key=(item['request_id'],item['arm']);h=item.get('demand_hits');m=item.get('demand_misses')
        if any(type(x) is not int or x<0 for x in (h,m)) or h+m!=26*6:raise ValueError('LOO Token demand differs')
        v=per_token.setdefault(key,[0,0]);v[0]+=h;v[1]+=m
    for key,row in row_map.items():
        h=row.get('demand_hits');m=row.get('demand_misses');n=row['decode_steps']
        costs=[row.get(name) for name in ('replay_wall_ns','replay_process_cpu_ns','admit_calls','admit_wall_ns','changed_victims','max_history_tokens')]
        if (any(type(x) is not int or x<0 for x in (h,m,*costs)) or [h,m]!=per_layer[key] or [h,m]!=per_token[key]
                or h+m!=n*26*6 or row.get('prefetch_loads')!=0 or row.get('total_loads')!=m
                or row['changed_victims']>row['admit_calls'] or row['max_history_tokens']>min(n,16)
                or (row['arm']==ARMS[0] and (row['changed_victims'] or row['max_history_tokens']))):
            raise ValueError('LOO demand, cost or history accounting differs')
    groups={rid:snapshot['native']['traces'][rid]['document_group'] for rid in ids}
    for fold in folds:
        rid=fold['request_id'];allowed={other for other in ids if groups[other]!=groups[rid]}
        if (fold.get('excluded_group')!=groups[rid] or fold.get('prior_document_count')!=len(allowed)
                or len(allowed)!=44 or set(fold.get('prior_document_ids',[]))!=allowed
                or len(fold.get('prior_document_ids',[]))!=44 or fold.get('effective_prior_weight')!=45):
            raise ValueError('LOO prior document group exclusion differs')
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs,
            'request_rows':len(rows),'layer_rows':len(layers),'token_rows':len(tokens),'fold_rows':len(folds)}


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
        feature=feature_identity(prior);selection=validate_selection();past=past_header_identity(prior,oracle,feature,selection)
        spec=checked_spec();truncated=truncated_identity(prior,oracle,feature,selection,past,spec);manifest=native_source_snapshot(prior)
        snapshot={'prior':prior,'oracle':oracle,'feature':feature,'selection':selection,'past':past,
                  'spec_sha256':spec,'truncated':truncated,'native':manifest}
        budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='layer-demand-loo-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU contracts failed or skipped')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection() or spec!=checked_spec()
                    or past!=past_header_identity(prior,oracle,feature,selection)
                    or truncated!=truncated_identity(prior,oracle,feature,selection,past,spec) or manifest!=native_source_snapshot(prior)):
                raise RuntimeError('Frozen source or inputs changed')
            validate_guard_root(ROOT)
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='layer-demand-loo-cpu-replay')
            if (before!=source_hashes() or prior!=check_prior()[3] or oracle!=oracle_identity(prior)
                    or feature!=feature_identity(prior) or selection!=validate_selection() or spec!=checked_spec()
                    or past!=past_header_identity(prior,oracle,feature,selection)
                    or truncated!=truncated_identity(prior,oracle,feature,selection,past,spec) or manifest!=native_source_snapshot(prior)):
                raise RuntimeError('Frozen source or inputs changed')
            audit=verify_output(snapshot,manifest['training_ids'])
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'leave-group-out causal cache simulation, instantaneous transfers; no inference or GPU',
                'source_sha256':before,'input_snapshot':snapshot,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**audit})

if __name__=='__main__':main()
