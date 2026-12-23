"""Guarded CPU-only launcher for native-history cache-feature diagnostics.

No model, prediction, caching policy, or GPU runs in this launcher. Source
records and the prior selection audit are read only. Existing or interrupted
output is preserved rather than overwritten or silently resumed.
"""
import fcntl
from pathlib import Path

from .cache_replacement_launcher_v1 import input_manifest
from .common import atomic_json,digest,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_oracle_lower_bound_v2 import validate_guard_root
from .prefill_temporal_layer_selection_launcher_v1 import FILES as BASE,PROJECT
from .selected_layer_real_timing_config_v1 import validate_selection
from .prefill_cross_policy_diagnostic_v1 import check_prior

ROOT=Path('/opt/moe/data/results/cache_temporal_feature_diagnostic_v1')
EXECUTION=Path('/opt/moe/data/execution/cache_temporal_feature_diagnostic_v1')
SELECTION=Path('/opt/moe/data/results/prefill_temporal_layer_selection_v1')
SELECTION_RECEIPT=Path('/opt/moe/data/execution/prefill_temporal_layer_selection_v1/complete.json')
SOURCE_MANIFEST=Path('/opt/moe/data/results/deepseek_five_core_comparison_v1/source_manifest.json')
WORKER='moe_am.cache_temporal_feature_diagnostic_v1'
SOURCES=tuple(sorted(set(BASE)|{'moe_am/cache_temporal_feature_diagnostic_v1.py',
    'moe_am/cache_temporal_feature_guard_v1.py','tests/test_cache_temporal_feature_diagnostic_v1.py',
    'tests/test_cache_temporal_feature_guard_v1.py','moe_am/pinned_hot_trace_audit.py',
    'moe_am/selected_layer_real_timing_config_v1.py','moe_am/selected_layer_real_timing_controller_v1.py'}))
CONTRACTS=('tests.test_cache_temporal_feature_diagnostic_v1','tests.test_cache_temporal_feature_guard_v1')
TEST_COUNT=9
OUTPUTS=frozenset(('per_request_layer.json','layer_feature_summary.json','folds.json'))


def source_hashes():
    result={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        result[str(path)]=sha_file(path)
    return result


def input_snapshot(*,receipt_path=None,selection=None,manifest_path=None,native_inputs=None,
                   selection_identity=None,prior_identity=None):
    """Bind the completed 45/5 selection and all trace/metadata identities.

    The lightweight input manifest stat-binds bulk traces; the guarded worker
    must additionally read and verify each complete native trace SHA before
    reading its expert IDs. No future route values are read in this function.
    """
    receipt_path=Path(receipt_path or SELECTION_RECEIPT)
    selection=Path(selection or SELECTION);manifest_path=Path(manifest_path or SOURCE_MANIFEST)
    summary_path=selection/'summary.json';scores_path=selection/'training_layer_scores.json'
    paths=(receipt_path,summary_path,scores_path,manifest_path)
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Missing prior input or unsafe path')
    receipt,summary,scores,manifest=(read_json(p) for p in paths)
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(summary_path)
            or receipt.get('outputs_sha256',{}).get('training_layer_scores.json')!=sha_file(scores_path)
            or summary.get('passed') is not True or summary.get('training_request_count')!=45
            or summary.get('evaluation_request_count')!=5
            or summary.get('outputs_sha256',{}).get('training_layer_scores.json')!=sha_file(scores_path)
            or receipt.get('training_manifest_sha256')!=sha_file(manifest_path)
            or summary.get('training_manifest_sha256')!=sha_file(manifest_path)
            or manifest.get('passed') is not True or manifest.get('request_count')!=50):
        raise ValueError('Prior selection and source manifest identity differ')
    records=manifest.get('traces');hold=manifest.get('timing_request_ids')
    if not isinstance(records,list) or len(records)!=50 or not isinstance(hold,list) or len(hold)!=5 or len(set(hold))!=5:
        raise ValueError('Expected 50 requests and five distinct held-out requests')
    by_id={x.get('id'):x for x in records if isinstance(x,dict)}
    if len(by_id)!=50 or None in by_id or not set(hold)<=set(by_id):raise ValueError('Duplicate or missing native request')
    if any(not isinstance(x.get('document_group'),str) or not x['document_group'] for x in records):
        raise ValueError('Missing native document group')
    excluded_groups={by_id[rid]['document_group'] for rid in hold}
    train={rid for rid,row in by_id.items() if rid not in hold and row['document_group'] not in excluded_groups}
    excluded=set(by_id)-train
    if (len(train)!=45 or len(excluded)!=5 or set(scores.get('training_ids',[]))!=train
            or {x.get('id') for x in scores.get('excluded',[]) if isinstance(x,dict)}!=excluded):
        raise ValueError('45/5 document-group split differs from prior selection')
    native_inputs=input_manifest() if native_inputs is None else native_inputs
    requests=native_inputs.get('requests') if isinstance(native_inputs,dict) else None
    if not isinstance(requests,dict) or set(requests)!=set(by_id):raise ValueError('Native trace request coverage differs')
    for rid,row in by_id.items():
        expected=requests[rid]
        if (row.get('trace_path')!=expected.get('trace_path')
                or row.get('trace_sha256')!=expected.get('trace_sha256_expected')
                or row.get('metadata_sha256')!=expected.get('trace_metadata_sha256')):
            raise ValueError('Native trace/metadata SHA differs: '+str(rid))
    selection_identity=validate_selection() if selection_identity is None else selection_identity
    prior_identity=check_prior()[3] if prior_identity is None else prior_identity
    return {'selection_receipt_sha256':sha_file(receipt_path),'selection_summary_sha256':sha_file(summary_path),
        'selection_scores_sha256':sha_file(scores_path),'training_manifest_sha256':sha_file(manifest_path),
        'native_input_manifest_sha256':digest(native_inputs),'training_request_ids':sorted(train),
        'evaluation_request_ids':sorted(hold),'excluded_document_groups':sorted(excluded_groups),
        'document_groups':{rid:row['document_group'] for rid,row in sorted(by_id.items())},
        'selection':selection_identity,'source':prior_identity}


def verify_output(snapshot,root=ROOT):
    root=Path(root);path=root/'summary.json'
    if path.is_symlink() or not path.is_file():raise ValueError('Diagnostic summary missing')
    summary=read_json(path);outputs=summary.get('outputs_sha256')
    if (summary.get('passed') is not True or summary.get('source')!=snapshot['source']
            or summary.get('selection')!=snapshot['selection']
            or summary.get('manifest_sha256')!=snapshot['training_manifest_sha256']
            or summary.get('training_requests')!=45 or summary.get('exploratory_requests')!=5
            or summary.get('layers')!=26 or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('Diagnostic identity, coverage or output inventory differs')
    for name,expected in outputs.items():
        file=root/name
        if file.is_symlink() or not file.is_file() or sha_file(file)!=expected:raise ValueError('Diagnostic output SHA differs')
    rows=read_json(root/'per_request_layer.json')
    ids=snapshot['training_request_ids']+snapshot['evaluation_request_ids']
    if (not isinstance(rows,list) or len(rows)!=1300 or
            {(x.get('request_id'),x.get('layer')) for x in rows}!=
            {(rid,layer) for rid in ids for layer in range(1,27)}):
        raise ValueError('Per-request and physical-layer coverage differs')
    train=set(snapshot['training_request_ids']);evaluation=set(snapshot['evaluation_request_ids'])
    if any(not isinstance(row.get('phases'),dict) or row.get('split')!=
           ('training_loo_group' if row['request_id'] in train else 'heldout_exploratory')
           or row['request_id'] not in train|evaluation for row in rows):
        raise ValueError('Per-request split or phase inventory differs')
    features={'frequency8','frequency16','recency','prior'};phases={'early','warm'}
    expected_summary=set()
    for row in rows:
        if set(row['phases'])!=phases:raise ValueError('Unexpected feature phases')
        for phase,value in row['phases'].items():
            n=value.get('events');hits=value.get('top6_overlap_sum');bins=value.get('bins')
            if (type(n) is not int or n<0 or not isinstance(hits,dict) or set(hits)!=features
                    or any(type(v) is not int or not 0<=v<=6*n for v in hits.values())
                    or not isinstance(bins,list)):
                raise ValueError('Invalid feature event or overlap count')
            seen=set();totals={feature:[0,0] for feature in features}
            for entry in bins:
                feature,label=entry.get('feature'),entry.get('bin');count=entry.get('candidates');demand=entry.get('actual_demand')
                if (feature not in features or not isinstance(label,str) or (feature,label) in seen
                        or type(count) is not int or type(demand) is not int or not 0<=demand<=count):
                    raise ValueError('Invalid or duplicate feature bin')
                seen.add((feature,label));totals[feature][0]+=count;totals[feature][1]+=demand
            if any(total!=[64*n,6*n] for total in totals.values()):raise ValueError('Feature bin totals differ')
            if n:
                expected_summary.update((row['split'],row['layer'],phase,feature) for feature in features)
    aggregate=read_json(root/'layer_feature_summary.json')
    if not isinstance(aggregate,list):raise ValueError('Feature distribution summary is not a list')
    top=set();all_keys=set()
    for row in aggregate:
        if not isinstance(row,dict):raise ValueError('Invalid feature distribution row')
        key=(row.get('split'),row.get('layer'),row.get('phase'),row.get('feature'),row.get('kind'),row.get('bin'))
        n=row.get('requests');value=row.get('mean_request_rate')
        if (key in all_keys or key[0] not in ('training_loo_group','heldout_exploratory') or key[1] not in range(1,27)
                or key[2] not in phases or key[3] not in features or key[4] not in ('top6_overlap','demand_probability')
                or type(n) is not int or not 1<=n<=(45 if key[0]=='training_loo_group' else 5)
                or type(value) not in (int,float) or not 0<=value<=1):
            raise ValueError('Invalid or duplicate feature distribution row')
        all_keys.add(key)
        if key[4]=='top6_overlap':
            if key[5] is not None:raise ValueError('Unexpected overlap bin')
            top.add(key[:4])
        elif not isinstance(key[5],str):raise ValueError('Missing demand-probability bin')
    if top!=expected_summary:raise ValueError('Feature overlap summary coverage differs')
    folds=read_json(root/'folds.json');fold_info=folds.get('folds') if isinstance(folds,dict) else None
    groups=snapshot['document_groups']
    if (not isinstance(fold_info,dict) or set(fold_info)!=set(ids)
            or set(folds.get('training_ids',[]))!=train or
            {x.get('id') for x in folds.get('excluded',[]) if isinstance(x,dict)}!=evaluation):
        raise ValueError('Feature prior-fold coverage differs')
    for rid,value in fold_info.items():
        group=groups[rid] if rid in train else None
        count=sum(groups[t]!=group for t in train)
        if value.get('prior_excluded_group')!=group or value.get('prior_request_count')!=count:
            raise ValueError('Feature prior fold leaks its request group')
    return {'summary_sha256':sha_file(path),'outputs_sha256':outputs}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<1:raise RuntimeError('Worker/guard contract count not frozen')
    partial=ROOT.with_name(ROOT.name+'.partial')
    if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing or interrupted diagnostic')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output appeared')
        before=source_hashes();snapshot=input_snapshot();budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='cache-feature-cpu-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image CPU feature contracts failed or skipped')
            if before!=source_hashes() or snapshot!=input_snapshot():raise RuntimeError('Frozen source or inputs changed')
            validate_guard_root(ROOT)
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='cache-feature-cpu-analysis')
            if before!=source_hashes() or snapshot!=input_snapshot():raise RuntimeError('Frozen source or inputs changed')
            audit=verify_output(snapshot)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'native routing only; no model, cache-policy execution or GPU',
                'source_sha256':before,'input_snapshot':snapshot,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**audit})

if __name__=='__main__':main()
