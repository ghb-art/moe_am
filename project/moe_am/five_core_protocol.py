"""Freeze the scientific identity of one five-core comparison run."""
from __future__ import annotations

import random
from pathlib import Path
import shutil

from .common import atomic_json, digest, read_json, sha_file
from .five_core_prepare import ROOT, MODEL, REVISION, SOURCE, TIMING_IDS, budget

IMAGE='sha256:fcccc358405a9f491d42fdfd9f86f02cacf83e12f535b4f16dab9cd2fbeb72cb'
METHODS=['pure','direct','fate_gpu','fate_cpu','finemoe','moe_infinity',
         'local_first','direct_dual','local_dual']
CORE_NAMES=['five_core_comparison.py','five_core_prepare.py','five_core_protocol.py',
            'five_core_methods.py','five_core_live.py','five_core_evaluation.py']
CORE_TESTS=['test_five_core_prepare.py','test_five_core_protocol.py',
            'test_five_core_methods.py','test_five_core_live.py','test_five_core_evaluation.py']
PRIOR_SOURCE=['adapters.py','collector.py','common.py','full_trace_precheck.py','guard.py',
    'history_capture_v2.py','history_common.py','history_evaluation.py','history_full_accuracy.py',
    'history_live_b.py','history_prediction.py','history_v2_budget.py','history_v2_finalize.py',
    'joint_adapters.py','joint_collector.py','joint_guard.py','joint_spec.py',
    'local_cross_layer_index.py','local_cross_layer_request.py','local_opt_accuracy.py',
    'noextra_equivalence.py','noextra_precision.py','pipeline.py','spec.py','bootstrap.py']


def timing_order():
    """Pre-register every request/method slot without timing-based selection."""
    base=list(METHODS);random.Random(17).shuffle(base)
    rows=[]
    for round_index in range(3):
        for request_index,rid in enumerate(TIMING_IDS):
            shift=(round_index*5+request_index)%len(base)
            rows.append({'request_id':rid,'round':round_index,
                         'methods':base[shift:]+base[:shift]})
    return rows


def freeze():
    source=read_json(ROOT/'source_manifest.json');sidecars=read_json(ROOT/'sidecars.complete.json')
    if (source.get('passed') is not True or source.get('request_count')!=50
            or sidecars.get('passed') is not True or sidecars.get('requests')!=50
            or sidecars.get('source_manifest_sha256')!=sha_file(ROOT/'source_manifest.json')):
        raise ValueError('Complete and associated source and sidecars are required')
    budget(32 << 20)
    project=Path('/opt/moe/project'); code=project/'moe_am';tests=project/'tests'
    missing=[name for name in CORE_NAMES if not (code/name).is_file()]
    if missing:raise ValueError('Five-core implementation incomplete: '+repr(missing))
    sources={name:sha_file(code/name) for name in sorted(set(PRIOR_SOURCE)|set(CORE_NAMES))}
    test_files=[tests/name for name in CORE_TESTS]
    if any(not p.is_file() for p in test_files):raise ValueError('Five-core core tests incomplete')
    test_hashes={p.name:sha_file(p) for p in test_files}
    reference=read_json(Path('/opt/moe/data/results/local_cross_layer_optimized_v1/run_config.json'))
    if any(sources[name]!=sha for name,sha in reference.get('sources',{}).items() if name in sources):
        raise ValueError('Frozen original local implementation differs')
    order=timing_order()
    protocol={'schema':'five-core-comparison-v1','seed':17,'base_image':IMAGE,
        'model_key':'deepseek','model_path':str(MODEL),'model_revision':REVISION,
        'source_dir':str(SOURCE),'source_manifest_sha256':sha_file(ROOT/'source_manifest.json'),
        'sidecars_complete_sha256':sha_file(ROOT/'sidecars.complete.json'),
        'preimplementation_snapshot_sha256':sha_file(ROOT/'preimplementation_snapshot.json'),
        'sidecar_preparation_source_audit_sha256':sha_file(ROOT/'prepare_source_audit/change_receipt.json'),
        'method_implementation_audit_sha256':sha_file(ROOT/'method_implementation_audit.md'),
        'model_config_sha256':sha_file(MODEL/'config.json'),
        'precision_settings_path':'/opt/moe/data/results/local_cross_layer_noextra_v1/precision_settings.json',
        'precision_settings_sha256':'66b7e353bc9b67ce53f334fb9e692646bd3c062e81114c00682b79d40e87a061',
        'sources':sources,'tests':test_hashes,'timing_request_ids':TIMING_IDS,
        'requests':50,'decode_tokens':3200,'target_layers':list(range(2,27)),
        'physical_layers':27,'hidden_size':2048,'moe_layers':list(range(1,27)),
        'experts':64,'top_k':6,'methods':METHODS,'rounds':3,'warmup_decode':8,
        'timing_order':order,'batch_size':1,'max_new_tokens':65,'generation':'greedy',
        'dtype':'bfloat16','attention':'eager','route':'native_rmsnorm_and_gate',
        'cpu_consumer':True,'serial':True,'gpu_worker_thread_settings':4,
        'first_trigger':'E0_source_post_attention_norm_pre',
        'corrected_trigger':'E3_source_moe_output','accuracy_main_excludes_first_decode':True,
        'confidence':'2000 paired request bootstrap, conditional on shared leave-one-out history',
        'candidate_policy':{'exclude_self_and_document_group':True,
            'online':'completed tokens only','local_min_history_step':1,'fine_min_history_step':0,
            'invalid_retrieval_fallback':'direct_E0','infinity_empty_prefix':'sum_legal_history_counts'},
        'paper_references':{'fate':'f7c0eebc9648b0335c2f18a85acf88a438096480',
            'finemoe':'80717e96e6f52aaad6032b8844d6973a2daccca6',
            'moe_infinity':'c87fa0a2c94b44725e5639c0598c6ccc37359cde'},
        'bounds':{'global_results_bytes':24<<30,'new_results_bytes':4<<30,'disk_reserve_bytes':20<<30}}
    output=ROOT/'run_config.json'
    if output.exists():
        if read_json(output)!=protocol:raise ValueError('Frozen five-core identity changed')
    else:
        snapshot=ROOT/'source_final'
        for origin,inventory in ((code,sources),(tests,test_hashes)):
            for name,wanted in inventory.items():
                dst=snapshot/origin.name/name;dst.parent.mkdir(parents=True,exist_ok=True)
                if dst.exists() and sha_file(dst)!=wanted:raise ValueError('Existing source snapshot changed')
                if not dst.exists():shutil.copy2(origin/name,dst)
                if sha_file(dst)!=wanted:raise ValueError('Source snapshot copy mismatch')
        atomic_json(snapshot/'manifest.json',{'sources':sources,'tests':test_hashes})
        atomic_json(output,protocol)
    return protocol


def verify():
    config=read_json(ROOT/'run_config.json')
    project=Path('/opt/moe/project')
    for kind,sub in (('sources','moe_am'),('tests','tests')):
        for name,wanted in config[kind].items():
            if sha_file(project/sub/name)!=wanted or sha_file(ROOT/'source_final'/sub/name)!=wanted:
                raise ValueError('Frozen '+kind+' changed: '+name)
    if (sha_file(ROOT/'source_manifest.json')!=config['source_manifest_sha256']
            or sha_file(ROOT/'sidecars.complete.json')!=config['sidecars_complete_sha256']
            or sha_file(ROOT/'preimplementation_snapshot.json')!=config['preimplementation_snapshot_sha256']
            or sha_file(ROOT/'prepare_source_audit/change_receipt.json')!=config['sidecar_preparation_source_audit_sha256']
            or sha_file(ROOT/'method_implementation_audit.md')!=config['method_implementation_audit_sha256']):
        raise ValueError('Frozen input identities changed')
    return config


def freeze_late(name):
    """Freeze profiler/report separately before their first use.

    These components cannot influence the sealed prediction-core measurements;
    registering them later avoids editing any source bound to earlier stages.
    """
    if name not in ('profile','report'):raise ValueError('Unknown late component')
    verify(); project=Path('/opt/moe/project')
    source=project/'moe_am'/('five_core_'+name+'.py')
    test=project/'tests'/('test_five_core_'+name+'.py')
    if not source.is_file() or not test.is_file():raise ValueError('Component and tests are required: '+name)
    record={'schema':'five-core-late-source-v1','component':name,
        'core_config_sha256':sha_file(ROOT/'run_config.json'),
        'source_name':source.name,'source_sha256':sha_file(source),
        'test_name':test.name,'test_sha256':sha_file(test)}
    directory=ROOT/'late_source'/name;directory.mkdir(parents=True,exist_ok=True)
    for p in (source,test):
        dst=directory/p.name
        if dst.exists() and sha_file(dst)!=sha_file(p):raise ValueError('Late source snapshot changed: '+name)
        if not dst.exists():shutil.copy2(p,dst)
    manifest=directory/'manifest.json'
    if manifest.exists() and read_json(manifest)!=record:raise ValueError('Late component identity changed: '+name)
    if not manifest.exists():atomic_json(manifest,record)
    return manifest


def verify_late(name, expected=None):
    if name not in ('profile','report'):raise ValueError('Unknown late component')
    manifest=ROOT/'late_source'/name/'manifest.json'
    if expected is not None and sha_file(manifest)!=expected:raise ValueError('Late component receipt changed')
    record=read_json(manifest);project=Path('/opt/moe/project')
    if record.get('core_config_sha256')!=sha_file(ROOT/'run_config.json'):
        raise ValueError('Late component belongs to another experiment')
    for kind,sub in (('source','moe_am'),('test','tests')):
        filename=record[kind+'_name'];wanted=record[kind+'_sha256']
        if (sha_file(project/sub/filename)!=wanted or
                sha_file(manifest.parent/filename)!=wanted):
            raise ValueError('Late component source or snapshot changed: '+name)
    return record
