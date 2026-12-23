"""Validate CPU-selected target layers and prepare a frozen GPU configuration."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .deepseek_layer_distance_timing_v3 import ROOT as PRIOR_ROOT,STAGE as PRIOR_STAGE
from .local_single_pipeline import check_stage,check_worker_receipt,validate_config,verify
from .selected_layer_real_timing_controller_v1 import ROOT,EXECUTION,SMOKE_STAGE,STAGE,MODULE,POLICIES

SELECTION=Path('/opt/moe/data/results/prefill_temporal_layer_selection_v1')
SELECTION_RECEIPT=Path('/opt/moe/data/execution/prefill_temporal_layer_selection_v1/complete.json')
EXPECTED=(26,21,25,24,22,23,2,18,19,20,17,4)
CONFIG=EXECUTION/'config.json'


def validate_selection(receipt_path=SELECTION_RECEIPT,root=SELECTION):
    receipt_path=Path(receipt_path);root=Path(root)
    paths=(receipt_path,root/'summary.json',root/'training_layer_scores.json')
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Missing or unsafe selection receipt')
    receipt,summary,training=(read_json(p) for p in paths)
    if (receipt.get('passed') is not True or receipt.get('gpu_requested') is not False
            or receipt.get('summary_sha256')!=sha_file(paths[1])
            or receipt.get('outputs_sha256',{}).get('training_layer_scores.json')!=sha_file(paths[2])
            or summary.get('outputs_sha256',{}).get('training_layer_scores.json')!=sha_file(paths[2])
            or summary.get('passed') is not True or summary.get('training_request_count')!=45
            or summary.get('evaluation_request_count')!=5
            or tuple(summary.get('selected_layers',[]))!=EXPECTED or tuple(training.get('selected',[]))!=EXPECTED):
        raise ValueError('Frozen CPU-selected target layers differ')
    scores=training.get('scores');train=training.get('training_ids');excluded=training.get('excluded')
    if (not isinstance(scores,dict) or set(scores)!={str(x) for x in range(2,27)}
            or any(type(x) not in (int,float) or not 0<=x<=1 for x in scores.values())
            or not isinstance(train,list) or len(train)!=45 or len(set(train))!=45
            or not isinstance(excluded,list) or len(excluded)!=5
            or {x.get('id') for x in excluded}&set(train)
            or tuple(sorted(range(2,27),key=lambda layer:(scores[str(layer)],layer))[:12])!=EXPECTED):
        raise ValueError('Selection scores or held-out identity differ')
    return {'selected_layers':list(EXPECTED),'selection_receipt_sha256':sha_file(paths[0]),
            'selection_summary_sha256':sha_file(paths[1]),'training_scores_sha256':sha_file(paths[2])}


def build():
    from .selected_layer_real_timing_tests_v1 import NAMES,PROJECT,TEST_COUNT,RECEIPT
    from .five_core_prepare import MODEL
    tests=read_json(RECEIPT);sources=tests.get('source_sha256')
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False or tests.get('test_count')!=TEST_COUNT
            or not isinstance(sources,dict) or set(sources)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image CPU test receipt differs')
    if any(sha_file(name)!=digest for name,digest in sources.items()):raise ValueError('CPU test sources changed')
    log=Path(tests['attempt'])/'worker.log'
    if (log.is_symlink() or not log.is_file() or sha_file(log)!=tests.get('worker_log_sha256')
            or f'Ran {TEST_COUNT} tests' not in log.read_text() or '\nOK\n' not in log.read_text()):
        raise ValueError('CPU test log differs')
    selection=validate_selection()
    old_path=PRIOR_ROOT/'run_config.json';old=read_json(old_path);verify(old,PRIOR_ROOT)
    if not check_stage(PRIOR_ROOT,PRIOR_STAGE,old['identity']):raise ValueError('Prior real timing not committed')
    prior_receipt=check_worker_receipt(PRIOR_ROOT,PRIOR_STAGE,old['identity'])
    paths={Path(p) for p in old['inputs']}
    paths.update((RECEIPT,log,old_path,prior_receipt,PRIOR_ROOT/'stages'/(PRIOR_STAGE+'.json'),
                  SELECTION_RECEIPT,SELECTION/'summary.json',SELECTION/'training_layer_scores.json'))
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Missing fixed prerequisite')
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':MODULE,'stages':[{'name':SMOKE_STAGE,'gpu':True},{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':{str(p):sha_file(p) for p in paths},
        'worker_options':{'policies':POLICIES,'rounds':3},'model_path':str(MODEL)}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing config differs')
    atomic_json(CONFIG,config);return config,selection

if __name__=='__main__':
    config,selection=build();print('Prepared',CONFIG,'layers',selection['selected_layers'])
