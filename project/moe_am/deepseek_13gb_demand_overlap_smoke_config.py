"""Freeze the overlap smoke only after all required committed evidence."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config,verify
from .deepseek_13gb_native_smoke_v5 import validate_cap_probe_prior
from .deepseek_13gb_demand_overlap_smoke import (ROOT,STAGE,PRIOR_ROOT,PRIOR_STAGE,
    PRIOR_SMOKE_STAGE,NATIVE_ROOT,NATIVE_STAGE,OVERLAP_RECEIPT,
    validate_prerequisites,validate_sources,validate_segmented_prior,validate_prediction_reference)
from .deepseek_13gb_demand_overlap_smoke_tests import EXECUTION,NAMES,PROJECT,TEST_COUNT

CONFIG=EXECUTION/'config.json';RECEIPT=EXECUTION/'tests/complete.json'


def build():
    tests=read_json(RECEIPT);entries=tests.get('source_sha256',{})
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or tests.get('test_count')!=TEST_COUNT or not isinstance(entries,dict)
            or set(entries)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Fixed-image overlap smoke CPU contracts differ')
    for name,expected in entries.items():
        if sha_file(name)!=expected:raise ValueError('Smoke source changed since CPU tests: '+name)
    if sha_file(Path(tests['attempt'])/'worker.log')!=tests.get('worker_log_sha256'):
        raise ValueError('Overlap smoke CPU log changed')
    prior_path=PRIOR_ROOT/'run_config.json';prior=read_json(prior_path);verify(prior,PRIOR_ROOT)
    paths={Path(name) for name in prior['inputs']}
    paths.update((RECEIPT,OVERLAP_RECEIPT,prior_path,NATIVE_ROOT/'run_config.json'))
    for root,stage in ((PRIOR_ROOT,PRIOR_SMOKE_STAGE),(PRIOR_ROOT,PRIOR_STAGE),(NATIVE_ROOT,NATIVE_STAGE)):
        paths.update((root/'stages'/(stage+'.json'),root/'receipts'/(stage+'.json'),root/stage/'summary.json'))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('A completed prerequisite or frozen source is missing')
    inputs={str(path):sha_file(path) for path in paths}
    record={'model_path':str(MODEL),'inputs':inputs}
    validate_prerequisites(record)
    manifest,_,_,ids=validate_sources(record)
    validate_segmented_prior(record);validate_cap_probe_prior(record)
    validate_prediction_reference(record,ids[0],manifest)
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.deepseek_13gb_demand_overlap_smoke',
        'stages':[{'name':STAGE,'gpu':True}],'sources':list(NAMES),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing overlap config differs')
    atomic_json(CONFIG,config)
    return config


if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
