"""Freeze small smoke then resumable request-level LRU timing."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config
from .deepseek_13gb_native_smoke_v5 import PROBE_ROOT,PROBE_STAGE,validate_cap_probe_prior
from .deepseek_13gb_lru_timing_v4 import (ROOT,STAGE,SMOKE_STAGE,SOURCE,MANIFEST,SMOKE_ROOT,
    LOCAL_PRIOR_STAGE as PRIOR_STAGE,SEGMENTED_ROOT,SEGMENTED_STAGE,validate_sources,validate_segmented_prior,
    prediction_reference_paths,validate_prediction_reference)
from .deepseek_13gb_lru_timing_v4_tests import EXECUTION,NAMES,PROJECT,TEST_COUNT

CONFIG=EXECUTION/'config.json';RECEIPT=EXECUTION/'tests/complete.json'


def build():
    tests=read_json(RECEIPT);entries=tests.get('source_sha256',{})
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or tests.get('test_count')!=TEST_COUNT or set(entries)!={str(PROJECT/n) for n in NAMES}):
        raise ValueError('Fixed-image timing CPU contract receipt differs')
    for path,expected in entries.items():
        if sha_file(path)!=expected:raise ValueError('Timing source changed: '+path)
    if sha_file(Path(tests['attempt'])/'worker.log')!=tests.get('worker_log_sha256'):
        raise ValueError('Timing CPU test log changed')
    manifest=read_json(MANIFEST)
    paths=[RECEIPT,MODEL/'.moe_am_verified.json',MANIFEST,Path(manifest['prompt_path']),
        SMOKE_ROOT/'run_config.json',SMOKE_ROOT/'receipts'/(PRIOR_STAGE+'.json'),
        SMOKE_ROOT/PRIOR_STAGE/'summary.json',PROBE_ROOT/'run_config.json',
        PROBE_ROOT/'receipts'/(PROBE_STAGE+'.json'),PROBE_ROOT/PROBE_STAGE/'summary.json',
        SEGMENTED_ROOT/'run_config.json',SEGMENTED_ROOT/'receipts'/(SEGMENTED_STAGE+'.json'),
        SEGMENTED_ROOT/SEGMENTED_STAGE/'summary.json']
    paths += [Path(item[key]) for item in manifest.get('traces',[]) for key in ('metadata_path','trace_path')]
    paths += list(prediction_reference_paths(manifest['timing_request_ids'][0]))
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Timing input/prerequisite missing')
    inputs={str(path):sha_file(path) for path in paths}
    validate_sources({'model_path':str(MODEL),'inputs':inputs});validate_cap_probe_prior({'inputs':inputs})
    validate_segmented_prior({'inputs':inputs})
    validate_prediction_reference({'inputs':inputs},manifest['timing_request_ids'][0],manifest)
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.deepseek_13gb_lru_timing_v4',
        'stages':[{'name':SMOKE_STAGE,'gpu':True},{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':inputs,
        'worker_options':{'policies':['lru','lru_local1','segmented192','segmented192_local1'],'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing timing config differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
