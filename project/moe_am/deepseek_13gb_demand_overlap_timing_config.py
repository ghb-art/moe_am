"""Freeze paired timing only after fixed-image tests and real overlap smoke."""
from pathlib import Path
from .common import atomic_json, read_json, sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config, verify
from .deepseek_13gb_lru_timing_v4 import ROOT as PRIOR
from .deepseek_13gb_demand_overlap_smoke import ROOT as SMOKE_ROOT, STAGE as SMOKE_STAGE
from .deepseek_13gb_demand_overlap_timing import ROOT, STAGE, SMOKE_STAGE as OWN_SMOKE, validate_demand_smoke
from .deepseek_13gb_demand_overlap_timing_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT

CONFIG=EXECUTION/'config.json'
RECEIPT=EXECUTION/'tests/complete.json'


def build():
    tests=read_json(RECEIPT); entries=tests.get('source_sha256',{})
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or tests.get('test_count')!=TEST_COUNT or set(entries)!={str(PROJECT/n) for n in NAMES}):
        raise ValueError('Fixed-image paired timing CPU contract receipt differs')
    for name, expected in entries.items():
        if sha_file(name)!=expected: raise ValueError('Paired timing source changed: '+name)
    if sha_file(Path(tests['attempt'])/'worker.log')!=tests.get('worker_log_sha256'):
        raise ValueError('Paired timing CPU test log changed')
    prior_path=PRIOR/'run_config.json';prior=read_json(prior_path);verify(prior,PRIOR)
    paths={Path(name) for name in prior['inputs']}
    paths.update({RECEIPT, prior_path, SMOKE_ROOT/'run_config.json',
                  SMOKE_ROOT/'stages'/(SMOKE_STAGE+'.json'),
                  SMOKE_ROOT/'receipts'/(SMOKE_STAGE+'.json'),
                  SMOKE_ROOT/SMOKE_STAGE/'summary.json'})
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('Paired timing prerequisite is missing or symbolic')
    inputs={str(path):sha_file(path) for path in paths}
    validate_demand_smoke({'inputs':inputs})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.deepseek_13gb_demand_overlap_timing',
        'stages':[{'name':OWN_SMOKE,'gpu':True},{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':inputs,
        'worker_options':{'policies':['segmented_local1_off','segmented_local1_on'],'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config: raise ValueError('Existing paired timing config differs')
    atomic_json(CONFIG,config)
    return config


if __name__=='__main__':
    build(); print('Prepared',CONFIG,flush=True)
