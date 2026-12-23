"""Freeze LocalFirst prefetch diagnostic only after all prior receipts."""
from pathlib import Path
from .common import atomic_json, read_json, sha_file
from .five_core_prepare import MODEL
from .local_single_pipeline import validate_config
from .deepseek_13gb_native_smoke_v5 import PROBE_ROOT, PROBE_STAGE, validate_cap_probe_prior
from .deepseek_13gb_local_prefetch_smoke_v2 import (ROOT, STAGE, NATIVE_ROOT, NATIVE_STAGE, HISTORY_MANIFEST,
    OLD_EVALUATION, OLD_REQUEST, REQUESTS, validate_inputs)
from .deepseek_13gb_local_prefetch_smoke_v2_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT

CONFIG=EXECUTION/'config.json'
RECEIPT=EXECUTION/'tests/complete.json'


def build():
    test=read_json(RECEIPT);entries=test.get('source_sha256',{})
    if (test.get('passed') is not True or test.get('gpu_requested') is not False
            or test.get('test_count')!=TEST_COUNT or set(entries)!={str(PROJECT/n) for n in NAMES}):
        raise ValueError('Fixed-image LocalFirst CPU receipt is missing or differs')
    for path, expected in entries.items():
        if sha_file(path)!=expected: raise ValueError('LocalFirst source changed: '+path)
    if sha_file(Path(test['attempt'])/'worker.log')!=test.get('worker_log_sha256'):
        raise ValueError('LocalFirst test log changed')
    manifest=read_json(HISTORY_MANIFEST)
    paths=[RECEIPT,MODEL/'.moe_am_verified.json',REQUESTS,HISTORY_MANIFEST,OLD_EVALUATION,
        OLD_REQUEST/'complete.json',OLD_REQUEST/'events.jsonl.gz',NATIVE_ROOT/'run_config.json',
        NATIVE_ROOT/'receipts'/(NATIVE_STAGE+'.json'),NATIVE_ROOT/NATIVE_STAGE/'summary.json',
        PROBE_ROOT/'run_config.json',PROBE_ROOT/'receipts'/(PROBE_STAGE+'.json'),PROBE_ROOT/PROBE_STAGE/'summary.json']
    paths += [Path(item[key]) for item in manifest.get('traces',[]) for key in ('metadata_path','trace_path')]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError('Required LocalFirst source or prerequisite is missing')
    inputs={str(path):sha_file(path) for path in paths}
    validate_inputs({'model_path':str(MODEL),'inputs':inputs})
    validate_cap_probe_prior({'inputs':inputs})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.deepseek_13gb_local_prefetch_smoke_v2',
        'stages':[{'name':STAGE,'gpu':True}],'sources':list(NAMES),'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing LocalFirst config differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
