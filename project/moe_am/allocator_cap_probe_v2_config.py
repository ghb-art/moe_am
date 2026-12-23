"""Freeze the one-shot tiny allocator probe after its CPU contracts."""
from pathlib import Path
import re
from .common import atomic_json, read_json, sha_file
from .allocator_cap_probe_v2 import ROOT, STAGE
from .allocator_cap_probe_v2_tests import EXECUTION, NAMES, PROJECT, TEST_COUNT
from .deepseek_13gb_native_smoke_v3 import TINY_ROOT, TINY_STAGE, validate_tiny_prior
from .local_single_pipeline import validate_config

CONFIG=EXECUTION/'config.json'
RECEIPT=EXECUTION/'tests/complete.json'


def build():
    test=read_json(RECEIPT); entries=test.get('source_sha256',{})
    if (test.get('passed') is not True or test.get('gpu_requested') is not False
            or test.get('test_count')!=TEST_COUNT
            or re.fullmatch('[0-9a-f]{40}',str(test.get('torch_git_commit',''))) is None
            or set(entries)!={str(PROJECT/n) for n in NAMES}):
        raise ValueError('Fixed-image CPU probe receipt is missing or differs')
    for path, expected in entries.items():
        if sha_file(path)!=expected: raise ValueError('Probe source changed: '+path)
    if sha_file(Path(test['attempt'])/'worker.log')!=test.get('worker_log_sha256'):
        raise ValueError('Probe test log changed')
    paths=(RECEIPT,TINY_ROOT/'run_config.json',TINY_ROOT/'receipts'/(TINY_STAGE+'.json'),
           TINY_ROOT/TINY_STAGE/'summary.json')
    if any(p.is_symlink() or not p.is_file() for p in paths): raise ValueError('Probe prerequisite missing')
    inputs={str(path):sha_file(path) for path in paths}
    validate_tiny_prior({'inputs':inputs,'sources':{n:sha_file(PROJECT/n) for n in NAMES}})
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.allocator_cap_probe_v2','stages':[{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':inputs,'worker_options':{'expected_torch_git':test['torch_git_commit']}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing probe config differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':
    build();print('Prepared',CONFIG,flush=True)
