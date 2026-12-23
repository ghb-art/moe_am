"""Freeze real rank6 paired timing after CPU and causal replay evidence."""
from pathlib import Path
import hashlib
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import validate_config,verify
from .deepseek_13gb_demand_overlap_timing import ROOT as PRIOR_ROOT
from .rank6_admission_launcher import EXECUTION as REPLAY_EXECUTION,OUTPUT as REPLAY_OUTPUT
from .rank6_admission_timing import (ROOT,STAGE,SMOKE_STAGE,SOURCE,MANIFEST,
                                    validate_demand_smoke,validate_rank6_replay_prior,
                                    validate_all_prediction_references)
from .rank6_admission_timing_tests import EXECUTION,NAMES,PROJECT,TEST_COUNT

CONFIG=EXECUTION/'config.json';RECEIPT=EXECUTION/'tests/complete.json'


def build():
    tests=read_json(RECEIPT);entries=tests.get('source_sha256',{})
    if (tests.get('passed') is not True or tests.get('gpu_requested') is not False
            or tests.get('test_count')!=TEST_COUNT or set(entries)!={str(PROJECT/name) for name in NAMES}):
        raise ValueError('Pinned rank6 timing CPU receipt differs')
    for name,digest in entries.items():
        if sha_file(name)!=digest:raise ValueError('Rank6 timing source changed: '+name)
    if sha_file(Path(tests['attempt'])/'worker.log')!=tests.get('worker_log_sha256'):
        raise ValueError('Rank6 timing CPU contract log changed')
    prior_path=PRIOR_ROOT/'run_config.json';prior=read_json(prior_path);verify(prior,PRIOR_ROOT)
    replay=REPLAY_EXECUTION/'complete.json';value=read_json(replay)
    paths={Path(name) for name in prior['inputs']}
    paths.update((RECEIPT,prior_path,replay,REPLAY_OUTPUT/'summary.json'))
    paths.update(REPLAY_OUTPUT/name for name in value.get('outputs_sha256',{}))
    manifest=read_json(MANIFEST);ids=manifest.get('timing_request_ids',[])
    if len(ids)!=5 or len(set(ids))!=5:raise ValueError('Expected five fixed timing requests')
    paths.add(SOURCE/'evaluation'/'complete.json')
    for rid in ids:
        folder=SOURCE/'evaluation'/'local_first'/'requests'/hashlib.sha256(rid.encode()).hexdigest()[:24]
        paths.update((folder/'complete.json',folder/'events.jsonl.gz'))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError('A rank6 timing prerequisite is missing or symbolic')
    inputs={str(path):sha_file(path) for path in paths}
    validate_demand_smoke({'inputs':inputs});validate_rank6_replay_prior({'inputs':inputs})
    validate_all_prediction_references({'inputs':inputs},manifest,ids)
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.rank6_admission_timing',
        'stages':[{'name':SMOKE_STAGE,'gpu':True},{'name':STAGE,'gpu':True}],
        'sources':list(NAMES),'inputs':inputs,'worker_options':{'policies':['baseline','skip_rank6'],'rounds':4}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Existing rank6 timing config differs')
    atomic_json(CONFIG,config);return config


if __name__=='__main__':build();print('Prepared',CONFIG,flush=True)
