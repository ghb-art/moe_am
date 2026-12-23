"""Prepare SHA-bound validation then serial benchmark stages."""
from pathlib import Path
from .common import atomic_json,read_json,sha_file
from .local_single_pipeline import BASE_SOURCES,check_worker_receipt,validate_config
from .local_single_incremental_serial_v2 import ROOT,STAGE,VALIDATION
from .local_single_incremental_serial_tests_v2 import NAMES
from .local_single_incremental_serial_validate_v2 import SOURCES

PROJECT=Path('/opt/moe/project');EXECUTION=Path('/opt/moe/data/execution/local_single_incremental_serial_v2')
CPU=EXECUTION/'tests/complete.json';CONFIG=EXECUTION/'config.json'
PREVIOUS=Path('/opt/moe/data/execution/local_single_final_retest_v3/config.json')
PRIORS=((Path('/opt/moe/data/results/local_single_incremental_probe_v1'),'incremental_probe'),
        (Path('/opt/moe/data/results/local_single_fused_stage_probe_v1'),'fused_stage_probe'),
        (Path('/opt/moe/data/results/local_single_final_retest_v3'),'retest_smoke'),
        (Path('/opt/moe/data/results/local_single_final_retest_v3'),'retest_benchmark'))

def build():
    receipt=read_json(CPU)
    if receipt.get('passed') is not True or receipt.get('gpu_requested') is not False:
        raise ValueError('Fixed-image CPU contracts missing')
    if sha_file(Path(receipt['attempt'])/'worker.log')!=receipt.get('worker_log_sha256'):
        raise ValueError('Fixed CPU test log differs')
    if any(receipt['source_sha256'].get(str(PROJECT/n))!=sha_file(PROJECT/n) for n in NAMES):
        raise ValueError('Tested source differs')
    old=read_json(PREVIOUS);inputs=dict(old.get('inputs',{}));inputs[str(CPU)]=sha_file(CPU)
    for root,stage in PRIORS:
        run=root/'run_config.json';old_run=read_json(run)
        proof=check_worker_receipt(root,stage,old_run['identity']);data=read_json(proof)
        if stage in ('incremental_probe','fused_stage_probe') and (
                data.get('events')!=75 or data.get('prediction_mismatch_events')!=0
                or data.get('staged_row_mismatches')!=0 or data.get('backend')!='final'):
            raise ValueError('Prior staging diagnostic did not pass')
        inputs[str(run)]=sha_file(run);inputs[str(proof)]=sha_file(proof)
    config={'schema':'local-single-pipeline-v1','output_dir':str(ROOT),'execution_dir':str(EXECUTION),
        'worker_module':'moe_am.local_single_incremental_serial_v2',
        'stages':[{'name':VALIDATION,'gpu':True,'worker_module':'moe_am.local_single_incremental_serial_validate_v2'},
                  {'name':STAGE,'gpu':True,'rounds':4}],
        'sources':sorted(set(old['sources'])|set(BASE_SOURCES)|set(SOURCES)|set(NAMES)),
        'inputs':inputs,'worker_options':{}}
    validate_config(config)
    if CONFIG.exists() and read_json(CONFIG)!=config:raise ValueError('Different config already exists')
    atomic_json(CONFIG,config);return config

if __name__=='__main__':build();print('Prepared',CONFIG,flush=True)
