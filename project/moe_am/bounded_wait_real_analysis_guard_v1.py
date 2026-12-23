"""Guarded CPU entry point for independent bounded-wait timing analysis.

The launcher does not use a GPU. All model/trial files remain read-only.
Each run requires the 45-trial committed production stage and a new result
directory; partial results are retained for inspection rather than resumed.
"""
import fcntl
from pathlib import Path

from .common import atomic_json,digest,now,read_json,sha_file
from .five_core_prepare import MODEL
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import BudgetMonitor,budget
from .prefill_oracle_lower_bound_v2 import validate_guard_root
from .prefill_oracle_lower_bound_launcher_v2 import FILES as ANALYSIS_DEPS
from .bounded_wait_real_timing_tests_v1 import NAMES as BASE,PROJECT

PRODUCTION=Path('/opt/moe/data/results/bounded_wait_real_timing_v1')
STAGE='bounded_wait_real_timing'
ROOT=Path('/opt/moe/data/results/bounded_wait_real_analysis_v1')
EXECUTION=Path('/opt/moe/data/execution/bounded_wait_real_analysis_v1')
WORKER='moe_am.bounded_wait_real_analysis_v1'
POLICIES=('segmented_demand','segmented_local1','bounded_local1')
OUTPUTS=frozenset(('per_request.json','contrasts.json','per_trial_memory.json','bounded_audit.json'))
SOURCES=tuple(sorted(set(BASE)|set(ANALYSIS_DEPS)|{'moe_am/bounded_wait_real_analysis_v1.py',
    'moe_am/bounded_wait_real_analysis_guard_v1.py','tests/test_bounded_wait_real_analysis_v1.py',
    'tests/test_bounded_wait_real_analysis_guard_v1.py',
    'moe_am/bounded_wait_warning_watch_v1.py','moe_am/bounded_wait_tiny_cuda_controller_v1.py',
    'moe_am/selected_layer_warning_watch_v1.py','moe_am/v3_warning_watch.py',
    'moe_am/pinned_hot_trace_audit.py','moe_am/deepseek_layer_distance_analysis_v3.py',
    'moe_am/deepseek_13gb_lru_timing_analysis_v4.py'}))
CONTRACTS=('tests.test_bounded_wait_real_analysis_v1','tests.test_bounded_wait_real_analysis_guard_v1')
TEST_COUNT=10


def source_hashes():
    result={}
    for name in SOURCES:
        path=PROJECT/name
        if path.is_symlink() or not path.is_file():raise ValueError('Missing or unsafe source: '+name)
        result[str(path)]=sha_file(path)
    return result


def production_snapshot(root=PRODUCTION):
    """Lightweight header hash snapshot; full trial audit runs under guard."""
    root=Path(root);config=root/'run_config.json';marker=root/'stages'/(STAGE+'.json')
    receipt=root/'receipts'/(STAGE+'.json');summary=root/STAGE/'summary.json';setup=root/STAGE/'setup.json'
    paths=(config,marker,receipt,summary,setup)
    if any(path.is_symlink() or not path.is_file() for path in paths):raise ValueError('Missing production headers')
    record=read_json(config);identity=record.get('identity');body={k:v for k,v in record.items() if k!='identity'}
    if digest(body)!=identity:raise ValueError('Frozen production configuration identity differs')
    mark,worker,report,settings=(read_json(path) for path in paths[1:])
    if (mark.get('passed') is not True or mark.get('identity')!=identity or mark.get('stage')!=STAGE
            or mark.get('worker_receipt_sha256')!=sha_file(receipt)
            or worker.get('passed') is not True or worker.get('identity')!=identity or worker.get('stage')!=STAGE
            or not isinstance(worker.get('outputs'),dict)
            or worker['outputs'].get(str(summary.relative_to(root)))!=sha_file(summary)
            or worker['outputs'].get(str(setup.relative_to(root)))!=sha_file(setup)
            or report.get('passed') is not True or report.get('identity')!=identity
            or report.get('scope_tag')!='formal_full_requests' or report.get('trial_count')!=45
            or not isinstance(report.get('trials'),list) or len(report['trials'])!=45
            or not isinstance(report.get('request_groups'),list) or len(report['request_groups'])!=5
            or settings.get('identity')!=identity):
        raise ValueError('45-trial production header identity differs')
    jobs=[item.get('job',{}) for item in report['trials']]
    ids={job.get('request_id') for job in jobs}
    if (len(ids)!=5 or None in ids or
            {(j.get('request_id'),j.get('round'),j.get('policy')) for j in jobs}!=
            {(rid,r,policy) for rid in ids for r in range(3) for policy in POLICIES}
            or {x.get('request_id') for x in report['request_groups']}!=ids):
        raise ValueError('Production request/round/arm header coverage differs')
    return {'identity':identity,'run_config_sha256':sha_file(config),'stage_marker_sha256':sha_file(marker),
        'worker_receipt_sha256':sha_file(receipt),'summary_sha256':sha_file(summary),
        'setup_sha256':sha_file(setup),'request_ids':sorted(ids)}


def verify_output(snapshot,root=ROOT):
    root=Path(root);summary_path=root/'summary.json'
    if summary_path.is_symlink() or not summary_path.is_file():raise ValueError('Analysis summary missing')
    summary=read_json(summary_path);outputs=summary.get('outputs_sha256')
    if (summary.get('passed') is not True or summary.get('identity')!=snapshot['identity']
            or summary.get('trial_count')!=45 or not isinstance(summary.get('source'),dict)
            or not isinstance(outputs,dict) or set(outputs)!=OUTPUTS):
        raise ValueError('Analysis summary identity or inventory differs')
    for name in ('run_config_sha256','stage_marker_sha256','worker_receipt_sha256','summary_sha256','setup_sha256'):
        if not isinstance(snapshot.get(name),str) or summary['source'].get(name)!=snapshot[name]:
            raise ValueError('Analysis source SHA differs: '+name)
    for name,expected in outputs.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or sha_file(path)!=expected:
            raise ValueError('Analysis output SHA differs: '+name)
    return {'summary_sha256':sha_file(summary_path),'outputs_sha256':outputs}


def main():
    if type(TEST_COUNT) is not int or TEST_COUNT<=0:raise RuntimeError('Analysis contract count not frozen')
    partial=ROOT.with_name(ROOT.name+'.partial')
    if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists() or (EXECUTION/'complete.json').exists():
        raise FileExistsError('Preserve existing/partial analysis')
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if ROOT.is_symlink() or ROOT.exists() or partial.is_symlink() or partial.exists():raise FileExistsError('Output appeared')
        before=source_hashes();snapshot=production_snapshot();budget(32<<20,execution=EXECUTION)
        with BudgetMonitor(directory=EXECUTION/'guard',execution=EXECUTION) as monitor:
            configure(monitor,ROOT,MODEL);validate_guard_root(ROOT)
            tests=run_container(monitor,['python','-m','unittest',*CONTRACTS,'-v'],gpu=False,label='bounded-wait-analysis-contracts')
            log=tests/'worker.log';text=log.read_text()
            if f'Ran {TEST_COUNT} tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
                raise RuntimeError('Fixed-image analysis contracts failed or skipped')
            if before!=source_hashes() or snapshot!=production_snapshot():raise RuntimeError('Source or production header changed')
            validate_guard_root(ROOT)
            attempt=run_container(monitor,['python','-m',WORKER,'--lease-path',str(monitor.path)],
                                  gpu=False,label='bounded-wait-analysis')
            if before!=source_hashes() or snapshot!=production_snapshot():raise RuntimeError('Source or production header changed')
            audit=verify_output(snapshot)
            atomic_json(EXECUTION/'complete.json',{'passed':True,'completed_at':now(),'gpu_requested':False,
                'scope':'CPU-only independent analysis of 45 stored trials; no inference or GPU execution',
                'source_sha256':before,'production_snapshot':snapshot,'test_count':TEST_COUNT,
                'test_attempt':str(tests),'test_log_sha256':sha_file(log),'analysis_attempt':str(attempt),
                'analysis_attempt_sha256':sha_file(attempt/'complete.json'),'worker_log_sha256':sha_file(attempt/'worker.log'),**audit})

if __name__=='__main__':main()
