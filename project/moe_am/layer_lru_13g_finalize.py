"""CPU-only report recovery; never restarts the completed GPU campaign."""
import argparse
from pathlib import Path
import shutil
import time
import unittest

from .common import BusinessBusy, atomic_json, digest, now, read_json, sha_file
from . import layer_lru_13g as main

RECOVERY = main.EXECUTION/'report_recovery'
FILES = ('layer_lru_13g_finalize.py', 'layer_lru_13g_report_recovery.py',
         'tests.test_layer_lru_13g_report_recovery')


def revision():
    with main.scope():
        identity = main.freeze()
    content = {'parent_identity': identity, 'config_sha256': sha_file(main.ROOT/'run_config.json'),
        'frozen_report_sha256': sha_file(Path(__file__).with_name('layer_lru_13g_report.py')),
        'sources': {name: sha_file(main.campaign.source_path(name)) for name in FILES},
        'reason': 'Derive copy aggregates from saved raw H2D records; no GPU work repeated.',
        'cpu_only': True}
    value = {'identity': digest(content), **content}
    path = RECOVERY/'revision.json'
    if path.exists():
        if read_json(path) != value: raise ValueError('CPU report recovery source changed')
    else:
        main.space(4 << 20); RECOVERY.mkdir(parents=True, exist_ok=True)
        atomic_json(path, value)
        for name in FILES:
            shutil.copyfile(main.campaign.source_path(name), RECOVERY/main.campaign.source_path(name).name)
    return value


def worker():
    proof = revision()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(
        'tests.test_layer_lru_13g_report_recovery'))
    if not result.wasSuccessful() or result.skipped:
        raise ValueError('CPU report schema regression failed')
    from .layer_lru_13g_report_recovery import report
    summary = report(main.ROOT)
    if not summary.get('passed') or not summary.get('complete'):
        raise ValueError('Completed60-trial report missing')
    if revision() != proof: raise ValueError('Report sources changed during CPU summary')
    atomic_json(RECOVERY/'worker_complete.json', {'passed': True, 'identity': proof['identity'],
        'tests': result.testsRun, 'summary_sha256': sha_file(main.ROOT/'report/summary.json'), 'at': now()})


def run():
    proof = revision(); start = time.time()
    from .history_prediction import configure
    from .local_single_pipeline import MODEL
    from .c4_guarded_docker_v1 import run_cpu_container
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    with main.scope(), main.campaign.namespace() as base, base.guarded() as guard:
        with cpu_monitor_type(guard.GammaBudgetMonitor)(output=main.ROOT, execution=main.EXECUTION) as monitor:
            configure(monitor, main.ROOT, MODEL)
            while True:
                try:
                    attempt = run_cpu_container(monitor, ['env', 'CUDA_VISIBLE_DEVICES=',
                        'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                        'python3', '-m', 'moe_am.layer_lru_13g_finalize', 'worker'], label='layer-lru-cpu-report-recovery')
                    break
                except BusinessBusy: monitor.rearm()
    done = read_json(RECOVERY/'worker_complete.json')
    if not done.get('passed') or done.get('identity') != proof['identity']:
        raise ValueError('CPU recovery worker not sealed')
    out = main.ROOT/'report'; summary_sha = sha_file(out/'summary.json')
    if done['summary_sha256'] != summary_sha: raise ValueError('Report changed after worker')
    publication = read_json(out/'publication.json')
    for name, expected in publication['outputs'].items():
        if sha_file(out/name) != expected: raise ValueError('Published report output changed')
    atomic_json(out/'release_complete.json', {'passed': True, 'attempt': str(attempt),
        'summary_sha256': summary_sha, 'report_recovery_identity': proof['identity'], 'at': now()})
    clock_path = main.ROOT/'campaign_clock.json'; state = read_json(clock_path); end = time.time()
    state['stages']['report_recovery'] = {'started_epoch': start, 'finished_epoch': end, 'wall_seconds': end-start}
    state.update(complete=True, finished_at=now(), elapsed_wall_seconds=end-state['started_epoch'])
    atomic_json(clock_path, state)
    atomic_json(main.ROOT/'campaign_complete.json', {'passed': True, 'identity': proof['parent_identity'],
        'report_recovered': True, 'report_recovery_identity': proof['identity'],
        'report_summary_sha256': summary_sha, 'clock_sha256': sha_file(clock_path),
        'elapsed_wall_seconds': state['elapsed_wall_seconds'], 'at': now()})
    with main.scope(): main.campaign.status('complete_with_report_recovery', automatic_resume=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=('run', 'worker'))
    args = parser.parse_args(); globals()[args.command]()
