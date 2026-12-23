"""Finalize sealed measurements through the original CPU report entry.

The recovery launcher intentionally has a narrow command set. This helper
uses the original report_worker dispatch after every GPU group has sealed;
it launches no GPU work and never repeats completed measurements.
"""
import argparse
from pathlib import Path
import time

from .common import atomic_json, now, read_json, sha_file
from . import cpu_incremental_timing as main
from . import cpu_incremental_timing_recovery as recovery


def ready():
    identity = read_json(main.ROOT/'run_config.json')['identity']
    for arm in main.ARMS:
        for rnd in range(3):
            base = main.ROOT/arm/'timing'/main.mode_for(arm)/str(rnd)
            path = base/'release_complete.json'
            if not path.exists(): return False
            seal, group = read_json(path), read_json(base/'complete.json')
            expected = main.digest({'identity': identity, 'stage': 'timing',
                                    'arm': arm, 'mode': main.mode_for(arm), 'round': rnd})
            if (seal.get('passed') is not True or seal.get('identity') != expected
                    or seal.get('report_sha256') != sha_file(base/'complete.json')
                    or not group.get('passed') or group.get('requests') != 5
                    or not group.get('resources_closed')):
                raise ValueError('A formal GPU group is not sealed')
            attempt = Path(seal['attempt'])
            outer, release = read_json(attempt/'complete.json'), read_json(attempt/'release.json')
            if (not outer.get('passed') or outer.get('exit_code') != 0 or not release.get('released')
                    or not release.get('gpu_release', {}).get('verified')):
                raise ValueError('Formal GPU release unverified')
    return 'timing' in read_json(main.ROOT/'campaign_clock.json').get('stages', {})


def run():
    if not ready(): raise RuntimeError('All30 measurements and6 releases must finish first')
    revision = recovery.revision()
    started = time.time()
    with main.scope():
        # This scope invokes the unchanged original module's report_worker,
        # rather than redirecting that CPU-only command to the repair CLI.
        main.report()
        clock_path = main.ROOT/'campaign_clock.json'
        state = read_json(clock_path)
        ended = time.time()
        state['stages']['report'] = {'started_epoch': started, 'finished_epoch': ended,
                                    'wall_seconds': ended-started, 'cpu_only_report_dispatch': True}
        state.update(finished_at=now(), complete=True,
                     elapsed_wall_seconds=ended-state['started_epoch'])
        atomic_json(clock_path, state)
        atomic_json(main.ROOT/'campaign_complete.json', {'passed': True, 'at': now(),
            'identity': read_json(main.ROOT/'run_config.json')['identity'],
            'elapsed_wall_seconds': state['elapsed_wall_seconds'], 'clock_sha256': sha_file(clock_path),
            'report_summary_sha256': sha_file(main.ROOT/'report/summary.json'),
            'scope': 'Original controller start through recovered CPU report release, including actual waits and smoke repair; no GPU measurements repeated.'})
        recovery.finish_revision()
    atomic_json(main.ROOT/'report/dispatch_recovery.json', {'passed': True, 'at': now(),
        'helper_source_sha256': sha_file(__file__), 'execution_revision': revision['identity'],
        'reason': 'Use original CPU report_worker entry after formal GPU measurements; recovery CLI has no report_worker command.',
        'gpu_measurements_repeated': False, 'campaign_complete_sha256': sha_file(main.ROOT/'campaign_complete.json'),
        'recovery_complete_sha256': sha_file(main.ROOT/'recovery_complete.json'),
        'report_summary_sha256': sha_file(main.ROOT/'report/summary.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('run', 'ready'))
    args = parser.parse_args()
    if args.command == 'run': run()
    else: print(ready())
