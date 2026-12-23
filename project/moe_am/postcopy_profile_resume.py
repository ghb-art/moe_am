"""Operational named-module entry for the unchanged v2 diagnostic.

Using ``python -c`` avoids loading the controller as both __main__ and its
package name during its own tests. No numerical or measurement code changes.
"""
import argparse
import json

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import postcopy_profile_bench_v2 as science


def launch(phase):
    from pathlib import Path
    from .history_prediction import configure
    from .cpu_incremental_cpu_guard import cpu_monitor_type
    from .c4_guarded_docker_v1 import run_cpu_container
    from .fifo_capacity_gpu_control import installed
    from .prefetch_exit import installed as exit_control
    from .speculating_experts import usable
    require = science.require
    require(phase in ('audit', 'profile'), 'Unknown diagnostic phase')
    with science.installed():
        base, cfg = science.base, science.config()
        output = science.ROOT/'phases'/(phase+'.json')
        seal = science.ROOT/'receipts'/(phase+'.json')
        if seal.exists():
            return base.sealed_phase(phase, cfg)
        if phase == 'profile':
            base.sealed_phase('audit', cfg)
        gpu = phase == 'profile'
        with installed(evidence_path=science.EX/('named_'+phase+'_ownership.json')), base.guarded() as guard:
            cls = guard.GammaBudgetMonitor if gpu else cpu_monitor_type(guard.GammaBudgetMonitor)
            with cls(output=science.ROOT, execution=science.EX, poll=1) as monitor:
                configure(monitor, science.ROOT, base.MODEL)
                argv = ['env', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
                if not gpu:
                    argv.append('CUDA_VISIBLE_DEVICES=')
                argv += ['python3', '-c', 'from moe_am.postcopy_profile_bench_v2 import main; main()',
                         phase, '--worker', '--lease-path', str(monitor.path)]
                if gpu:
                    with exit_control(guard, science.EX/('named_'+phase+'_exit.json'),
                                      lambda: check_lease(monitor.path) or True):
                        attempt = guard.run_gpu_container(monitor, argv, label='postcopy-profile-named-'+phase)
                else:
                    attempt = run_cpu_container(monitor, argv, label='postcopy-profile-named-'+phase)
        stage = read_json(output)
        require(stage['passed'] and stage['identity'] == cfg['identity'] and usable(attempt, gpu),
                'Actual matching named-module diagnostic/normal exit/noOOM/release required')
        atomic_json(seal, dict(passed=True, identity=cfg['identity'], attempt=str(attempt), gpu=gpu,
            output_sha256=sha_file(output), terminal_sha256=sha_file(attempt/'terminal.json'),
            release_sha256=sha_file(attempt/'release.json'), operational_source=__file__,
            operational_source_sha256=sha_file(__file__), named_module_worker=True))
        return stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('run', 'status'))
    args = parser.parse_args()
    if args.command == 'status':
        path = science.ROOT/'campaign_complete.json'
        if not path.exists():
            path = science.ROOT/'progress.json'
        print(json.dumps(read_json(path) if path.exists() else dict(stage='prepared')))
        return
    with science.installed():
        cfg = science.config()
        done = science.ROOT/'campaign_complete.json'
        if done.exists():
            science.require(read_json(done)['identity'] == cfg['identity'], 'Completed diagnostic identity changed')
            for phase in ('audit', 'profile'):
                science.base.sealed_phase(phase, cfg)
            return
    for phase in ('audit', 'profile'):
        launch(phase)
    atomic_json(science.ROOT/'campaign_complete.json', dict(passed=True, science_complete=True,
        objective_complete=False, diagnostic_only=True, identity=cfg['identity'], at=now(),
        operational_source_sha256=sha_file(__file__), named_module_worker=True))


if __name__ == '__main__':
    main()
