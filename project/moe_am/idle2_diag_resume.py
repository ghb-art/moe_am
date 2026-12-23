"""Finish only the interrupted readiness pass and the paired D report."""
import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess

from . import idle2_priority, idle_twoahead as trial
from .common import atomic_json, digest, read_json, sha_file


def launch_command():
    command = idle2_priority.launch_command()
    return ['--unit=moe-wildchat-idle-twoahead-diagnostic-v2' if word == f'--unit={idle2_priority.UNIT}'
            else 'moe_am.idle2_diag_resume' if word == 'moe_am.idle2_priority' else word for word in command]


def run():
    from paper80_v2.resident import _derive
    from . import idle2_diag_fixed, idle2_priority_report
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    root, execution = trial.ROOT, trial.EXECUTION
    with (execution / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            trial.budget(4 << 20)
            cfg = read_json(root / 'config.json')
            if cfg != trial.configuration():
                raise ValueError('Original experiment identity changed')
            label = 'idle2_diagnose_d_r0'
            first = execution / 'guard/attempts/ecf-idle2-diagnose-d-r0_20261124T124027_434685cd'
            terminal, release = (read_json(first / name) for name in ('terminal.json', 'release.json'))
            if (terminal['Running'] or terminal['Pid'] != 0 or terminal['OOMKilled'] or
                    terminal['ExitCode'] != 1 or not release['released'] or not release['gpu_release']['verified']):
                raise ValueError('Cannot confirm release of interrupted diagnostic')
            receipts = {}
            for stage, arm, repeat in idle2_priority.JOBS[:-1]:
                folder = trial.cell(stage, arm, repeat)
                owner = read_json(root / f'owners/idle2_{stage}_{arm.lower()}_r{repeat}.json')
                receipt = read_json(folder / 'complete.json')
                if (not receipt['passed'] or receipt['binding'] != digest(cfg) or
                        sha_file(folder / 'complete.json') != owner['sha256']):
                    raise ValueError(f'Original result changed: {folder}')
                trial.baseline.checked_outputs(folder, receipt['files'])
                receipts[str(folder.relative_to(root))] = owner['sha256']
            worker_hash = sha_file(idle2_diag_fixed.__file__)
            report_hash = sha_file(idle2_priority_report.__file__)
            manifest = dict(failed_attempt=str(first), failure_log_sha256=sha_file(first/'worker.log'),
                            reused=receipts, original_binding=digest(cfg), probe_sha256=worker_hash,
                            controller_sha256=sha_file(__file__), report_sha256=report_hash,
                            stage='D readiness, followed by CPU report', command=shlex.join(launch_command()))
            path = root / 'diagnostic_recovery.json'
            if path.exists() and read_json(path) != manifest:
                raise ValueError('Diagnostic recovery identity changed')
            atomic_json(path, manifest)
            folder = trial.cell('diagnose', 'D', 0)
            job = dict(stage='diagnose', policy='lru', arm='D', round=0, binding=digest(cfg),
                       output=str(folder), config_sha256=sha_file(root / 'config.json'), probe_sha256=worker_hash)
            attempt = _derive(trial.baseline.stage_attempt, (
                ("'moe_am.cache_followup_live'", "'moe_am.idle2_diag_fixed'"),),
                ROOT=root, EXECUTION=execution, publish=trial.publish, budget=trial.budget)
            trial.publish('diagnose', arm='D', round=1, completed_cells=4, total_cells=5,
                          progress=str(folder/'progress.json'), mode='diagnostic_recovery')
            attempt(label, folder/'complete.json', None, gpu=True, job=job)
            trial.publish('priority_report', completed_cells=5, total_cells=5)
            atomic_json(root/'priority_report_source.json', dict(sha256=report_hash))
            attempt('idle2_priority_report', root/'first_report/complete.json',
                    ['python3', '-B', '-m', 'moe_am.idle2_priority_report', '--root', str(root)])
            trial.publish('priority_complete', report=str(root/'first_report/summary.md'))
        except BaseException as exc:
            trial.publish('diagnostic_recovery_interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'run'))
    if parser.parse_args().action == 'start':
        subprocess.run(launch_command(), check=True)
    else:
        run()
