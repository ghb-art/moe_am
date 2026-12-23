"""Prioritize the newest WildChat prefetch method using the frozen experiment."""

import argparse
import csv
import fcntl
import shlex
import subprocess

from . import idle_twoahead as trial
from .common import atomic_json, digest, read_json, sha_file


UNIT = 'moe-wildchat-idle-twoahead-priority-v1'
JOBS = [('smoke', 'D', 0), *(('timing', 'D', r) for r in range(3)), ('diagnose', 'D', 0)]


def launch_command():
    replacements = {f'--unit={trial.UNIT}': f'--unit={UNIT}',
                    'moe_am.idle_twoahead': 'moe_am.idle2_priority'}
    return [replacements.get(word, word) for word in trial.launch_command()]


def verify_smoke(binding):
    """Use the sealed B smoke to check that D's addition leaves the native path intact."""
    fields = ('id', 'category', 'decode_steps', 'generated_sha256', 'native_expert_sha256',
              'stop_reason', 'prediction_sha256')
    expected = None
    receipts = {}
    for arm in ('B', 'D'):
        folder = trial.cell('smoke', arm, 0)
        path = folder / 'complete.json'
        receipt = read_json(path)
        owner = read_json(trial.ROOT / f'owners/idle2_smoke_{arm.lower()}_r0.json')
        if (receipt['passed'] is not True or receipt['binding'] != binding or receipt['rows'] != 2
                or receipt['arm'] != arm or owner['sha256'] != sha_file(path)):
            raise ValueError(f'Unverified smoke for {arm}')
        trial.baseline.checked_outputs(folder, receipt['files'])
        with (folder / 'requests.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        keys = [tuple(row[key] for key in fields) for row in rows]
        if (len(rows) != 2 or any(row['decode_steps'] != '8' or not row['prediction_sha256'] for row in rows)
                or (expected is not None and expected != keys)):
            raise ValueError('Normal prediction or native output changed under extra prefetch')
        if arm == 'D' and any(int(r['twoahead_attempts']) != 200 or not r['twoahead_prediction_sha256'] for r in rows):
            raise ValueError('The two-layer forecast did not cover all 200 targets per smoke request')
        expected = keys
        receipts[arm] = owner['sha256']
    atomic_json(trial.ROOT / 'priority_smoke_verified.json', dict(passed=True, files=receipts, binding=binding))


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    root, execution = trial.ROOT, trial.EXECUTION
    with (execution / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            path = root / 'config.json'
            cfg = read_json(path)
            if cfg != trial.configuration():
                raise ValueError('Frozen experiment source or inputs changed')
            binding = digest(cfg)
            report = root / 'first_report/complete.json'
            report_owner = root / 'owners/idle2_priority_report.json'
            if report.exists() and report_owner.exists():
                owner = read_json(report_owner)
                if owner['sha256'] != sha_file(report):
                    raise ValueError('Priority report receipt changed')
                trial.baseline.checked_outputs(report.parent, read_json(report)['files'])
                trial.publish('priority_complete', report=str(report.parent / 'summary.md'))
                return
            trial.budget(4 << 20)
            manifest = dict(binding=binding, jobs=JOBS, historical=['A', 'B'], deferred=['C'],
                            original_schedule_sha256=sha_file(root / 'schedule.json'),
                            controller_sha256=sha_file(__file__))
            schedule = root / 'priority_schedule.json'
            if schedule.exists() and digest(read_json(schedule)) != digest(manifest):
                raise ValueError('Priority schedule changed')
            atomic_json(schedule, manifest)
            (root / 'PRIORITY_REPRODUCE.txt').write_text(shlex.join(launch_command()) + '\n', encoding='utf8')
            attempt = _derive(trial.baseline.stage_attempt, (
                ("'moe_am.cache_followup_live'", "'moe_am.idle_twoahead_worker'"),
            ), ROOT=root, EXECUTION=execution, publish=trial.publish, budget=trial.budget)
            for index, (stage, arm, round_no) in enumerate(JOBS):
                if index == 1:
                    verify_smoke(binding)
                folder = trial.cell(stage, arm, round_no)
                label = f'idle2_{stage}_{arm.lower()}_r{round_no}'
                trial.publish(stage, arm=arm, round=round_no + 1, completed_cells=index,
                              total_cells=len(JOBS), progress=str(folder / 'progress.json'), mode='priority')
                job = dict(stage=stage, policy='lru', arm=arm, round=round_no, binding=binding,
                           output=str(folder), config_sha256=sha_file(path))
                attempt(label, folder / 'complete.json', None, gpu=True, job=job)
            trial.publish('priority_report', completed_cells=len(JOBS), total_cells=len(JOBS))
            from . import idle2_priority_report
            atomic_json(root / 'priority_report_source.json',
                        dict(sha256=sha_file(idle2_priority_report.__file__)))
            attempt('idle2_priority_report', report, ['python3', '-B', '-m', 'moe_am.idle2_priority_report',
                    '--root', str(root)])
            trial.publish('priority_complete', report=str(report.parent / 'summary.md'))
        except BaseException as error:
            trial.publish('priority_interrupted', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'run'))
    if parser.parse_args().command == 'start':
        subprocess.run(launch_command(), check=True)
    else:
        run()


if __name__ == '__main__':
    main()
