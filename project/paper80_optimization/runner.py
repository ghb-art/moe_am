"""Remeasure the optimized local arm on the sealed 80-request WildChat flow.

The existing three unmodified-local rounds are the baseline. This command runs
one new warm-cache flow on the same 80 inputs. The ordinary science worker owns
all model, trace verification, timing, checkpoint and resource cleanup logic.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import time
import uuid
from pathlib import Path
from unittest.mock import patch

from moe_am import paper1600_run_control as control
from moe_am.common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from moe_am.paper_wildchat_supervisor import EXECUTION, ROOT, budget

STAGE = dict(id='opt80_local_v1', kind='system', scope='repeat80',
             arm='local', run_id='paper80_opt_v1_optimized', cold=False)
OUTPUT = ROOT / 'system' / STAGE['scope'] / STAGE['run_id'] / STAGE['arm']
RESULT = ROOT / 'paper80_opt_v1'
OPS = EXECUTION / 'paper80_opt_v1'
LABEL = 'paper80-opt-local-v1'
SOURCES = ('paper80_optimization/runner.py', 'paper80_optimization/core.py',
           'paper80_optimization/live.py', 'paper80_optimization/test_live.py',
           'tests/test_paper80_opt_core.py')


def _sources():
    project = Path(__file__).resolve().parent.parent
    return {name: sha_file(project / name) for name in SOURCES}


def _freeze(context):
    sources = _sources()
    manifest = dict(stage=STAGE, original_source_identity=context['source_identity'],
                    original_config_sha256=context['config_sha256'], optimized_sources=sources,
                    reference_owner_sha256=sha_file(ROOT/'owners/reference_repeat80.json'),
                    baseline_runs=[f'repeat_round_{n:02d}' for n in (1, 2, 3)])
    path = RESULT / 'config.json'
    if path.exists():
        control.need(read_json(path) == manifest, 'Previously frozen optimizer or reference differs')
    else:
        budget(1 << 16)
        atomic_json(path, manifest)
    return manifest


def _preemption_released(before):
    attempts = EXECUTION / 'guard' / 'attempts'
    added = set(attempts.glob(LABEL + '_*')) - before
    control.need(len(added) == 1, 'Cannot identify preempted experimental container')
    attempt = added.pop()
    done = read_json(attempt/'complete.json')
    terminal = read_json(attempt/'terminal.json')
    release = read_json(attempt/'release.json')
    control.need(done.get('business_revoked') is True and not done.get('passed')
                 and done.get('failure') in (None, 'BusinessBusy')
                 and done.get('container_id') and done['container_id'] == release.get('container_id')
                 and terminal.get('Pid') == 0 and not terminal.get('Running')
                 and not terminal.get('OOMKilled') and release.get('released') is True
                 and release.get('gpu_release', {}).get('verified') is True,
                 'Experimental process or its GPU release is unconfirmed: ' + str(attempt))


def worker(job_path):
    # The original worker configures global CPU thread counts before importing
    # Torch. Install the overlays inside its scientific call, after setup.
    from moe_am import paper1600_system_worker as system
    job = read_json(control._file(job_path, OPS))
    check_lease(job['lease_path'])
    control.need(job['controller_stage'] == STAGE and job['optimized_sources'] == _sources()
                 and job['opt_manifest_sha256'] == sha_file(RESULT/'config.json'),
                 'Optimized worker configuration changed')
    original = system.run

    def optimized_run(job, guard):
        import unittest
        from . import core, live
        # The image may contain another top-level package named "tests".
        # Discover the project test by its own directory, as in the original worker.
        suite = unittest.defaultTestLoader.discover(
            str(Path(__file__).resolve().parent.parent / 'tests'), pattern='test_paper80_opt_core.py')
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('paper80_optimization.test_live'))
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        control.need(outcome.wasSuccessful() and not outcome.skipped and outcome.testsRun >= 5,
                     'Fixed-image optimization contract tests failed or skipped')
        with core.installed(), live.installed():
            return original(job, guard)

    with patch.object(system, 'run', optimized_run):
        control.worker(job_path, 'system')


def _validate_predictions(context):
    from moe_am.paper1600_reference import request_folder
    from moe_am.paper_wildchat_events import unpack
    rows, _ = control._rows('repeat80', context)
    count = 0
    for index, row in enumerate(rows):
        source = request_folder(ROOT/'accuracy/repeat80', row['id'], index, len(rows))/'local.pwc'
        measured = OUTPUT/'block-0000-0080'/'requests'/f'{index:04d}'/'predictions.pwc'
        first = unpack(control._file(source, ROOT/'accuracy/repeat80').read_bytes())
        second = unpack(control._file(measured, OUTPUT).read_bytes())
        control.need(first == second and first[0] == row['id'],
                     f'Optimized prediction differs from its sealed reference at row {index}')
        count += len(first[2])
    return count


def _receipt(context, attempt, job_path):
    job = read_json(control._file(job_path, OPS))
    proof = control._attempt(attempt, job_path)
    expected = control.make_job(STAGE, context, job['lease_path'])
    control.need(job['controller_stage'] == STAGE and job['optimized_sources'] == _sources()
                 and job['opt_manifest_sha256'] == sha_file(RESULT/'config.json')
                 and all(job[k] == v for k, v in expected.items()),
                 'Changed optimized job or scientific config')
    hint = read_json(control._file(job['completion_hint'], EXECUTION/'tmp'))
    control.need(hint['nonce'] == job['attempt_nonce'] and hint['identity'] == job['identity']
                 and hint['stage'] == STAGE['id'] and hint['stream_id'] == job['stream_id']
                 and hint['kind'] == 'system' and hint['arm'] == 'local'
                 and hint['resources_closed'] is True and hint['completed'] == 80,
                 'Failed worker completion or identity check')
    artifact = control._system_artifact(STAGE, context)
    return dict(passed=True, stage=STAGE, requests=80, events=_validate_predictions(context),
                configuration_sha256=job['opt_manifest_sha256'], attempt=str(attempt), job=str(job_path),
                job_sha256=sha_file(job_path), guard_proof=proof, artifact=artifact,
                timing=control._timing_evidence(STAGE, hint, job, artifact))


def _launch(context):
    from moe_am.history_prediction import configure
    from moe_am.paper_wildchat_supervisor import guarded_budget
    from moe_am.rolling_exit import installed as exit_control
    nonce = uuid.uuid4().hex
    manifest_sha = sha_file(RESULT/'config.json')
    identity = digest({'stage': STAGE, 'optimized_manifest_sha256': manifest_sha})
    with guarded_budget() as guard, guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION,
                                                            poll=1) as monitor:
        configure(monitor, ROOT, control.MODEL_PATH)
        hint = EXECUTION/'tmp'/('done_'+nonce+'.json')
        job_path = OPS / ('job_'+nonce+'.json')
        job = control.make_job(STAGE, context, monitor.path)
        job.update(controller_stage=STAGE, attempt_nonce=nonce, identity=identity,
                   completion_hint=str(hint), opt_manifest_sha256=manifest_sha,
                   optimized_sources=_sources())
        budget(1 << 20)
        atomic_json(job_path, job)
        with exit_control(guard, EXECUTION/'tmp'/('exit_'+nonce+'.json'),
                          lambda: guard.guard.running_allowed(monitor.state), hint_path=hint,
                          nonce=nonce, identity=identity, stage=STAGE['id']):
            attempt = guard.run_gpu_container(monitor, [
                'python3', '-m', 'paper80_optimization.runner', 'worker', '--job', str(job_path)],
                label=LABEL)
    return _receipt(context, attempt, job_path)


def run():
    control.require_controller_limits()
    print(json.dumps(dict(at=now(), state='waiting_for_experiment_lock')), flush=True)
    with (EXECUTION/'run_control.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        context = control.preflight()
        reference = next(s for s in control.stages() if s['id'] == 'reference_repeat80')
        control.need(control.verify_owner(reference, context), 'Missing fixed 80 reference')
        _freeze(context)
        accepted = RESULT/'accepted.json'
        if accepted.exists():
            saved = read_json(accepted)
            control.need(saved == _receipt(context, Path(saved['attempt']), Path(saved['job'])),
                         'Saved optimized acceptance changed')
            return saved
        attempts = EXECUTION/'guard'/'attempts'
        while True:
            before = set(attempts.glob(LABEL + '_*'))
            try:
                receipt = _launch(context)
            except BusinessBusy:
                _preemption_released(before)
                print(json.dumps(dict(at=now(), state='released_waiting_for_fresh_idle')), flush=True)
                time.sleep(5)
                continue
            budget(1 << 16)
            atomic_json(accepted, receipt)
            return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        if args.job is None:
            parser.error('worker requires --job')
        return worker(args.job)
    if args.action == 'run':
        receipt = run()
        from .report import publish
        publish()
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    else:
        path = OUTPUT/'progress.json'
        print(json.dumps(dict(progress=read_json(path) if path.exists() else None,
                              accepted=(RESULT/'accepted.json').is_file())))


if __name__ == '__main__':
    main()
