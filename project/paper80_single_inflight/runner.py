"""Remeasure the frozen 80-request WildChat stream with one prefetch in flight."""
import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

from moe_am import paper1600_run_control as control
from moe_am.common import atomic_json, check_lease, digest, read_json, sha_file
from moe_am.paper_wildchat_supervisor import EXECUTION, ROOT, budget
from paper80_optimization import runner as controller
from paper80_v2 import runner as two_inflight

PROJECT = Path(__file__).resolve().parent.parent
STAGE = dict(two_inflight.STAGE, id='paper80_single_inflight', run_id='paper80_single_inflight')
OUTPUT = ROOT / 'system' / STAGE['scope'] / STAGE['run_id'] / STAGE['arm']
RESULT = ROOT / 'paper80_single_inflight'
OPS = EXECUTION / RESULT.name
LABEL = 'paper80-single-inflight'
BASELINE = two_inflight.RESULT / 'accepted.json'
CAPACITY = 1
# The controller's source reader is temporarily scoped to the new variant.
read_controller_sources = controller._sources


def sources():
    paths = sorted(Path(__file__).resolve().parent.glob('*.py'))
    return {**read_controller_sources(), **two_inflight.sources(),
            **{str(path.relative_to(PROJECT)): sha_file(path) for path in paths}}


def freeze(context):
    old = read_json(BASELINE)
    config_path = BASELINE.with_name('config.json')
    config = read_json(config_path)
    control.need(old['passed'] and old['requests'] == 80 and old['stage'] == two_inflight.STAGE
                 and old['configuration_sha256'] == sha_file(config_path)
                 and config['original_config_sha256'] == context['config_sha256']
                 and config['original_source_identity'] == context['source_identity']
                 and config['optimized_sources'] == two_inflight.sources()
                 and old['artifact'] == control._system_artifact(two_inflight.STAGE, context),
                 'The sealed two-expert comparison is missing or changed')
    manifest = dict(stage=STAGE, original_source_identity=context['source_identity'],
                    original_config_sha256=context['config_sha256'], optimized_sources=sources(),
                    baseline_acceptance_sha256=sha_file(BASELINE), prefetch_inflight_cap=CAPACITY,
                    requests=80)
    path = RESULT / 'config.json'
    if path.exists():
        control.need(read_json(path) == manifest, 'Existing single-inflight configuration changed')
    else:
        budget(1 << 16)
        atomic_json(path, manifest)


def validate(context):
    from paper80_optimization.report import fine_checkpoint, load

    old_block = two_inflight.OUTPUT / 'block-0000-0080'
    new_block = OUTPUT / 'block-0000-0080'
    control.need(fine_checkpoint(old_block) == fine_checkpoint(new_block),
                 'Final fine LRU history differs')
    events = 0
    for i, row in enumerate(load(OUTPUT)):
        path = Path(f'requests/{i:04d}/real_events.json.gz')
        control.need(sha_file(old_block / path) == sha_file(new_block / path),
                     f'Prediction ledger changed on request {i}')
        maximum = row['prefetch_inflight']['observed_max']
        control.need(row['prefetch_inflight']['limit'] == CAPACITY
                     and type(maximum) is int and 0 <= maximum <= CAPACITY
                     and bool(maximum) == bool(row['prefetch_copies_per_request']),
                     f'Observed prefetch capacity differs on request {i}')
        events += 25 * row['decode_steps']
    return events


def worker(job_path):
    from moe_am import paper1600_system_worker as system
    from paper80_v2 import observations

    job = read_json(control._file(job_path, OPS))
    check_lease(job['lease_path'])
    config_path = RESULT / 'config.json'
    config = read_json(config_path)
    control.need(job['controller_stage'] == STAGE and job['optimized_sources'] == sources()
                 and job['opt_manifest_sha256'] == sha_file(config_path)
                 and config['prefetch_inflight_cap'] == CAPACITY
                 and config['baseline_acceptance_sha256'] == sha_file(BASELINE),
                 'Worker source or experiment settings changed')
    original = system.run

    def single_inflight(job, guard):
        from paper80_optimization import core, live
        from paper80_v2 import batch, matcher, resident
        from . import policy

        suites = unittest.defaultTestLoader.loadTestsFromNames((
            'paper80_v2.test_matcher', 'paper80_v2.test_resident', 'paper80_v2.test_batch',
            'paper80_single_inflight.test_policy',
        ))
        outcome = unittest.TextTestRunner(verbosity=2).run(suites)
        control.need(outcome.wasSuccessful() and not outcome.skipped, 'Prefetch CPU contracts failed')
        observed = deque()

        def write_result(folder, index, row, result, **kwargs):
            control.need(len(observed) == 1, 'Missing or duplicate drained request observation')
            result['prefetch_inflight'] = dict(limit=CAPACITY, observed_max=observed.popleft())
            return observations.write_result(folder, index, row, result, **kwargs)

        with ExitStack() as stack:
            for module in (core, matcher, live, batch, resident):
                stack.enter_context(module.installed())
            stack.enter_context(policy.installed(observed))
            stack.enter_context(patch.object(observations, 'SUMMARY_FIELDS',
                                            (*observations.SUMMARY_FIELDS, 'prefetch_inflight')))
            stack.enter_context(patch.object(system, '_write_result', write_result))
            return original(job, guard)

    with patch.object(system, 'run', single_inflight):
        control.worker(job_path, 'system')


def launch(context):
    from moe_am.history_prediction import configure
    from moe_am.paper_wildchat_supervisor import guarded_budget
    from moe_am.rolling_exit import installed as exit_control

    nonce = uuid.uuid4().hex
    manifest_sha = sha_file(RESULT / 'config.json')
    identity = digest({'stage': STAGE, 'optimized_manifest_sha256': manifest_sha})
    with guarded_budget() as guard, guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION,
                                                            poll=1) as monitor:
        configure(monitor, ROOT, control.MODEL_PATH)
        hint = EXECUTION / 'tmp' / ('done_' + nonce + '.json')
        job_path = OPS / ('job_' + nonce + '.json')
        job = control.make_job(STAGE, context, monitor.path)
        job.update(controller_stage=STAGE, attempt_nonce=nonce, identity=identity,
                   completion_hint=str(hint), opt_manifest_sha256=manifest_sha, optimized_sources=sources())
        budget(1 << 20)
        atomic_json(job_path, job)
        with exit_control(guard, EXECUTION / 'tmp' / ('exit_' + nonce + '.json'),
                          lambda: guard.guard.running_allowed(monitor.state), hint_path=hint,
                          nonce=nonce, identity=identity, stage=STAGE['id']):
            attempt = guard.run_gpu_container(monitor, [
                'python3', '-m', 'paper80_single_inflight.runner', 'worker', '--job', str(job_path)
            ], label=LABEL)
    return controller._receipt(context, attempt, job_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        if args.job is None:
            parser.error('worker requires --job')
        return worker(args.job)
    if args.action == 'status':
        progress = OUTPUT / 'progress.json'
        print(json.dumps(dict(progress=read_json(progress) if progress.exists() else None,
                              accepted=(RESULT / 'accepted.json').exists())))
        return
    if args.action == 'run':
        with patch.multiple(controller, STAGE=STAGE, OUTPUT=OUTPUT, RESULT=RESULT, OPS=OPS, LABEL=LABEL,
                            _sources=sources, _freeze=freeze, _launch=launch, _validate_predictions=validate):
            receipt = controller.run()
        print(json.dumps({'passed': receipt['passed'], 'requests': receipt['requests']}), flush=True)
    from .report import publish
    publish()


if __name__ == '__main__':
    main()
