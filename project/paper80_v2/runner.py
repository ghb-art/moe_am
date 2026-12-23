"""Run only the new optimized Local system on the published repeat80 sequence."""
import argparse
import json
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from moe_am import paper1600_run_control as control
from moe_am.common import atomic_json, check_lease, digest, read_json, sha_file
from moe_am.paper_wildchat_supervisor import EXECUTION, ROOT, budget
from paper80_optimization import runner as previous

PROJECT = Path(__file__).resolve().parent.parent
STAGE = dict(id='opt80_local_v2', kind='system', scope='repeat80', arm='local',
             run_id='paper80_opt_v2_optimized', cold=False)
OUTPUT = ROOT / 'system' / 'repeat80' / STAGE['run_id'] / 'local'
RESULT = ROOT / 'paper80_opt_v2'
OPS = EXECUTION / 'paper80_opt_v2'
LABEL = 'paper80-local-v2'
OLD = ROOT / 'system' / 'repeat80' / 'paper80_opt_v1_optimized' / 'local'


def sources():
    paths = sorted((PROJECT / 'paper80_v2').glob('*.py'))
    return {str(p.relative_to(PROJECT)): sha_file(p) for p in paths}


def freeze(context):
    old = read_json(ROOT / 'paper80_opt_v1' / 'accepted.json')
    old_config = read_json(ROOT / 'paper80_opt_v1' / 'config.json')
    control.need(old['passed'] and old['requests'] == 80 and
                 old_config['original_config_sha256'] == context['config_sha256'] and
                 old_config['optimized_sources'] == {p: sha_file(PROJECT / p)
                                                      for p in old_config['optimized_sources']} and
                 sha_file(OLD / 'block-0000-0080/commit.json') == old['artifact']['commit_sha256'][0],
                 'Prior optimized reference files or configuration changed')
    config = dict(stage=STAGE, original_source_identity=context['source_identity'],
                  original_config_sha256=context['config_sha256'], optimized_sources=sources(),
                  previous_optimized_acceptance_sha256=sha_file(ROOT / 'paper80_opt_v1/accepted.json'),
                  new_streams=1, requests=80, live_forecast_layers=list(range(2, 27)),
                  first_layer='real match and LRU touch; no scheduling IDs', controls_rerun=False)
    path = RESULT / 'config.json'
    if path.exists():
        control.need(read_json(path) == config, 'Existing run used different sources or settings')
    else:
        budget(1 << 16)
        atomic_json(path, config)
    return config


def validate(context):
    from .observations import check_request
    from paper80_optimization.report import fine_checkpoint
    old_block, new_block = [folder / 'block-0000-0080' for folder in (OLD, OUTPUT)]
    control.need(fine_checkpoint(old_block) == fine_checkpoint(new_block), 'Final fine payload or LRU order differs')
    rows, _ = control._rows('repeat80', context)
    predictions = 0
    for i in range(len(rows)):
        relative = f'requests/{i:04d}'
        count, resident, _ = check_request(old_block / relative, new_block / relative)
        steps = read_json(new_block / relative / 'summary.json')['decode_steps']
        control.need(resident == steps and count == 25 * steps, 'Incorrect coverage')
        predictions += count
    return predictions


def worker(job_path):
    from moe_am import paper1600_system_worker as system
    from .observations import write_result
    job = read_json(control._file(job_path, OPS))
    check_lease(job['lease_path'])
    control.need(job['controller_stage'] == STAGE and job['optimized_sources'] == sources()
                 and job['opt_manifest_sha256'] == sha_file(RESULT / 'config.json'), 'Worker source drift')
    original = system.run

    def optimized(job, guard):
        from contextlib import ExitStack
        from paper80_optimization import core, live
        from . import batch, matcher, resident
        names = ('paper80_v2.test_matcher', 'paper80_v2.test_resident', 'paper80_v2.test_batch')
        suite = unittest.defaultTestLoader.loadTestsFromNames(names)
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
        control.need(outcome.wasSuccessful() and not outcome.skipped and outcome.testsRun >= 3,
                     'CPU implementation contracts failed or skipped')
        with ExitStack() as stack:
            for module in (core, matcher, live, batch, resident):
                stack.enter_context(module.installed())
            stack.enter_context(patch.object(system, '_write_result', write_result))
            return original(job, guard)

    with patch.object(system, 'run', optimized):
        control.worker(job_path, 'system')


def launch(context):
    from moe_am.history_prediction import configure
    from moe_am.paper_wildchat_supervisor import guarded_budget
    from moe_am.rolling_exit import installed as exit_control
    nonce = uuid.uuid4().hex
    manifest_sha = sha_file(RESULT / 'config.json')
    identity = digest({'stage': STAGE, 'optimized_manifest_sha256': manifest_sha})
    with guarded_budget() as guard, guard.GammaBudgetMonitor(output=ROOT, execution=EXECUTION, poll=1) as monitor:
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
                'python3', '-m', 'paper80_v2.runner', 'worker', '--job', str(job_path)], label=LABEL)
    return previous._receipt(context, attempt, job_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'worker':
        if not args.job:
            parser.error('worker requires --job')
        return worker(args.job)
    if args.action == 'status':
        p = OUTPUT / 'progress.json'
        print(json.dumps(dict(progress=read_json(p) if p.exists() else None,
                              accepted=(RESULT / 'accepted.json').exists())))
        return
    if args.action == 'run':
        with patch.multiple(previous, STAGE=STAGE, OUTPUT=OUTPUT, RESULT=RESULT, OPS=OPS, LABEL=LABEL,
                            _sources=sources, _freeze=freeze, _launch=launch, _validate_predictions=validate):
            receipt = previous.run()
        print(json.dumps({'passed': receipt['passed'], 'requests': receipt['requests']}), flush=True)
    from .report import publish
    publish()


if __name__ == '__main__':
    main()
