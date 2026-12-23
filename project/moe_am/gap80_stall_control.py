"""Targeted repeat of the observed WildChat step 31 / layer 3 transfer stall."""
import argparse
import fcntl
import inspect
import json
from pathlib import Path
import shutil

from . import cache_followup_queue as queue, gap80_control as previous
from .common import atomic_json, digest, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as measure_disk_budget

ROOT = previous.ROOT.with_name('deepseek_wildchat_h2d_stall70_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
PROJECT = previous.PROJECT
REQUEST_ID = 'wildchat:sample-0004'


def budget(additional=0):
    return measure_disk_budget(additional, root=ROOT, execution=EXECUTION)


def publish(phase, **detail):
    atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **detail))


def configuration():
    old = previous.ROOT
    original = read_json(old/'config.json')
    if original != previous.configuration():
        raise ValueError('Original predictor, cohort or diagnostic source changed')
    cohort = [json.loads(s) for s in Path(original['inputs']).read_text().splitlines()]
    if cohort[69]['id'] != REQUEST_ID:
        raise ValueError('The observed case is no longer number 70 in the frozen stream')
    source_dir = old/'system/repeat80/gap_diagnostic/local'
    block = source_dir/'block-0065-0070'
    sealed = read_json(old/'diagnostic/complete.json')
    if not sealed['passed'] or sealed['completed'] != 80:
        raise ValueError('Incomplete original stream')
    queue.checked_outputs(source_dir, sealed['ledger'])
    receipt = read_json(block/'commit.json')['files']
    for name in ('requests/0069/timeline.json.gz', 'requests/0069/diagnostic.json'):
        if sha_file(block/name) != receipt[name]:
            raise ValueError(f'Original target evidence changed: {name}')
    sources = dict(original['sources'])
    for suffix in ('control','worker','probe','report'):
        rel = 'moe_am/gap80_stall_' + suffix + '.py'
        sources[rel] = sha_file(PROJECT/rel)
    return dict(original_root=str(old), original_config_sha256=sha_file(old/'config.json'),
                baseline_config_sha256=original['baseline_config_sha256'], original_proof_sha256=sha_file(old/'diagnostic/complete.json'),
                original_event_sha256=receipt['requests/0069/timeline.json.gz'], sources=sources,
                request_index=69, request_id=REQUEST_ID, step=31, layer=3, repetitions=3,
                mode='none', predictor='local', common_slots=original['common_slots'], history=original['history'],
                prefetch_inflight=1, h2d_streams=1, detector='observation only; original automatic GC policy')


def attempt():
    source = inspect.getsource(queue.stage_attempt)
    entry = "'moe_am.cache_followup_live'"
    if source.count(entry) != 1:
        raise RuntimeError('Original guarded worker launcher changed')
    scope = dict(queue.stage_attempt.__globals__, ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
    exec(compile(source.replace(entry, "'moe_am.gap80_stall_worker'"), __file__, 'exec'), scope)
    return scope['stage_attempt']


def run():
    from .paper1600_run_control import require_controller_limits
    from .gap80_stall_report import report
    require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_NB | fcntl.LOCK_EX)
        try:
            cfg = configuration()
            frozen = ROOT/'config.json'
            if frozen.exists() and read_json(frozen) != cfg:
                raise ValueError('Configuration differs from this attempt')
            if not frozen.exists():
                budget(1 << 20)
                atomic_json(frozen, cfg)
                for rel in cfg['sources']:
                    target = EXECUTION/'source'/rel
                    target.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(PROJECT/rel, target)
            publish('reproduce', request_id=REQUEST_ID)
            job = dict(stage='stall70', policy='none', arm='local', round=0,
                       binding=digest(cfg), config_sha256=sha_file(frozen))
            proof = ROOT/'diagnostic/complete.json'
            receipt = attempt()('stall70_local', proof, None, gpu=True, job=job)
            if receipt['completed'] != cfg['repetitions']:
                raise ValueError('Missing target repeats')
            publish('report')
            budget(2 << 20)
            report(ROOT)
            output = ROOT/'report/summary.md'
            atomic_json(ROOT/'complete.json', dict(passed=True, repetitions=cfg['repetitions'],
                        report_sha256=sha_file(output), worker_sha256=sha_file(proof)))
            publish('complete', report=str(output))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('run', 'status'))
    if cli.parse_args().command == 'run':
        run()
    else:
        path = ROOT/'status.json'
        print(read_json(path) if path.exists() else '尚未启动')
