"""Run the fixed WildChat repeat80 expert H2D gap diagnostic independently of the paused comparison."""
import argparse
from collections import Counter
import fcntl
import inspect
import json
from pathlib import Path
import shutil

from . import cache_followup_queue as queue, paper_baselines1600 as baseline, paper_wildchat_supervisor as limits
from .common import atomic_json, digest, now, read_json, sha_file
from .paper1600_reference import order_sha256
from .paper_wildchat_supervisor import budget as measure_disk_budget

ROOT = baseline.ROOT.with_name('deepseek_wildchat_h2d_gap80_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
PROJECT = Path(__file__).resolve().parents[1]
UNIT = 'moe-wildchat-h2d-gap80-v1'
INPUT = limits.ROOT / 'inputs/repeat80.jsonl'


def budget(extra=0):
    return measure_disk_budget(extra, root=ROOT, execution=EXECUTION)


def configuration():
    cfg = read_json(baseline.ROOT/'config.json')
    if cfg['sources'] != baseline.manifest():
        raise ValueError('Baseline source no longer matches the sealed comparison')
    rows = [json.loads(line) for line in INPUT.read_text().splitlines()]
    ids = [row['id'] for row in rows]
    counts = Counter(row['category'] for row in rows)
    if len(set(ids)) != 80 or len(counts) != 8 or set(counts.values()) != {10}:
        raise ValueError('Invalid repeat80 cohort')
    sources = {str(p.relative_to(PROJECT)): sha_file(p) for p in (
        Path(__file__), Path(__file__).with_name('gap80_probe.py'), Path(__file__).with_name('gap80_worker.py'),
        Path(__file__).with_name('gap80_analysis.py'))}
    return dict(schema='wildchat-h2d-gap80-v1', cohort='repeat80', inputs=str(INPUT),
                input_sha256=sha_file(INPUT), order_sha256=order_sha256(ids), categories=dict(counts),
                baseline_config_sha256=sha_file(baseline.ROOT/'config.json'), sources=sources,
                reference_owner_sha256=sha_file(baseline.ROOT/'owners/full_none_local.json'),
                history=cfg['history'], model_revision=cfg['model_revision'],
                history_scope='separate repeat80 stream, empty online history at stream start',
                mode='none', predictor='local', targets=cfg['targets'], top_k=6,
                prefetch_inflight=1, h2d_streams=1, demand_priority=True,
                common_slots=cfg['common_slots'], kind='separate, instrumented diagnosis')


def publish(phase, **details):
    atomic_json(ROOT/'status.json', dict(phase=phase, updated=now(), **details))


def stage():
    # Reuse the same container lifecycle, resource accounting and platform guard.
    source = inspect.getsource(queue.stage_attempt)
    old = "'moe_am.cache_followup_live'"
    if source.count(old) != 1:
        raise RuntimeError('Guarded worker entry changed')
    scope = dict(queue.stage_attempt.__globals__, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)
    exec(compile(source.replace(old, "'moe_am.gap80_worker'"), __file__, 'exec'), scope)
    return scope['stage_attempt']


def run():
    from .paper1600_run_control import require_controller_limits
    from .gap80_analysis import report
    require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg = configuration()
            frozen = ROOT/'config.json'
            if frozen.exists() and read_json(frozen) != cfg:
                raise ValueError('Diagnostic config changed. Review the previous attempt before continuing.')
            if not frozen.exists():
                budget(1 << 20)
                atomic_json(frozen, cfg)
                for rel in cfg['sources']:
                    target = EXECUTION/'source'/rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(PROJECT/rel, target)
            publish('diagnose', method='local', scope='repeat80')
            job = dict(stage='diagnose', policy='none', arm='local', round=0,
                       binding=digest(cfg), config_sha256=sha_file(frozen))
            proof = ROOT/'diagnostic/complete.json'
            result = stage()('gap80_local', proof, None, gpu=True, job=job)
            if result['completed'] != 80:
                raise ValueError('Missing part of the 80-request diagnostic')
            publish('report')
            budget(2 << 20)
            report(ROOT)
            output = ROOT/'report/summary.md'
            atomic_json(ROOT/'complete.json', dict(passed=True, diagnostic_sha256=sha_file(proof),
                        report_sha256=sha_file(output), completed=80))
            publish('complete', report=str(output))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'status'])
    if parser.parse_args().command == 'run':
        run()
    else:
        for p in (ROOT/'status.json', ROOT/'complete.json'):
            if p.exists():
                print(p, read_json(p))
