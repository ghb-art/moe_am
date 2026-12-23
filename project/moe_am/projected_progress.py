"""Measure the physical-layer timeline of the sealed three-arm WildChat comparison."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil

from paper80_v2.resident import _derive

from . import paired_residual_6788 as quiet
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, read_json, sha_file

ROOT = quiet.ROOT.with_name('deepseek_wildchat_projected_layer_progress_v2')
EXECUTION = quiet.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.projected_progress'
UNIT = 'moe-wildchat-projected-progress-20261126-v2'
METHODS = quiet.METHODS
PROJECT = quiet.retained.PROJECT
FILES = ('projected_progress.py', 'projected_progress_worker.py')
PROBES = ('warm_block_layer_probe.py', 'warm_block_latest_timeline.py', 'gap80_probe.py')
publish = _derive(quiet.retained.publish, (), ROOT=ROOT)
read_runs = _derive(quiet.retained.accepted, (
    ('owners/paired_residual_6544.json', 'owners/projected_progress.json'),
), ROOT=ROOT, METHODS=METHODS)


def budget(extra=0):
    usage = quiet.retained.single.previous.disk_budget(extra, root=ROOT, execution=EXECUTION)
    require(usage['new_bytes'] + extra <= 128 << 20, 'Layer diagnostic exceeds 128 MiB')
    return usage


def launch_command():
    return [f'--unit={UNIT}' if item.startswith('--unit=') else ENTRY if item == quiet.ENTRY else item
            for item in quiet.launch_command()]


def configuration():
    path = quiet.ROOT/'config.json'
    cfg = read_json(path)
    previous = read_json(quiet.ROOT/'complete.json')
    require(cfg == quiet.configuration() and previous['passed'] and previous['requests'] == 80
            and previous['config_sha256'] == sha_file(path)
            and previous['report_sha256'] == sha_file(quiet.ROOT/'report/complete.json'),
            'Sealed three-arm configuration or quiet measurements changed')
    quiet.verify_rank(cfg)
    quiet.accepted(cfg)
    checked_outputs(quiet.ROOT/'report', read_json(quiet.ROOT/'report/complete.json')['files'])
    names = [f'moe_am/{name}' for name in (*FILES, *PROBES)]
    return dict(cfg, sources={**cfg['sources'], **{n: sha_file(PROJECT/n) for n in names}},
                new_sources=names[:len(FILES)], projected_6788_complete_sha256=sha_file(quiet.ROOT/'complete.json'),
                quiet_config_sha256=sha_file(path), quiet_root=str(quiet.ROOT),
                timeline='All single-token decode steps, dense layer 0 and all 26 MoE layers. '
                         'CUDA model-stream markers and CPU submission times are separate clocks.',
                comparison='diagnostic; uninstrumented request/decode times are read from quiet_root')


def accepted(cfg):
    runs = read_runs(cfg)
    previous = quiet.accepted(read_json(quiet.ROOT/'config.json'))
    for method in METHODS:
        cell, rows = runs[method]
        require(all(f'timeline/{i:03d}.json.gz' in cell['files'] for i in range(len(rows))),
                f'Missing timeline hashes for {method}')
        fields = quiet.NATIVE if method == 'lru' else (*quiet.NATIVE, 'prediction_sha256', 'anchor_metadata_sha256')
        require(all(all(r[f] == ref[f] for f in fields)
                    for r, ref in zip(rows, previous[method][1])),
                f'Native execution or forecast identity differs from the quiet arm {method}')
    return runs


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    (EXECUTION/'source').mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        try:
            publish('verify_quiet_run')
            cfg, config_path = configuration(), ROOT/'config.json'
            require(not config_path.exists() or read_json(config_path) == cfg, 'Diagnostic configuration changed')
            current = budget()
            budget(max(0, (82 << 20) - current['new_bytes']))
            atomic_json(config_path, cfg)
            for name in (*FILES, *PROBES):
                shutil.copyfile(PROJECT/'moe_am'/name, EXECUTION/'source'/name)
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch_command())+'\n', encoding='utf-8')
            attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            publish('layer_diagnostic')
            out = ROOT/'full'
            job = dict(stage='timing', arm='grid', policy='lru', round=0, binding=digest(cfg),
                       experiment_stage='full', selected_optimization=None, output=str(out),
                       config_sha256=sha_file(config_path))
            attempt('projected_progress', out/'complete.json', None, gpu=True, job=job)
            publish('report')
            from .projected_progress_report import report

            report_source = EXECUTION/'source/projected_progress_report.py'
            shutil.copyfile(PROJECT/'moe_am/projected_progress_report.py', report_source)
            proof = report(ROOT, accepted(cfg), cfg)
            checked_outputs(proof.parent, read_json(proof)['files'])
            total = budget()
            atomic_json(ROOT/'complete.json', dict(passed=True, requests=80, arms=3, budget=total,
                        config_sha256=sha_file(config_path), report_sha256=sha_file(proof),
                        report_source_sha256=sha_file(report_source),
                        worker_owner_sha256=sha_file(ROOT/'owners/projected_progress.json')))
            publish('complete', report=str(proof.parent/'summary.md'))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run()
    elif args.action == 'worker':
        from .projected_progress_worker import make_worker
        if args.job is None:
            parser.error('worker requires --job')
        make_worker()(args.job)
    else:
        path = ROOT/'status.json'
        status = read_json(path) if path.exists() else dict(phase='not_started')
        if (ROOT/'full/progress.json').exists():
            status['progress'] = read_json(ROOT/'full/progress.json')
        print(json.dumps(status, ensure_ascii=False))


if __name__ == '__main__':
    main()
