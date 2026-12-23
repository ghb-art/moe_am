"""Run two cost controls and a separate prefetch diagnostic on the fixed 80 prompts."""

import argparse
import csv
import fcntl
import gzip
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import idle_twoahead_worker as previous, missing_wait80 as waits
from .cache_followup_live import require
from .common import atomic_json, digest, now, read_json, sha_file


ROOT = waits.ROOT.with_name('deepseek_wildchat_lru24g_wait_cost80_v1')
EXECUTION = waits.EXECUTION.with_name(ROOT.name)
CONTROLS = ('input_only', 'predict_only')
JOBS = (
    *(('smoke', arm, 0) for arm in (*CONTROLS, 'B')),
    *(('timing', arm, 0) for arm in CONTROLS),
    ('diagnose', 'B', 0),
)


def cell(stage, arm, round_no):
    return ROOT / 'runs' / stage / arm / f'r{round_no}'


def publish(phase, **fields):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **fields))


def budget(additional=0):
    return waits.disk_budget(additional, root=ROOT, execution=EXECUTION)


def configuration():
    source = waits.ROOT / 'config.json'
    frozen = read_json(source)
    require(frozen == waits.configuration(), 'Original wait diagnostic sources changed')
    sources = dict(frozen['sources'])
    components = ('wildchat_wait_cost80.py', 'wildchat_wait_cost_controls.py',
                  'wildchat_wait_schedule_probe.py', 'wildchat_wait_cost_report.py')
    for name in components:
        path = Path(__file__).with_name(name)
        sources[str(path.relative_to(waits.trial.PROJECT))] = sha_file(path)
    reference = {}
    for stage in ('smoke', 'diagnose'):
        folder = waits.cell(stage, 'B', 0)
        owner = waits.ROOT / 'owners' / f'{stage}_b.json'
        proof = folder / 'complete.json'
        require(read_json(owner)['sha256'] == sha_file(proof), 'Original wait result lost its owner')
        waits.trial.baseline.checked_outputs(folder, read_json(proof)['files'])
        reference[str(owner)] = sha_file(owner)
    return dict(frozen, sources=sources, wait_reference_sha256=sha_file(source),
                wait_reference_owners=reference, new_rounds=1,
                measurement='separate input, prediction and submission controls',
                schedule=[list(job) for job in JOBS])


def save_trace(out, index, request_id, steps, detail, files):
    file = out / f'schedule_{index:03d}.json.gz'
    tmp = file.with_suffix('.tmp')
    payload = dict(id=request_id, steps=steps, detail=detail)
    data = gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    budget(len(data))
    tmp.write_bytes(data)
    tmp.replace(file)
    files[file.name] = sha_file(file)


def worker(path):
    from contextlib import nullcontext
    from paper80_v2.resident import _derive
    from . import wildchat_wait_cost_controls as controls, wildchat_wait_schedule_probe as probe

    raw_job = read_json(path)
    phase, group, _ = (raw_job['stage'], raw_job['arm'], raw_job['round'])
    control = SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, PROJECT=waits.trial.PROJECT,
                              baseline=waits.trial.baseline, schedule=lambda: JOBS, cell=cell)
    instrument = group == 'B'

    def request_row(index, row, result, observed, stage, reference, layer_rows):
        if group == 'input_only':
            reference = dict(reference, prediction_sha256='')
            require(observed.popleft() == 0, 'Input-only scheduler started a transfer')
        actual = previous.request_row(index, row, result, observed, stage, reference, layer_rows)
        if group in CONTROLS:
            actual.update(controls.request_metrics(result, group))
        return actual

    def save_request(out, row, result, index, files):
        if not instrument:
            return
        save_trace(out, index, row['id'], result['decode_steps'], result['_schedule_detail'], files)

    execute = _derive(previous.worker, (
        ("diagnostic = phase == 'diagnose' and not warming", "diagnostic = instrument and not warming"),
        ("obs = scopes.enter_context(diagnose.capture(", "obs = scopes.enter_context(capture("),
        ("result['_diagnostic'] = obs.resolve(result, hint_summary)", "result['_schedule_detail'] = obs.resolve(result)"),
        ("handles, wall = {}, {}", "handles, wall, trace_files = {}, {}, {}"),
        ("            del result\n            done = index + 1",
         "            save_request(out, row, result, index, trace_files)\n            del result\n            done = index + 1"),
        ("files = {'requests.csv': sha_file(out / 'requests.csv')}",
         "files = {'requests.csv': sha_file(out / 'requests.csv'), **trace_files}"),
    ), control=control, request_row=request_row, save_request=save_request,
        instrument=instrument, capture=probe.capture)
    with nullcontext() if instrument else controls.installed(group):
        execute(path)


def measured(stage, arm):
    folder = cell(stage, arm, 0)
    proof = folder / 'complete.json'
    receipt = read_json(proof)
    owner = read_json(ROOT / 'owners' / f'{stage}_{arm.lower()}.json')
    require(receipt['passed'] is True and owner['sha256'] == sha_file(proof), f'Unowned {stage} {arm}')
    waits.trial.baseline.checked_outputs(folder, receipt['files'])
    with (folder / 'requests.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    count = 2 if stage == 'smoke' else 80
    require(len(rows) == receipt['rows'] == count, 'Incomplete stream')
    return rows


def smoke_check():
    rows = {arm: measured('smoke', arm) for arm in (*CONTROLS, 'B')}
    fields = ('id', 'category', 'decode_steps', 'native_expert_sha256', 'generated_sha256', 'stop_reason')
    for trial_rows in rows.values():
        require(all(r['decode_steps'] == '8' for r in trial_rows), 'Incomplete eight-step smoke')
        require([[r[k] for k in fields] for r in trial_rows] == [[r[k] for k in fields] for r in rows['B']],
                'Smoke changed original routed model output')
    require([r['prediction_sha256'] for r in rows['predict_only']] ==
            [r['prediction_sha256'] for r in rows['B']], 'Smoke changed forecast IDs or history')
    for arm in CONTROLS:
        require(all(r['decode_prefetch_copies'] == '0' for r in rows[arm]), 'Control issued speculative copies')
    atomic_json(ROOT / 'smoke_verified.json', dict(passed=True, rows=6, steps_per_request=8))


def schedule_report(stage):
    from .wildchat_wait_schedule_probe import summarize

    rows = measured(stage, 'B')
    out = cell(stage, 'B', 0)
    reference = waits.read_cell(stage, 'B', len(rows))
    counters = Counter()
    request_rows = []
    for index, (row, (old, old_waits)) in enumerate(zip(rows, reference, strict=True)):
        fields = ('id', 'decode_steps', 'generated_sha256', 'native_expert_sha256', 'prediction_sha256', 'stop_reason')
        require(all(row[key] == old[key] for key in fields), 'Schedule trace changed model output or forecast')
        with gzip.open(out / f'schedule_{index:03d}.json.gz', 'rt', encoding='utf8') as stream:
            trace = json.load(stream)
        require(trace['id'] == row['id'] and trace['steps'] == int(row['decode_steps']), 'Wrong schedule trace identity')
        stats = summarize(trace['detail'], old_waits)
        counters.update(stats)
        request_rows.append(dict(id=row['id'], decode_steps=trace['steps'], counts=dict(stats)))
    path = ROOT / stage / 'schedule_summary.json'
    path.parent.mkdir(exist_ok=True)
    atomic_json(path, dict(requests=len(rows), totals=dict(counters), by_request=request_rows))
    return path


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits
    from .wildchat_wait_cost_report import run as report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            config = ROOT / 'config.json'
            cfg = configuration()
            require(not config.exists() or read_json(config) == cfg, 'Frozen experiment configuration changed')
            budget(64 << 20)
            atomic_json(config, cfg)
            attempt = _derive(waits.trial.baseline.stage_attempt,
                              (("'moe_am.cache_followup_live'", "'moe_am.wildchat_wait_cost80'"),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            for stage, arm, round_no in JOBS:
                if stage == 'timing' and arm == CONTROLS[0]:
                    smoke_check()
                    schedule_report('smoke')
                out = cell(stage, arm, round_no)
                publish(stage, arm=arm, progress=str(out / 'progress.json'))
                job = dict(stage=stage, arm=arm, policy='lru', round=round_no, binding=digest(cfg),
                           output=str(out), config_sha256=sha_file(config))
                attempt(f'{stage}_{arm.lower()}', out / 'complete.json', None, gpu=True, job=job)
            publish('report')
            detail = schedule_report('diagnose')
            report(ROOT)
            atomic_json(ROOT / 'complete.json', dict(passed=True, requests=80,
                        report_sha256=sha_file(ROOT / 'report' / 'complete.json'),
                        schedule_report_sha256=sha_file(detail)))
            publish('complete', report=str(ROOT / 'report' / 'summary.md'), schedule=str(detail))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'run'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    worker(args.job) if args.action == 'worker' else run()
