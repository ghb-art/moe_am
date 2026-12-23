"""Compare strict ranked Top-2 and Top-3 on the frozen 24 GB warm stream."""

import argparse
import csv
import fcntl
import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import idle_twoahead_worker as previous, missing_wait80 as waits
from .cache_followup_live import require
from .common import atomic_json, digest, now, read_json, sha_file


ROOT = waits.ROOT.with_name('deepseek_wildchat_lru24g_top23_v1')
EXECUTION = waits.EXECUTION.with_name(ROOT.name)
ARMS = {'top2': 2, 'top3': 3}
JOBS = tuple((stage, arm, 0) for stage in ('smoke', 'timing', 'diagnose') for arm in ARMS)
WINDOW_ROOT = ROOT.with_name('deepseek_wildchat_cached_attention_window_v1')
MAX_NEW_BYTES = 64 << 20


def cell(stage, arm, round_no):
    return ROOT / 'runs' / stage / arm / f'r{round_no}'


def publish(phase, **values):
    atomic_json(ROOT / 'status.json', dict(phase=phase, updated=now(), **values))


def budget(extra=0):
    measured = waits.disk_budget(extra, root=ROOT, execution=EXECUTION)
    require(measured['new_bytes'] + extra <= MAX_NEW_BYTES, 'New diagnostic result budget exceeded')
    return measured


def configuration():
    reference = waits.ROOT / 'config.json'
    cfg = read_json(reference)
    require(cfg == waits.configuration(), 'Warm stream reference changed')
    proof = WINDOW_ROOT / 'diagnostic' / 'complete.json'
    owner = read_json(WINDOW_ROOT / 'owners' / 'cached_window_top5.json')
    sample = read_json(proof)
    indices = sample['selected_indices']
    require(owner['sha256'] == sha_file(proof) and sample['passed'] and sample['order_sha256'] == cfg['order_sha256']
            and len(indices) == len(set(indices)) == 8 and all(0 <= i < 80 for i in indices),
            'Existing eight-request diagnostic sample changed')
    sources = dict(cfg['sources'])
    for name in ('warm_top23.py', 'warm_top23_probe.py', 'warm_top23_report.py'):
        path = Path(__file__).with_name(name)
        sources[str(path.relative_to(waits.trial.PROJECT))] = sha_file(path)
    return dict(cfg, sources=sources, top_caps=ARMS, diagnostic_indices=indices,
                diagnostic_sample_sha256=sha_file(proof), source_configuration_sha256=sha_file(reference),
                benchmark_jobs=[list(job) for job in JOBS], new_rounds=1,
                copy_rule='original ranked prefix, skip ready/inflight, no backfill',
                diagnostic_rule='same complete warm stream, detailed probes on fixed eight requests')


@lru_cache(maxsize=2)
def capped_submit(limit):
    from paper80_v2 import batch, resident

    require(limit in ARMS.values(), 'Unsupported ranked prefix')
    return resident._derive(batch._submit, (
        ('prefetch_top_k=6', f'prefetch_top_k={limit}'),
        ("dict.fromkeys(order, 'late_prediction')", f"dict.fromkeys(order[:{limit}], 'late_prediction')"),
        ('self.pending.add(Batch(key, record))',
         'candidate = Batch(key, record)\n'
         f'        candidate.experts = order[:{limit}]\n'
         '        self.pending.add(candidate)'),
    ))


def forecast_counts(result, labels, limit):
    counts = dict.fromkeys(('forecast_layers', 'prefix_inspected_layers', 'prefix_all_ready_layers',
                           'prefix_missing_candidates', 'prefix_correct_candidates',
                           'prefetch_selected', 'prefetch_wrong_for_target'), 0)
    for event in result['gate_events']:
        step, target = event['step'], event['target']
        ranked = event['schedule_ids']
        prefix = ranked[:limit]
        started = event.get('started_generations', {})
        true_ids = set(labels[step][target - 1])
        states = event['states_at_owner_ingest']
        require(event['prefetch_top_k'] == limit and len(ranked) == len(set(ranked)) == 6
                and set(started).issubset(prefix) and len(started) == event['new_prefetch_copies_started'],
                'A physical copy escaped the original ranked prefix')
        counts['forecast_layers'] += 1
        counts['prefix_correct_candidates'] += sum(expert in true_ids for expert in prefix)
        if states:
            require(set(states) == set(ranked), 'Incomplete residency check')
            counts['prefix_inspected_layers'] += 1
            counts['prefix_all_ready_layers'] += all(states[expert] == 'ready' for expert in prefix)
            counts['prefix_missing_candidates'] += sum(states[expert] == 'missing' for expert in prefix)
        counts['prefetch_selected'] += sum(expert in true_ids for expert in started)
        counts['prefetch_wrong_for_target'] += sum(expert not in true_ids for expert in started)
    physical = sum(c['kind'] == 'prefetch' and c['phase'] == 'decode' for c in result['transfers'])
    require(counts['forecast_layers'] == 25 * result['decode_steps']
            and counts['prefetch_selected'] + counts['prefetch_wrong_for_target'] == physical,
            'Forecasts and physical copies do not reconcile')
    return counts


def worker(path):
    from paper80_v2 import batch, resident
    from . import warm_top23_probe as probe

    job = read_json(path)
    phase, arm, _ = (job['stage'], job['arm'], job['round'])
    limit = ARMS[arm]
    control = SimpleNamespace(ROOT=ROOT, EXECUTION=EXECUTION, PROJECT=waits.trial.PROJECT,
                              baseline=waits.trial.baseline, schedule=lambda: JOBS, cell=cell)

    def capture(ctx, request_id, labels, *, arm):
        return probe.capture(ctx, request_id, labels, k=ARMS[arm])

    def request_row(index, row, result, observed, stage, reference, layer_rows):
        actual = previous.request_row(index, row, result, observed, stage, reference, layer_rows)
        actual.update(result['_forecast_counts'])
        return actual

    def save_request(out, row, result, index, files):
        if '_top_trace' not in result:
            return
        detail = result['_top_trace']
        require(detail['request_id'] == row['id'] and detail['decode_steps'] == result['decode_steps'],
                'Diagnostic trace lost request alignment')
        detail.update(index=index, category=row['category'])
        target = out / f'trace_{index:03d}.json.gz'
        content = gzip.compress(json.dumps(detail, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        budget(len(content))
        tmp = target.with_suffix('.tmp')
        tmp.write_bytes(content)
        tmp.replace(target)
        files[target.name] = sha_file(target)

    execute = resident._derive(previous.worker, (
        ("handles, wall = {}, {}", "handles, wall, trace_files = {}, {}, {}\n"
         "    selected = {rows[i]['id'] for i in cfg['diagnostic_indices']}"),
        ("diagnostic = phase == 'diagnose' and not warming",
         "diagnostic = not warming and (phase == 'smoke' or phase == 'diagnose' and record['id'] in selected)"),
        ("obs = scopes.enter_context(diagnose.capture(", "obs = scopes.enter_context(capture("),
        ("result['_diagnostic'] = obs.resolve(result, hint_summary)",
         "result['_top_trace'] = obs.resolve(result)\n"
         "        result['_forecast_counts'] = forecast_counts(result, record['expert_ids'].tolist(), limit)"),
        ("            del result\n            done = index + 1",
         "            save_request(out, row, result, index, trace_files)\n"
         "            del result\n            done = index + 1"),
        ("files = {'requests.csv': sha_file(out / 'requests.csv')}",
         "files = {'requests.csv': sha_file(out / 'requests.csv'), **trace_files}\n"
         "    require(len(trace_files) == (2 if phase == 'smoke' else 8 if phase == 'diagnose' else 0),"
         " 'Missing or misplaced diagnostic capture')"),
    ), control=control, request_row=request_row, save_request=save_request, capture=capture,
        forecast_counts=forecast_counts, limit=limit, require=require)
    with patch.object(batch, '_submit', capped_submit(limit)):
        execute(path)


def smoke_check():
    def read(arm):
        d = cell('smoke', arm, 0)
        proof = d / 'complete.json'
        saved = read_json(proof)
        require(saved['passed'] and read_json(ROOT/'owners'/f'smoke_{arm}.json')['sha256'] == sha_file(proof),
                'Unverified capped smoke arm')
        waits.trial.baseline.checked_outputs(d, saved['files'])
        with (d/'requests.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == 2 and all(r['decode_steps'] == '8' for r in rows), 'Incomplete capped smoke')
        fields = ('id', 'decode_steps', 'generated_sha256', 'native_expert_sha256', 'prediction_sha256', 'stop_reason')
        return [[r[k] for k in fields] for r in rows]

    require(read('top2') == read('top3'), 'Top-2 and Top-3 changed native outputs or predictions')
    atomic_json(ROOT/'smoke_verified.json', dict(passed=True, requests=2, steps=8, arms=list(ARMS)))


def run():
    from paper80_v2.resident import _derive
    from .paper1600_run_control import require_controller_limits
    from .warm_top23_report import run as report

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            cfg = configuration()
            path = ROOT/'config.json'
            require(not path.exists() or read_json(path) == cfg, 'Frozen Top-2/3 experiment changed')
            if (ROOT/'complete.json').exists():
                return
            budget(16 << 20)
            atomic_json(path, cfg)
            attempt = _derive(waits.trial.baseline.stage_attempt,
                              (("'moe_am.cache_followup_live'", "'moe_am.warm_top23'"),),
                              ROOT=ROOT, EXECUTION=EXECUTION, publish=publish, budget=budget)
            for stage, arm, round_no in JOBS:
                if (stage, arm) == ('timing', 'top2'):
                    smoke_check()
                out = cell(stage, arm, round_no)
                publish(stage, arm=arm, progress=str(out/'progress.json'))
                job = dict(stage=stage, arm=arm, policy='lru', round=round_no,
                           binding=digest(cfg), output=str(out), config_sha256=sha_file(path))
                attempt(f'{stage}_{arm}', out/'complete.json', None, gpu=True, job=job)
            publish('report')
            report(ROOT, budget=budget)
            summary = ROOT/'report'/'summary.md'
            atomic_json(ROOT/'complete.json', dict(passed=True, requests=80, diagnostic_requests=8,
                        arms=list(ARMS), report_sha256=sha_file(summary)))
            publish('complete', report=str(summary))
        except BaseException as exc:
            publish('interrupted', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('worker', 'run'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    worker(args.job) if args.action == 'worker' else run()
