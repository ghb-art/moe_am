"""Spot-check three low-scoring WildChat requests with only 384 static rows."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import history_bank_capacity as capacity
from . import wildchat_weight_1600 as original, wildchat_weight_completion as native
from .coarse384_only80 import GRID, PERCENT, STATIC
from .common import BusinessBusy, atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

ROOT = GRID.with_name('deepseek_wildchat_coarse384_low_examples_v1')
EXECUTION = capacity.EXECUTION.with_name(ROOT.name)
LABEL = 'wildchat-coarse384-low-examples'


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def shortlist():
    full = GRID/'full1600'
    path = full/'by_request_layer.csv.gz'
    receipt = read_json(full/'report.json')
    counts = defaultdict(lambda: [0, 0])
    if receipt['attention_percent'] != PERCENT or sha_file(path) != receipt['files']['full1600/'+path.name]:
        raise ValueError('The completed capacity report changed')
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            if row['role'] != 'candidate' or row['scope'] != 'main' or int(row['layer']) < 2:
                continue
            n = int(row['n'])
            counts[row['request_id']][0] += n
            if n:
                counts[row['request_id']][1] += round(6*n*float(row['recall']))
    eligible = sorted((h/(6*n), rid, n, h) for rid, (n,h) in counts.items() if n)
    if len(counts) != 1600 or len(eligible) != 1597:
        raise ValueError('Unexpected 1,600-request coverage')
    return dict(source_sha256=sha_file(path), code_sha256=sha_file(__file__),
                candidates=[dict(request_id=rid, archived_recall=score, events=n, hits=h)
                            for score,rid,n,h in eligible[:3]])


def measure(lease):
    import torch
    from .bank_grid_weight_final import locked_percent
    from .coarse1000_layer1_eval import Predictor26, replay_request
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    torch.set_num_threads(1)
    plan = shortlist()
    if plan != read_json(ROOT/'config.json'):
        raise ValueError('The shortlist changed')
    guard = lambda: check_lease(lease)
    guard()
    job, rows, metadata_sha, commits, source = original.source()
    index = {row['id']: i for i,row in enumerate(rows)}
    chosen = [rows[index[item['request_id']]] for item in plan['candidates']]
    choice = read_json(GRID/'choice.json')
    percent, _ = locked_percent(GRID, choice)
    if percent != PERCENT or choice['coarse'] != STATIC.coarse:
        raise ValueError('The selected bank or retrieval weight changed')
    records = []
    with load_banks(guard=guard, budget=budget) as (banks, *_):
        arrays, coordinates, audit = banks['candidate']
        ranked = read_json(capacity.previous.SELECTION)['representatives']
        bank = capacity.prefix(arrays, coordinates, ranked, STATIC.coarse)
        if audit['selection_sha256'] != source['coarse_selection_sha256'] or (
                {r['document_group'] for r in chosen} & {r['document_group'] for r in bank[1]}):
            raise ValueError('The bank is different or overlaps a shortlisted request')
        state = capacity.make_state(bank, STATIC)
        native.set_weight(SimpleNamespace(state=state), PERCENT)
        predictor = Predictor26(state, *context(job['model_path']))
        with patch.object(native, 'ROOT', ROOT), native.native_capture(torch, job, chosen, lease, guard) as (capture, _):
            for i, row in enumerate(chosen):
                old, truth = original.reference(row, index[row['id']], metadata_sha, commits)
                saved = capture(row)
                if (saved['generated_token_ids'], saved['stop_reason']) != (old['generated_token_ids'], old['stop_reason']):
                    raise ValueError('Native generation differs from the saved request')
                prediction = replay_request(state, predictor, row, saved['trace'], saved['supplement'], guard=guard)
                totals = native.count_scores(prediction['events'], truth)
                events, hits, exact, fallback = map(sum, zip(*totals[0][1:]))
                if events != plan['candidates'][i]['events'] or not events or state.memory_bytes()['fine_records']:
                    raise ValueError('Missing paired events or unexpected fine history')
                records.append(dict(**plan['candidates'][i], position=index[row['id']]+1, category=row['category'],
                                    topic=row['topic'], recall_at_6=hits/(6*events), expert_hits=hits,
                                    exact_match=exact/events, exact_sets=exact, fallback=fallback))
                atomic_json(ROOT/'status.json', dict(phase='spot_check', requests_completed=len(records), total=3,
                                                    updated=now()))
    guard()
    atomic_json(ROOT/'worker_complete.json', dict(passed=True, plan=plan, results=records))


def run():
    import fcntl
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits
    from .qwen36_exit_control import exit_race_control

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        try:
            budget(8 << 20)
            plan = shortlist()
            config = ROOT/'config.json'
            if config.exists() and read_json(config) != plan:
                raise ValueError('The frozen shortlist changed')
            atomic_json(config, plan)
            atomic_json(ROOT/'status.json', dict(phase='waiting_for_gpu_admission', updated=now()))
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget), exit_race_control():
                attempt = runtime.run_gpu(lambda lease: [
                    'env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'python3', '-B', '-m', 'moe_am.coarse384_low_examples', 'worker', '--lease', lease], label=LABEL)
            proof = ROOT/'worker_complete.json'
            result = read_json(proof)
            if result['passed'] is not True or result['plan'] != plan or len(result['results']) != 3:
                raise ValueError('The spot-check worker did not complete')
            atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), worker_sha256=sha_file(proof)))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except BusinessBusy as exc:
            atomic_json(ROOT/'status.json', dict(phase='platform_preempted', error=repr(exc), updated=now()))
            raise
        except Exception as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease')
    options = parser.parse_args()
    if options.action == 'worker':
        measure(options.lease)
    else:
        run()
