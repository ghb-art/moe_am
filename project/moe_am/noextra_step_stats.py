"""Validate paired previous/final request trials and assess incremental speed.

The statistical decision concerns execution time only. Memory and prediction
correctness remain independent admission gates owned by the controller.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import statistics

from .common import read_json, sha_file

METHODS = ('previous', 'final')
ROUNDS = 4
REQUESTS = 5


def _quantile(values, probability):
    values = sorted(values)
    point = (len(values) - 1) * probability
    low, high = math.floor(point), math.ceil(point)
    return values[low] + (values[high] - values[low]) * (point - low)


def _read_regular(folder, name, expected):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError('Unsafe receipt filename')
    path = folder / name
    if path.is_symlink() or not path.is_file() or sha_file(path) != expected:
        raise ValueError('Receipt or trial SHA differs: ' + name)
    return read_json(path)


def step_rows(run_dir, request_ids):
    """Read exactly five complete, same-session, request-level trial groups."""
    folder = Path(run_dir)
    ids = list(request_ids)
    if (len(ids) != REQUESTS or len(set(ids)) != REQUESTS or
        any(not isinstance(rid, str) or not rid for rid in ids)):
        raise ValueError('Exactly five distinct nonempty request IDs are required')
    receipt_path = folder / 'complete.json'
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError('Step completion receipt is missing')
    receipt = read_json(receipt_path)
    enabled = receipt.get('enabled')
    previous_enabled = receipt.get('previous_enabled')
    previous_version = receipt.get('previous_version')
    version = receipt.get('version')
    if (receipt.get('passed') is not True or receipt.get('mode') != 'step'
        or receipt.get('requests') != REQUESTS or receipt.get('rounds') != ROUNDS
        or receipt.get('trials') != REQUESTS * ROUNDS * len(METHODS)
        or receipt.get('request_ids') != ids or tuple(receipt.get('methods', ())) != METHODS
        or receipt.get('full_token_ids_equal') is not True
        or receipt.get('incomplete_sessions_excluded') is not True):
        raise ValueError('Complete five-request/four-round step receipt required')
    if not isinstance(receipt.get('identity'), str) or not receipt['identity']:
        raise ValueError('Step execution identity is missing')
    if (version not in ('B', 'C', 'D') or previous_version not in ('A', 'B', 'C')
        or previous_version == version or not isinstance(enabled, list)
        or not isinstance(previous_enabled, list)
        or len(set(enabled)) != len(enabled) or len(set(previous_enabled)) != len(previous_enabled)
        or any(x not in ('B', 'C', 'D') for x in enabled + previous_enabled)
        or enabled != previous_enabled + [version]
        or ('A', 'B', 'C', 'D').index(previous_version) >= ('A', 'B', 'C', 'D').index(version)):
        raise ValueError('Previous and candidate feature identities are invalid')
    if previous_version == 'A' and previous_enabled:
        raise ValueError('Baseline A cannot have candidate features')
    if previous_version != 'A' and previous_version not in previous_enabled:
        raise ValueError('Previous version is absent from its enabled features')
    if version not in enabled or version in previous_enabled:
        raise ValueError('Candidate must add its own feature to its predecessor')
    latency = folder / 'request_latency.csv'
    if latency.is_symlink() or not latency.is_file() or sha_file(latency) != receipt.get('latency_sha256'):
        raise ValueError('Step timing CSV SHA differs')

    groups = receipt.get('group_receipts_sha256')
    all_trials = receipt.get('trials_sha256')
    if not isinstance(groups, dict) or len(groups) != REQUESTS:
        raise ValueError('Request-group inventory is incomplete')
    if not isinstance(all_trials, dict) or len(all_trials) != REQUESTS * ROUNDS * len(METHODS):
        raise ValueError('Trial inventory is incomplete')

    rows, seen_files, seen_ids = [], set(), set()
    for group_name, expected in sorted(groups.items()):
        group = _read_regular(folder / 'groups', group_name, expected)
        rid, session = group.get('request_id'), group.get('session')
        if (group.get('passed') is not True or group.get('identity') != receipt.get('identity')
            or rid not in ids or rid in seen_ids or not isinstance(session, str) or not session):
            raise ValueError('Request-group identity or session differs')
        seen_ids.add(rid)
        trials = group.get('trials_sha256')
        if not isinstance(trials, dict) or len(trials) != len(METHODS) * ROUNDS:
            raise ValueError('Request group must contain eight trials')
        for filename, wanted in trials.items():
            if filename in seen_files or all_trials.get(filename) != wanted:
                raise ValueError('Repeated trial or inconsistent inventory')
            seen_files.add(filename)
            row = _read_regular(folder / 'trials', filename, wanted)
            if (row.get('passed') is not True or row.get('identity') != receipt.get('identity')
                or row.get('request_id') != rid or row.get('session') != session):
                raise ValueError('Trial identity, request or paired session differs')
            rows.append(row)
    if seen_ids != set(ids) or seen_files != set(all_trials):
        raise ValueError('Request groups and trial inventory differ')
    expected_coords = {(rid, method, rnd) for rid in ids for method in METHODS for rnd in range(ROUNDS)}
    coordinates = [(r.get('request_id'), r.get('method'), r.get('round')) for r in rows]
    if (len(coordinates) != len(expected_coords) or set(coordinates) != expected_coords
        or any(type(r.get('round')) is not int for r in rows)):
        raise ValueError('Step trial coordinates are missing or repeated')
    for rid in ids:
        samples = [r for r in rows if r['request_id'] == rid]
        sequences = []
        for row in samples:
            token_ids = row.get('generated_token_ids')
            if (not isinstance(token_ids, list) or len(token_ids) < 2
                or any(type(t) is not int or t < 0 for t in token_ids)
                or type(row.get('real_decode_forwards')) is not int
                or row['real_decode_forwards'] != len(token_ids) - 1):
                raise ValueError('Invalid generated token IDs or decode count')
            sequences.append(tuple(token_ids))
            duration = row.get('request_wall_ms')
            if (not isinstance(duration, (int, float)) or isinstance(duration, bool)
                or not math.isfinite(duration) or duration < 0):
                raise ValueError('Invalid or missing request wall time')
        stops = {r.get('stop_reason') for r in samples}
        if len(set(sequences)) != 1 or len(stops) != 1 or not next(iter(stops)):
            raise ValueError('Generated token IDs or stop reason differ between methods')
    return receipt, rows


def paired_step(run_dir, request_ids, *, seed=17, repetitions=2000):
    """Calculate final minus previous with request-level paired bootstrap."""
    if seed != 17 or repetitions != 2000:
        raise ValueError('Seed and bootstrap repetitions must remain fixed')
    receipt, rows = step_rows(run_dir, request_ids)
    by_coord = {(r['request_id'], r['method'], r['round']): r for r in rows}
    deltas = []
    for rid in request_ids:
        paired = []
        for rnd in range(ROUNDS):
            first = by_coord[(rid, 'previous', rnd)]
            second = by_coord[(rid, 'final', rnd)]
            if first['session'] != second['session']:
                raise ValueError('Unpaired worker sessions')
            paired.append(float(second['request_wall_ms']) - float(first['request_wall_ms']))
        deltas.append(statistics.mean(paired))
    rng = random.Random(seed)
    draws = [statistics.mean(deltas[rng.randrange(REQUESTS)] for _ in range(REQUESTS))
             for _ in range(repetitions)]
    mean = statistics.mean(deltas)
    low, high = _quantile(draws, .025), _quantile(draws, .975)
    return {'passed': mean < 0 and high < 0, 'timing_passed': mean < 0 and high < 0,
            'mean_delta_ms': mean, 'ci_low_ms': low, 'ci_high_ms': high,
            'per_request_delta_ms': dict(zip(request_ids, deltas)),
            'version': receipt['version'], 'enabled': receipt['enabled'],
            'previous_version': receipt['previous_version'],
            'previous_enabled': receipt['previous_enabled'],
            'requests': REQUESTS, 'rounds_per_request': ROUNDS, 'seed': seed,
            'bootstrap_repetitions': repetitions,
            'confidence_scope': 'conditional on the five fixed requests and paired experiment conditions',
            'memory_check': 'separate mandatory acceptance gate',
            'run_receipt_sha256': sha_file(Path(run_dir) / 'complete.json')}
