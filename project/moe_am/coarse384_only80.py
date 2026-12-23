"""Replay the sealed 80 WildChat requests with the selected static bank alone."""
import argparse
from collections import Counter
import os
from pathlib import Path
import time
from unittest.mock import patch

from . import history_bank_capacity as capacity
from . import history_bank_capacity_report as report
from .common import BusinessBusy, atomic_json, check_lease, digest, now, read_json, sha_file
from .history_bank_grid40 import ROOT as GRID
from .paper_wildchat_supervisor import budget as project_budget

ROOT = GRID.with_name('deepseek_wildchat_coarse384_only80_v1')
EXECUTION = capacity.EXECUTION.with_name(ROOT.name)
STATIC = capacity.Arm(384, 0)
REFERENCE = capacity.Arm(384, 64)
PERCENT = 40
LABEL = 'wildchat-coarse384-only80'


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def development_inputs():
    from coarse1000_lru256_v1.runner import request_rows
    from .grid40_weight_choice import read_weight

    dev = GRID/'development'
    choice = read_json(GRID/'choice.json')
    lock = GRID/'weight_choice.json'
    grid_seal = read_json(GRID/'complete.json')
    plan = read_json(dev/'plan.json')
    source = read_json(capacity.ROOT/'config.json')['cohorts']['development']
    rows = request_rows()
    actual = [{key: row[key] for key in capacity.AUDIT_FIELDS} for row in rows]
    files = read_json(dev/'complete.json')
    reference_files = files['arms'][REFERENCE.name]
    if (sha_file(GRID/'choice.json') != grid_seal['choice_sha256'] or
            read_weight(GRID)['attention_percent'] != PERCENT or
            sha_file(lock) != choice['weight_lock_sha256'] or
            (choice['coarse'], choice['fine'], choice['attention_percent']) != (STATIC.coarse, REFERENCE.fine, PERCENT) or
            sha_file(dev/'arms.csv') != choice['arms_sha256']['development'] or
            sha_file(dev/'plan.json') != files['outputs']['plan.json'] or
            plan['attention_percent'] != PERCENT or digest(source) != plan['cohort_sha256'] or actual != source or
            sorted(Counter(row['category'] for row in rows).values()) != [10]*8 or
            any(sha_file(dev/REFERENCE.name/name) != reference_files[name] for name in ('quality.json', 'counts.npz'))):
        raise ValueError('Frozen 80-request development cohort or reference changed')
    return rows, dict(weights=[0.4, 0.6], arm=STATIC.name, reference=REFERENCE.name,
                      cohort_sha256=digest(actual), selection_sha256=sha_file(capacity.previous.SELECTION),
                      reference_counts_sha256=reference_files['counts.npz'],
                      code_sha256=sha_file(__file__))


def worker(lease):
    import numpy as np
    import torch
    from .bank_grid_weight_replay import weighted_states
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError('Expected a CPU-only guarded worker')
    torch.set_num_threads(1)
    rows, binding = development_inputs()
    if binding != read_json(ROOT/'config.json'):
        raise ValueError('Worker inputs changed')
    next_check = 0.

    def guard():
        nonlocal next_check
        current = time.monotonic()
        if current >= next_check:
            check_lease(lease)
            next_check = current + .25

    guard()
    output = ROOT/STATIC.name
    output.mkdir(exist_ok=True)
    if not report.done(output, False):
        atomic_json(ROOT/'status.json', dict(phase='loading_saved_traces', updated=now()))
        ranked = read_json(capacity.previous.SELECTION)['representatives']
        with load_banks(guard=guard, budget=budget) as (banks, _, _, _, embedding):
            arrays, coordinates, audit = banks['candidate']
            bank = capacity.prefix(arrays, coordinates, ranked, STATIC.coarse)
            excluded = {row['document_group'] for row in rows}
            if audit['selection_sha256'] != binding['selection_sha256'] or any(
                    row['document_group'] in excluded for row in bank[1]):
                raise ValueError('Selected history does not match the sealed bank or overlaps evaluation')
            atomic_json(ROOT/'status.json', dict(phase='replaying_80_requests', updated=now()))
            with weighted_states(PERCENT):
                capacity.evaluate(STATIC, bank, rows, context(str(MODEL)), embedding,
                                  'development', guard, {}, output)
    with np.load(output/'counts.npz', allow_pickle=False) as stream:
        counts = stream['counts']
    with np.load(GRID/'development'/REFERENCE.name/'counts.npz', allow_pickle=False) as stream:
        reference = stream['counts']
    report.validate_counts(counts, rows)
    report.validate_counts(reference, rows)
    memory = read_json(output/'quality.json')['memory']
    if (np.any(counts[..., -2:]) or memory['fine_capacity'] or memory['fine_records']
            or torch.cuda.is_initialized()):
        raise RuntimeError('Static-only replay used a fine record or a CUDA device')
    groups = report.groups_for(rows)
    guard()
    budget(2 << 20)
    report.table(ROOT/'quality.csv', (row for arm, values in ((STATIC, counts), (REFERENCE, reference))
                                     for row in report.quality_rows(arm, values, groups)))
    report.table(ROOT/'paired.csv', report.contrast(REFERENCE, STATIC,
                 {REFERENCE: reference, STATIC: counts}, groups, bootstrap=True))
    files = ('quality.csv', 'paired.csv', f'{STATIC.name}/counts.npz', f'{STATIC.name}/quality.json')
    atomic_json(ROOT/'worker_complete.json', dict(passed=True, binding=binding,
                requests=len(rows), cuda_initialized=False, files={name:sha_file(ROOT/name) for name in files}))


def run():
    import fcntl
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        _, binding = development_inputs()
        cfg = ROOT/'config.json'
        if cfg.exists() and read_json(cfg) != binding:
            raise ValueError('Previously frozen test configuration differs')
        budget(2 << 20)
        atomic_json(cfg, binding)

        def command(lease):
            return ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'OPENBLAS_NUM_THREADS=1', 'python3', '-B', '-m', 'moe_am.coarse384_only80',
                    'worker', '--lease', lease]

        attempts = EXECUTION/'guard/attempts'
        try:
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
                while True:
                    atomic_json(ROOT/'status.json', dict(phase='waiting_for_cpu_admission', updated=now()))
                    before = set(attempts.glob(LABEL+'_*'))
                    try:
                        attempt = runtime.run_cpu(command, label=LABEL)
                    except BusinessBusy:
                        new = set(attempts.glob(LABEL+'_*')) - before
                        if len(new) != 1:
                            raise
                        stopped = new.pop()
                        terminal = read_json(stopped/'terminal.json')
                        if (terminal['Pid'] or terminal['Running'] or terminal['OOMKilled']
                                or not read_json(stopped/'release.json')['released']
                                or not read_json(stopped/'complete.json')['business_revoked']):
                            raise
                        continue
                    break
            stamp = ROOT/'worker_complete.json'
            result = read_json(stamp)
            if (result['binding'] != binding or result['passed'] is not True or
                    any(sha_file(ROOT/name) != value for name,value in result['files'].items())):
                raise ValueError('Result failed readback')
            atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), worker_sha256=sha_file(stamp)))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except BaseException as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.lease)
    else:
        run()
