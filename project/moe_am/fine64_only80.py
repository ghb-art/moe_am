"""Replay the original 80 WildChat requests with only LRU64 at 40:60."""
import argparse
import os
import time
from unittest.mock import patch

from . import coarse384_only80 as coarse
from . import history_bank_capacity as capacity
from . import history_bank_capacity_report as report
from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

ROOT = coarse.ROOT.with_name('deepseek_wildchat_fine64_only80_v1')
EXECUTION = coarse.EXECUTION.with_name(ROOT.name)
ARM = capacity.Arm(0, 64)


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def worker(lease):
    import numpy as np
    import torch
    from .bank_grid_weight_replay import weighted_states
    from .coarse1000_layer1_eval_worker import embedding_table
    from .coarse1000_layer1_worker import MODEL
    from .coarse_replay import context
    from .paper1600_sealed_bank import sealed_identities

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized() or not lease:
        raise RuntimeError('Expected the guarded CPU worker')
    torch.set_num_threads(1)
    next_check = 0.

    def guard():
        nonlocal next_check
        current = time.monotonic()
        if current >= next_check:
            check_lease(lease)
            next_check = current + .25

    guard()
    rows, reference = coarse.development_inputs()
    binding = dict(reference=reference, arm=ARM.name, initial_fine_records=0, warm_across_requests=True,
                   code_sha256=sha_file(__file__))
    identity = sealed_identities(guard=guard)
    arrays = dict(keys_a=np.empty((26,0,64), np.float32), keys_m=np.empty((26,0,64), np.float32),
                  values_a=np.empty((0,27,2048), np.uint16), values_m=np.empty((0,27,2048), np.uint16),
                  flags=np.empty((26,0), np.uint8))
    output = ROOT/ARM.name
    output.mkdir(exist_ok=True)
    if not report.done(output, False):
        with embedding_table(str(MODEL.resolve()), identity['model_receipt_sha256'], guard=guard) as (embedding, _):
            atomic_json(ROOT/'status.json', dict(phase='replaying_80_requests', updated=now()))
            with weighted_states(coarse.PERCENT):
                capacity.evaluate(ARM, (arrays, ()), rows, context(str(MODEL)), embedding,
                                  'development', guard, {}, output)
    with np.load(output/'counts.npz', allow_pickle=False) as stream:
        counts = stream['counts']
    with np.load(coarse.GRID/'development'/coarse.REFERENCE.name/'counts.npz', allow_pickle=False) as stream:
        combined = stream['counts']
    report.validate_counts(counts, rows)
    report.validate_counts(combined, rows)
    memory = read_json(output/'quality.json')['memory']
    if np.any(counts[..., 4]) or memory['borrowed_coarse_payload_bytes'] or torch.cuda.is_initialized():
        raise ValueError('Fine-only replay used coarse history or CUDA')
    groups = report.groups_for(rows)
    guard()
    budget(2<<20)
    report.table(ROOT/'quality.csv', (row for arm, values in ((ARM, counts), (coarse.REFERENCE, combined))
                                     for row in report.quality_rows(arm, values, groups)))
    report.table(ROOT/'paired.csv', report.contrast(ARM, coarse.REFERENCE,
                 {ARM: counts, coarse.REFERENCE: combined}, groups, bootstrap=True))
    names = ('quality.csv', 'paired.csv', f'{ARM.name}/counts.npz', f'{ARM.name}/quality.json')
    atomic_json(ROOT/'worker_complete.json', dict(passed=True, requests=len(rows), binding=binding,
                cuda_initialized=False, files={name:sha_file(ROOT/name) for name in names}))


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
        try:
            budget(2<<20)
            atomic_json(ROOT/'status.json', dict(phase='waiting_for_cpu_admission', updated=now()))
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
                attempt = runtime.run_cpu(lambda lease: [
                    'env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',
                    'python3','-B','-m','moe_am.fine64_only80','worker','--lease',lease], label='wildchat-fine64-only80')
            path = ROOT/'worker_complete.json'
            proof = read_json(path)
            if (not proof['passed'] or proof['requests'] != 80 or proof['binding']['code_sha256'] != sha_file(__file__)
                    or any(sha_file(ROOT/name) != value for name,value in proof['files'].items())):
                raise ValueError('Fine-only result failed readback')
            atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), worker_sha256=sha_file(path)))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except Exception as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease')
    options = parser.parse_args()
    if options.action == 'worker':
        worker(options.lease)
    else:
        run()
