"""Record lookup source and score for request 536 with an initially empty LRU64."""
import argparse
from functools import partial
from unittest.mock import patch
from uuid import uuid4

from . import coarse384_low_examples as spot
from .coarse384_first_decode536 import POSITION, REQUEST_ID
from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

ROOT = spot.ROOT.with_name('deepseek_wildchat_coarse384_trace536_v1')
EXECUTION = spot.EXECUTION.with_name(ROOT.name)
LABEL = 'wildchat-coarse384-trace536'
ARM = spot.capacity.Arm(384, 64)


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def worker(lease, nonce, identity):
    from types import SimpleNamespace
    import torch
    from .coarse1000_layer1_eval import Predictor26, replay_request
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    torch.set_num_threads(1)
    guard = partial(check_lease, lease)
    guard()
    if sha_file(__file__) != identity:
        raise ValueError('Worker source changed after admission')
    job, rows, metadata, commits, source = spot.original.source()
    row = rows[POSITION-1]
    old, truth = spot.original.reference(row, POSITION-1, metadata, commits)
    if row['id'] != REQUEST_ID or len(truth) != 64*26:
        raise ValueError('Frozen request identity differs')
    with load_banks(guard=guard, budget=budget) as (banks, *_):
        arrays, coords, audit = banks['candidate']
        if audit['selection_sha256'] != source['coarse_selection_sha256']:
            raise ValueError('The bank identity differs')
        ranked = read_json(spot.capacity.previous.SELECTION)['representatives']
        bank = spot.capacity.prefix(arrays, coords, ranked, ARM.coarse)
        state = spot.capacity.make_state(bank, ARM)
        spot.native.set_weight(SimpleNamespace(state=state), spot.PERCENT)
        predictor = Predictor26(state, *context(job['model_path']))
        if state.memory_bytes()['fine_records']:
            raise ValueError('Expected an initially empty fine bank')
        atomic_json(ROOT/'status.json', dict(phase='capturing_one_request', updated=now()))
        with patch.object(spot.native, 'ROOT', ROOT):
            with spot.native.native_capture(torch, job, [row], lease, guard) as (capture, _):
                saved = capture(row)
                if (saved['generated_token_ids'], saved['stop_reason']) != (old['generated_token_ids'], old['stop_reason']):
                    raise ValueError('The original native generation differs')
                evaluated = replay_request(state, predictor, row, saved['trace'], saved['supplement'], guard=guard)
                counts = spot.native.count_scores(evaluated['events'], truth)
        events = [dict(step=e['decode_step'], layer=e['target_layer'], source=e['candidate_source'],
                       candidate_step=e['candidate']['decode_step'] if e['candidate'] else None,
                       joint_cosine=e['score'], hits=round(6*e['recall_at_6']), exact=e['exact_match'])
                  for e in evaluated['events'] if e['target_layer'] >= 2]
        budget(1<<20)
        atomic_json(ROOT/'trace.json', dict(passed=True, request_id=REQUEST_ID, position=POSITION,
                    weights=[0.4, 0.6], coarse=ARM.coarse, fine=ARM.fine, initial_fine_records=0,
                    counts=counts, events=events, implementation_sha256=identity))
    guard()
    atomic_json(EXECUTION/f'drained_{nonce}.json',
                dict(nonce=nonce, identity=identity, stage=LABEL, resources_closed=True, at=now()))


def run():
    import fcntl
    from coarse1000_sampled_v1 import runtime
    from . import gamma_async_guard
    from .paper1600_run_control import require_controller_limits
    from .rolling_exit import installed

    require_controller_limits()
    ROOT.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            return
        try:
            budget(4<<20)
            nonce, identity = uuid4().hex, sha_file(__file__)
            atomic_json(ROOT/'status.json', dict(phase='waiting_for_gpu_admission', updated=now()))
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget), installed(
                    gamma_async_guard, EXECUTION/f'exit_{nonce}.json',
                    lambda: check_lease(EXECUTION/'guard/latest_lease.json') or True,
                    hint_path=EXECUTION/f'drained_{nonce}.json', nonce=nonce, identity=identity, stage=LABEL):
                attempt = runtime.run_gpu(lambda lease: [
                    'env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1', 'python3', '-B',
                    '-m','moe_am.coarse384_trace536','worker','--lease',lease,'--nonce',nonce,'--identity',identity],
                    label=LABEL)
            path = ROOT/'trace.json'
            data = read_json(path)
            if not data['passed'] or data['implementation_sha256'] != identity or len(data['events']) != 64*25:
                raise ValueError('Incomplete first-request trace')
            atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), trace_sha256=sha_file(path)))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except Exception as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease')
    parser.add_argument('--nonce')
    parser.add_argument('--identity')
    options = parser.parse_args()
    if options.action == 'worker':
        worker(options.lease, options.nonce, options.identity)
    else:
        run()
