"""Measure the first real decode step of frozen WildChat request 536."""
import argparse
from functools import partial
from unittest.mock import patch

from . import coarse384_low_examples as spot
from .common import atomic_json, check_lease, now, read_json, sha_file
from .paper_wildchat_supervisor import budget as project_budget

ROOT = spot.ROOT.with_name('deepseek_wildchat_coarse384_first_decode536_v1')
EXECUTION = spot.EXECUTION.with_name(ROOT.name)
POSITION = 536
REQUEST_ID = 'wildchat:sample-0003'


def budget(extra=0):
    return project_budget(extra, root=ROOT, execution=EXECUTION)


def worker(lease):
    from types import SimpleNamespace
    import torch
    from . import paper1600_capture_live
    from .coarse1000_layer1_eval import Predictor26, replay_request
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks

    torch.set_num_threads(1)
    guard = partial(check_lease, lease)
    guard()
    job, rows, metadata, commits, source = spot.original.source()
    row = rows[POSITION-1]
    old, truth = spot.original.reference(row, POSITION-1, metadata, commits)
    if row['id'] != REQUEST_ID or len(truth) != 64*26:
        raise ValueError('Frozen request identity differs')
    with load_banks(guard=guard, budget=budget) as (banks, *_):
        arrays, coords, audit = banks['candidate']
        if audit['selection_sha256'] != source['coarse_selection_sha256']:
            raise ValueError('The coarse bank changed')
        ranked = read_json(spot.capacity.previous.SELECTION)['representatives']
        bank = spot.capacity.prefix(arrays, coords, ranked, spot.STATIC.coarse)
        state = spot.capacity.make_state(bank, spot.STATIC)
        spot.native.set_weight(SimpleNamespace(state=state), spot.PERCENT)
        predictor = Predictor26(state, *context(job['model_path']))
        atomic_json(ROOT/'status.json', dict(phase='first_decode', updated=now()))
        short = partial(paper1600_capture_live.capture, maximum=2)
        with patch.object(spot.native, 'ROOT', ROOT), patch.object(paper1600_capture_live, 'capture', short):
            with spot.native.native_capture(torch, job, [row], lease, guard) as (capture, _):
                saved = capture(row)
                if saved['decode_steps'] != 1 or saved['generated_token_ids'] != old['generated_token_ids'][:2]:
                    raise ValueError('Native token prefix differs from the original full decode')
                replayed = replay_request(state, predictor, row, saved['trace'], saved['supplement'], guard=guard)
                counts = spot.native.count_scores(replayed['events'], truth[:26])[1]
                if state.memory_bytes()['fine_capacity'] or [x[0] for x in counts] != [1]*26:
                    raise ValueError('Unexpected fine history or decode coverage')
    guard()
    atomic_json(ROOT/'first_decode.json', dict(passed=True, request_id=REQUEST_ID, position=POSITION,
                weights=[0.4, 0.6], coarse_rows=384, fine_rows=0, decode_steps=1,
                code_sha256=sha_file(__file__),
                by_layer=[dict(layer=i, hits=x[1], exact=x[2], fallback=x[3])
                          for i,x in enumerate(counts,1)]))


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
            budget(4 << 20)
            atomic_json(ROOT/'status.json', dict(phase='waiting_for_gpu_admission', updated=now()))
            with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget), exit_race_control():
                attempt = runtime.run_gpu(lambda lease: [
                    'env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                    'python3', '-B', '-m', 'moe_am.coarse384_first_decode536', 'worker', '--lease', lease],
                    label='wildchat-coarse384-first-decode536')
            path = ROOT/'first_decode.json'
            result = read_json(path)
            if result['passed'] is not True or result['code_sha256'] != sha_file(__file__):
                raise ValueError('First-step worker result changed')
            atomic_json(ROOT/'complete.json', dict(attempt=str(attempt), result_sha256=sha_file(path)))
            atomic_json(ROOT/'status.json', dict(phase='complete', updated=now()))
        except Exception as exc:
            atomic_json(ROOT/'status.json', dict(phase='interrupted', error=repr(exc), updated=now()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'worker'))
    parser.add_argument('--lease')
    options = parser.parse_args()
    worker(options.lease) if options.action == 'worker' else run()
