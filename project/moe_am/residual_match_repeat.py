"""Count candidate and selected-row repetition in the sealed 6544 replay."""

import argparse
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path
import shutil
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_group_sweep as prior
from .cache_followup_live import fingerprint, write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, check_lease, digest, read_json, sha_file


ROOT = prior.ROOT.with_name('deepseek_6544_match_repeat_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_match_repeat'
UNIT = 'moe-residual-match-repeat-20261127-v1'
budget = _derive(prior.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    source = prior.ROOT/'replay'
    proof = prior.replay_proof()
    replay = read_json(prior.ROOT/'replay_config.json')
    if proof['requests'] != 80:
        raise ValueError('Incomplete frozen 6544 development replay')
    return dict(replay, prior_proofs_sha256=sha_file(source/'proofs.json'),
                source_sha256=sha_file(Path(__file__)), method='6544')


def identity(row):
    candidate = row[2]
    if candidate is None:
        return None
    return candidate['request_id'], candidate['decode_step']


def count_pairs(pairs):
    total = valid = exact = same_request = 0
    for left, right in pairs:
        total += 1
        if left is not None and right is not None:
            valid += 1
            exact += left == right
            same_request += left[0] == right[0]
    return Counter(total=total, valid=valid, same_row=exact, same_request=same_request)


def check_pool(state, req, step, anchors, matches):
    import numpy as np
    from .fine_sim_lru_state import _flags_valid

    cutoff = state.sequence
    coarse = state._legal('coarse', req.id, req.group, step, cutoff)
    fine = state._legal('fine', req.id, req.group, step, cutoff)
    masks = []
    for target, row in zip(anchors, matches, strict=True):
        c = coarse & state._coarse_valid[target-1]
        f = fine & _flags_valid(state.fine['flags'][target-1])
        if int(c.sum()+f.sum()) != row[-1]:
            raise ValueError('Observed candidate count differs from the exact matcher')
        masks.append(np.concatenate((c, f)))
    return all(np.array_equal(a, masks[0]) for a in masks[1:]), int(coarse.sum()), int(fine.sum())


def replay(lease):
    import torch
    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_group_sweep_core import PLANS, Request, load_predictors
    from .residual_increment_replay import request_input

    def guard():
        check_lease(lease)

    cfg = read_json(ROOT/'config.json')
    if cfg != configuration() or torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('The model, input manifest or CPU environment changed')
    torch.set_num_threads(1)
    rows = cohorts()['development']
    if [r['id'] for r in rows] != cfg['development_ids']:
        raise ValueError('Frozen development order changed')
    reference = {row['id']: row for row in read_json(prior.ROOT/'replay/proofs.json') if row['method'] == '6544'}
    model, plan = Path(MODEL_PATH), PLANS['6544']
    anchors = plan.anchors
    within = Counter()
    across = {l: Counter() for l in anchors}
    adj = {(a, b): Counter() for a, b in pairwise(anchors)}
    draft = []
    with torch.inference_mode(), embedding_table(model, cfg['model_receipt_sha256'], guard=guard) as (embedding, _):
        with load_predictors(cfg['predictor'], model, guard, budget, rows, ('6544',)) as selected:
            predictor = selected['6544']
            for i, row in enumerate(rows):
                guard()
                trace, supplement = request_input('development', row, embedding, guard)
                audit_trace(row, trace, supplement)
                branches = branch_fields(trace, supplement)
                request = Request(predictor, row, lambda *_: None, audit=True)
                last, counters = None, Counter()
                for t, fields in enumerate(branches):
                    for source, targets in plan.inputs.items():
                        request.consume(t, targets[0], trace['router_residual'][t, source-1])
                    matches = request.matches[-len(anchors):]
                    if [(a[0], a[1]) for a in matches] != [(t, target) for target in anchors]:
                        raise ValueError('Incomplete group matches')
                    if t:
                        identities = tuple(map(identity, matches))
                        same_pool, c, f = check_pool(predictor.state, request.request, t, anchors, matches)
                        counts = count_pairs(combinations(identities, 2))
                        counters.update(tokens=1, distinct=len({x for x in identities if x is not None}),
                            any_same=int(counts['same_row'] > 0),
                            all_same=int(all(x is not None and x == identities[0] for x in identities)),
                            same_pool=int(same_pool), coarse_candidates=c, fine_candidates=f,
                            coarse_winners=sum(m[3] == 'coarse' for m in matches),
                            fine_winners=sum(m[3] == 'fine' for m in matches),
                            fallback=sum(m[2] is None for m in matches), **counts)
                        for key, pair in zip(adj, pairwise(identities), strict=True):
                            adj[key].update(count_pairs((pair,)))
                        if t > 1:
                            for l, a, b in zip(anchors, last, identities, strict=True):
                                across[l].update(count_pairs(((a, b),)))
                        last = identities
                    request.consume(t, None, fields)
                request.close()
                expected = reference[row['id']]
                if (fingerprint(request.matches) != expected['match_sha256']
                        or fingerprint(request.forecasts) != expected['forecast_sha256']
                        or len(branches) != expected['steps']):
                    raise ValueError('Replay did not reproduce the sealed group references')
                within.update(counters)
                draft.append(dict(id=row['id'], **counters))
                if (i+1) % 10 == 0:
                    atomic_json(ROOT/'progress.json', dict(completed=i+1, total=len(rows)))
                    print(f'{i+1}/{len(rows)} verified', flush=True)
    if torch.cuda.is_initialized():
        raise ValueError('Replay initialized CUDA')
    guard()
    write_csv(ROOT/'by_request.csv', draft)
    result = dict(passed=True, binding=digest(cfg), requests=len(rows), within=within,
        adjacent_groups=sum(adj.values(), Counter()), adjacent_tokens=sum(across.values(), Counter()),
        by_group_pair=[dict(first=a, second=b, **stats) for (a, b), stats in adj.items()],
        by_anchor=[dict(anchor=l, **stats) for l, stats in across.items()],
        files={'by_request.csv': sha_file(ROOT/'by_request.csv')})
    atomic_json(ROOT/'result.json', result)


def control():
    from coarse1000_sampled_v1 import runtime
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    ROOT.mkdir(exist_ok=True)
    EXECUTION.mkdir(exist_ok=True)
    cfg = configuration()
    budget(2 << 20)
    atomic_json(ROOT/'config.json', cfg)
    shutil.copyfile(__file__, EXECUTION/Path(__file__).name)
    with patch.multiple(runtime, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget):
        attempt = runtime.run_cpu(lambda lease: [
            'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1', 'python3', '-B', '-m', ENTRY, 'worker', '--lease', str(lease),
        ], label='residual-match-repeat')
    result = read_json(ROOT/'result.json')
    if result['passed'] is not True or result['binding'] != digest(cfg) or not usable(attempt, False):
        raise ValueError('CPU replay did not exit cleanly')
    checked_outputs(ROOT, result['files'])
    atomic_json(ROOT/'complete.json', dict(passed=True, attempt=str(attempt), sha256=sha_file(ROOT/'result.json')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'worker'))
    cli.add_argument('--lease')
    args = cli.parse_args()
    if args.action == 'run':
        control()
    else:
        replay(args.lease)
