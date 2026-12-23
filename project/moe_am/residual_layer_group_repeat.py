"""Replay independent layer matches and two-, three-, and four-layer groups."""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import residual_match_repeat as previous
from .cache_followup_live import fingerprint, write_csv
from .common import atomic_json, check_lease, digest, read_json, sha_file
from .residual_anchor_report import paired
from .residual_group_sweep_core import PLANS, Plan


ROOT = previous.ROOT.with_name('deepseek_6544_layer_group_repeat_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_layer_group_repeat'
UNIT = 'moe-residual-layer-group-repeat-20261127-v1'
METHODS = ('single6', 'group2', 'group3', '6544')
NAMES = dict(single6='逐层独立', group2='每组2层', group3='每组3层', **{'6544': '每组4层'})
PLANS_TO_TEST = {'single6': PLANS['single6'], 'group2': Plan((6, 6)),
                 'group3': Plan((6, 6, 6)), '6544': PLANS['6544']}
EXISTING = {'single6': 'single6', 'group2': '77', '6544': '6544'}
LAYERS = tuple(range(2, 27))
budget = _derive(previous.prior.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def configuration():
    parent = previous.configuration()
    return dict(parent, plans={name: list(plan.caps) for name, plan in PLANS_TO_TEST.items()},
                source_sha256=sha_file(Path(__file__)), original_match_repeat_sha256=parent['source_sha256'],
                method='compare_independent_and_group_lengths')


def recall(counts):
    return 100 * counts['hits'] / (6 * counts['events'])


def exact(counts):
    return 100 * counts['exact'] / counts['events']


def result_counts(predicted, native, counts):
    hit = len(set(predicted).intersection(native))
    counts.update(events=1, hits=hit, exact=int(hit == 6), fallback=int(not predicted))


def forced_reuse(reference, plan):
    """Check if a full group's independently chosen rows already agree."""
    width = len(plan.caps)
    counts = Counter(blocks=0, same_block=0, members=0, same_as_first=0)
    for head in plan.anchors:
        ids = [reference[l] for l in plan.targets(head)]
        if len(ids) != width:
            continue
        counts.update(blocks=1, same_block=int(all(x == ids[0] and x is not None for x in ids)),
                      members=width-1, same_as_first=sum(x == ids[0] and x is not None for x in ids[1:]))
    return counts


def replay(lease):
    import torch
    from .coarse1000_layer1_eval_worker import embedding_table
    from .history_bank_capacity import cohorts
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_group_sweep_core import Request, load_predictors
    from .residual_increment_replay import request_input

    def guard():
        check_lease(lease)

    cfg = read_json(ROOT/'config.json')
    if cfg != configuration() or torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('Unexpected data, code or CPU environment for the replay')
    torch.set_num_threads(1)
    rows = cohorts()['development']
    if [r['id'] for r in rows] != cfg['development_ids']:
        raise ValueError('Request membership or order changed')
    refs = {(r['id'], r['method']): r for r in read_json(previous.prior.ROOT/'replay/proofs.json')}
    model = Path(MODEL_PATH)
    adjacency = {key: Counter() for key in pairwise(LAYERS)}
    per_request = []
    quality = {m: {l: Counter() for l in LAYERS} for m in METHODS}
    groups = {m: Counter() for m in METHODS}
    block_reuse = {m: Counter() for m in METHODS[1:]}
    independence = Counter()
    with (torch.inference_mode(), patch.dict(PLANS, PLANS_TO_TEST),
          embedding_table(model, cfg['model_receipt_sha256'], guard=guard) as (embedding, _),
          load_predictors(cfg['predictor'], model, guard, budget, rows, METHODS) as predictors):
        for index, row in enumerate(rows):
            guard()
            trace, supplement = request_input('development', row, embedding, guard)
            audit_trace(row, trace, supplement)
            truth = trace['expert_ids'][:, 1:].tolist()
            reqs = {m: Request(p, row, lambda *_: None, audit=True) for m, p in predictors.items()}
            req_stats = {m: Counter() for m in METHODS}
            for t, fields in enumerate(branch_fields(trace, supplement)):
                winners = {}
                for m, req in reqs.items():
                    for source, anchors in req.plan.inputs.items():
                        req.consume(t, anchors[0], trace['router_residual'][t, source-1])
                    entries = req.matches[-len(req.plan.anchors):]
                    seen = [(a[0], a[1]) for a in entries]
                    if seen != [(t, l) for l in req.plan.anchors]:
                        raise ValueError('Incomplete or out-of-order history matches')
                    winners[m] = tuple(map(previous.identity, entries))
                    if t:
                        forecast = req.forecasts[-len(LAYERS):]
                        if [(step, l) for step, l, _ in forecast] != [(t, l) for l in LAYERS]:
                            raise ValueError('Incomplete Top-6 forecast coverage')
                        for (_, l, prediction), actual in zip(forecast, truth[t], strict=True):
                            result_counts(prediction, actual, req_stats[m])
                            result_counts(prediction, actual, quality[m][l])
                    req.consume(t, None, fields)
                if not t:
                    continue
                single = winners['single6']
                independent_rows = dict(zip(LAYERS, single, strict=True))
                independence.update(tokens=1, distinct=len({x for x in single if x is not None}))
                for key, match in zip(adjacency, pairwise(single), strict=True):
                    adjacency[key].update(previous.count_pairs((match,)))
                for m in METHODS:
                    plan, selected = reqs[m].plan, winners[m]
                    groups[m].update(previous.count_pairs(pairwise(selected)))
                    for head, winner in zip(plan.anchors, selected, strict=True):
                        for l in plan.targets(head):
                            groups[m].update(layer_events=1, same_as_single=int(winner is not None
                                and winner == independent_rows[l]))
                    if m != 'single6':
                        block_reuse[m].update(forced_reuse(independent_rows, plan))
            for m, req in reqs.items():
                req.close()
                if m in EXISTING:
                    ref = refs[row['id'], EXISTING[m]]
                    if (fingerprint(req.matches) != ref['match_sha256'] or
                            fingerprint(req.forecasts) != ref['forecast_sha256']):
                        raise ValueError(f'{m} differs from its sealed hypothesis-free reference')
                per_request.append(dict(id=row['id'], category=row['category'], method=m, **req_stats[m]))
            if (index+1) % 10 == 0:
                atomic_json(ROOT/'progress.json', dict(completed=index+1, total=len(rows)))
                print(f'{index+1}/{len(rows)} verified', flush=True)
    if torch.cuda.is_initialized() or independence['tokens'] <= 0:
        raise ValueError('No CPU replay result')
    by_method = {m: [r for r in per_request if r['method'] == m] for m in METHODS}
    scores = {m: dict(recall=fmean(map(recall, results)), exact=fmean(map(exact, results)),
                      fallbacks=sum(r['fallback'] for r in results), head_searches_per_token=len(PLANS_TO_TEST[m].anchors))
              for m, results in by_method.items()}
    gain = {m: paired([(r['category'], recall(r)-recall(ref)) for r, ref in
                        zip(by_method[m], by_method['6544'], strict=True)], stratified=False) for m in METHODS[:-1]}
    adjacent_rows = [dict(first=a, second=b, **s) for (a, b), s in adjacency.items()]
    write_csv(ROOT/'adjacent_layers.csv', adjacent_rows)
    write_csv(ROOT/'by_request.csv', per_request)
    write_csv(ROOT/'by_layer.csv', [dict(method=m, layer=l, **c) for m, data in quality.items() for l, c in data.items()])
    result = dict(passed=True, binding=digest(cfg), requests=len(rows), independence=independence,
                  adjacent_layers=sum(adjacency.values(), Counter()), quality=scores,
                  group_comparison=groups, full_block_independent_reuse=block_reuse, paired_recall_vs_6544=gain,
                  sealed_checks=EXISTING, files={name: sha_file(ROOT/name) for name in
                    ('adjacent_layers.csv', 'by_request.csv', 'by_layer.csv')})
    guard()
    atomic_json(ROOT/'result.json', result)


control = _derive(previous.control, (("label='residual-match-repeat'", "label='residual-layer-group-repeat'"),),
                  ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, configuration=configuration,
                  budget=budget, __file__=__file__)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'worker'))
    cli.add_argument('--lease')
    args = cli.parse_args()
    if args.action == 'run':
        control()
    else:
        replay(args.lease)
