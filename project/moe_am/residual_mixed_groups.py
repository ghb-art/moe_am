"""Screen mixed layer groups on an independent stream of saved traces."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from pathlib import Path
from statistics import fmean
import csv

from paper80_v2.resident import _derive

from . import residual_group_sweep_core as core
from . import residual_layer_group_repeat as development
from . import residual_match_repeat as runner
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs, usable
from .common import atomic_json, check_lease, digest, read_json, sha_file
from .residual_anchor_report import paired


ROOT = development.ROOT.with_name('deepseek_residual_mixed_groups_v1')
EXECUTION = development.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_mixed_groups'
UNIT = 'moe-residual-mixed-groups-20261127-v1'
LAYERS = tuple(range(2, 27))
HISTORICAL_OFFERS = 120
OFFER_LIMIT = HISTORICAL_OFFERS * 115 // 100
OFFSET_CAPS = (6, 5, 4, 4)
METHODS = ('single6', 'group2', 'group3', '6544', 'mix8', 'mix10', 'depth10')
budget = _derive(runner.prior.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


@dataclass(frozen=True)
class Layout:
    lengths: tuple

    def __post_init__(self):
        if sum(self.lengths) != 25 or any(n not in (1, 2, 3, 4) for n in self.lengths):
            raise ValueError('Layer grouping must partition 25 targets into lengths 1–4')

    @cached_property
    def anchors(self):
        return tuple(accumulate(self.lengths[:-1], initial=2))

    @cached_property
    def caps(self):
        return tuple(k for n in self.lengths for k in OFFSET_CAPS[:n])

    @cached_property
    def ends(self):
        return {head: head+n for head, n in zip(self.anchors, self.lengths, strict=True)}

    def targets(self, anchor):
        return range(anchor, self.ends[anchor])

    def width(self, target):
        return self.caps[target-2]

    @staticmethod
    def source(anchor):
        return 1 if anchor == 2 else anchor - 2

    @cached_property
    def earlier(self):
        return {l: self.source(a) for a in self.anchors[1:] for l in self.targets(a)}

    @cached_property
    def inputs(self):
        groups = defaultdict(list)
        for head in self.anchors:
            groups[self.source(head)].append(head)
        return dict(groups)

    @cached_property
    def extra_layers(self):
        tails = tuple(self.ends[a]-1 for a, n in zip(self.anchors, self.lengths, strict=True) if n > 1)
        return tails[:max(0, OFFER_LIMIT-sum(self.caps))]


def shortlist(quality):
    data = {(r['method'], int(r['layer'])): int(r['hits'])/(6*int(r['events'])) for r in quality}
    intervals = {}
    for m, plan in development.PLANS_TO_TEST.items():
        for start in plan.anchors:
            total = 0.
            for n, layer in enumerate(plan.targets(start), 1):
                total += data[m, layer]
                intervals[start, n] = max(total, intervals.get((start, n), -1.))
    frontier = {(2, 0): (0., ())}
    for start in LAYERS:
        for count in range(25):
            path = frontier.get((start, count))
            if path is None:
                continue
            for length in (1, 2, 3, 4):
                score = intervals.get((start, length))
                if score is None:
                    continue
                key = start+length, count+1
                candidate = path[0]+score, path[1]+(length,)
                frontier[key] = max(frontier.get(key, (-1., ())), candidate)
    return {count: frontier[27, count] for count in (7, 8, 9, 10, 11, 13)}


def cohort():
    from .history_bank_capacity import cohorts

    groups = cohorts()
    dev_ids = {r['id'] for r in groups['development']}
    dev_docs = {r['document_group'] for r in groups['development']}
    counts, selected = Counter(), []
    for row in groups['17']:
        kind = row['category']
        if counts[kind] >= 4:
            continue
        if row['id'] in dev_ids or row['document_group'] in dev_docs:
            raise ValueError('Development and validation have overlapping history groups')
        counts[kind] += 1
        selected.append(row)
    if len(selected) != 32 or len(counts) != 8 or any(n != 4 for n in counts.values()):
        raise ValueError(f'Expected four exact independent validation requests per class, got {counts}')
    return selected


def configuration():
    parent = development.ROOT
    proof = read_json(parent/'complete.json')
    result = read_json(parent/'result.json')
    if not proof['passed'] or proof['sha256'] != sha_file(parent/'result.json') or not usable(Path(proof['attempt']),False):
        raise ValueError('The measured development profiles are unavailable')
    checked_outputs(parent, result['files'])
    with (parent/'by_layer.csv').open(newline='') as h:
        front = shortlist(csv.DictReader(h))
    lengths = {m: [len(plan.targets(a)) for a in plan.anchors] for m,plan in development.PLANS_TO_TEST.items()}
    lengths.update(mix8=list(front[8][1]), mix10=list(front[10][1]), depth10=[2,2,2,2,3,3,2,4,4,1])
    predictor_cfg = runner.configuration()
    return dict(layouts=lengths, predicted_development={str(k): dict(estimate=100*score/25, layout=list(lens))
                for k,(score,lens) in front.items()}, predictor=predictor_cfg['predictor'],
                model_receipt_sha256=predictor_cfg['model_receipt_sha256'], development_seal=proof['sha256'],
                validation=[dict(id=r['id'], trace_sha256=r['trace_sha256']) for r in cohort()],
                offer_limit=OFFER_LIMIT, source_sha256=sha_file(Path(__file__)))


def prefix(plan, a, m):
    end = plan.targets(2).stop
    return (m[..., 1:end-1, :].float()+a[..., 2:end, :].float()).cumsum(dim=-2)


make_tables = _derive(core.make_tables, (), first_group_prefix=prefix)


def make_loader(plans):
    return _derive(core.load_predictors.__wrapped__, (
        ('tables = {span: make_tables(next(PLANS[m] for m in methods if len(PLANS[m].caps) == span),\n'
         '                                        arrays, phases, anchor_gate, projections, replay)\n'
         '                      for span in {len(PLANS[m].caps) for m in methods}}',
         'tables = {name: make_tables(PLANS[name], arrays, phases, anchor_gate, projections, replay) for name in methods}'),
        ('adapted, delta = tables[len(plan.caps)]', 'adapted, delta = tables[method]'),
    ), PLANS=plans, make_tables=make_tables)


class MixedRequest(core.Request):
    _commit_delta = _derive(core.Request._commit_delta, (), first_group_prefix=prefix)


def score_layer(stats, actual, ranks, width, extra):
    real = set(actual)
    hits = len(real.intersection(ranks))
    base_hits = len(real.intersection(ranks[:width]))
    tail_hits = len(real.intersection(ranks[:width+int(extra)]))
    stats.update(events=1, hits=hits, exact=int(hits==6), base_hits=base_hits, tail_hits=tail_hits,
                 base_all=int(base_hits==6), tail_all=int(tail_hits==6), fallback=int(not ranks))


def replay(lease):
    import torch
    from .coarse1000_layer1_eval_worker import embedding_table
    from .paired_residual_replay import audit_trace
    from .paper1600_run_control import MODEL_PATH
    from .residual_anchor_replay import branch_fields
    from .residual_increment_replay import request_input

    def guard():
        check_lease(lease)

    cfg = read_json(ROOT/'config.json')
    if cfg != configuration() or torch.__version__ != '2.11.0+cu130' or torch.cuda.is_initialized():
        raise ValueError('The fixed replay environment changed')
    torch.set_num_threads(1)
    plans = {m: Layout(tuple(cfg['layouts'][m])) for m in METHODS}
    # For the independent scoring reference only, there is no restricted offer cap.
    if any(sum(p.caps)+len(p.extra_layers)>OFFER_LIMIT for m,p in plans.items() if m!='single6'):
        raise ValueError('A grouped candidate plan exceeds the 15% aggregate bound')
    model, rows = Path(MODEL_PATH), cohort()
    samples, layers = [], defaultdict(Counter)
    load = make_loader(plans)
    with (torch.inference_mode(),
          embedding_table(model, cfg['model_receipt_sha256'], guard=guard) as (embedding, _),
          load(cfg['predictor'], model, guard, budget, rows, METHODS) as predictors):
        for i, row in enumerate(rows):
            guard()
            trace, supplement = request_input('test', row, embedding, guard)
            audit_trace(row, trace, supplement)
            native = trace['expert_ids'][:,1:].tolist()
            fields = branch_fields(trace, supplement)
            for m, predictor in predictors.items():
                req = MixedRequest(predictor, row, lambda *_: None, audit=True)
                for t, values in enumerate(fields):
                    for source, anchors in req.plan.inputs.items():
                        req.consume(t, anchors[0], trace['router_residual'][t,source-1])
                    req.consume(t, None, values)
                req.close()
                if len(req.forecasts) != len(fields)*25:
                    raise ValueError('Incomplete forecast grid')
                stats = Counter()
                for t, l, ranks in req.forecasts:
                    if t:
                        args = native[t][l-2], ranks, req.plan.width(l), l in req.plan.extra_layers
                        score_layer(stats, *args)
                        score_layer(layers[m,l], *args)
                samples.append(dict(method=m,id=row['id'],category=row['category'],**stats))
            if (i+1) % 4 == 0:
                atomic_json(ROOT/'progress.json',dict(completed=i+1,total=len(rows)))
                print(f'{i+1}/{len(rows)} validated',flush=True)
    if torch.cuda.is_initialized():
        raise ValueError('This validation must remain CPU-only')
    summary, paired_vs4 = {}, {}
    by_method = {m: [s for s in samples if s['method']==m] for m in METHODS}
    for m, p in plans.items():
        data=by_method[m]
        summary[m] = dict(groups=list(p.lengths), heads=len(p.anchors), base_offers=sum(p.caps),
            tail_offers=sum(p.caps)+len(p.extra_layers), extra_layers=list(p.extra_layers),
            recall=fmean(100*s['hits']/(6*s['events']) for s in data),
            exact=fmean(100*s['exact']/s['events'] for s in data),
            base_coverage=fmean(100*s['base_hits']/(6*s['events']) for s in data),
            tail_coverage=fmean(100*s['tail_hits']/(6*s['events']) for s in data),
            fallbacks=sum(s['fallback'] for s in data))
        paired_vs4[m] = paired([(r['category'],100*(r['hits']/r['events']-s['hits']/s['events'])/6)
                               for r,s in zip(data,by_method['6544'],strict=True)])
    write_csv(ROOT/'by_request.csv',samples)
    write_csv(ROOT/'by_layer.csv',[dict(method=m,layer=l,**s) for (m,l),s in sorted(layers.items())])
    guard()
    atomic_json(ROOT/'result.json',dict(passed=True,binding=digest(cfg),requests=len(rows),quality=summary,
                  paired_recall_vs_6544=paired_vs4,files={name:sha_file(ROOT/name) for name in ('by_request.csv','by_layer.csv')}))


control = _derive(runner.control, (("label='residual-match-repeat'", "label='residual-mixed-groups'"),),
                  ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, configuration=configuration,
                  budget=budget, __file__=__file__)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run','worker'))
    cli.add_argument('--lease')
    args=cli.parse_args()
    if args.action=='run':
        control()
    else:
        replay(args.lease)
