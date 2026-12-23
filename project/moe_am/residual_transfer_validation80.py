"""Validate the layer-wise excess expert copies on all 80 WildChat requests."""

import argparse
from collections import Counter, defaultdict
from inspect import getsource
import json
from pathlib import Path

from paper80_v2.resident import _derive

from . import residual_history_projection_reuse as baseline
from .cache_followup_queue import checked_outputs, stage_attempt, usable
from .common import digest, read_json, sha_file
from .residual_transfer_validation80_report import report


previous = baseline.previous
ROOT = baseline.ROOT.with_name('deepseek_residual_transfer_validation80_v1')
EXECUTION = baseline.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.residual_transfer_validation80'
UNIT = 'moe-residual-transfer-validation80-20261127-v1'
SOURCES = (Path(__file__), Path(__file__).with_name('residual_transfer_validation80_report.py'))
METHODS = ('demand', 'reuse')
SIX = [6] * len(previous.LAYERS)
FOCUS = (16, 7, 17, 21, 25)
CappedLayout = baseline.baseline.CappedLayout
budget = _derive(previous.existing.balance.previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(previous.existing.balance.old_publish, (), ROOT=ROOT)
run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                    ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=publish)


def configuration():
    folder = baseline.ROOT
    cfg = read_json(folder/'config.json')
    seal, measured = (read_json(folder/f'{name}.json') for name in ('complete', 'measurement'))
    owner = read_json(folder/'owners/residual_history_projection_reuse.json')
    if (cfg != baseline.configuration() or not seal['passed'] or not measured['passed']
            or measured['binding'] != digest(cfg) or not usable(Path(owner['attempt']), True)
            or seal['measurement_sha256'] != owner['sha256']
            or sha_file(folder/'measurement.json') != owner['sha256']):
        raise ValueError('Expected the accepted projection reuse runtime and measurements')
    checked_outputs(folder, measured['files'])
    checked_outputs(folder, seal['files'])
    inputs = previous.PAPER_ROOT/'inputs/repeat80.jsonl'
    rows = [json.loads(line) for line in inputs.read_text().splitlines()]
    if (sha_file(inputs) != cfg['input_sha256'] or [r['id'] for r in rows] != cfg['full_ids']
            or len({r['document_group'] for r in rows}) != 80):
        raise ValueError('The fixed 80-question WildChat input set differs')
    categories = defaultdict(list)
    for row in rows:
        categories[row['category']].append(row['id'])
    if len(categories) != 8 or any(len(ids) != 10 for ids in categories.values()):
        raise ValueError('Expected ten fixed prompts in each of eight categories')
    episodes = [list(group) for group in zip(*categories.values(), strict=True)]
    return dict(cfg, heldout_ids=[rid for episode in episodes for rid in episode],
                episodes=episodes, methods=list(METHODS), orders=[list(METHODS)],
                discovery_ids=cfg['heldout_ids'], focus_layers=list(FOCUS),
                reuse_receipt_sha256=owner['sha256'],
                sources={**cfg['sources'], **{p.name: sha_file(p) for p in SOURCES}})


def transfer_profile(result, forecast):
    by_layer = {l: dict(layer=l, demand_copy_ms=0., prefetch_copy_ms=0., ranks=[[0, 0] for _ in range(6)])
                for l in range(1, 27)}
    actual = Counter()
    for move in result['transfers']:
        if move['phase'] == 'decode':
            by_layer[move['layer']][move['kind']+'_copy_ms'] += move['gpu_stream_ms']
            if move['kind'] == 'prefetch':
                actual[move['layer'], move['expert']] += 1
    if forecast:
        truth = result['native_actual_ids']
        predicted = Counter()
        for g in result['gate_events']:
            layer, step = g['target'], g['step']
            ranks = {expert: rank for rank, expert in enumerate(g['ranked_prediction_ids'])}
            selected = set(truth[step][layer-1])
            for expert in g.get('started_generations', {}):
                counts = by_layer[layer]['ranks'][ranks[expert]]
                counts[0] += 1
                counts[1] += expert in selected
                predicted[layer, expert] += 1
        if actual != predicted:
            raise ValueError('The ranked physical prefetch origins did not match the actual copies')
    elif actual:
        raise ValueError('Demand LRU issued a prefetch copy')
    return list(by_layer.values())


def verify(streams, *, smoke=False):
    previous.verify_streams(streams, smoke=smoke)
    if smoke:
        for i, row in enumerate(streams['reuse']):
            saved = read_json(baseline.ROOT/f'smoke/reuse/{i:03d}.json')
            previous.existing.balance.validate_pair(row, saved, forecasts=True)
            if (row['match_sha256'] != saved['match_sha256']
                    or row['history']['fine_sha256'] != saved['history']['fine_sha256']
                    or not row['history']['projection']['checked']):
                raise ValueError('The short runtime replay differs from the accepted projection reuse')


_STAGE_START = "            smoke = {'fixed': stream('smoke', 'fixed'"
_STAGE_END = '            peak = sampler.max_device_used_bytes'
_OLD_STAGES = _STAGE_START+getsource(previous.worker).split(_STAGE_START, 1)[1].split(_STAGE_END, 1)[0]
worker = _derive(previous.worker, (
    ("'layer_topk_'+job['attempt_nonce'][:12]", "'transfer80_'+job['attempt_nonce'][:12]"),
    ('for rid in (*fit_ids, *heldout_ids)}', 'for rid in dict.fromkeys((*fit_ids, *heldout_ids))}'),
    ("loader = mixed.make_loader({'fixed': BASE})", "loader = mixed.make_loader({'fixed': CappedLayout([8]*len(LAYERS))})"),
    ("loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',)) as models):",
     "loader(cfg['predictor'], Path(MODEL_PATH), guard, budget, rows, ('fixed',), check_rank=True) as models):"),
    ('records[rid], metadata[rid], maximum=65)', 'records[rid], metadata[rid], maximum=9 if smoke else 65)'),
    ('''                            result = measure_forecast(ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke, method=arm)''',
     '''                            result = measure(arm, ctx, components, records[rid], metadata[rid],
                                records[rid]['expert_ids'], maximum=9 if smoke else 65, buffers=(pool, capture),
                                predictor=predictor, smoke=smoke)'''),
    ("                    save(result_path, item)",
     "                    item['transfer'] = transfer_profile(result, predictor is not None)\n"
     "                    if predictor is not None:\n"
     "                        item['history'] = result['_early_history']\n"
     "                    save(result_path, item)"),
    (_OLD_STAGES, '''            smoke = {m: stream('smoke', m, fit_ids[:2], SIX, smoke=True) for m in METHODS}
            verify(smoke, smoke=True)
            counts['smoke'] = sum(map(len, smoke.values()))
            runs = {m: stream('validation80', m, heldout_ids, SIX) for m in METHODS}
            verify(runs)
            counts['validation80'] = sum(map(len, runs.values()))
'''),
    ("requests=sum(counts.values())-counts['profile']", "requests=counts['validation80']"),
), ROOT=ROOT, budget=budget, METHODS=METHODS, SIX=SIX, CappedLayout=CappedLayout,
   measure=baseline.measure, verify=verify, transfer_profile=transfer_profile)


control = _derive(previous.control, (("arm='residual_layer_topk'", "arm='residual_transfer_validation80'"),
    ("run_stage('residual_layer_topk',", "run_stage('residual_transfer_validation80',")),
    ROOT=ROOT, EXECUTION=EXECUTION, SOURCES=SOURCES, configuration=configuration, budget=budget,
    publish=publish, run_stage=run_stage, report=lambda cfg: report(ROOT, cfg), launch=lambda: launch())


def launch():
    return previous.existing.balance.previous.previous.launch(ENTRY, UNIT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('audit', 'run', 'worker', 'status'))
    cli.add_argument('--job', type=Path)
    args = cli.parse_args()
    if args.action == 'audit':
        print(configuration())
    elif args.action == 'run':
        control()
    elif args.action == 'worker':
        worker(args.job)
    else:
        for name in ('status.json', 'progress.json'):
            if (ROOT/name).is_file():
                print((ROOT/name).read_text())
