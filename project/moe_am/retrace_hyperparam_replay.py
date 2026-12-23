"""Replay group boundaries, correction scale and capacity against saved routes."""

from contextlib import contextmanager
from statistics import fmean
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality, interval


def partitions(start, end, span):
    return [list(range(head, min(head + span, end))) for head in range(start, end, span)]


def cases(model):
    if model == 'deepseek':
        groups = [[*range(head, min(head + size, 27))]
                  for head, size in zip((1, 4, 7, 10, 13, 16, 19, 23), (3, 3, 3, 3, 3, 3, 4, 4), strict=True)]
        layouts = {f'group{n}': partitions(1, 27, n) for n in (1, 2, 3, 4)}
        scale = None
        scales = (0., .5, 1.)
    elif model == 'qwen':
        groups = [[0], *partitions(1, 40, 3)]
        layouts = dict(short_front=[[0], [1], [2, 3], *partitions(4, 40, 3)],
                       group2=[[0], *partitions(1, 40, 2)], group4=[[0], *partitions(1, 40, 4)])
        scale = .5
        scales = (0., .25, .75, 1.)
    else:
        raise ValueError(f'Unknown replay model: {model}')
    base = dict(groups=groups, scale=scale, coarse=384, fine=64)
    result = {'default': dict(base, axis='control')}
    result.update({name: dict(base, groups=value, axis='groups') for name, value in layouts.items()})
    result.update({f'alpha{round(value * 100):03d}': dict(base, scale=value, axis='scale')
                   for value in scales})
    for coarse, fine in ((256, 64), (384, 32), (384, 128), (512, 64)):
        result[f'bank{coarse}_{fine}'] = dict(base, coarse=coarse, fine=fine, axis='capacity')
    return result


def deepseek_plans(settings):
    from .deepseek_shifted_groups import Layout

    return {name: Layout(tuple((group[0] - 1, tuple(group)) for group in case['groups']))
            for name, case in settings.items()}


@contextmanager
def deepseek_bank(guard, budget, rows):
    from . import deepseek_shifted_groups as shifted
    from . import history_bank_capacity as capacity
    from . import paired_residual_speed_core as core
    from . import paired_residual_replay as paired
    from .coarse_replay import context
    from .paper1600_sealed_bank import load_banks
    from .paired_residual_live_runtime import load_native
    from .residual_anchor_capture import make_capture
    from .shifted_probability_eviction_80 import load_native as load_rank
    from .wildchat_ready_cpu import load as load_scored
    from .retrace_hyperparams import REFERENCE

    config = read_json(REFERENCE)
    native = load_native(config['predictor']['extension'])
    rank = load_rank()
    gate, matcher, blas = context(config['model_directory'])
    anchor_gate = core.AnchorGate(gate)
    projections = {layer: native.Projection(*gate.layers[layer], list(range(64)), False)
                   for layer in shifted.TARGETS}
    calibration = config['predictor']
    if sha_file(calibration['calibration_path']) != calibration['calibration_sha256']:
        raise ValueError('The frozen residual correction calibration changed')
    variant = core.Variant('residual', 64, projected=True)
    rules = (*read_json(calibration['calibration_path'])[variant.name], (0., 1.))
    params = gate, matcher, blas, load_scored()
    dots = native.DotProducts(*blas)
    with core.installed(), load_banks(guard=guard, budget=budget) as (loaded, build, _, _, embedding):
        arrays, coordinates, _ = loaded['candidate']
        ordered = read_json(capacity.previous.SELECTION)['representatives']
        coarse = {}
        wanted_ids = {r['id'] for r in rows}
        wanted_groups = {r['document_group'] for r in rows}
        for count in (256, 384, 512):
            subset = capacity.prefix(arrays, coordinates, ordered, count)
            if any(c['request_id'] in wanted_ids or c['document_group'] in wanted_groups for c in subset[1]):
                raise ValueError('A DeepSeek coarse prefix overlaps the development requests')
            values, coords, phases = shifted.collect_residuals(
                paired, subset, build['traces'], embedding, anchor_gate, guard)
            coarse[count] = values, coords, phases
        del loaded, build, arrays, coordinates
        tables = {}

        def prepare(plan, case):
            count, fine, fixed_scale = case['coarse'], case['fine'], case['scale']
            values, coords, phases = coarse[count]
            key = plan, count
            if key not in tables:
                tables[key] = shifted.make_tables(plan, values, phases, anchor_gate, projections, paired)
            bank, delta = tables[key]
            state = SimpleNamespace(variant=variant, experts=bank['keys_a'].shape[-1],
                                    coarse=bank, coarse_coordinates=coords,
                                    capacity=fine, dots=dots, coarse_delta=delta, fine_delta=delta[:, :fine])
            model = core.Predictor(state, params, native, projections, rules if fixed_scale is None else None)
            model.plan = plan

            def rank_logits(_target, base, correction, scale):
                scale = scale if fixed_scale is None else fixed_scale * scale
                ids, scores, _ = rank.rank_with_probabilities(base, correction, scale)
                return ids, scores, ()

            model.rank = rank_logits
            request_type = shifted.capture_type(make_capture(True)).request_type
            return shifted.predictor_for(model), request_type

        yield embedding, prepare


def deepseek_replay(guard, budget, output, settings):
    from . import deepseek_shifted_groups as shifted
    from .paired_residual_replay import audit_trace
    from .residual_anchor_replay import branch_fields
    from .residual_increment_replay import request_input
    from .retrace_hyperparams import progress, stream

    _, rows = stream()
    plans = deepseek_plans(settings)
    with deepseek_bank(guard, budget, rows) as (embedding, prepare):
        for name, case in settings.items():
            path = output / f'case-{name}.json'
            if path.exists():
                check_case(path, case, rows)
                continue
            plan = plans[name]
            progress('replaying', model='deepseek', arm=name, completed=0, total=len(rows))
            with patch.object(shifted, 'PLAN', plan):
                predictor, request_type = prepare(plan, case)
                memory = predictor.state.memory_bytes()
                results = []
                for index, row in enumerate(rows):
                    guard()
                    trace, supplement = request_input('development', row, embedding, guard)
                    audit_trace(row, trace, supplement)
                    fields = branch_fields(trace, supplement)
                    residual = trace['router_residual']
                    zero = supplement['residual_z0']
                    native = [dict(zip(shifted.TARGETS, ids, strict=True)) for ids in trace['expert_ids'].tolist()]
                    events = {}

                    def publish(step, layer, ranked, _offered):
                        if (step, layer) in events:
                            raise ValueError('The same DeepSeek target was predicted twice')
                        events[step, layer] = ranked

                    started = perf_counter_ns()
                    request = request_type(predictor, row, publish, audit=index == 0)
                    for step, field in enumerate(fields):
                        for source, targets in plan.groups:
                            z = residual[step, source - 1] if source else zero[step]
                            request.consume(step, targets[0], z)
                        request.consume(step, None, field)
                        request.commit_prepared(step)
                    request.close()
                    elapsed = perf_counter_ns() - started
                    result = forecast_quality(events, native, shifted.TARGETS, 6)
                    if len(request.anchor_core_ns) != len(fields) * len(plan.anchors):
                        raise ValueError('The DeepSeek sweep did not retrieve once per group')
                    results.append(dict(id=row['id'], category=row['category'], steps=len(fields),
                                        cpu_ms_per_token=elapsed / (1e6 * len(fields)) if len(fields) else None,
                                        forecast_sha256=digest(list(events.items())), **result))
                    if (index + 1) % 10 == 0:
                        progress('replaying', model='deepseek', arm=name, completed=index+1, total=len(rows))
                atomic_json(path, dict(case=case, requests=results, memory=memory))


def qwen_replay(guard, output, settings):
    from . import qwen36_group_accuracy as old, qwen36_group_live as shared
    from . import qwen36_single0_group3_accuracy as triplets
    from .qwen36_evaluate import manifest_items
    from .retrace_hyperparams import progress

    manifest = old.spec.ROOT / 'trace_manifest.json'
    _, items = manifest_items(manifest)
    torch, matrices, gains, epsilon = old.weights()
    records = old.load_records(items, torch)
    folds = read_json(triplets.ROOT / 'config.json')['folds']
    baseline = {row['id']: row['grouped']['recall'] for row in read_json(triplets.ROOT / 'results.json')['requests']}
    rows = [records[rid] for fold in folds for rid in fold]
    if len(rows) != len(records) or len({r['id'] for r in rows}) != 50:
        raise ValueError('Qwen must replay the ten sealed GSM8K folds')
    placements = {}
    for name, case in settings.items():
        path = output / f'case-{name}.json'
        if path.exists():
            check_case(path, case, rows)
            continue
        geom = tuple(tuple(g) for g in case['groups'])
        design = shared.design(geom)
        scorer = design.scorer.__new__(design.scorer)
        scorer.torch, scorer.weight, scorer.gain, scorer.epsilon = torch, matrices, gains, epsilon
        choose = rebind(old.base.choose_history, COARSE=case['coarse'])
        fine = case['fine']
        class History(design.history):
            __init__ = rebind(design.history.__init__, FINE=fine)
            commit = rebind(design.history.commit, FINE=fine)

        class Prediction(design.prediction):
            forecast = rebind(design.prediction.forecast, SCALE=case['scale'])

        results = []
        for index, fold in enumerate(folds):
            guard()
            heldout = {records[rid]['document_group'] for rid in fold}
            pool = [item for item in items if item['document_group'] not in heldout]
            if len(pool) != 45 or len(heldout) != 5:
                raise ValueError('Qwen build and held-out document groups overlap')
            key = index, geom, case['coarse']
            if key not in placements:
                placements[key] = choose(pool)
            bank = History(scorer, old.build_bank(scorer, placements[key], records))
            for rid in fold:
                row = records[rid]
                prediction = Prediction('ours', scorer, bank, None, rid, row['document_group'])
                started = perf_counter_ns()
                quality, _, _ = old.replay(row, prediction, design.sources, old.TARGETS)
                elapsed = perf_counter_ns() - started
                steps = row['n_decode']
                if name == 'default' and abs(quality['recall'] - baseline[rid]) > 1e-10:
                    raise ValueError(f'Qwen default did not reproduce the request-level result: {rid}')
                results.append(dict(id=rid, category='gsm8k', fold=index, steps=steps,
                                    cpu_ms_per_token=elapsed / (1e6 * steps) if steps else None, **quality))
            progress('replaying', model='qwen', arm=name, completed=len(results), total=len(rows))
        memory = {name: int(getattr(bank, name).numel() * getattr(bank, name).element_size())
                  for name in ('coarse_keys', 'coarse_delta', 'keys', 'delta')}
        atomic_json(path, dict(case=case, requests=results, memory=memory))


def check_case(path, case, rows):
    saved = read_json(path)
    if saved['case'] != case or [r['id'] for r in saved['requests']] != [r['id'] for r in rows]:
        raise ValueError(f'Partial replay no longer matches {path}')


def summary(output, settings, width):
    inputs = {name: read_json(output / f'case-{name}.json') for name in settings}
    base = inputs['default']['requests']
    stats = {}
    for name, stored in inputs.items():
        actual = stored['requests']
        if any((a['id'], a['steps']) != (b['id'], b['steps']) for a, b in zip(base, actual, strict=True)):
            raise ValueError('The hyperparameters did not see identical requests and Token counts')
        paired = [(a, b) for a, b in zip(base, actual, strict=True) if a['recall'] is not None]
        means = {}
        for k in ('recall', 'exact', 'cold_recall', 'cold_exact', 'cpu_ms_per_token'):
            values = [r[k] for r in actual if r[k] is not None]
            means[k] = fmean(values) if values else None
        differences = [(b['category'], b['recall']-a['recall']) for a,b in paired]
        layers = {}
        for layer in sorted({r['layer'] for row in actual for r in row['layers']}):
            values = [r for row in actual for r in row['layers'] if r['layer'] == layer and not r['first']]
            if values:
                layers[str(layer)] = dict(recall=100*fmean(r['hits']/(width*r['events']) for r in values),
                                          exact=100*fmean(r['exact']/r['events'] for r in values))
        stats[name] = dict(**means, case=stored['case'], memory=stored['memory'],
                           requests=len(actual), valid=len(paired), by_layer=layers,
                           recall_delta=fmean(v for _,v in differences), recall_ci=interval(differences))
    atomic_json(output / 'metrics.json', stats)


def worker(model):
    import torch
    from .retrace_hyperparams import ROOT, budget, verify_config

    cfg = verify_config()
    if torch.cuda.is_initialized() or torch.__version__ != '2.11.0+cu130':
        raise RuntimeError('Replay requires the sealed CPU image without CUDA initialization')
    torch.set_num_threads(1)
    output = ROOT / 'replay' / model
    output.mkdir(parents=True, exist_ok=True)
    settings = {name: cfg['replay'][model][name] for name in cases(model)}
    budget(24 << 20)
    with torch.inference_mode():
        if model == 'deepseek':
            deepseek_replay(lambda: None, budget, output, settings)
        else:
            qwen_replay(lambda: None, output, settings)
    if torch.cuda.is_initialized():
        raise RuntimeError('The hyperparameter replay initialized CUDA')
    summary(output, settings, 6 if model == 'deepseek' else 8)
    files = [f'case-{name}.json' for name in settings] + ['metrics.json']
    atomic_json(output / 'complete.json', dict(passed=True, model=model, cases=len(settings),
                files={name: sha_file(output / name) for name in files}))
