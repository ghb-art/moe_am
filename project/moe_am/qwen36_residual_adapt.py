"""Qwen lead-length and residual-scale adaptation with the frozen history bank."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import qwen36_grouped_cpu as base, qwen36_wildchat_24g as wildchat, qwen36_wildchat_native as native
from .common import atomic_json, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality
from .paper_wildchat_supervisor import budget as stream_budget
from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, MODEL_PATH, TARGETS, TOP_K


ROOT = wildchat.ROOT.with_name('qwen36_residual_adaptation_v1')
EXECUTION = wildchat.EXECUTION.with_name(ROOT.name)
WIDE = 'four_layer'
DESIGNS = {
    WIDE: native.GROUPS,
    'two_layer': tuple(tuple(TARGETS[i:i + 2]) for i in range(0, len(TARGETS), 2)),
    'hybrid': ((2,), (3,), *(group for i in range(4, LAYERS, 4) for group in ((i, i + 1), (i + 2,), (i + 3,)))),
    'one_layer': tuple((i,) for i in TARGETS),
}
budget = partial(stream_budget, root=ROOT, execution=EXECUTION)


def geometry(groups):
    if tuple(target for group in groups for target in group) != TARGETS:
        raise ValueError('Every Qwen target must have one causal forecast')
    sources = {group[0] - 1: index for index, group in enumerate(groups)}
    return dict(GROUPS=groups, SOURCES=sources, PREFIX_END=groups[0][-1],
                SOURCES_BY_LAYER={target: source for source, group in zip(sources, groups, strict=True)
                                  for target in group})


def implementation(design, scale):
    if scale not in (0., .5, 1.):
        raise ValueError('Expected one of the frozen residual scales')
    bindings = geometry(DESIGNS[design])
    caps = dict(native.CAPS)

    class Scorer(base.Scorer):
        table = rebind(base.Scorer.table, **bindings)

    class FineHistory(base.FineHistory):
        __init__ = rebind(base.FineHistory.__init__, **bindings)

    class Prediction(base.Prediction):
        __init__ = rebind(base.Prediction.__init__, **bindings)
        forecast = _derive(base.Prediction.forecast, (
            ('base = base + delta[where]', 'base = base + SCALE * delta[where]'),
            ('return [(layer, row, coord) for layer, row in zip(layers, ids, strict=True)]',
             'probabilities = base.softmax(-1, dtype=scorer.torch.float32).tolist()\n'
             '    return list(zip(layers, ids, [coord] * len(layers), probabilities, strict=True))'),
        ), **bindings, SCALE=scale)

    class Actor(native.ResidualActor):
        capture = rebind(native.ResidualActor.capture, **bindings)
        release = rebind(native.ResidualActor.release, **bindings)
        _predict = rebind(native.ResidualActor._predict, **bindings, CAPS=caps)

    class Graph(native.GraphEngine):
        __init__ = rebind(native.GraphEngine.__init__, **bindings)
        _install = rebind(native.GraphEngine._install, **bindings)
        begin = rebind(native.GraphEngine.begin, **bindings, Prediction=Prediction, ResidualActor=Actor)

    return SimpleNamespace(Scorer=Scorer, History=FineHistory, Prediction=Prediction, Graph=Graph,
                           build=rebind(base.build, **bindings), sources=bindings['SOURCES'],
                           targets=bindings['SOURCES_BY_LAYER'])


def weights():
    import torch
    from safetensors import safe_open

    from .qwen36_cpu import Gate

    gate = Gate.from_checkpoint(MODEL_PATH)
    matrices = torch.zeros((LAYERS, EXPERTS, HIDDEN), dtype=torch.float32)
    gains = torch.empty((LAYERS, HIDDEN), dtype=torch.float32)
    for layer, (gain, matrix) in gate.layers.items():
        gains[layer].copy_(gain)
        matrices[layer].copy_(matrix)
    index = read_json(MODEL_PATH / 'model.safetensors.index.json')['weight_map']
    for layer in (0, 1):
        key = f'model.language_model.layers.{layer}.post_attention_layernorm.weight'
        with safe_open(MODEL_PATH / index[key], framework='pt', device='cpu') as shard:
            gains[layer].copy_(1 + shard.get_tensor(key).float())
    return torch, matrices, gains, gate.epsilon


def from_weights(cls, setup):
    scorer = cls.__new__(cls)
    scorer.torch, scorer.weight, scorer.gain, scorer.epsilon = setup
    return scorer


def replay(inst, scorer, coarse, items):
    bank = inst.History(scorer, coarse)
    rows = []
    for row in items:
        predictor = inst.Prediction('ours', scorer, bank, None, row['id'], row['document_group'])
        events = {}
        truth = []
        for step, residual in enumerate(row['router_residual']):
            for source in inst.sources:
                for target, ids, _, _ in predictor.forecast(step, source, residual[source]):
                    events[step, target] = ids
            truth.append(row['expert_ids'][step].tolist())
            predictor.commit(step, residual, row['a'][step], row['ffn'][step])
        rows.append(dict(id=row['id'], **forecast_quality(events, truth, TARGETS, TOP_K)))
    return rows


def numerical_audit(scorer, items):
    torch = scorer.torch
    results = []
    for row in items:
        residual = row['router_residual'][1:]
        if not len(residual):
            continue
        target_norm = scorer.normalized(residual)
        rates = []
        for layer in TARGETS:
            truth = row['expert_ids'][1:, layer]
            logits = (scorer.project(layer, residual[:, layer]), scorer.raw(layer, target_norm[:, layer]))
            layer_rates = []
            for score in logits:
                ids = scorer.ranked(score)
                same = (ids[:, :, None] == truth[:, None, :]).any(-1)
                layer_rates.append(100*float(same.float().mean()))
            rates.append(layer_rates)
        results.append([fmean(x) for x in zip(*rates, strict=True)])
    gamma, rms = (fmean(col) for col in zip(*results, strict=True))
    return dict(gamma_only_on_truth=gamma, full_rms_on_truth=rms)


def pilot():
    from .local_single_thread_worker import configure_environment
    from .qwen36_evaluate import load_record

    configure_environment({'threads': 1})
    setup = weights()
    torch = setup[0]
    torch.set_num_threads(1)
    _, traces, history = wildchat.prior.inputs()
    ids = list(wildchat.REQUEST_IDS)
    for rid in ids:
        if sha_file(traces[rid]['trace_path']) != traces[rid]['trace_sha256']:
            raise ValueError('The separate GSM8K validation trace changed')
    items = [load_record(traces[rid]) for rid in ids]
    stats, per_request = [], {}
    with torch.inference_mode():
        audit = numerical_audit(from_weights(native.Scorer, setup), items)
        for design, groups in DESIGNS.items():
            fresh = implementation(design, 1.)
            scorer = from_weights(fresh.Scorer, setup)
            coarse, _, _ = fresh.build(scorer, history, lambda: None)
            for scale in ((0., .5, 1.) if design == WIDE else (.5, 1.)):
                inst = implementation(design, scale)
                rows = replay(inst, scorer, coarse, items)
                entry = dict(design=design, scale=scale, groups=len(groups),
                             **{k: fmean(r[k] for r in rows if r[k] is not None) for k in ('recall', 'exact')})
                stats.append(entry)
                per_request[f'{design}_{scale}'] = rows
                print(entry, flush=True)
    current = next(s for s in stats if s['design'] == WIDE and s['scale'] == 1.)
    winner = max((s for s in stats if s['scale']), key=lambda s: (s['recall'], -s['groups'], s['exact']))
    result = dict(at=now(), requests=ids, truth_gate=audit, baseline=current,
                  chosen=winner if winner['recall'] > current['recall'] else None,
                  configurations=stats, layer_counts=per_request,
                  history_manifest_sha256=sha_file(wildchat.spec.ROOT / 'trace_manifest.json'))
    budget(1 << 20)
    atomic_json(ROOT / 'pilot.json', result)
    print(dict(baseline=current, chosen=result['chosen'], truth_gate=audit), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pilot', 'status'))
    if parser.parse_args().action == 'pilot':
        pilot()
    else:
        print(read_json(ROOT / 'pilot.json')['chosen'])


if __name__ == '__main__':
    main()
