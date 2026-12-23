"""Live Qwen residual prediction using the selected layer-0 plus triplets layout."""

from statistics import fmean
from time import perf_counter_ns
from types import SimpleNamespace

from paper80_v2.resident import _derive

from . import qwen36_group_accuracy as replay, qwen36_single0_group3_accuracy as triplets
from . import qwen36_wildchat_native as native
from .common import digest
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality
from .qwen36_spec import LAYERS, TOP_K


GROUPS = triplets.GROUPS
SINGLE_GROUPS = tuple((layer,) for layer in range(LAYERS))


def design(groups):
    sources = {replay.EMBEDDING if group[0] == 0 else group[0] - 1: i
               for i, group in enumerate(groups)}
    source_for = {layer: source for source, group in zip(sources, groups, strict=True) for layer in group}
    geometry = dict(GROUPS=groups, SOURCES=sources, SOURCE_FOR=source_for)

    class Scorer(replay.Scorer):
        table = rebind(replay.Scorer.table, **geometry)

    class History(replay.FineHistory):
        __init__ = rebind(replay.FineHistory.__init__, GROUPS=groups)

    class Prediction(replay.Prediction):
        __init__ = rebind(replay.Prediction.__init__, GROUPS=groups)
        forecast = rebind(replay.Prediction.forecast, **geometry)

    return SimpleNamespace(sources=sources, scorer=Scorer, history=History, prediction=Prediction)


GROUPED = design(GROUPS)
SINGLE = design(SINGLE_GROUPS)
# Retain the previous Qwen transfer limits. The first layer can offer four
# candidates as the only member of its group.
CAPS = {layer: 3 if len(group) > 1 and layer == group[-1] else 4 for group in GROUPS for layer in group}


class LivePrediction(GROUPED.prediction):
    forecast = _derive(GROUPED.prediction.forecast, (
        ('return list(zip(layers, ranked, [coordinate] * len(layers), strict=True))',
         'weights = scores.softmax(-1, dtype=self.scorer.torch.float32).tolist()\n'
         '    return list(zip(layers, ranked, [coordinate] * len(layers), weights, strict=True))'),
    ))


class Actor(native.ResidualActor):
    _predict = _derive(native.ResidualActor._predict, (
        ('split = LAYERS + PREFIX_END + 1\n'
         '                    self.predictor.commit(step, value[:LAYERS], value[LAYERS:split], value[split:])',
         'self.predictor.commit(step, value[:LAYERS + 1], value[LAYERS + 1:], value[:0])'),
    ), CAPS=CAPS)

    def capture(self, step, tag, layer, value):
        index = layer if tag == 'z' else LAYERS + 1
        self.gpu[step, index].copy_(value.reshape(-1))

    def embedding(self, step, value):
        self.enter(step, -1)
        self.gpu[step, replay.EMBEDDING].copy_(value.reshape(-1))
        event = self.torch.cuda.Event()
        event.record()
        self.jobs.put((step, replay.EMBEDDING, event, perf_counter_ns()))

    release = rebind(native.ResidualActor.release, SOURCES=GROUPED.sources)


class Graph(native.GraphEngine):
    __init__ = rebind(native.GraphEngine.__init__, PREFIX_END=0)
    begin = rebind(native.GraphEngine.begin, Prediction=LivePrediction, ResidualActor=Actor)

    _install = _derive(native.GraphEngine._install, (
        ("            if layer <= PREFIX_END:\n"
         "                self.handles.append(attention.register_forward_hook(partial(self._capture, 'a', layer)))\n"
         "                self.handles.append(block.register_forward_hook(partial(self._capture, 'm', layer)))",
         "            if layer == 0:\n"
         "                self.handles.append(attention.register_forward_hook(partial(self._capture, 'a', layer)))"),
        ('    if self.maps is not None:', '    if self.mode == "ours":'),
    ))

    def _embedding(self, _module, _args, value):
        if self.step >= 0:
            self.actor.embedding(self.step, value)


def build_banks(modules, epsilon, history, guard):
    scorer = GROUPED.scorer(modules, epsilon=epsilon)
    reference_scorer = SINGLE.scorer.__new__(SINGLE.scorer)
    reference_scorer.__dict__.update(scorer.__dict__)
    for item in history:
        guard()
        if replay.sha_file(item['trace_path']) != item['trace_sha256']:
            raise ValueError('The calibrated Qwen history changed')
    records = replay.load_records(history, scorer.torch)
    coords = replay.base.choose_history(history)
    bank = GROUPED.history(scorer, replay.build_bank(scorer, coords, records))
    reference_bank = SINGLE.history(reference_scorer, replay.build_bank(reference_scorer, coords, records))
    return scorer, bank, reference_scorer, reference_bank


def score_groups(events, routes, groups=GROUPS):
    output = []
    for group in groups:
        width = TOP_K * len(group)
        hits = [sum(len(set(events.get((step, layer), ())).intersection(actual[layer])) for layer in group)
                for step, actual in enumerate(routes)]
        main = hits[1:]
        output.append(dict(layers=group, main_steps=len(main), hits=sum(main),
                           token_at_least_75=sum(4 * hit >= 3 * width for hit in main),
                           token_exact=sum(hit == width for hit in main), cold_hits=hits[0] if hits else None))
    return output


def quality(actor, routes):
    events = {(step, layer): actor.forecasts.get((step, layer), ())
              for step in range(len(routes)) for layer in replay.TARGETS}
    return dict(forecast_quality(events, routes, replay.TARGETS, TOP_K),
                groups=score_groups(events, routes), prediction_sha256=digest(sorted(events.items())),
                cpu_ready_ms=fmean(actor.ready) if actor.ready else None)


def replay_accuracy(engine, row, scorer, bank, layout=SINGLE):
    """Consume the drained pinned snapshots after the timed grouped request."""
    predictor = layout.prediction('ours', scorer, bank, None, row['id'], row['document_group'])
    events = {}
    for step, value in enumerate(engine.cpu_history[:len(engine.routes)]):
        for source in layout.sources:
            for layer, ids, _ in predictor.forecast(step, source, value[source]):
                events[step, layer] = ids
        predictor.commit(step, value[:LAYERS + 1], value[LAYERS + 1:], value[:0])
    return dict(forecast_quality(events, engine.routes, replay.TARGETS, TOP_K),
                prediction_sha256=digest(sorted(events.items())))
