"""Qwen3.6 accuracy replay with layer 0 alone and thirteen three-layer groups."""

from . import qwen36_group_accuracy as previous
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind


ROOT = previous.ROOT.with_name('qwen36_single0_group3_accuracy_v1')
GROUPS = ((0,), *(tuple(range(head, head + 3)) for head in range(1, previous.spec.LAYERS, 3)))
SOURCES = {previous.EMBEDDING if group[0] == 0 else group[0] - 1: index
           for index, group in enumerate(GROUPS)}
SOURCE_FOR = {layer: source for source, group in zip(SOURCES, GROUPS, strict=True) for layer in group}
GEOMETRY = dict(GROUPS=GROUPS, SOURCES=SOURCES, SOURCE_FOR=SOURCE_FOR)


class Scorer(previous.Scorer):
    table = rebind(previous.Scorer.table, **GEOMETRY)


class FineHistory(previous.FineHistory):
    __init__ = rebind(previous.FineHistory.__init__, GROUPS=GROUPS)


class Prediction(previous.Prediction):
    __init__ = rebind(previous.Prediction.__init__, GROUPS=GROUPS)
    forecast = rebind(previous.Prediction.forecast, **GEOMETRY)


run = rebind(previous.run, **GEOMETRY, ROOT=ROOT, Scorer=Scorer, FineHistory=FineHistory, Prediction=Prediction,
             groups_for_request=rebind(previous.groups_for_request, **GEOMETRY), __file__=__file__)


def comparison():
    old = read_json(previous.ROOT / 'results.json')
    new = read_json(ROOT / 'results.json')
    for root, results in ((previous.ROOT, old), (ROOT, new)):
        if results['config_sha256'] != sha_file(root / 'config.json'):
            raise ValueError('The Qwen result and configuration must match')
    configs = [read_json(root / 'config.json') for root in (previous.ROOT, ROOT)]
    for key in ('revision', 'trace_manifest_sha256', 'folds', 'scale', 'coarse', 'fine', 'top_k', 'seed'):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f'Cannot pair the Qwen grouping runs with different {key}')
    paired = list(zip(old['requests'], new['requests'], strict=True))
    if len(paired) != 50 or any(a['id'] != b['id'] or a['single'] != b['single'] for a, b in paired):
        raise ValueError('Grouping arms and their shared single-layer reference differ')
    return dict(previous_groups=len(previous.GROUPS), proposed_groups=len(GROUPS),
                full_difference=previous.interval([
                    ('gsm8k', b['grouped']['recall'] - a['grouped']['recall']) for a, b in paired]),
                shared_difference=previous.interval([
                    ('gsm8k', b['grouped']['shared_recall'] - a['grouped']['shared_recall']) for a, b in paired]))


main = rebind(previous.main, ROOT=ROOT, run=run)


if __name__ == '__main__':
    main()
