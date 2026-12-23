"""Qwen group-width sweep over all 40 MoE layers and fixed WildChat rows."""

from inspect import getclosurevars
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_spec as spec, retrace_unified_1600 as unified
from .common import digest, read_json, sha_file
from .deepseek_grouped_13g import rebind


def coordinates():
    bank = read_json(unified.HISTORY / 'bank.json')
    points = tuple(map(tuple, bank['coordinates']))
    if (bank['revision'] != spec.REVISION or len(points) != 384
            or tuple(sorted(set(points))) != points or any(step < 1 for _, step in points)
            or len({rid for rid, _ in points}) != bank['represented_requests']):
        raise ValueError('Invalid frozen Qwen representative coordinates')
    return points


def history_rows():
    """Keep only original construction requests represented in the frozen bank."""
    ids = {rid for rid, _ in coordinates()}
    rows = [row for row in unified.history.inputs([])[0] if row['id'] in ids]
    if [row['id'] for row in rows] != sorted(ids):
        raise ValueError('Qwen representative source requests changed')
    return rows


def _selected(item, receipt, positions, points):
    if (item['id'] != receipt['id'] or digest(item['input_ids']) != receipt['model_input_sha256']
            or item['decode_steps'] != receipt['n_decode'] or positions != receipt['positions']
            or any(item[name] != receipt[name] for name in ('generated_ids', 'native_sha256', 'stop_reason'))):
        raise ValueError('Qwen construction inputs, generation or native routing changed')
    steps = [step for rid, step in points if rid == item['id']]
    if not steps or not set(steps) <= set(positions):
        raise ValueError('Missing original Qwen representative positions')
    return steps, [positions.index(step) for step in steps]


def collect(run, lifetime):
    """Recover only the selected BF16 residuals, before width-specific projections."""
    import torch

    (old_keys, old_delta), points = unified.history.load_bank(unified.HISTORY, run.guard)
    if points != coordinates():
        raise ValueError('Sealed Qwen coordinates disagree')
    originals = {r['id']: i for i, r in enumerate(unified.history.inputs([])[0])}
    by_coord = {coord: i for i, coord in enumerate(points)}

    def publish(item, batch, keys, delta, positions):
        rid = item['id']
        receipt = read_json(unified.HISTORY / 'requests' / f'{originals[rid]:04d}.json')
        steps, selected = _selected(item, receipt, positions, points)
        indices = [by_coord[rid, step] for step in steps]
        if (not torch.equal(keys[selected], old_keys[:, indices].transpose(0, 1))
                or not torch.equal(delta[selected], old_delta[indices])):
            raise ValueError('Recovered Qwen traces disagree with the frozen triplet projections')
        run.save(item, steps, batch[selected])

    # Preserve the original collection batch shape when verifying the frozen
    # triplets. Only write vectors for the selected coordinates, in bank order.
    recover = _derive(unified.history.collect, ((
        'run.save(item, keys, delta, positions)', 'publish(item, batch, keys, delta, positions)',
    ),), publish=publish)
    recover(run, lifetime)


def design(groups):
    from . import qwen36_group_live as grouped

    groups = tuple(map(tuple, groups))
    if any(not group for group in groups) or tuple(x for g in groups for x in g) != tuple(range(spec.LAYERS)):
        raise ValueError('Qwen groups must be a contiguous partition of layers 0..39')
    layout = grouped.design(groups)
    # The embedding is the sole source for the first group. Keep the original
    # unrounded a0 projection only for layer 0. All later targets, including
    # those in group one, use target projection minus source projection.
    layout.scorer.table = _derive(layout.scorer.table, (('end = len(GROUPS[0])', 'end = 1'),))
    return layout


def _project_bank(folder, scorer, guard):
    from safetensors.torch import load_file

    torch = scorer.torch
    folder = Path(folder)
    points = coordinates()
    rows = []
    for index, (rid, coords) in enumerate(groupby(points, lambda coord: coord[0])):
        guard()
        receipt = read_json(folder / 'requests' / f'{index:04d}.json')
        path = folder / receipt['payload']
        steps = [step for _, step in coords]
        if (receipt['id'] != rid or receipt['index'] != index or receipt['positions'] != steps
                or sha_file(path) != receipt['payload_sha256']):
            raise ValueError(f'Qwen representative payload changed for {rid}')
        batch = load_file(path, device='cpu')['vectors']
        if (batch.dtype != torch.bfloat16 or tuple(batch.shape) != (len(steps), spec.LAYERS + 2, spec.HIDDEN)
                or not torch.equal((batch[:, -2] + batch[:, -1]).view(torch.uint16), batch[:, 0].view(torch.uint16))):
            raise ValueError(f'Invalid Qwen residual payload for {rid}')
        rows.append(batch)
    batch = torch.cat(rows)
    keys, delta, valid = scorer.table(batch[:, :-1], batch[:, -1:], batch[:, :0])
    if not bool(valid.all()):
        raise ValueError('Invalid Qwen keys or deltas in the fixed bank')
    guard()
    return (keys.transpose(0, 1).contiguous(), delta), points


def _make_banks(model, modules, folder, guard):
    from . import qwen36_group_live as grouped
    from .retrace_unified_history import QwenHistory

    scorer = grouped.GROUPED.scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
    bank = QwenHistory(scorer, _project_bank(folder, scorer, guard))
    # The archived history class was compiled for 14 heads. Only the key
    # dimension varies; the score table, ordering and LRU are unchanged.
    bank.keys = bank.keys.new_empty((len(grouped.GROUPS), *bank.keys.shape[1:]))
    return scorer, bank, None, None


def _timed_actor(factory, *args):
    actor = factory(*args)
    actor.core_ns = 0
    actor._predict = _derive(actor._predict, ((
        'predictions = self.predictor.forecast(step, source, value)\n'
        '                ready = perf_counter_ns()',
        'begin = perf_counter_ns()\n'
        '                predictions = self.predictor.forecast(step, source, value)\n'
        '                ready = perf_counter_ns()\n'
        '                self.core_ns += ready - begin',
    ),), **getclosurevars(actor._predict).nonlocals)
    return actor


def adapter(run, lifetime):
    from functools import partial

    from . import qwen36_group_live as grouped, qwen36_wildchat_retest as recent
    from . import retrace_unified_prefetch as transfer

    groups = tuple(map(tuple, run.cfg['groups']))
    layout = design(groups)
    if {int(k): v for k, v in run.cfg['prefetch_caps'].items()} != dict.fromkeys(range(spec.LAYERS), spec.TOP_K):
        raise ValueError('The Qwen sweep requires Top-8 at every physical layer')

    class Actor(grouped.Actor):
        release = rebind(grouped.native.ResidualActor.release, SOURCES=layout.sources)

    original = rebind(grouped.quality, score_groups=partial(grouped.score_groups, groups=groups))

    def quality(actor, routes):
        if (len(actor.ready) != len(routes) * len(groups)
                or len(actor.forecasts) != len(routes) * spec.LAYERS):
            raise ValueError('Qwen group predictions did not cover every decode layer exactly once')
        result = original(actor, routes)
        return dict(result, predictor_core_ms=actor.core_ns / 1e6, predictor_ready_ms=result['cpu_ready_ms'])

    lifetime.enter_context(patch.multiple(grouped, GROUPS=groups, GROUPED=layout,
                                          Actor=Actor, LivePrediction=layout.prediction))
    lifetime.enter_context(patch.object(transfer, 'qwen_actor', partial(_timed_actor, transfer.qwen_actor)))
    lifetime.enter_context(patch.object(recent, 'measure', rebind(recent.measure, quality=quality)))
    runner = unified.qwen_adapter(run, lifetime)
    # Install in the copied globals as in retrace_qwen_bank_recovery.qwen_adapter.
    build = rebind(recent.build_engine, build_banks=_make_banks)
    lifetime.enter_context(patch.multiple(recent, build_engine=build, build_banks=_make_banks))
    smoke = _derive(unified.qwen_smoke, ((
        "expected = read_json(REFERENCES['qwen'] / 'requests' / f'{index:04d}.json')",
        'expected = run.reference(row)',
    ),))
    return rebind(runner, qwen_smoke=smoke)


def engine(run, lifetime):
    if run.method != 'ours':
        raise ValueError('Only the Qwen ReTrace predictor is supported')
    adapter(run, lifetime)(run, lifetime)
