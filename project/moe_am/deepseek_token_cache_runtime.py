"""Token-local expert residency and the existing residual predictor with an empty coarse bank."""

from contextlib import contextmanager
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import deepseek_wildchat_ablation_runtime as baseline
from .deepseek_grouped_13g import rebind


@contextmanager
def fine_only(config, model_path, plan):
    import numpy as np
    import torch

    from . import paired_residual_speed_core as algorithm
    from .coarse1000_layer1_eval import INTERNAL_VALUES, TARGETS
    from .coarse_replay import context
    from .common import read_json, sha_file
    from .paired_residual_live_runtime import load_native
    from .wildchat_ready_cpu import load as load_scored

    class Predictor(algorithm.Predictor):
        def rank(self, _target, base, delta, scale):
            ids, scores = self.algorithm.rank(base, delta, scale)
            return ids, scores, ()

    if config['coarse'] != 0 or config['fine'] != 64:
        raise ValueError('The fine-only arm requires zero coarse rows and LRU64')
    calibration = config['calibration_path']
    if sha_file(calibration) != config['calibration_sha256']:
        raise ValueError('The sealed residual scaling rules changed')
    variant = algorithm.Variant('residual', 64, projected=True)
    rules = tuple(tuple(row) for row in read_json(calibration)[variant.name])
    with algorithm.installed():
        with torch.inference_mode():
            native = load_native(config['extension'])
            gate, matcher, blas = context(str(model_path))
            experts, hidden = gate.layers[1][1].shape
            if (experts, hidden) != (64, 2048):
                raise ValueError('Unexpected DeepSeek projection geometry')
            keys = np.empty((len(TARGETS), 0, experts), np.float32)
            values = np.empty((0, len(INTERNAL_VALUES), hidden), np.uint16)
            arrays = dict(keys_a=keys, keys_m=keys, values_a=values, values_m=values,
                          flags=np.empty((len(TARGETS), 0), np.uint8))
            state = algorithm.History(variant, (arrays, ()), native.DotProducts(*blas),
                                      coarse_delta=keys, token_projector=None, observe=False)
            projections = {layer: native.Projection(*gate.layers[layer], list(range(experts)), False)
                           for layer in TARGETS}
            predictor = Predictor(state, (gate, matcher, blas, load_scored()), native, projections,
                                  (*rules, (0., 1.)))
            predictor.plan = plan
        yield {'shifted': predictor}


def direct_fallback_capture(original):
    from .residual_group_sweep_core import Request

    def derive(fn, edits, **kwargs):
        if fn is Request._anchor:
            edits = (*edits, (
                "failed = first['fallback_reason'] is not None or first['projected_fallback']\n"
                "    scale = first['scale']",
                "reason = first['fallback_reason']\n"
                "    direct = reason in ('no_history', 'no_valid_candidate')\n"
                "    failed = (reason is not None and not direct) or first['projected_fallback']\n"
                "    scale = 0. if direct else first['scale']",
            ))
        return _derive(fn, edits, **kwargs)

    return rebind(original, _derive=derive)


def install_epoch(engine, native):
    begin = engine.begin_iteration
    cache = engine.cache._native
    reset = native.begin_weight_epoch

    def begin_epoch(module, args, output):
        reset(cache, engine.iteration + 1)
        begin(module, args, output)

    engine.hook.remove()
    engine.hook = engine.model.get_input_embeddings().register_forward_hook(begin_epoch)


def install_request_statistics(engine, native, cfg):
    begin_request, summarize = engine.begin_request, engine.summarize
    begin_counts = (0, 0)

    def matches():
        if not engine.enabled:
            return (0, 0)
        state = engine.residual_predictor.state
        if state.n != cfg['coarse_records'] or state.capacity != cfg['fine_records']:
            raise ValueError('The live history geometry differs from the scheduled arm')
        return tuple(state.counters['prediction_' + source] for source in ('coarse', 'fine'))

    def start(row):
        nonlocal begin_counts
        begin_counts = matches()
        begin_request(row)

    def finish(steps):
        stats = summarize(steps)
        epoch = native.weight_epoch(engine.cache._native)
        if epoch != (engine.iteration if cfg['token_local_weights'] else -1):
            raise ValueError('Expert residency did not follow the scheduled Token policy')
        coarse, fine = (end-start for start, end in zip(begin_counts, matches(), strict=True))
        queries = (stats.get('delivery') or {}).get('anchor_queries', 0)
        if not 0 <= coarse + fine <= queries or (cfg['coarse_records'] == 0 and coarse):
            raise ValueError('Unexpected history choice in Token-cache ablation')
        return dict(stats, coarse_matches=coarse, fine_matches=fine, history_misses=queries-coarse-fine)

    engine.begin_request, engine.summarize = start, finish


def smoke(run, engine, measure):
    baseline.smoke(run, engine, measure)
    if run.cfg['coarse_records'] == 0 and run.cfg['fine_records']:
        first = [ids for (step, _), ids in engine.forecasts.items() if step == 0]
        if len(first) != 26 or any(len(ids) != 6 for ids in first):
            raise ValueError('Fine-only cold start did not offer a full group forecast')


run_engine = _derive(baseline.run_engine, (
    ('    lifetime.enter_context(one.installed())',
     '    lifetime.enter_context(one.installed())\n'
     '    lifetime.enter_context(patch.object(residual, "scored_capture",\n'
     '                                       direct_fallback_capture(residual.scored_capture)))'),
    ("        banks = lifetime.enter_context(source(cfg['predictor'], model_path, run.guard, budget, run.rows, ('shifted',)))",
     "        loader = source(cfg['predictor'], model_path, run.guard, budget, run.rows, ('shifted',)) \\\n"
     "            if cfg['coarse_records'] else fine_only(cfg['predictor'], model_path, one.PLAN)\n"
     "        banks = lifetime.enter_context(loader)"),
    ('    lifetime.callback(engine.close)',
     '    lifetime.callback(engine.close)\n'
     "    if cfg['token_local_weights']:\n"
     '        install_epoch(engine, native)\n'
     '    install_request_statistics(engine, native, cfg)'),
    ("    run.progress('measuring')", "    if run.job.get('smoke_only'):\n        return\n    run.progress('measuring')"),
), direct_fallback_capture=direct_fallback_capture, fine_only=fine_only, install_epoch=install_epoch,
   install_request_statistics=install_request_statistics, smoke=smoke)
