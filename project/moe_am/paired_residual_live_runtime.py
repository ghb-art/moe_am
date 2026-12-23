"""Fit the sealed 64-direction CPU predictor into the original one-layer worker."""
from contextlib import ExitStack, contextmanager, nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import cache_followup_live as base
from .common import read_json, sha_file


def load_native(binding):
    import torch

    path = Path(binding['path'])
    name = path.name.split('.', 1)[0]
    base.require(path.is_file() and not path.is_symlink() and name.startswith('moe_paired_residual_speed_')
                 and binding['sha256'] == sha_file(path) and binding['torch'] == torch.__version__,
                 'The sealed residual projection extension differs')
    spec = importlib.util.spec_from_file_location(name, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


@contextmanager
def projected_history(config, guard):
    import numpy as np
    import torch

    from . import (history_bank_capacity as capacity, paired_residual_replay as replay,
                   paired_residual_speed_core as algorithm, paper1600_model, paper1600_sealed_bank,
                   wildchat_ready_cpu)

    arm = algorithm.Variant('residual', 64, projected=True)
    native = load_native(config['extension'])
    calibration = Path(config['calibration_path'])
    base.require(sha_file(calibration) == config['calibration_sha256'], 'Confidence thresholds changed')
    rules = tuple(tuple(row) for row in read_json(calibration)[arm.name])
    base.require(len(rules) == 25, 'Missing frozen confidence rule for a target layer')
    ranked = read_json(capacity.previous.SELECTION)['representatives']
    saved_bank = paper1600_sealed_bank.load_banks
    parent = paper1600_model.StreamHistory26
    source = {}

    @contextmanager
    def load_banks(**kwargs):
        with saved_bank(**kwargs) as data:
            banks, build, _, _, embedding = data
            source.update(build=build['traces'], embedding=embedding,
                          selection=banks['candidate'][2]['selection_sha256'])
            try:
                yield data
            finally:
                source.clear()

    class LivePredictor(algorithm.Predictor):
        def predict(self, *args, **kwargs):
            result = super().predict(*args, **kwargs)
            # The new C++ rank returns probabilities and IDs from one native ATen Top-k.
            result['schedule_score_source'] = 'same_native_unsorted_topk_values'
            return result

    class ProjectedHistory(parent):
        def __init__(self, arrays, coordinates, context, *, lease=None, scored_module=None, bindings=None):
            base.require(source['selection'] == bindings['coarse_sha256']
                         and scored_module is not None and len(coordinates) == 1000,
                         'The resident bank is not bound to the sealed project selection')
            bank = capacity.prefix(arrays, coordinates, ranked, config['coarse'])
            self.gate, self.module, self.provider = context
            self.context = context
            self.scored_module, self.lease = scored_module, lease
            self.bindings = dict(bindings, followup_capacity=[config['coarse'], config['fine']],
                                 attention_percent=config['attention_percent'], predictor=arm.name)
            self.params = (*context, scored_module)
            with torch.inference_mode():
                self.arrays, rows = replay.residual_bank(bank, source['build'], source['embedding'],
                                                         algorithm.AnchorGate(self.gate), guard)
                self.coordinates = tuple(rows)
                self.coarse_ids = frozenset(row['request_id'] for row in rows)
                self.projections = {layer: native.Projection(*self.gate.layers[layer], list(range(64)), False)
                                    for layer in replay.LAYERS}
                gammas, weights = zip(*(self.gate.layers[layer] for layer in replay.LAYERS), strict=True)
                self.token_projector = native.TokenContributions(gammas, weights)
                a = torch.from_numpy(self.arrays['values_a']).view(torch.bfloat16)
                m = torch.from_numpy(self.arrays['values_m']).view(torch.bfloat16)
                self.coarse_delta = np.stack([
                    self.projections[layer].contribution(m[:, layer-1], a[:, layer]).numpy()
                    for layer in replay.LAYERS])
                base.require(np.isfinite(self.coarse_delta).all(), 'Nonfinite coarse contribution')
            self.dots = native.DotProducts(*self.provider)
            self._request = None
            self.reset_stream()

        def new_predictor(self):
            state = algorithm.History(arm, (self.arrays, self.coordinates), self.dots,
                coarse_delta=self.coarse_delta, token_projector=self.token_projector, observe=False)
            return LivePredictor(state, self.params, native, self.projections, rules)

        def reset_stream(self):
            if self._request is not None and not self._request.closed:
                raise RuntimeError('Cannot reset an active projected history request')
            self.predictor = self.new_predictor()
            self.state = self.predictor.state
            self.completed_requests = {}
            self._request = None

    with ExitStack() as scopes:
        scopes.enter_context(algorithm.installed())
        scopes.enter_context(patch.object(algorithm, 'scheduling_order', wildchat_ready_cpu.scheduling_order))
        scopes.enter_context(patch.object(paper1600_sealed_bank, 'load_banks', load_banks))
        scopes.enter_context(patch.object(paper1600_model, 'StreamHistory26', ProjectedHistory))
        yield


@contextmanager
def collect_smoke(ctx):
    """Capture actual norm inputs and the already delivered branches in short smokes."""
    from .adapters import hidden_input
    from .coarse1000_layer1_eval import Request26
    from .local_prefetch_13g_runtime import _step
    from .paired_residual_replay import bitwise_equal

    audit = SimpleNamespace(anchors={}, predictions={}, tokens={})
    first, finish = Request26.first, Request26.finish_token

    def capture(target):
        def before_norm(_module, args, kwargs):
            step = _step(ctx.sink._bound().observer)
            if step is not None:
                key = step, target
                base.require(key not in audit.anchors, 'Repeated native smoke anchor')
                audit.anchors[key] = hidden_input(args, kwargs).detach().cpu().reshape(-1)
        return before_norm

    def checked_first(request, target, z):
        key = request.step, target
        base.require(key in audit.anchors and bitwise_equal(z.reshape(-1), audit.anchors[key]),
                     f'Reconstructed CPU z differs from the real model norm input at {key}')
        result = first(request, target, z)
        audit.predictions[key] = result
        return result

    def capture_token(request):
        audit.tokens[request.step] = (request.current['e', 0].clone(),
                                      request.a.clone(), request.m.clone())
        return finish(request)

    with ExitStack() as scopes:
        for target in range(2, 27):
            hook = ctx.modules[target-1][3].register_forward_pre_hook(capture(target), with_kwargs=True)
            scopes.callback(hook.remove)
        scopes.enter_context(patch.object(Request26, 'first', checked_first))
        scopes.enter_context(patch.object(Request26, 'finish_token', capture_token))
        yield audit


def verify_smoke_request(ctx, audit, record, result):
    import numpy as np
    import torch

    from . import paired_residual_replay as replay

    state = ctx.cpu_history
    if not hasattr(state, '_smoke_reference'):
        state._smoke_reference = state.new_predictor()
    predictor = state._smoke_reference
    steps = result['decode_steps']
    base.require(set(audit.tokens) == set(range(steps)) and steps == 8
                 and len(audit.anchors) == len(audit.predictions) == 25*steps, 'Incomplete real smoke trace')
    tokens = [audit.tokens[i] for i in range(steps)]
    e, a, m = (torch.stack(parts) for parts in zip(*tokens, strict=True))
    with torch.inference_mode():
        expected = replay.replay(predictor, dict(record, n_decode=steps),
            dict(a=a[:, 1:], ffn=m[:, 1:], dense_m0=m[:, 0]),
            dict(embedding=e, attention_a0=a[:, 0]), audit=True)['events']
    keys = ('ids', 'schedule_ids', 'prediction_scores', 'candidate', 'source', 'publish_seq',
            'score', 'fallback_reason', 'raw_candidates', 'valid_candidates', 'legal_publish_cutoff',
            'scale', 'projected_fallback')
    sent = {(entry['step'], entry['target']): entry for entry in result['gate_events']}
    for i, reference in enumerate(expected):
        key = i//25, 2+i%25
        got, sink = audit.predictions[key], sent[key]
        base.require(all(got[field] == reference[field] for field in keys)
                     and torch.equal(got['query_keys'], reference['query_keys'])
                     and tuple(got['ids']) == tuple(sink['predicted_ids'])
                     and tuple(got['schedule_ids']) == tuple(sink['ranked_prediction_ids']),
                     f'Real predicted history, key, scores or scheduled IDs differ from CPU replay at {key}')
    live = state.state
    shadow = predictor.state
    base.require(live.sequence == shadow.sequence and live.lru_slots == shadow.lru_slots
                 and live.coordinates == shadow.coordinates
                 and all(np.array_equal(live.fine[key][:, live.lru_slots] if key.startswith('keys_')
                                        or key == 'flags' else live.fine[key][list(live.lru_slots)],
                                        shadow.fine[key][:, shadow.lru_slots] if key.startswith('keys_')
                                        or key == 'flags' else shadow.fine[key][list(shadow.lru_slots)])
                         for key in live.fine)
                 and np.array_equal(live.fine_delta[:, live.lru_slots], shadow.fine_delta[:, shadow.lru_slots]),
                 'Live fine history or its projected contributions diverged from real-branch replay')
    return len(expected)


def forecast_counts(record, result):
    labels = record['expert_ids'].tolist()
    good, exact, events, late = 0, 0, 0, 0
    for pred in result['prediction_events']:
        if pred['step'] == 0:
            continue
        hit = len(set(pred['ids']).intersection(labels[pred['step']][pred['layer']-1]))
        events += 1
        good += hit
        exact += hit == 6
    for row in result['gate_events']:
        late += row['deadline_passed']
    return dict(quality_events=events, recall_hits=good, exact_sets=exact, late_predictions=late)


def run_local(ctx, layout, plan, cap, move, monitor, record, metadata, maximum, runner, *, smoke):
    with collect_smoke(ctx) if smoke else nullcontext() as audit:
        result = base.local_request(ctx, layout, plan, cap, move, monitor, record, metadata, maximum, runner)
    result['_forecast_counts'] = forecast_counts(record, result)
    result['_smoke_predictions'] = verify_smoke_request(ctx, audit, record, result) if smoke else 0
    return result


def worker(path):
    from paper80_v2.resident import _derive
    from . import idle_twoahead_worker as original, paired_residual_live as control

    # Keep stock request timing, token/router checks, setup, memory guard and drain.
    # Historical forecast equality is intentionally replaced with a new-variant smoke.
    request_row = _derive(original.request_row, (
        ("'stop_reason', 'prediction_sha256'):", "'stop_reason'):"),
    ))

    def measured_row(index, row, result, observed, phase, reference, layer_rows):
        data = request_row(index, row, result, observed, phase, reference, layer_rows)
        data.update(result.get('_forecast_counts', dict(quality_events=0, recall_hits=0,
                                                       exact_sets=0, late_predictions=0)))
        data['prediction_smoke_count'] = result.get('_smoke_predictions', 0)
        return data

    install_old = "            scopes.enter_context(history.installed(Path(cfg['bank_root']), cfg['coarse'], cfg['fine'],\n                                                   cfg['attention_percent'], guard))"
    predict_old = """                with predictor.installed(ctx, publish) if more else nullcontext() as previews:
                    result = base.local_request(ctx, layout, plan, cap, move, monitor, record, meta,
                                                maximum, handles['runner'])
                    if previews is not None:
                        previews.verify(result['decode_steps'])
                        preview_events = previews.events"""
    run = _derive(original.worker, (
        ("    from . import (cache_followup_history as history, idle_twoahead_diagnose as diagnose,",
         "    from . import (idle_twoahead_diagnose as diagnose,"),
        ("for component in (core, matcher, live, batch, resident):",
         "for component in (core, live, batch, resident):"),
        (install_old, "            scopes.enter_context(projected_history(cfg, guard))"),
        (predict_old, "                result = run_local(ctx, layout, plan, cap, move, monitor, record, meta,\n"
                      "                                   maximum, handles['runner'], smoke=phase=='smoke' and not warming)"),
        ("f'idle2_{phase}_{arm.lower()}_r{round_no}'", "f'paired_residual_{phase}_{arm.lower()}_r{round_no}'"),
        ("                     attention_percent=cfg['attention_percent'])",
         "                     attention_percent=cfg['attention_percent'],\n"
         "                     predictor=cfg['predictor'] if local else None)\n"
         "        setup['prior']['history'] = 'residual64_projected, 384+64' if local else 'none'"),
    ), control=control, projected_history=projected_history, run_local=run_local, request_row=measured_row)
    run(path)
