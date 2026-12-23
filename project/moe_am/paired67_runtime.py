"""One causal residual match per pair, with an additional seventh far offer."""

from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import first_layer_prefetch_runtime as first, paper1600_live, paper1600_local
from .cache_followup_live import require
from .common import read_json, sha_file

ANCHORS = tuple(range(1, 27, 2))
TARGETS = tuple(range(1, 27))


def cumulative_pairs(m, a):
    """Use both outputs from the same historical row, independently per pair."""
    pair = m.float() + a.float()
    if pair.shape[-2:] != (26, 2048):
        raise ValueError('Expected one branch pair for each physical MoE layer')
    grouped = pair.unflatten(-2, (13, 2))
    grouped[..., 1, :].add_(grouped[..., 0, :])
    return pair


def residual_bank(bank, build, embedding, gate, guard):
    from . import paired_residual_replay as replay

    construct = _derive(replay.residual_bank, (
        ('    z = zero',
         "    key, valid, _ = _normalized_projected(gate, 1, zero, 64)\n"
         "    if not valid.all():\n"
         "        raise ValueError('Invalid coarse z0 key')\n"
         "    keys_a[0] = keys_m[0] = key\n"
         "    z = zero"),
    ))
    return construct(bank, build, embedding, gate, guard)


@contextmanager
def history(config, rank, guard):
    import numpy as np
    import torch

    from . import history_bank_capacity as capacity, paired_residual_speed_core as core
    from . import paired_residual_live_runtime as retained, paper1600_model, paper1600_sealed_bank

    native = retained.load_native(config['extension'])
    calibration = config['calibration_path']
    require(sha_file(calibration) == config['calibration_sha256'], 'Frozen confidence rules changed')
    variant = core.Variant('residual', 64, projected=True)
    old_rules = read_json(calibration)[variant.name]
    require(len(old_rules) == 25, 'Expected 25 retained rules for targets 2–26')
    rules = ((float('-inf'), 1.), *(tuple(r) for r in old_rules))
    ranked = read_json(capacity.previous.SELECTION)['representatives']
    saved_bank = paper1600_sealed_bank.load_banks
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

    class History(core.History):
        def __init__(self, bank, dots, coarse_delta, projector):
            super().__init__(variant, bank, dots, coarse_delta=coarse_delta,
                             token_projector=projector, observe=False)
            self.fine_delta = np.empty((26, self.capacity, 64), dtype=np.float32)
            self.zero_delta = torch.zeros((), device='cpu', dtype=torch.float32)

        def score_eligible(self, source, layer, qa, qm, legal, previous):
            # The first anchor is a real z0 key as well, including at online commit.
            if layer:
                return super().score_eligible(source, layer, qa, qm, legal, previous)
            bank = self.coarse if source == 'coarse' else self.fine
            out = self._work[source]['score']
            self.dots.single(bank['keys_a'][0], qa, 64, out)
            return out

        def commit(self, record, coordinate, **kwargs):
            result = super(core.History, self).commit(record, coordinate, **kwargs)
            if result['action'] == 'insert':
                m = torch.from_numpy(record['m'][:26]).view(torch.bfloat16)
                a = torch.from_numpy(record['a'][1:27]).view(torch.bfloat16)
                self.fine_delta[:, result['slot']] = self.token_projector.project(
                    cumulative_pairs(m, a), self.zero_delta).numpy()
            return result

        def contribution(self, target, match):
            bank = self.coarse_delta if match['source'] == 'coarse' else self.fine_delta
            return torch.from_numpy(bank[target-1, match['row']])

    class Predictor(core.Predictor):
        predict = _derive(core.Predictor.predict, (
            ('self.rules[target-2]', 'self.rules[target-1]'),
            ('projected_fallback=projected_fallback)', 'projected_fallback=projected_fallback, winner=selected)'),
        ))

        def far(self, target, z, near):
            base = self.projections[target].base(z)
            winner = near['winner']
            scale = near['scale'] if winner is not None and not near['projected_fallback'] else 0.
            delta = self.state.contribution(target, winner) if scale else base
            ids, scores, extra = rank(base, delta, scale, 1)
            if ids is None:
                # Reuse the same uncompensated anchor on a nonfinite projection.
                ids, scores, extra = rank(base, base, 0., 1)
                if ids is None:
                    raise ValueError('Nonfinite real anchor has no valid forecast')
                reason, candidate = 'nonfinite_projected_far', None
            else:
                reason, candidate = near['fallback_reason'], near['candidate'] if scale else None
            return dict(ids=ids.tolist(), prediction_scores=scores.tolist(), extra=extra,
                        candidate=candidate, fallback_reason=reason)

    class StreamHistory(paper1600_local.StreamHistory26):
        def __init__(self, arrays, coordinates, context, *, lease=None, scored_module=None, bindings=None):
            require(len(coordinates) == 1000 and source['selection'] == bindings['coarse_sha256']
                    and scored_module is not None, 'Wrong coarse history for the paired comparison')
            bank = capacity.prefix(arrays, coordinates, ranked, config['coarse'])
            self.gate, self.module, self.provider = context
            self.context = context
            self.scored_module, self.lease = scored_module, lease
            self.bindings = dict(bindings, followup_capacity=[config['coarse'], config['fine']],
                                 attention_percent=config['attention_percent'], predictor='paired67_residual64')
            with torch.inference_mode():
                self.arrays, rows = residual_bank(bank, source['build'], source['embedding'],
                                                  core.AnchorGate(self.gate), guard)
                self.coordinates = tuple(rows)
                self.coarse_ids = frozenset(r['request_id'] for r in rows)
                self.projections = {l: native.Projection(*self.gate.layers[l], list(range(64)), False)
                                    for l in TARGETS}
                gammas, weights = zip(*(self.gate.layers[l] for l in TARGETS), strict=True)
                self.projector = native.TokenContributions(gammas, weights)
                a = torch.from_numpy(self.arrays['values_a']).view(torch.bfloat16)
                m = torch.from_numpy(self.arrays['values_m']).view(torch.bfloat16)
                pairs = cumulative_pairs(m[:, :26], a[:, 1:27])
                zero = pairs.new_zeros(())
                self.coarse_delta = np.stack([self.projections[l].contribution(
                    pairs[:, l-1], zero).numpy() for l in TARGETS])
                require(np.isfinite(self.coarse_delta).all(), 'Coarse projected increments are nonfinite')
            self.dots = native.DotProducts(*self.provider)
            self._request = None
            self.reset_stream()

        def reset_stream(self):
            if self._request is not None and not self._request.closed:
                raise RuntimeError('Previous request still owns fine history')
            self.state = History((self.arrays, self.coordinates), self.dots, self.coarse_delta, self.projector)
            self.predictor = Predictor(self.state, (*self.context, self.scored_module),
                                       native, self.projections, rules)
            self._request = None
            self.completed_requests = {}

    with core.installed(), patch.object(paper1600_sealed_bank, 'load_banks', load_banks), \
            patch.object(paper1600_model, 'StreamHistory26', StreamHistory):
        yield


def store_real_key(request, target, z):
    request.guard()
    if (target % 2 or target != len(request.predicted)+1 or request.step is None
            or ('a', target-1) not in request.current or ('m', target-2) not in request.current):
        raise ValueError('Real history update was reordered or incomplete')
    proj = request.predictor.projections[target]
    keys, valid, zero = proj.residual_key(proj.base(z))
    offset = target-1
    request.ka[offset], request.km[offset] = keys.numpy()
    request.valid[offset], request.zero[offset] = valid, zero
    request.predicted.add(target)


def publish(sink, target, value):
    from .wildchat_ready_cpu import scheduling_order

    ids, scores = value['ids'], value['prediction_scores']
    order = (*scheduling_order(ids, scores), *value.get('extra', ()))
    sink.sink(dict(request_id=sink.request_id, decode_step=sink.step, target_layer=target,
                   schedule_ids=order, prediction_scores=scores,
                   candidate=value['candidate'], fallback_reason=value['fallback_reason']), ids)


def deliver_pair(sink, target, z):
    near = sink.inner.first(target, z)
    publish(sink, target, near)
    far_start = perf_counter_ns()
    predictor = sink.inner.predictor
    far = predictor.far(target+1, z, near)
    publish(sink, target+1, far)
    near['far_core_ns'] = perf_counter_ns() - far_start
    if hasattr(predictor, 'audit_pairs') and near['winner'] is not None:
        import torch
        winner = near['winner']
        accumulated = None
        for layer, forecast in ((target, near), (target+1, far)):
            m, a = predictor.state.values(winner, layer)
            pair = torch.from_numpy(m).view(torch.bfloat16).float() + torch.from_numpy(a).view(torch.bfloat16).float()
            accumulated = pair if accumulated is None else accumulated + pair
            if forecast['candidate'] is not None:
                predictor.audit_pairs[sink.step, layer] = accumulated, near['scale']
    return near


def packet_scope():
    loop = _derive(first.run_packets, (
        ('                    else:\n                        if (p.step, target) in self._seen:',
         '                    elif target % 2 == 0:\n'
         '                        store_real_key(self.predictor.inner, target, p.z)\n'
         '                        self._next_target += 1\n'
         '                    else:\n'
         '                        if (p.step, target) in self._seen:'),
        ('value = self.predictor.first(target, p.z);ready = time.perf_counter_ns()',
         'value = deliver_pair(self.predictor, target, p.z);ready = time.perf_counter_ns()'),
        ("fallback_reason=value.get('fallback_reason')))",
         "fallback_reason=value.get('fallback_reason'), far_core_ns=value['far_core_ns']))"),
    ), store_real_key=store_real_key, deliver_pair=deliver_pair)
    return contextmanager(_derive(first.installed.__wrapped__, (
        ('@contextmanager\n', ''),
        ('    from .first_layer_prefetch_core import CombinedHistory\n', ''),
        ('ctx.cpu_history = CombinedHistory(old_history, ctx.first_history)', 'ctx.cpu_history = old_history'),
    ), FirstArenaView=paper1600_local.DirectFirstArenaView, run_packets=loop))


def run(ctx, *args, maximum, **kwargs):
    model_runner = paper1600_live.prepare_local_runner()
    with patch.object(paper1600_local, '_adapt_first_layer_scope', packet_scope), paper1600_local.installed(ctx):
        result = model_runner(ctx, *args, **kwargs, mode='background', maximum=maximum,
                              reference=None, audit=False)
    ctx.cpu_history.retire_request(args[-2], result['decode_steps'])
    return result
