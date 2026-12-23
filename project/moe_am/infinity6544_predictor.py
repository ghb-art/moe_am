"""The existing projected 6544 predictor, fed by per-group true BF16 inputs."""
from contextlib import contextmanager
from types import SimpleNamespace
from time import perf_counter_ns

from .common import read_json, sha_file
from .warm_block_handoff import ANCHORS, CAPS


@contextmanager
def load_predictor(config, model_path, guard, budget, rows):
    import numpy as np
    import torch

    from . import history_bank_capacity as capacity
    from . import paired_residual_6544_runtime as grouped
    from . import paired_residual_replay as replay
    from . import paired_residual_speed_core as algorithm
    from .coarse_replay import context
    from .paired_residual_live_runtime import load_native
    from .paper1600_sealed_bank import load_banks
    from .wildchat_ready_cpu import load as load_scored

    native = load_native(config['extension'])
    variant = algorithm.Variant('residual', 64, projected=True)
    rules_file = config['calibration_path']
    if (len(ANCHORS) != 7 or tuple(CAPS) != (6, 5, 4, 4)
            or sha_file(rules_file) != config['calibration_sha256']):
        raise ValueError('Frozen 6544 definition changed')
    rules = tuple(tuple(rule) for rule in read_json(rules_file)[variant.name])

    class History(algorithm.History):
        selected = None

        def match(self, *args, **kwargs):
            self.selected = super().match(*args, **kwargs)
            return self.selected

    with algorithm.installed():
        with torch.inference_mode(), load_banks(guard=guard, budget=budget) as (loaded, build, _, _, embedding):
            arrays, coords, _ = loaded['candidate']
            order = read_json(capacity.previous.SELECTION)['representatives']
            bank = capacity.prefix(arrays, coords, order, 384)
            wanted_groups = {r['document_group'] for r in rows}
            wanted_ids = {r['id'] for r in rows}
            if any(c['request_id'] in wanted_ids or c['document_group'] in wanted_groups for c in bank[1]):
                raise ValueError('Evaluation stream overlaps the 384 coarse representatives')
            gate, matcher, blas = context(str(model_path))
            arrays, coords = replay.residual_bank(bank, build['traces'], embedding,
                                                  algorithm.AnchorGate(gate), guard)
            projections = {layer: native.Projection(*gate.layers[layer], list(range(64)), False)
                           for layer in replay.LAYERS}
            gammas, weights = zip(*(gate.layers[layer] for layer in replay.LAYERS), strict=True)
            projector = grouped.GroupContributions(native.TokenContributions(gammas, weights))
            values_m = torch.from_numpy(arrays['values_m']).view(torch.bfloat16)
            values_a = torch.from_numpy(arrays['values_a']).view(torch.bfloat16)
            delta = grouped.coarse_contributions(projections, values_m, values_a, projector.zero)
            if len(rules) != 25 or not np.isfinite(delta).all():
                raise ValueError('Missing calibration or invalid coarse contribution')
            state = History(variant, (arrays, coords), native.DotProducts(*blas),
                            coarse_delta=delta, token_projector=projector, observe=False)
            predictor = algorithm.Predictor(state, (gate, matcher, blas, load_scored()),
                                            native, projections, rules)
            del bank, loaded, build, embedding, values_m, values_a
        yield predictor


class Request:
    def __init__(self, predictor, row, publish, smoke=False):
        from .coarse1000_layer1_eval import Request26

        self.request = Request26(predictor.state, predictor, row)
        self.publish = publish
        self.z = None
        self.smoke = smoke
        self.residual_checks = 0
        self.commits = 0
        self.anchor_core_ns = []
        self.commit_ns = 0
        self.forecasts = []

    def _check_z(self, expected):
        from .paired_residual_replay import bitwise_equal

        if expected is not None:
            if not bitwise_equal(self.z, expected):
                raise ValueError('Reconstructed BF16 residual differs from true MoE-Infinity norm input')
            self.residual_checks += 1

    def _forecast(self, event):
        ranked = tuple(event['ranked_ids'])
        target = event['target']
        self.publish(event['step'], target, ranked)
        if self.smoke:
            self.forecasts.append((event['step'], target, ranked))

    def _fill_keys(self, target):
        request = self.request
        old = ('e', 0) if target == 1 else ('m', target - 2)
        match = request.predictor.native.match(
            target, request.current['a', target - 1], request.current[old], 0)
        keys = match.keys.numpy()
        row = target - 1
        request.ka[row], request.km[row] = keys
        request.valid[row] = tuple(bool(x) for x in match.valid)
        request.zero[row] = tuple(bool(x) for x in match.zero)

    def _anchor(self, target):
        from .paired_residual_6544_runtime import after_anchor

        req = self.request
        start = perf_counter_ns()
        first = req.first(target, self.z)
        self.anchor_core_ns.append(perf_counter_ns() - start)
        first['group_anchor'] = self.z
        self._forecast(dict(step=req.step, target=target, ranked_ids=first['schedule_ids']))
        selected = req.state.selected
        req.state.selected = None
        session = SimpleNamespace(state=req.state, events=[], publish=self._forecast,
                                  _pending=(req.id, req.step, target, req.state.sequence, selected))
        after_anchor(session, req, target, first)
        # The original policy records empty deeper forecasts when an anchor fails.
        for event in session.events:
            if not event['ranked_ids']:
                self._forecast(event)

    def consume(self, step, anchor, buffer, audit=None):
        """Groups carry m/a pairs from the previous anchor up to the current one."""
        req = self.request
        if anchor is None:
            started = perf_counter_ns()
            req.reveal('m', 25, buffer[52])
            req.reveal('a', 26, buffer[53])
            req.finish_token()
            self.commits += 1
            self.commit_ns += perf_counter_ns() - started
            self.z = None
            return
        if anchor == 2:
            req.begin_token(step)
            req.reveal('e', 0, buffer[0])
            req.reveal('a', 0, buffer[1])
            self.z = req.current['e', 0] + req.current['a', 0]
            self._check_z(None if audit is None else audit[0])
            req.predicted.add(1)
            earlier = [1]
            start = 2
        else:
            earlier = list(range(anchor - 3, anchor))
            start = anchor - 3
        for target in range(start, anchor + 1):
            m, a = buffer[2 * target - 2], buffer[2 * target - 1]
            req.reveal('m', target - 2, m)
            req.reveal('a', target - 1, a)
            self.z = (self.z + m) + a
            self._check_z(None if audit is None else audit[target - 1])
            if target < anchor:
                req.predicted.add(target)
        self._anchor(anchor)
        for target in earlier:
            self._fill_keys(target)

    def close(self):
        self.request.end_request()
