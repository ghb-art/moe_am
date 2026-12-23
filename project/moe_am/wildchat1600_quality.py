"""Score baseline predictors in a separate BF16 routing run."""

from types import MethodType

from paper80_v2.resident import _derive

from .grouped_budget_compare import forecast_quality
from .wildchat_predictor_accuracy import per_request
from .wildchat_predictor_probe import PredictorProbe


def entry_slot(access, occupied):
    """Fill empty rows first, then use the author's least-accessed replacement."""
    return occupied if occupied < len(access) else int(access.argmin())


score_candidates = _derive(forecast_quality, ((
    'len(ids) not in (0, width)', 'len(ids) > width',
),))


class ScoreProbe(PredictorProbe):
    def __init__(self, model, family, history=()):
        super().__init__(model, family, history)
        if family == 'qwen':
            observed = _derive(type(self.eam).predict, ((
                'expert_matrix[l] + 1e-8', 'expert_matrix[l] + (expert_matrix[l] > 0) * 1e-8',
            ),))
            self.eam.predict = MethodType(observed, self.eam)

    def put(self, method, layer, ids):
        if method == 'infinity':
            point = self.step, layer
            if point in self.forecasts[method] or len(ids) > self.width or len(set(ids)) != len(ids):
                raise ValueError('Invalid supported EAM candidates')
            self.forecasts[method][point] = tuple(ids)
        else:
            super().put(method, layer, ids)

    route = _derive(PredictorProbe.route, ((
        '        ranked = self.eam.ranked_candidates(matrix, next_layer)[:self.width]\n'
        "        self.put('infinity', next_layer, [idx for idx, _ in ranked])",
        '        ranked = self.eam.ranked_candidates(matrix, next_layer)\n'
        "        self.put('infinity', next_layer, [idx for idx, value in ranked if value > 1e-8][:self.width])",
    ),))

    finish = _derive(PredictorProbe.finish, ((
        '    index = self.tracer.capacity\n'
        "    # The fixed 80-request cohort fits the author's 1,000-request store.\n",
        '    index = entry_slot(self.tracer.collection_access, self.tracer.capacity)\n',
    ), (
        '    self.tracer.capacity = index + 1\n'
        '    self.tracer.trace_collection = self.collection[:index + 1]',
        '    self.tracer.capacity = min(len(self.collection), self.tracer.capacity + 1)\n'
        '    self.tracer.trace_collection = self.collection[:self.tracer.capacity]',
    )), entry_slot=entry_slot, forecast_quality=score_candidates)

    def summarize(self, steps, runtime_routes):
        expected = [[row[layer] for layer in self.layers] for row in self.truth]
        actual = [[row[layer] for layer in self.layers] for row in runtime_routes]
        if expected != actual:
            raise ValueError('The score probe did not see the actual native Top-k')
        scores = self.finish(steps)
        return {name: per_request(score, self.layers[-1], self.width) for name, score in scores.items()}
