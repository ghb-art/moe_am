"""Strict p75 admission; retain the original six-ID CPU consumer and H2D policy."""
from contextlib import contextmanager
import ast
import inspect
import textwrap


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def selection(ids, metadata):
    """Validate forecasts separately from the variable-size prefetch set."""
    require(len(ids) == len(set(ids)) == 6 and all(type(e) is int and 0 <= e < 64 for e in ids),
            'The CPU forecast consumer still requires the original Top6')
    candidates = metadata.get('p75_ids')
    if candidates is None:
        return list(ids), 'top6'
    require(isinstance(candidates, (list, tuple)) and 0 <= len(candidates) <= 16
            and len(candidates) == len(set(candidates))
            and all(type(e) is int and 0 <= e < 64 for e in candidates), 'Invalid strict-p75 candidates')
    scores = metadata.get('p75_scores')
    threshold = metadata.get('p75_threshold')
    import math
    require(isinstance(scores, (list, tuple)) and len(scores) == len(candidates)
            and isinstance(threshold, (int, float)) and math.isfinite(threshold)
            and all(math.isfinite(s) and s > threshold for s in scores)
            and all((-scores[i], candidates[i]) <= (-scores[i+1], candidates[i+1])
                    for i in range(len(scores)-1)), 'p75 probability/threshold/ranking differs')
    return list(candidates), 'p75'


@contextmanager
def installed(k):
    require(k in (6, 16), 'Only frozen Top6 and all strict-p75 candidates')
    from . import cpu_background_runtime as runtime
    from .prefetch_full_policy import installed as original
    with original(k=6, pipeline=True, score_order=True) as metrics:
        base = runtime.BackgroundArbiter
        class Arbiter(base):
            def submit(self, metadata, ids):
                eligible, kind = selection(ids, metadata)
                require((kind == 'p75') == (k == 16), 'Prediction/admission policy mismatch')
                with self.condition:
                    # The existing six-ID delivery validates ownership and wakes
                    # the copy actor only after this same RLock is released.
                    super().submit(metadata, ids)
                    key = metadata['decode_step'], metadata['target_layer']
                    record = self.events[key]
                    for expert in ids:
                        self.pending.pop((*key, expert), None)
                    record.update(forecast_ids=list(ids), predicted_ids=tuple(sorted(eligible)),
                        ranked_prediction_ids=tuple(eligible), prefetch_top_k=k,
                        candidate_policy=kind, candidate_count=len(eligible),
                        p75_threshold=metadata.get('p75_threshold'),
                        p75_scores=metadata.get('p75_scores'))
                    record['actions'] = {}
                    if record['deadline_passed']:
                        record['actions'] = {e: 'late_prediction' for e in eligible}
                    else:
                        for expert in eligible:
                            self.pending[*key, expert] = record
                    self.condition.notify()
        metrics.update(prefetch_top_k=k, candidate_policy='p75' if k == 16 else 'top6',
                       all_candidates_eligible=True, time_budget_clipping=False)
        runtime.BackgroundArbiter = Arbiter
        try:
            yield metrics
        finally:
            runtime.BackgroundArbiter = base


def sink_function():
    """Only pass newly computed p75 metadata; still deliver six forecast IDs."""
    from .prefetch_multihop_live import MultiHopSink
    original = MultiHopSink.advance
    source = textwrap.dedent(inspect.getsource(original))
    before = 'distance=value[\'distance\'], max_lead=self.max_lead), ids)'
    after = ('distance=value[\'distance\'], max_lead=self.max_lead, '
             'p75_ids=value.get(\'p75_ids\'), p75_scores=value.get(\'p75_scores\'), '
             'p75_threshold=value.get(\'p75_threshold\')), ids)')
    require(source.count(before) == 1, 'Original causal sink metadata boundary changed')
    changed = source.replace(before, after, 1)
    require(ast.dump(ast.parse(changed.replace(after, before, 1))) == ast.dump(ast.parse(source)),
            'p75 metadata adapter changed the causal sink')
    namespace = dict(original.__globals__)
    exec(compile(changed, __file__+'<p75-metadata-only>', 'exec'), namespace)
    return namespace['advance']


@contextmanager
def delivery():
    from .prefetch_multihop_live import MultiHopSink
    previous = MultiHopSink.advance
    MultiHopSink.advance = sink_function()
    try:
        yield
    finally:
        MultiHopSink.advance = previous
