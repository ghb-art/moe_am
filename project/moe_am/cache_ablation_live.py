"""Small cache-reuse ablation over the original GSM8K CPU predictor.

This adapter changes logical expert residency, not the prediction mathematics.
The retained native model, history, incremental53 transport and request timing
remain in cpu_background_live.  Importing this module launches no work.
"""
from contextlib import contextmanager
import time


ARMS = ('lru_demand', 'lru_prefetch', 'one_shot_demand', 'one_shot_prefetch')


def arm_properties(arm):
    if arm not in ARMS:
        raise ValueError('Unknown cache reuse ablation arm')
    return dict(prefetch=arm.endswith('_prefetch'), no_reuse=arm.startswith('one_shot_'))


def _step(observer):
    if getattr(observer, 'phase', None) != 'decode':
        return None
    value = getattr(observer, 'step', None)
    if value is None:
        value = observer.calls-2
    if type(value) is not int or not 0 <= value < 64:
        raise RuntimeError('Invalid actual decode epoch')
    return value


class BoundaryTracker:
    """Uniform model-thread boundaries, including the two ordinary LRU arms."""
    def __init__(self, ctx, *, no_reuse):
        self.ctx, self.no_reuse = ctx, bool(no_reuse)
        self.cache = None
        self.steps = []
        self.layers = []

    def _cache(self):
        context = vars(self.ctx.model).get('_gamma_13g_lru_context')
        if context is None or not context.entered:
            raise RuntimeError('Actual model expert context is absent')
        cache = context.cache
        if self.cache is None:
            self.cache = cache
        elif cache is not self.cache:
            raise RuntimeError('One request changed logical cache owner')
        return cache

    def begin(self, observer):
        step = _step(observer)
        if step is None:
            return
        cache = self._cache()
        if self.steps and step != self.steps[-1]+1 or not self.steps and step != 0:
            raise RuntimeError('Decode cache epochs are not contiguous')
        self.steps.append(step)
        method = getattr(cache, 'begin_decode', None)
        if self.no_reuse != callable(method):
            raise RuntimeError('Selected cache reuse policy differs from the arm')
        if method is not None:
            method(step)

    def after_layer(self, observer, layer):
        step = _step(observer)
        if step is None:
            return
        if not self.steps or self.steps[-1] != step:
            raise RuntimeError('Expert layer ran outside its current decode epoch')
        expected = (step, 1) if not self.layers else (
            (self.layers[-1][0]+1, 1) if self.layers[-1][1] == 26
            else (self.layers[-1][0], self.layers[-1][1]+1))
        if (step, layer) != expected:
            raise RuntimeError('Actual expert layers are missing or reordered')
        self.layers.append((step, layer))
        method = getattr(self._cache(), 'finish_decode_layer', None)
        if self.no_reuse != callable(method):
            raise RuntimeError('Missing one-shot expert retirement boundary')
        if method is not None:
            # Full native MLP output is ready for enqueue. All routed experts
            # have released their leases with model-stream completion fences.
            method(layer, step)

    def summary(self, steps):
        if self.steps != list(range(steps)) or len(self.layers) != 26*steps:
            raise RuntimeError('Incomplete actual model cache-boundary coverage')
        audit = getattr(self.cache, 'ablation_audit', None)
        policy = audit() if callable(audit) else {}
        return dict(decode_boundary_calls=len(self.steps), layer_retirement_boundaries=len(self.layers),
            no_cross_token_reuse=self.no_reuse, policy=policy,
            scope='Full native MLP-exit retirement; retains in-flight copy and compute fences')


@contextmanager
def boundary_scope(ctx, *, no_reuse):
    """Add the same26 lightweight MLP hooks to every arm, then remove them.

    Root observer hooks already define real prefill/decode; subclassing their
    existing callbacks avoids an extra, independently ordered root hook.
    """
    from . import cpu_background_actor as background
    from . import history_live_b as pure
    old_background, old_pure = background.PublishObserver, pure.PureDecodeObserver
    tracker = BoundaryTracker(ctx, no_reuse=no_reuse)

    class Boundaries:
        def _install_ablation_hooks(self):
            self._ablation_handles = []
            try:
                for layer in range(1, 27):
                    def post(_module, _args, _output, *, physical_layer=layer):
                        tracker.after_layer(self, physical_layer)
                    self._ablation_handles.append(ctx.modules[layer][2].register_forward_hook(post))
                if getattr(self, '_expected_hooks', None) is not None:
                    from .local_single_no_clone import _hook_snapshot
                    self._expected_hooks = _hook_snapshot(self.model)
            except BaseException:
                self._remove_ablation_hooks()
                raise

        def _remove_ablation_hooks(self):
            for handle in getattr(self, '_ablation_handles', ()):
                handle.remove()
            self._ablation_handles = []
            if getattr(self, '_expected_hooks', None) is not None:
                from .local_single_no_clone import _hook_snapshot
                self._expected_hooks = _hook_snapshot(self.model)

        def __enter__(self):
            value = super().__enter__()
            self._install_ablation_hooks()
            return value

        def __exit__(self, *args):
            self._remove_ablation_hooks()
            return super().__exit__(*args)

    class PrefetchObserver(Boundaries, old_background):
        def _pre(self, module, args, kwargs):
            result = super()._pre(module, args, kwargs)
            tracker.begin(self)
            return result

    class DemandObserver(Boundaries, old_pure):
        def pre(self, module, args, kwargs):
            result = super().pre(module, args, kwargs)
            tracker.begin(self)
            return result

    background.PublishObserver, pure.PureDecodeObserver = PrefetchObserver, DemandObserver
    try:
        yield tracker
    finally:
        background.PublishObserver, pure.PureDecodeObserver = old_background, old_pure
        tracker.ctx = None


def verify_prediction_events(events, reference, steps):
    expected = {(t, layer) for t in range(steps) for layer in range(2, 27)}
    observed = set()
    for row in events:
        key = row['step'], row['layer']
        if key not in expected or key in observed:
            raise ValueError('Prediction event missing, repeated, or outside this request')
        wanted = reference[key]
        if (set(row['ids']) != set(wanted['predicted_experts'])
                or row['candidate'] != wanted['candidate']
                or row['fallback_reason'] != wanted['fallback_reason']):
            raise ValueError('Original one-layer CPU prediction changed')
        for name in ('intermediate_candidate', 'intermediate_fallback_reason'):
            if row.get(name) != wanted.get(name):
                raise ValueError('Original one-layer intermediate result changed')
        observed.add(key)
    if observed != expected:
        raise ValueError('Incomplete original one-layer prediction coverage')
    return len(observed)


def verify_transfer_records(records):
    if not records:
        raise ValueError('Actual expert copy records are missing')
    if any(row.get('completion_event_count') != 2 for row in records):
        raise ValueError('All arms must use the same two completion Events per copy')
    return sum(row.get('phase') == 'decode' for row in records)


def run_request(ctx, layout, plan, cap, move, guard, record, metadata, *, arm,
                maximum, reference=None, audit=False):
    """Run the retained real model once, including drain and CPU ID delivery."""
    from .cpu_background_live import run as original
    from .cpu_incremental_live_audit import installed as evaluator_audit
    properties = arm_properties(arm)
    if properties['prefetch'] and reference is None:
        raise ValueError('A sealed original CPU prediction reference is required')
    wall = time.perf_counter_ns()
    with boundary_scope(ctx, no_reuse=properties['no_reuse']) as boundaries, \
            evaluator_audit(record, enabled=audit and properties['prefetch']):
        result = original(ctx, layout, plan, cap, move, guard, record, metadata,
            mode='background' if properties['prefetch'] else 'demand', maximum=maximum,
            reference=reference, audit=audit)
        finished = time.perf_counter_ns()
        result['cache_reuse_audit'] = boundaries.summary(result['decode_steps'])
    result.update(arm=arm, actual_trial_wall_ms=(finished-wall)/1e6,
        common_boundary_hooks_per_layer=1, prediction_reference_verified=False,
        native_generation_verified=True, native_routes_verified=True,
        native_expert_ids=record['expert_ids'][:result['decode_steps']].tolist())
    result['decode_physical_copies'] = verify_transfer_records(result['transfers'])
    steps = result['decode_steps']
    if properties['no_reuse']:
        policy = result['cache_reuse_audit']['policy']
        invalidations = policy.get('invalidations', {})
        if (policy.get('decode_step') != steps-1 or policy.get('closed_layers') != list(range(1, 27))
                or policy.get('logical_resident_count') != 0
                or policy.get('pending_reservation_count') != 0 or policy.get('live_lease_count') != 0
                or invalidations.get('ablation_prefill_invalidations', 0) < 1
                or invalidations.get('ablation_decode_invalidations', 0) < 156*steps):
            raise ValueError('Incomplete one-shot epoch/retirement invariant evidence')
        result['reuse_audit'] = dict(prior_token_reuse_hits=None,
            prior_token_reuse_invariant_verified=True,
            prefill_entries_invalidated_before_decode=True,
            measurement_scope='Verified cache epoch/expiry invariant and all actual layer boundaries; no separate per-access prior-token-hit counter')
    if properties['prefetch']:
        result['prediction_reference_checks'] = verify_prediction_events(result['prediction_events'], reference, steps)
        result['prediction_reference_verified'] = True
        stats = result['queue']['inputs']
        if (stats.get('d2h_packets') != 26*steps or stats.get('d2h_copy_calls') != 26*steps
                or stats.get('d2h_logical_vectors') != 53*steps
                or stats.get('d2h_input_bytes') != 217088*steps
                or stats.get('d2h_fallback_packets') != 0):
            raise ValueError('Original53-vector incremental prediction transport changed')
        if result['queue'].get('residual_audit_events') != (25*steps if audit else 0):
            raise ValueError('Incorrect smoke-only exact real-residual audit coverage')
    elif result['prediction_events'] or result.get('queue') is not None:
        raise ValueError('Demand arm unexpectedly ran a predictor')
    if arm == 'one_shot_demand' and result['decode_physical_copies'] != 156*steps:
        raise ValueError('One-shot demand must physically copy all actual selected experts')
    if arm == 'one_shot_prefetch' and result['decode_physical_copies'] < 156*steps:
        raise ValueError('One-shot prefetch unexpectedly reused past-token weights')
    return result
