"""Prefill-only ablations on the unchanged unified ReTrace decode path."""

from inspect import unwrap
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import finemoe_prefill_overlap as baseline, qwen36_prefill_route as ordered
from .common import atomic_json, digest
from .deepseek_grouped_13g import rebind


base_prompt = _derive(baseline.route_prompt, (
    ('shared_ffn, *, gather, first_expert)', 'shared_ffn, engine, *, gather, first_expert)'),
    ('    groups = sorted(Counter(flat_ids.tolist()).items())',
     '    ids = flat_ids.tolist()\n'
     '    engine.prompt_routes.append(ids)\n'
     '    groups = sorted(Counter(ids).items())'),
))
rolling_prompt = _derive(ordered.route_prompt, (
    ('shared_ffn, native)', 'shared_ffn, engine, native)'),
    ('    groups = sorted(Counter(flat_ids.tolist()).items())',
     '    ids = flat_ids.tolist()\n'
     '    engine.prompt_routes.append(ids)\n'
     '    groups = sorted(Counter(ids).items())'),
    ('native.acquire(cache._native, index, None, stream)', 'native.acquire_prompt(cache._native, index, stream)'),
))
forward_with_engine = _derive(baseline.optimized_forward, (
    ('self.top_k, self.shared)\'),', 'self.top_k, self.shared, self.engine)\'),'),
))


def expert_forward(author_forward, torch, native, cfg):
    def rolling(flat, selected, weights, cache, layer, top_k, shared_ffn, engine, *, gather, first_expert):
        return rolling_prompt(flat, selected, weights, cache, layer, top_k, shared_ffn, engine, native)

    prompt = base_prompt if cfg['prefill_arm'] == 'A' else rolling
    return rebind(forward_with_engine, route_prompt=prompt)(author_forward, torch, native,
                                                           gather=cfg['batch_gather'], overlap=cfg['overlap_shared'])


def install_engine(lifetime, native, arm):
    from . import finemoe_prompt_predict as prediction, finemoe_residual_runtime as residual
    from . import finemoe_timing_nodes_runtime as timing
    from .finemoe_probability_runtime import reference

    summarize = _derive(residual.FineMoEResidual.summarize, (
        ('if prefill[1] or min(*prefill, *decode) < 0:', 'if min(*prefill, *decode) < 0:'),
        ('prefill_demand_copies=prefill[0], decode_demand_copies',
         'prefill_demand_copies=prefill[0], prefill_prefetch_copies=prefill[1], decode_demand_copies'),
    ))
    lifetime.enter_context(patch.object(residual.FineMoEResidual, 'summarize', summarize))
    parent = timing.FineMoETimingNodes
    decode_scheduler = parent._initialize.__globals__['GateCutoffScheduler']

    class PromptScheduler(decode_scheduler):
        def begin_request(self, first_decode):
            super().begin_request(first_decode)
            self.prompt_started = set()

        def prompt_live(self, iteration, layer):
            with self._cv:
                return self._iteration == iteration == self.first_decode - 1 and layer > self._layer

        def offer_prompt(self, iteration, layer, candidates):
            if not self.prompt_live(iteration, layer):
                return False
            for expert, score in candidates:
                key = layer, expert
                if self.cache.contains(key):
                    continue
                with self._cv:
                    if iteration != self._iteration or layer <= self._layer:
                        return False
                    self._pending[key] = iteration, score
                    self._cv.notify_all()
                return True
            return False

        def submit_candidate(self, iteration, key):
            if iteration != self.first_decode - 1:
                return super().submit_candidate(iteration, key)
            outcome = native.prefetch_prompt(self.cache._native, self.cache._indices[key], iteration)
            if outcome == 2:
                layer, _ = key
                if layer in self.prompt_started:
                    raise ValueError('More than one predicted prompt copy started at a target layer')
                self.prompt_started.add(layer)
            return outcome != 0

    class Engine(parent):
        _initialize = rebind(parent._initialize, GateCutoffScheduler=PromptScheduler) if arm == 'C' else parent._initialize

        def __init__(self, model, config, scorer, counters, guard, smoke, lifetime):
            super().__init__(model, config, scorer, counters, guard, smoke, lifetime)
            if arm == 'C':
                torch, count = self.torch, len(scorer.plan.anchors)
                self.buffers.prompt_rows = torch.empty((count, prediction.SAMPLE_TOKENS, 2048),
                                                       dtype=torch.bfloat16, pin_memory=True)
                self.buffers.prompt_events = [(torch.cuda.Event(), torch.cuda.Event(blocking=True))
                                              for _ in range(count)]
                consume = rebind(unwrap(prediction.input_consumer),
                                 _derive=prediction.with_prompt_messages)(readback=True)

                class PromptMatch(prediction.PromptMatch):
                    def __init__(self, *args):
                        super().__init__(*args)
                        state = self.request.state
                        state._identity_masks = state._identity_masks.copy()
                        state._identity_keys = state._identity_keys.copy()
                        state._identity_stats = state._identity_stats.copy()

                capture = rebind(prediction.prompt_capture, consume=consume, PromptMatch=PromptMatch)
                self.capture = capture(self.capture, reference.load_native().rank_with_probabilities)

        def begin_request(self, row):
            self.prompt_routes = []
            super().begin_request(row)

        def readback(self, layer, ids):
            if self.phase == 'prefill':
                self.prompt_routes.append(ids)
            super().readback(layer, ids)

        def summarize(self, steps):
            value = super().summarize(steps)
            if len(self.prompt_routes) != 26:
                raise ValueError('Missing real prompt Gate IDs')
            copies = value['prefill_prefetch_copies']
            if copies != (len(self.predictor.prompt_started) if arm == 'C' else 0):
                raise ValueError('Prompt copy counters differ from actual submissions')
            return dict(value, prompt_routes_sha256=digest(self.prompt_routes))

    lifetime.enter_context(patch.object(timing, 'FineMoETimingNodes', Engine))


def smoke(run, engine, measure):
    checked = []
    audit = baseline.audit_prefill(measure)
    native = run.extension
    for index in (0, len(run.rows) // 2):
        run.guard()
        row = run.rows[index]
        native.begin_prompt_waits(engine.cache._native, engine.iteration + 1)
        item = audit(engine, row, 9)
        waits, edges = native.end_prompt_waits(engine.cache._native)
        summary = engine.summarize(item['decode_steps'])
        expected = run.reference(row)
        if (item['id'], item['input_ids_sha256'], item['generated_ids']) != (
                expected['id'], expected['model_input_sha256'], expected['generated_ids'][:9]):
            raise ValueError('Prefill smoke changed the generated prefix')
        checked.append(dict(id=item['id'], generated_ids=item['generated_ids'], stop_reason=item['stop_reason'],
            prefill_gate_sha256=item['prefill_gate_sha256'], prefill_moe_sha256=item['prefill_moe_sha256'],
            native_sha256=digest(summary['native_ids']), prompt_routes_sha256=summary['prompt_routes_sha256'],
            forecast_sha256=digest(summary['ranked_ids']), weight_wait_ms=waits, wait_edges=edges))
    run.verify_smoke(checked)
    atomic_json(run.attempt / 'smoke.json', checked)
    engine.cache.clear()
    scheduler = engine.predictor
    scheduler.model = type(scheduler.model)(run.cfg['rank6_score'], {})


def engine(run, lifetime, budget):
    from . import finemoe_residual_copies as cache, retrace_unified_1600 as unified

    run_engine = unified.deep_adapter(lifetime)
    installed = cache.install

    def install(path):
        extension = installed(path)
        install_engine(lifetime, extension, run.cfg['prefill_arm'])
        run.extension = extension
        return extension

    lifetime.enter_context(patch.object(cache, 'install', install))
    rebind(run_engine, expert_forward=expert_forward, smoke=smoke)(run, lifetime, budget)
