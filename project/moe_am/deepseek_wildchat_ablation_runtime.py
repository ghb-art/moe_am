"""The four ablation arms share the sealed DeepSeek expert runtime."""

from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from .common import atomic_json, digest, read_json
from .deepseek_grouped_13g import rebind


def prefetch_api(native, probability):
    def prefetch(cache, expert, scores, mask, admission, iteration):
        if not probability:
            scores, mask = b'', 0
        return native.prefetch_probability(cache, expert, scores, mask, admission, iteration)

    return SimpleNamespace(prefetch_probability=prefetch, **{name: getattr(native, name) for name in (
        'copies', 'mark_gate', 'probability_evictions', 'set_timing_nodes', 'timing_counts',
    )})


class AnchorRequest:
    """Use the real group source and the existing target Gate, with zero correction."""

    def __init__(self, predictor, _row, publish, _smoke):
        self.predictor, self.plan, self.publish = predictor, predictor.plan, publish
        self.queries = 0

    def consume(self, step, head, residual):
        from .wildchat_ready_cpu import scheduling_order

        if (step, head) != (self.queries // len(self.plan.anchors),
                            self.plan.anchors[self.queries % len(self.plan.anchors)]):
            raise ValueError('Group source delivery is out of order')
        for target in self.plan.targets(head):
            base = self.predictor.projections[target].base(residual)
            ids, values, _ = self.predictor.rank(base, base, 0.)
            if ids is None:
                ranked, scores = (), ()
            else:
                ids, values = ids.tolist(), values.tolist()
                ranked = scheduling_order(ids, values)
                scores = zip(ids, values, strict=True)
            self.publish(step, target, ranked, ranked[:self.plan.width(target)], scores)
        self.queries += 1

    def close(self):
        pass


def anchor_engine(model, cfg, counters, guard, lifetime):
    from . import deepseek_shifted_groups as shifted
    from .finemoe_timing_nodes_runtime import FineMoETimingNodes
    from .infinity6544_capture import Capture
    from .local_single_cpu_core import CpuGateBank
    from .paired_residual_live_runtime import load_native
    from .residual_anchor_capture import make_capture
    from .shifted_phase_runtime import readback_handoff
    from .shifted_probability_eviction_80 import load_native as load_rank

    torch = FineMoETimingNodes.torch
    plan = shifted.PLAN
    gate = CpuGateBank.from_checkpoint(cfg['model_directory'])
    projector = load_native(cfg['predictor']['extension'])
    predictor = SimpleNamespace(plan=plan, rank=load_rank().rank_with_probabilities,
        projections={layer: projector.Projection(*gate.layers[layer], list(range(64)), False)
                     for layer in shifted.TARGETS})

    class GroupSources(Capture):
        __init__ = rebind(Capture.__init__, Request=AnchorRequest)
        _enqueue = make_capture(True)._enqueue

        def install(self, stack):
            for source, targets in plan.groups:
                norm = self.model.model.layers[source].post_attention_layernorm
                handle = norm.register_forward_pre_hook(self.source_hook(targets[0]), with_kwargs=True)
                stack.callback(handle.remove)

        def source_hook(self, head):
            def capture(_norm, args, kwargs):
                if self.observer.phase == 'decode':
                    self._enqueue(self.observer.calls - 2, head,
                                  args[0] if args else kwargs['hidden_states'])
            return capture

        def finish(self, steps=None):
            super().finish(steps, verify=False)
            if steps is None:
                return None
            expect = steps * len(plan.anchors)
            if self.published != expect or self.request.queries != expect or self.d2h_bytes != expect * 4096:
                raise ValueError('The history-free arm did not transfer exactly one residual per group')
            return dict(input_d2h_bytes=self.d2h_bytes, anchor_queries=expect, history_commit_ns=0)

    class AnchorOnly(FineMoETimingNodes):
        def __init__(self):
            self.buffers = SimpleNamespace(
                anchors=torch.empty((64, len(plan.anchors), 2048), dtype=torch.bfloat16, pin_memory=True),
                stream=torch.cuda.Stream(), events=[(torch.cuda.Event(), torch.cuda.Event())
                                                    for _ in range(64 * len(plan.anchors))],
            )
            self.capture = lifetime.enter_context(readback_handoff(GroupSources))
            self.residual_predictor, self.counters, self.guard = predictor, counters, guard
            self.pending_scores, self.smoke, self.enabled, self.request = None, False, True, None
            self._initialize(model, cfg)

    return AnchorOnly()


def expert_forward(author_forward, torch, native, cfg):
    from .finemoe_prefill_overlap import optimized_forward

    def omit_prediction(original, edits, **bindings):
        return _derive(original, (*edits, (
            '    self.engine.predictor.advance(self.engine.iteration, self.index)\n', '',
        )), **bindings)

    if not cfg['predict_enabled']:
        optimized_forward = rebind(optimized_forward, _derive=omit_prediction)
    return optimized_forward(author_forward, torch, native,
                             gather=cfg['batch_gather'], overlap=cfg['overlap_shared'])


def demand_engine(model, cfg, counters):
    from .finemoe_residual_runtime import FineMoEResidual

    class Demand(FineMoEResidual):
        _initialize = rebind(FineMoEResidual._initialize, ResidualScheduler=lambda _cache, _options: None)
        begin_iteration = _derive(FineMoEResidual.begin_iteration, ((
            '    self.predictor.advance(self.iteration, -1)\n', '',
        ),))

        def __init__(self):
            self.counters, self.enabled, self.request = counters, False, None
            self._initialize(model, cfg)
            counters.set_timing_nodes(self.cache._native, cfg['timing_nodes'])

        def end_request(self, _steps):
            try:
                self.cache.synchronize()
                self.end_copies = self.copy_counts()
            finally:
                self.hooks.close()

        def close(self):
            try:
                self.cache.synchronize()
            finally:
                self.hook.remove()

    return Demand()


def smoke(run, engine, measure):
    from .finemoe_prefill_overlap import audit_prefill

    observed = []
    check = audit_prefill(measure)
    for index, row in enumerate(run.rows[:2]):
        run.guard()
        item = check(engine, row, 9)
        result = engine.summarize(item['decode_steps'])
        expected = run.reference(index)
        if (item['id'] != expected['id'] or item['input_ids_sha256'] != expected['model_input_sha256']
                or item['generated_ids'] != expected['generated_ids'][:9]):
            raise ValueError('Ablation smoke changed the frozen generation prefix')
        data = run.copy_statistics(result, item['decode_steps'])
        observed.append(dict(id=item['id'], generated_ids=item['generated_ids'], stop_reason=item['stop_reason'],
                             route_sha256=digest(result['native_ids']),
                             gate=item['prefill_gate_sha256'], mlp=item['prefill_moe_sha256'],
                             forecast_sha256=digest(result.get('ranked_ids', [])), copies=data))
    common = ('id', 'generated_ids', 'stop_reason', 'route_sha256', 'gate', 'mlp')
    if run.method != 'demand':
        reference = read_json(run.folder.with_name('demand') / 'smoke.json')
        if any(any(a[k] != b[k] for k in common) for a, b in zip(reference, observed, strict=True)):
            raise ValueError('Ablation smoke changed native routes or prefill outputs')
    if run.method == 'probability':
        reference = read_json(run.folder.with_name('history') / 'smoke.json')
        if [r['forecast_sha256'] for r in reference] != [r['forecast_sha256'] for r in observed]:
            raise ValueError('Probability eviction changed the history forecast')
    atomic_json(run.attempt / 'smoke.json', observed)
    target = run.folder / 'smoke.json'
    if not target.exists():
        atomic_json(target, observed)
    engine.cache.clear()
    if engine.enabled:
        scheduler = engine.predictor
        scheduler.model = type(scheduler.model)(run.cfg['rank6_score'], {})


def run_engine(run, lifetime, budget):
    import torch

    from . import deepseek_oneahead_groups_80 as one
    from . import finemoe_residual_80 as fine, native_author_workload as workload
    from .finemoe_residual_copies import install
    from .token_endpoint_timing import hf_endpoints, timed_measure

    cfg, start = run.cfg, perf_counter_ns()
    if torch.__version__ != '2.11.0+cu130':
        raise ValueError('The fixed BF16 runtime version changed')
    workload.setup_gpu(cfg)
    native = install(Path(cfg['cache_extension']))
    counters = prefetch_api(native, cfg['probability_eviction'])
    # Import the cache frontend only after installing the frozen extension.
    from . import finemoe_residual_runtime as residual
    from .finemoe_timing_nodes_runtime import FineMoETimingNodes

    lifetime.enter_context(one.installed())
    lifetime.enter_context(hf_endpoints())
    fine.verify_layout(cfg['groups'], cfg['caps'])
    forward = expert_forward(residual.author.DeepSeekMoE.forward, torch, native, cfg)
    lifetime.enter_context(patch.object(residual.ResidualLayer, 'forward', forward))
    lifetime.enter_context(patch.object(residual, 'SOURCE_LAYERS', one.READBACK_LAYERS))
    scorer = None
    model_path = Path(cfg['model_directory'])
    if cfg['history_enabled']:
        shifted = residual.shifted
        source = shifted.loader(fine.previous.prior.trial.base.accepted.RequestLayout(cfg['caps'][1:]))
        banks = lifetime.enter_context(source(cfg['predictor'], model_path, run.guard, budget, run.rows, ('shifted',)))
        scorer = shifted.predictor_for(banks['shifted'])
    model = workload.load_deepseek(model_path)
    if scorer is not None:
        engine = FineMoETimingNodes(model, cfg, scorer, counters, run.guard, False, lifetime)
    elif cfg['predict_enabled']:
        engine = anchor_engine(model, cfg, counters, run.guard, lifetime)
    else:
        engine = demand_engine(model, cfg, counters)
    lifetime.callback(engine.close)

    if (engine.cache.capacity, engine.cache.weight_bytes, engine.enabled, engine.predictor is not None) != (
            cfg['expert_slots'], cfg['expert_slot_bytes'], cfg['predict_enabled'], cfg['predict_enabled']):
        raise ValueError('The live cache or predictor differed from the assigned ablation arm')
    measure = timed_measure(fine.measure)
    run.progress('smoke')
    smoke(run, engine, measure)
    if scorer is not None:
        scorer.state = shifted.predictor_for(banks['shifted']).state
    atomic_json(run.attempt / 'setup.json', dict(ms=(perf_counter_ns()-start)/1e6, slots=engine.cache.capacity,
                slot_bytes=engine.cache.weight_bytes, policy=run.method, timing_nodes=cfg['timing_nodes']))
    run.progress('measuring')
    for row in run.pending:
        run.guard()
        item = measure(engine, row, cfg['max_new_tokens'])
        run.save(item, engine.summarize(item['decode_steps']))
