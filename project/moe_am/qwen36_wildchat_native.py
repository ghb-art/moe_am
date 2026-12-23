"""Qwen residual predictor and FineMoE author-map runtime for the 24 GB trial."""

from collections import OrderedDict
from functools import partial
from queue import Queue
from statistics import fmean
from threading import Condition, Thread
from time import perf_counter_ns
from types import MethodType

from paper80_v2.resident import _derive

from . import qwen36_grouped_cpu as old_cpu, qwen36_grouped_runtime as old
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality
from .qwen36_spec import EXPERTS, HIDDEN, LAYERS, TARGETS, TOP_K


# Keep the first causal boundary, then align groups with Qwen's 3:1 blocks.
GROUPS = ((2, 3), *(tuple(range(i, i + 4)) for i in range(4, LAYERS, 4)))
SOURCES = {layers[0] - 1: index for index, layers in enumerate(GROUPS)}
SOURCE_FOR = {target: source for source, group in zip(SOURCES, GROUPS) for target in group}
PREFIX_END = GROUPS[0][-1]
CAPS = {target: 4 if target != group[-1] else 3 for group in GROUPS for target in group}
GEOMETRY = dict(GROUPS=GROUPS, SOURCES=SOURCES, SOURCES_BY_LAYER=SOURCE_FOR, PREFIX_END=PREFIX_END)


class Scorer(old_cpu.Scorer):
    table = rebind(old_cpu.Scorer.table, **GEOMETRY)


class Prediction(old_cpu.Prediction):
    __init__ = rebind(old_cpu.Prediction.__init__, **GEOMETRY)
    forecast = _derive(old_cpu.Prediction.forecast, (
        ('return [(layer, row, coord) for layer, row in zip(layers, ids, strict=True)]',
         'probabilities = base.softmax(-1, dtype=scorer.torch.float32).tolist()\n'
         '    return list(zip(layers, ids, [coord] * len(layers), probabilities, strict=True))'),
    ), **GEOMETRY)


class FineHistory(old_cpu.FineHistory):
    __init__ = rebind(old_cpu.FineHistory.__init__, **GEOMETRY)


build_bank = rebind(old_cpu.build, **GEOMETRY)


class ResidualActor:
    """Publish group inputs after mandatory Gate readback; commit one true token at a time."""

    def __init__(self, torch, cache, predictor, gpu_history, cpu_history, guard):
        self.torch, self.cache, self.predictor = torch, cache, predictor
        self.gpu, self.cpu = gpu_history, cpu_history
        self.d2h = torch.cuda.Stream()
        self.copy_done = torch.cuda.Event(blocking=True)
        self.guard = guard
        self.cv = Condition()
        self.jobs = Queue()
        self.pending = OrderedDict()
        self.forecasts, self.ready = {}, []
        self.progress = -1, -1
        self.closed = False
        self.error = None
        self.worker = Thread(target=self._predict, name='qwen-residual')
        self.transfer = Thread(target=self._prefetch, name='qwen-expert-copy')
        self.worker.start()
        self.transfer.start()

    def capture(self, step, tag, layer, value):
        index = layer if tag == 'z' else LAYERS + layer + (PREFIX_END + 1 if tag == 'm' else 0)
        self.gpu[step, index].copy_(value.reshape(-1))

    def enter(self, step, layer):
        self.cache.mark_gate(step, layer)
        with self.cv:
            self.progress = step, layer
            if self.pending:
                self.cv.notify()

    def release(self, step, layer):
        if layer in SOURCES:
            # All previous submissions on the model stream have reached CPU ID readback.
            self.jobs.put((step, layer, None, perf_counter_ns()))

    def token_done(self, step):
        produced = self.torch.cuda.Event()
        produced.record()
        self.jobs.put((step, None, produced, None))

    def _copy_input(self, step, layer, produced):
        target = self.cpu[step] if layer is None else self.cpu[step, layer]
        source = self.gpu[step] if layer is None else self.gpu[step, layer]
        with self.torch.cuda.stream(self.d2h):
            if produced is not None:
                self.d2h.wait_event(produced)
            target.copy_(source, non_blocking=True)
            self.copy_done.record(self.d2h)
        self.copy_done.synchronize()
        return target

    def _fail(self, error):
        with self.cv:
            self.error, self.closed = error, True
            self.cv.notify_all()

    def _predict(self):
        try:
            with self.torch.inference_mode():
                while (job := self.jobs.get()) is not None:
                    step, layer, event, started = job
                    value = self._copy_input(step, layer, event)
                    if layer is None:
                        split = LAYERS + PREFIX_END + 1
                        self.predictor.commit(step, value[:LAYERS], value[LAYERS:split], value[split:])
                        continue
                    predictions = self.predictor.forecast(step, layer, value)
                    self.ready.append((perf_counter_ns() - started) / 1e6)
                    with self.cv:
                        for target, ids, _, scores in predictions:
                            self.forecasts[step, target] = ids
                            if not self.closed and self.progress[0] == step and target > self.progress[1]:
                                self.pending[step, target] = (tuple(ids[:CAPS[target]]), scores)
                        self.cv.notify_all()
        except BaseException as error:
            self._fail(error)

    def _prefetch(self):
        try:
            while True:
                with self.cv:
                    if self.closed:
                        return
                    step, layer = self.progress
                    stale = [key for key in self.pending if key[0] != step or key[1] <= layer]
                    for key in stale:
                        del self.pending[key]
                    if not self.pending:
                        self.cv.wait()
                        continue
                    key = min(self.pending)
                    ids, probabilities = self.pending[key]
                self.cache.update_layer_probabilities(key[1], probabilities)
                for expert in ids:
                    if not self.cache.prefetch_at((key[1], expert), key[0]):
                        with self.cv:
                            self.cv.wait(.0001)
                        break
                else:
                    with self.cv:
                        del self.pending[key]
        except BaseException as error:
            self._fail(error)

    def finish(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.jobs.put(None)
        self.worker.join()
        self.transfer.join()
        if self.error is not None:
            raise RuntimeError('Qwen residual worker failed') from self.error


class AuthorMaps:
    """Use the released FineMoE tracer, map store and asynchronous scheduler."""

    def __init__(self, cache):
        from finemoe.memory import ExpertMapStore, ExpertTracer
        from finemoe.runtime.config import FineMoEConfig
        from finemoe.runtime.predictor import MapPredictor

        options = FineMoEConfig(devices=['cuda:0'], store_capacity=1000, prefetch_distance=3,
                                collect_maps=True, eval_mode='online')
        self.maps = ExpertMapStore(1000, LAYERS, EXPERTS, HIDDEN, 3)
        self.tracer = ExpertTracer(LAYERS, EXPERTS, self.maps, options.trace_capacity)
        self.predictor = MapPredictor(self.maps, cache, TOP_K, options)
        self.cache = cache
        self.iteration = -1

    def begin(self):
        self.tracer.start_request(1)

    def embedding(self, embedding, step):
        import torch

        self.iteration += 1
        self.prefill = step < 0
        self.trajectory = []
        self.embed = embedding.detach()
        mask = torch.ones(embedding.shape[:2], dtype=torch.bool, device=embedding.device)
        self.tracer.begin_iteration(self.embed, mask, self.prefill)
        self.predictor.advance(self.iteration, -1)
        if self.prefill:
            self.cache.reset_probabilities(1 / EXPERTS)
        else:
            self.predictor.publish(self.iteration, 'semantic', self.embed[:, -1])

    def observe(self, layer, logits, ids):
        import torch

        probabilities = logits.detach().softmax(-1, dtype=torch.float32).unsqueeze(0)
        self.tracer.observe(layer, probabilities, ids.detach().unsqueeze(0))
        self.trajectory.append(probabilities)
        if not self.prefill and layer + 3 < LAYERS:
            self.predictor.publish(self.iteration, 'trajectory',
                                   lambda: torch.stack([v[:, -1] for v in self.trajectory], dim=1))
        if layer == LAYERS - 1:
            if self.prefill:
                self.predictor.publish(self.iteration, 'update', torch.stack(self.trajectory, dim=2).flatten(0, 1),
                                       self.embed.flatten(0, 1))
            else:
                self.predictor.publish(self.iteration, 'update', torch.stack([v[:, -1] for v in self.trajectory], dim=1),
                                       self.embed[:, -1])

    def end(self):
        self.predictor.advance(-1, LAYERS)
        self.predictor.drain()

    def close(self):
        self.predictor.close()


def shared(block, hidden):
    return block.shared_expert_gate(hidden).sigmoid() * block.shared_expert(hidden)


class GraphEngine:
    def __init__(self, model, modules, cache, extension, mode):
        import torch

        self.torch, self.model, self.modules, self.cache = torch, model, modules, cache
        self.native, self.mode = extension, mode
        self.maps = AuthorMaps(cache) if mode == 'finemoe' else None
        self.actor = None
        self.handles, self.graphs = [], []
        self.cache.warmup_graphs()
        self._warm_shared()
        if mode == 'ours':
            layout = (64, LAYERS + 2 * (PREFIX_END + 1), HIDDEN)
            self.gpu_history = torch.empty(layout, dtype=torch.bfloat16, device='cuda:0')
            self.cpu_history = torch.empty(layout, dtype=torch.bfloat16, pin_memory=True)
        self._install()

    def _warm_shared(self):
        torch = self.torch
        stream = self.cache._capture_stream
        for _, _, block, _ in self.modules.values():
            x = self.cache.storage.new_zeros((1, HIDDEN))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                shared(block, x)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = shared(block, x)
            self.graphs.append((x, output, graph))
        stream.synchronize()

    def _install(self):
        for layer, (_, attention, block, norm) in self.modules.items():
            block.forward = MethodType(partial(self._forward, layer), block)
            if self.mode == 'ours':
                self.handles.append(norm.register_forward_pre_hook(partial(self._capture, 'z', layer)))
                if layer <= PREFIX_END:
                    self.handles.append(attention.register_forward_hook(partial(self._capture, 'a', layer)))
                    self.handles.append(block.register_forward_hook(partial(self._capture, 'm', layer)))
        self.handles.append(self.model.register_forward_pre_hook(self._model_pre, with_kwargs=True))
        self.handles.append(self.model.register_forward_hook(self._model_post))
        if self.maps is not None:
            self.handles.append(self.model.get_input_embeddings().register_forward_hook(self._embedding))

    def _capture(self, tag, layer, _module, args, output=None):
        if self.step >= 0:
            value = args[0] if output is None else output[0] if isinstance(output, tuple) else output
            self.actor.capture(self.step, tag, layer, value)

    def _model_pre(self, _model, _args, _kwargs):
        self.guard()
        self.step += 1
        if self.step == 0:
            self.decode_start = perf_counter_ns(), self.cache.copies()
        if self.step >= 0:
            self.routes.append([])

    def _embedding(self, _module, _args, value):
        self.maps.embedding(value, self.step)

    def _model_post(self, _model, _args, _output):
        if self.step >= 0 and self.actor is not None:
            self.actor.token_done(self.step)

    def _forward(self, layer, block, hidden_states):
        from .finemoe_prefill_overlap import first_prompt_expert, route_prompt

        flat = hidden_states.reshape(-1, HIDDEN)
        if self.step >= 0 and self.actor is not None:
            self.actor.enter(self.step, layer)
        if self.maps is not None:
            self.maps.predictor.advance(self.maps.iteration, layer)
        logits, weights, selected = block.gate(flat)
        if self.maps is not None:
            self.maps.observe(layer, logits, selected)
        if flat.shape[0] == 1:
            ids = selected[0].tolist()
            if self.step >= 0:
                self.routes[self.step].append(ids)
                if self.actor is not None:
                    self.actor.release(self.step, layer)
            order = [(rank, (layer, ids[rank])) for rank in sorted(range(TOP_K), key=ids.__getitem__)]
            x, shared_output, graph = self.graphs[layer]
            x.copy_(flat)
            routed, shared_output = self.cache.compute_routed(order, flat, weights[0], graph, shared_output)
        else:
            routed, shared_output = route_prompt(flat, selected, weights, self.cache, layer, TOP_K,
                partial(shared, block), gather=True,
                first_expert=partial(first_prompt_expert, self.torch, self.native) if self.mode == 'ours' else None)
        return (routed + shared_output).reshape_as(hidden_states)

    def begin(self, row, scorer, history, guard):
        self.guard = guard
        self.step, self.decode_start, self.routes = -2, None, []
        self.copies_start = self.cache.copies()
        if self.maps is not None:
            self.maps.begin()
        if self.mode == 'ours':
            prediction = Prediction('ours', scorer, history, None, row['id'], row['document_group'])
            self.actor = ResidualActor(self.torch, self.cache, prediction, self.gpu_history, self.cpu_history, guard)

    def end(self):
        actor, self.actor = self.actor, None
        if actor is not None:
            actor.finish()
        if self.maps is not None:
            self.maps.end()
        self.cache.expire_prefetches(LAYERS, True)
        self.cache.synchronize()
        return actor

    def close(self):
        try:
            if self.maps is not None:
                self.maps.close()
            self.cache.synchronize()
        finally:
            for handle in reversed(self.handles):
                handle.remove()
            for _, _, block, _ in self.modules.values():
                del block.forward


def quality(actor, routes):
    if actor is None:
        return {}
    events = {(step, layer): actor.forecasts.get((step, layer), ())
              for step in range(len(routes)) for layer in TARGETS}
    return dict(forecast_quality(events, routes, TARGETS, TOP_K),
                cpu_ready_ms=fmean(actor.ready) if actor.ready else None)
