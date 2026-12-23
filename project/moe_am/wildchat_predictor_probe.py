"""Score released predictor cores against the same true BF16 routes."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys

from .common import sha_file
from .grouped_budget_compare import forecast_quality


PREDICTORS = ('finemoe', 'dali', 'fate', 'infinity')


def qwen_dali_delta(model, history):
    import torch
    from safetensors import safe_open

    from .qwen36_collect import describe_model
    from .qwen36_grouped_cpu import Scorer
    from .qwen36_spec import HIDDEN, LAYERS

    _, modules = describe_model(model)
    scorer = Scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
    total = torch.zeros((LAYERS, HIDDEN), dtype=torch.float64)
    count = 0
    for row in history:
        if sha_file(row['trace_path']) != row['trace_sha256']:
            raise ValueError('Qwen DALI calibration trajectory changed')
        with safe_open(row['trace_path'], framework='pt', device='cpu') as source:
            residual = scorer.normalized(source.get_tensor('router_residual')[1:]).float()
        total[1:] += (residual[:, 1:] - residual[:, :-1]).sum(dim=0, dtype=torch.float64)
        count += len(residual)
    if not count or not bool(total.isfinite().all()):
        raise ValueError('Qwen DALI needs a finite calibration set')
    return (total / count).to('cuda:0', torch.bfloat16)


class PredictorProbe:
    def __init__(self, model, family, history=()):
        import torch
        from finemoe.memory.expert_map import ExpertMapStore, TrajectoryState, prefetch_rows

        from .qwen36_wildchat_infinity import REVIEW, STORE

        sys.path[:0] = [str(REVIEW), str(STORE), str(REVIEW / 'stage')]
        from moe_infinity.memory.expert_predictor import ExpertPredictor
        from moe_infinity.memory.expert_tracer import ExpertTracer

        self.torch = torch
        self.state_type, self.prefetch_rows = TrajectoryState, prefetch_rows
        if family == 'deepseek':
            from .paper_baselines_dali import load_existing_calibration

            layers = model.model.layers
            self.offset, self.width, experts = 1, 6, model.config.n_routed_experts
            self.delta = load_existing_calibration().mean.to('cuda:0')
        else:
            layers = model.model.language_model.layers
            self.offset, self.width, experts = 0, 8, model.config.text_config.num_experts
            self.delta = qwen_dali_delta(model, history)
        self.layers = tuple(range(self.offset, len(layers)))
        self.targets = tuple(range(2, len(layers)))
        self.gates = {idx: layers[idx].mlp.gate for idx in self.layers}
        self.fate_weights = {idx: self.gates[idx].weight.detach().cpu().contiguous() for idx in self.targets}
        self.maps = ExpertMapStore(1000, len(self.layers), experts, self.delta.shape[-1], 3)
        self.tracer = ExpertTracer(1000, model.config)
        self.eam = ExpertPredictor(model.config)
        self.eam.add_tracer(self.tracer)
        if self.tracer.num_layers != len(layers) or self.tracer.num_experts != experts:
            raise ValueError('The released EAM parser read a different routing topology')
        self.collection = self.tracer.trace_collection
        self.tracer.trace_collection = self.collection[:0]
        self.tracer.capacity = 0
        self.handles = ExitStack()

        def retain(handle):
            self.handles.callback(handle.remove)

        retain(model.get_input_embeddings().register_forward_hook(self.begin_forward))
        retain(model.register_forward_hook(self.finish_forward))
        for layer in self.layers:
            retain(layers[layer].post_attention_layernorm.register_forward_hook(partial(self.source, layer)))
            retain(self.gates[layer].register_forward_hook(partial(self.route, layer)))

    def close(self):
        self.handles.close()

    def begin(self):
        self.step = -2
        self.truth = []
        self.forecasts = {name: {} for name in PREDICTORS}
        self.request = self.tracer.create_entry()

    def put(self, method, layer, ids):
        key = self.step, layer
        if key in self.forecasts[method] or len(ids) != self.width or len(set(ids)) != self.width:
            raise ValueError(f'Unexpected {method} forecast at {key}')
        self.forecasts[method][key] = tuple(ids)

    def begin_forward(self, _module, _args, output):
        self.step += 1
        self.probabilities = []
        self.embedding = output.detach().reshape(-1, output.shape[-1]).cpu()
        self.states = self.state_type()
        if self.step >= 0:
            if self.embedding.shape[0] != 1:
                raise ValueError('Expected a single true decode token')
            self.truth.append({})
            initial = [l for l in self.targets if l - self.offset < self.maps.prefetch_distance]
            self.fine(initial, self.maps.match_embed(self.embedding))

    def source(self, layer, _module, _args, output):
        if self.step >= 0:
            self.norm = layer, output.detach()

    def fine(self, layers, match):
        scores, maps = match
        if maps is not None and layers:
            internal = [layer - self.offset for layer in layers]
            probabilities, _ = self.prefetch_rows(maps, scores, internal, self.width)
            for layer, row in zip(layers, probabilities, strict=True):
                ids = self.torch.from_numpy(row).argsort(descending=True, stable=True)[:self.width].tolist()
                self.put('finemoe', layer, ids)

    def route(self, layer, _module, _args, output):
        torch = self.torch
        logits, _, selected = output
        self.probabilities.append(logits.detach().reshape(-1, logits.shape[-1]).softmax(-1, dtype=torch.float32).cpu())
        ids = selected.detach().reshape(-1, self.width).cpu()
        next_layer = layer + 1
        if self.step >= 0:
            self.truth[self.step][layer] = ids[0].tolist()
            if self.norm[0] != layer:
                raise ValueError('The source norm must precede its actual Gate')
            if next_layer in self.targets:
                source_norm = self.norm[1]
                corrected = source_norm + self.delta[next_layer - self.offset]
                # Calling forward directly avoids firing the true-Gate probe again.
                dali = self.gates[next_layer].forward(corrected)[2].reshape(-1, self.width)[0]
                self.put('dali', next_layer, dali.tolist())
                fate = torch.nn.functional.linear(source_norm.cpu(), self.fate_weights[next_layer]).softmax(-1)
                chosen = fate.flatten().argsort(descending=True, stable=True)[:self.width].tolist()
                self.put('fate', next_layer, chosen)
            far = layer + self.maps.prefetch_distance
            if far in self.targets:
                prefix = torch.stack(self.probabilities, dim=1)
                self.fine([far], self.maps.match_traj(prefix, self.states))
        if self.step >= 0 and self.tracer.capacity and next_layer in self.targets:
            matrix = self.eam.predict(self.request, ids.numpy(), layer)
            ranked = self.eam.ranked_candidates(matrix, next_layer)[:self.width]
            self.put('infinity', next_layer, [idx for idx, _ in ranked])
        else:
            self.tracer.update_entry(self.request, ids.numpy(), layer)

    def finish_forward(self, _module, _args, _output):
        if len(self.probabilities) != len(self.layers):
            raise ValueError('The true forward did not visit every routed layer in order')
        self.maps.add(self.embedding, self.torch.stack(self.probabilities, dim=1))

    def finish(self, steps):
        if steps != len(self.truth) or self.step != steps - 1:
            raise ValueError('The decode route grid and generated length differ')
        entry = self.tracer.trace.pop(self.request)
        index = self.tracer.capacity
        # The fixed 80-request cohort fits the author's 1,000-request store.
        self.collection[index].copy_(self.torch.from_numpy(entry.matrix))
        self.tracer.collection_access[index] = 1
        self.tracer.capacity = index + 1
        self.tracer.trace_collection = self.collection[:index + 1]
        points = [(step, layer) for step in range(steps) for layer in self.targets]
        return {name: forecast_quality({point: self.forecasts[name].get(point, ()) for point in points},
                                      self.truth, self.targets, self.width) for name in PREDICTORS}
