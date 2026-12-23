"""Use the released DALI policy with DeepSeek and Qwen3.6 model bindings."""

import ast
from contextlib import contextmanager
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from time import perf_counter_ns
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from .common import digest


PREFETCH, WINDOW, UPDATE = 4, 4, 8
SEED = 1234


def load_qwen_release():
    """Run the author policy without importing its legacy Transformers models."""
    import torch
    import greedy_cuda
    from cpuinfer_ext import CPUInfer
    from cpuinfer_ext.moe import MOE, MOEConfig

    source = Path('/dali/source/ktransformers/dali')
    namespace = dict(torch=torch, greedy_cuda=greedy_cuda)
    # These definitions can run on Qwen weight bindings directly. Unused
    # legacy loading and LP-solver helpers do not run in the greedy path.
    for filename, name in (('util/find_exe_plan.py', 'FindExePlan'),
                           ('util/cache_tool.py', 'CacheTool'), ('util/prefetch_tool.py', 'PrefetchTool')):
        path = source/filename
        node, = (node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.ClassDef) and node.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    path = source/'expert_cpugpu.py'
    cls, = (node for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == 'KExpertsCPUGPU')
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in ('forward_cpu', 'forward')]
    if {method.name for method in methods} != {'forward_cpu', 'forward'}:
        raise ValueError('The release no longer exposes the same expert execution methods')
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    return SimpleNamespace(cache=namespace['CacheTool'], prefetch=namespace['PrefetchTool'],
                           solver=namespace['FindExePlan'](), CPUInfer=CPUInfer, MOE=MOE, MOEConfig=MOEConfig,
                           experts=type('ReleasedDaliExpertMethods', (), {m.name: namespace[m.name] for m in methods}))


def layer_operation(method, **bindings):
    """Resolve the release's tested DeepSeek branch through a routed-layer list."""
    source = dedent(getsource(method))
    tree = ast.parse(source)
    paths = {
        'self.model.model.layers[i + 1].mlp.experts.generate_experts': 'self.banks[i]',
        'self.model.model.layers[self.layer_id + 1].mlp.experts.generate_experts': 'self.banks[self.layer_id]',
        'self.model.model.layers[self.current_layer + 2].mlp.experts.generate_experts': 'self.banks[self.current_layer + 1]',
    }

    class Layout(ast.NodeTransformer):
        def visit_If(self, node):
            test = node.test
            clauses = test.values if isinstance(test, ast.BoolOp) else [test]
            if ast.unparse(clauses[0]) == 'isinstance(self.model, DeepseekV2ForCausalLM)':
                if len(clauses) == 1:
                    return [self.visit(child) for child in node.body]
                node.test, node.orelse = clauses[1], []
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if node.attr == 'generate_experts':
                name = ast.unparse(node)
                if name not in paths:
                    raise ValueError(f'Unsupported DALI bank coordinate {name}')
                return ast.copy_location(ast.parse(paths[name], mode='eval').body, node)
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(Layout().visit(tree))
    scope = dict(method.__globals__, **bindings)
    exec(compile(tree, f'<DALI layout adapter for {method.__qualname__}>', 'exec'), scope)
    return scope[method.__name__]


def configure_release(torch, cache_type, prefetch_type, banks, gates, delta, experts, top_k, slots):
    class Cache(cache_type):
        init_cache = layer_operation(cache_type.init_cache)
        evicit_cache = layer_operation(cache_type.evicit_cache)
        update_cache = layer_operation(cache_type.update_cache)
        # torch.unique sorts the workload IDs. Use that order for the counts.
        sta_hit_rate = _derive(cache_type.sta_hit_rate, (
            ('exp_hit_id = current_layer_exp_gpu[exp_hit_flag]', 'exp_hit_id = used_expert[gpu_used_exp_flag]'),
        ))

    class Prefetch(prefetch_type):
        prefetch = layer_operation(prefetch_type.prefetch)

    cache = Cache()
    cache.banks, cache.moe_layers, cache.expert_num_per_layer = banks, len(banks), experts
    cache.cache_expert_num, cache.topk = slots, top_k
    cache.w_size, cache.update_size = WINDOW, UPDATE
    cache.random_init, cache.enable_update = True, True
    cache.gpu_exp_score = torch.zeros((len(banks), experts), device='cuda', dtype=torch.float32)
    cache.cpu_exp_score = torch.zeros_like(cache.gpu_exp_score)
    cache.hit_rate_info = torch.zeros((len(banks), 65), device='cuda', dtype=torch.float32)
    cache.layer_id = cache.token_ind = 0

    prefetch = Prefetch()
    prefetch.banks, prefetch.moe_layers, prefetch.expert_num_per_layer = banks, len(banks), experts
    prefetch.topk, prefetch.current_layer, prefetch.pending_prefetch = PREFETCH, 0, {}
    prefetch.use_prefetch, prefetch.use_random_index, prefetch.use_res_mat = True, False, True
    prefetch.prefetch_stream = torch.cuda.Stream()
    prefetch.gate_list, prefetch.res_mat_list = gates, list(delta.unbind(0))
    return cache, prefetch


class BF16Projection:
    """Expose the release's projection lifecycle for a pinned Qwen BF16 matrix."""

    def __init__(self, weight):
        self.weight = weight
        self.cached = self.staged = None

    @property
    def is_cache(self):
        return self.cached is not None

    def cache_expert(self):
        self.cached = self.weight.to('cuda', non_blocking=True)

    def evict_cache(self):
        self.cached = None

    def prefetch_data(self):
        self.staged = self.weight.to('cuda', non_blocking=True)

    def prefetch_reset(self):
        self.staged = None

    def forward(self, value):
        import torch.nn.functional as F

        weight = self.cached if self.cached is not None else self.staged
        if weight is None:
            weight = self.weight.to(value.device, non_blocking=True)
        return F.linear(value, weight)

    forward_warmup = forward


def qwen_banks(torch, modules, author_experts, guard):
    """Bind author CPUInfer directly to the checkpoint's three BF16 matrices."""
    from .qwen36_spec import EXPERTS, HIDDEN, TOP_K

    cpu = author_experts.CPUInfer(4)
    banks = []
    for layer, (_, _, block, _) in modules.items():
        guard()
        gate, up = block.experts.gate_up_proj.detach().chunk(2, dim=1)
        down = block.experts.down_proj.detach()
        matrices = tuple(x.pin_memory() for x in (gate.contiguous(), up.contiguous(), down))
        if (matrices[0].shape, matrices[1].shape, matrices[2].shape) != (
                (EXPERTS, 512, HIDDEN), (EXPERTS, 512, HIDDEN), (EXPERTS, HIDDEN, 512)):
            raise ValueError(f'Unexpected Qwen routed weight geometry at layer {layer}')
        layout = author_experts.MOEConfig(EXPERTS, TOP_K, HIDDEN, 512, 64, 4, 1024,
                                          *(x.data_ptr() for x in matrices), 30, 30, 30, 30)
        bank = SimpleNamespace(cpu_infer=cpu, moe=author_experts.MOE(layout), out_device='cuda',
                               act_fn=torch.nn.functional.silu, owners=matrices,
                               **{name: [BF16Projection(x) for x in matrix.unbind(0)]
                                  for name, matrix in zip(('gate_projs', 'up_projs', 'down_projs'), matrices, strict=True)})
        bank.forward_cpu = MethodType(author_experts.experts.forward_cpu, bank)
        bank.forward_cpu_warmup = bank.forward_cpu
        banks.append(bank)
        del block.experts, gate, up, down
        if (layer + 1) % 10 == 0:
            print(f'Qwen CPUInfer bound {layer + 1}/{len(modules)} expert layers', flush=True)
    return tuple(banks)


def qwen_delta(torch, model, modules, guard):
    from safetensors import safe_open
    from . import qwen36_grouped_24g, qwen36_grouped_cpu
    from .common import sha_file
    from .qwen36_spec import HIDDEN, LAYERS

    _, _, history = qwen36_grouped_24g.inputs()
    gains = qwen36_grouped_cpu.Scorer(modules, epsilon=model.config.text_config.rms_norm_eps)
    total, count = torch.zeros((LAYERS - 1, HIDDEN), dtype=torch.float64), 0
    for row in history:
        guard()
        if sha_file(row['trace_path']) != row['trace_sha256']:
            raise ValueError('The frozen Qwen calibration trajectory changed')
        with safe_open(row['trace_path'], framework='pt', device='cpu') as record:
            gate_input = gains.normalized(record.get_tensor('router_residual')[1:]).float()
        total += (gate_input[:, 1:] - gate_input[:, :-1]).sum(dim=0, dtype=torch.float64)
        count += len(gate_input)
    if not count or not total.isfinite().all().item():
        raise ValueError('Expected nonempty finite Qwen calibration')
    return (total / count).to('cuda', torch.bfloat16).unsqueeze(1), count


def qwen_gate(block, hidden):
    logits, weights, ids = block.gate(hidden.reshape(-1, hidden.shape[-1]))
    return ids, weights, logits


def qwen_wait(self, bank):
    entry = self.pending_prefetch.pop(self.current_layer, None)
    if entry is None:
        return ()
    import torch

    event, experts = entry
    stream = torch.cuda.current_stream()
    stream.wait_event(event)
    parts = tuple(projection[expert] for expert in experts
                  for projection in (bank.gate_projs, bank.up_projs, bank.down_projs))
    for projection in parts:
        projection.staged.record_stream(stream)
    return parts


class ReleaseDali:
    def __init__(self, model, release, banks, gates, residual, experts, top_k, slots, offset, output):
        import torch
        from .native_dali_author_80 import profile_planner

        self.torch, self.model, self.banks, self.top_k, self.offset = torch, model, banks, top_k, offset
        self.cache, self.prefetch = configure_release(torch, release.cache, release.prefetch, banks, gates,
                                                       residual, experts, top_k, slots)
        profile = _derive(profile_planner, (
            ('def profile_planner(model, solver, output):', 'def profile_planner(bank, hidden_size, solver, output):'),
            ('    bank = model.model.layers[10].mlp.experts.generate_experts\n', ''),
            ('model.config.hidden_size', 'hidden_size'),
        ))
        profile(banks[0], residual.shape[-1], release.solver, output)
        self.author_experts = release.experts
        heavy = _derive(release.prefetch.get_heavy_expert, (
            ('    predict_expert, predict_out_workload =', '    observe_prediction(topk_expert_id_predict)\n'
             '    predict_expert, predict_out_workload ='),
        ), observe_prediction=self.observe_prediction)
        self.prefetch.get_heavy_expert = MethodType(heavy, self.prefetch)
        if offset == 0:
            self.prefetch.take_current_prefetch = MethodType(qwen_wait, self.prefetch)
        self.forward = _derive(release.experts.forward, (
            ('    prefetcher.prefetch(hidden_states_cpu)',
             '    observe_native(self, selected_experts_cpu)\n'
             '    prefetcher.prefetch(hidden_states_cpu)'),
            ('    selected_experts_cpu[sequence_on_cpu] = 2048',
             '    selected_experts_cpu = selected_experts_cpu.masked_fill(sequence_on_cpu, 2048)'),
        ), cache_manager=self.cache, prefetcher=self.prefetch,
           plan_solver=release.solver, observe_native=self.observe_native)

    def observe_native(self, bank, ids):
        layer = self.cache.layer_id
        if bank is not self.banks[layer] or self.prefetch.current_layer != layer:
            raise ValueError('DALI planner, prefetch and native layer indices diverged')
        if self.calls > 1:
            self.native.append(ids[0])

    def observe_prediction(self, ids):
        if self.calls > 1:
            self.predicted.append(ids[0])

    @contextmanager
    def request(self, index):
        self.calls, self.native, self.predicted = 0, [], []
        self.decode_start = None
        if self.cache.exp_on_gpu is not None:
            self.cache.evicit_cache()
        self.cache.reset_score()
        if self.prefetch.pending_prefetch or self.prefetch.current_layer:
            raise ValueError('DALI has unfinished prefetch work at the request boundary')
        self.torch.cuda.manual_seed(SEED + index)
        self.cache.init_cache()
        self.torch.cuda.synchronize()

        def begin(_model, _inputs):
            self.calls += 1
            if self.calls == 2:
                self.decode_start = perf_counter_ns()

        handle = self.model.register_forward_pre_hook(begin)
        try:
            with patch.object(self.author_experts, 'forward', self.forward):
                yield
        finally:
            handle.remove()
            self.torch.cuda.synchronize()

    def quality(self, steps):
        torch = self.torch
        layers = len(self.banks)
        if (self.calls != steps + 1 or len(self.native) != steps * layers
                or len(self.predicted) != steps * (layers - 1) or self.cache.layer_id
                or self.prefetch.current_layer or self.prefetch.pending_prefetch):
            raise ValueError('Incomplete DALI native and forecast coverage')
        if not steps:
            return digest([]), []
        actual = torch.stack(self.native).view(steps, layers, self.top_k).cpu()
        predicted = torch.stack(self.predicted).view(steps, layers - 1, self.top_k).cpu()
        hits = (predicted[..., None] == actual[:, 1:, None, :]).any(dim=-1).sum(dim=-1)
        exact = hits.eq(self.top_k)
        rows = [dict(layer=self.offset + i + 1, first_hits=int(hits[0, i]),
                     main_hits=int(hits[1:, i].sum()), main_exact=int(exact[1:, i].sum()))
                for i in range(layers - 1)]
        return digest(actual.tolist()), rows


@contextmanager
def install_qwen(model, modules, runtime):
    from contextlib import ExitStack
    from .qwen36_wildchat_other import shared

    def layer_forward(bank):
        def forward(block, hidden_states):
            hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            ids, weights, _ = qwen_gate(block, hidden)
            routed = runtime.forward(bank, hidden, ids, weights)
            return (routed + shared(block, hidden)).reshape_as(hidden_states)
        return forward

    with ExitStack() as stack:
        for layer, (_, _, block, _) in modules.items():
            stack.enter_context(patch.object(block, 'forward', MethodType(layer_forward(runtime.banks[layer]), block)))
        yield
