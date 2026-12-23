"""YALIS default-vector speculation and selective row offloading for DeepSeek MLA."""

import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import torch
import torch.distributed as dist
from torch import nn
from safetensors.torch import load_file

from . import native_author_workload as workload
from .common import read_json, sha_file


def yalis_components(path):
    """Load the author's offloader without starting the unrelated TP frontend."""
    if 'yalis' in sys.modules:
        raise ValueError('YALIS author components were already loaded')
    package = ModuleType('yalis')
    package.__package__ = 'yalis'
    package.__path__ = [str(Path(path) / 'yalis')]
    sys.modules['yalis'] = package
    manager = importlib.import_module('yalis.offloading.manager')
    return manager.CPUOffloadManager, manager.PrefetchMode, manager.EnginePhase


def load_defaults(config):
    tensor = next(Path(name) for name in config['artifacts'] if name.endswith('/defaults.safetensors'))
    receipt = read_json(tensor.with_name('complete.json'))
    used = set(receipt['train_requests']) | set(receipt['validation_requests'])
    evaluation = {row['id'] for row in workload.inputs(config)}
    if (not receipt['passed'] or used & evaluation or
            sha_file(tensor) != receipt['files'][str(tensor)]):
        raise ValueError('Speculating Experts default vectors failed provenance or isolation')
    values = load_file(tensor)['defaults']
    if values.shape != (26, 64, 2048) or values.dtype != torch.float32 or not values.isfinite().all():
        raise ValueError('The default vectors do not match DeepSeek routed experts')
    return values, receipt['train_unique_tokens']


def compute_kernel(config):
    upstream = Path(config['author_path'])
    binaries = (upstream.parents[1] / 'deepseek_native_baselines_13g_v1' / 'upstream' / 'yalis-native')
    options = read_json(binaries / 'kernel.json')
    if options['backend'] == 'transformers':
        return None, options
    path = binaries / options['extension']
    if sha_file(path) != options['sha256']:
        raise ValueError('The built YALIS vLLM extension differs from the frozen artifact')
    sys.path.insert(0, str(binaries))
    try:
        kernel = importlib.import_module('yalis.external.fused_moe').fused_experts
    finally:
        sys.path.remove(str(binaries))
    return kernel, options


class DeepSeekSpecMoE(nn.Module):
    def __init__(self, original, index, engine):
        super().__init__()
        self.gate, self.experts = original.gate, original.experts
        self.shared = original.shared_experts
        self.index, self.engine = index, engine

    def forward(self, hidden):
        engine = self.engine
        flattened = hidden.reshape(-1, hidden.shape[-1])
        if engine.choice is None or engine.prefill:
            _, weights, ids = self.gate(hidden)
        else:
            weights, ids = engine.choice
            engine.speculative_routes += 1
        next_ids = None
        engine.choice = None
        if not engine.prefill and self.index < 25:
            layer = engine.model.model.layers[self.index + 2]
            default = (weights.unsqueeze(-1) * engine.defaults[self.index][ids]).sum(dim=1)
            guess = engine.residual + default.reshape_as(hidden).to(hidden.dtype)
            _, next_weights, next_ids = layer.mlp.gate(layer.post_attention_layernorm(guess))
            engine.choice = next_weights, next_ids
        phase = engine.phases.PREFILL if engine.prefill else engine.phases.DECODE_SINGLE
        with engine.manager.layer_context(self.index, phase, ids, next_ids):
            if engine.fused is None:
                value = self.experts(flattened, ids, weights)
            else:
                value = engine.fused(flattened, self.experts.gate_up_proj, self.experts.down_proj,
                                     weights, ids, inplace=False, override_config=None,
                                     use_fp8_w8a8=False, use_int8_w8a16=False,
                                     w1_scale=None, w2_scale=None, a1_scale=None, a2_scale=None)
            return value.view_as(hidden) + self.shared(hidden)


class DeepSeekSpeculating:
    @torch.no_grad()
    def __init__(self, model, config):
        self.model = model
        self.speculative_routes = 0
        self.defaults, self.calibration_tokens = load_defaults(config)
        manager, modes, self.phases = yalis_components(config['author_path'])
        self.fused, self.kernel = compute_kernel(config)

        class DeepSeekManager(manager):
            def _get_transformer_blocks(self):
                return self.model.model.layers[1:]

            def _move_fixed_components_to_gpu(self):
                super()._move_fixed_components_to_gpu()
                transformer = self.model.model
                for component in (transformer.embed_tokens, transformer.norm, transformer.rotary_emb,
                                  transformer.layers[0]):
                    component.to(self.device)

        self.rank = TemporaryDirectory(prefix='speculating-rank-', dir='/dev/shm')
        dist.init_process_group('gloo', init_method=(Path(self.rank.name) / 'rank0').as_uri(),
                                rank=0, world_size=1)
        self.hooks = []
        for index, layer in enumerate(model.model.layers[1:]):
            layer.mlp = DeepSeekSpecMoE(layer.mlp, index, self)
            self.hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(self.source_residual))
        self.hooks.append(model.get_input_embeddings().register_forward_hook(self.iteration))
        self.defaults = self.defaults.to('cuda:0')
        self.manager = DeepSeekManager(model, device=torch.device('cuda:0'), num_prefetch_layers=1,
                                       pin_memory=True, use_preallocated_buffers=True,
                                       offload_modules=['mlp.experts'], prefetch_mode=modes.SELECTIVE)
        self.manager.set_row_indices_callback(self.missing_route)
        self.manager.prepare_for_offloading(torch.bfloat16)

    def source_residual(self, _module, args):
        self.residual = args[0]

    def iteration(self, _module, _args, _result):
        self.prefill, self.first = self.first, False
        self.choice = None
        if self.manager.transfer_events:
            raise ValueError('YALIS retained transfers from a previous Token')
        # The two physical buffers remain allocated. Each iteration starts at layer 1.
        self.manager.layers_on_gpu.clear()

    def missing_route(self, index):
        raise ValueError(f'YALIS speculative route was not produced for routed layer {index}')

    def begin_request(self):
        self.first = True

    def end_request(self):
        self.choice = self.residual = None

    def receipt(self):
        if not self.speculative_routes:
            raise ValueError('YALIS speculative execution was not exercised')
        return dict(prefetch_layers=1, expert_transfer='YALIS selective row buffers',
                    direct_speculative_routes=self.speculative_routes,
                    calibration_tokens=self.calibration_tokens, kernel=self.kernel)

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.manager.cleanup()
        dist.destroy_process_group()
        self.rank.cleanup()


if __name__ == '__main__':
    workload.run(workload.parser(__doc__).parse_args(), DeepSeekSpeculating)
