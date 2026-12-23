"""Guarded, bounded DALI integration test. No benchmark result is published."""
from contextlib import ExitStack
import sys
from unittest.mock import patch
from . import wc_run
from .common import check_lease, read_json

OUT = wc_run.ROOT.with_name('wc_dali_probe_v2')
EX = wc_run.EXECUTION.with_name(OUT.name)
ENTRY = 'moe_am.wc_dali_probe'


def real_layer(family, layer, stack):
    from safetensors import safe_open
    from .wc_dali_quant import deepseek_layers
    root = wc_run.OLD.MODELS[family][1]
    if family == 'deepseek':
        source = deepseek_layers(root)
        stack.callback(source.close)
        for _ in range(layer):
            _, read = next(source)
        return read
    index = read_json(root/'model.safetensors.index.json')['weight_map']
    def tensor(name):
        key = f'model.language_model.layers.{layer}.mlp.experts.{name}'
        f = stack.enter_context(safe_open(str(root/index[key]), framework='pt', device='cpu'))
        return f.get_slice(key)
    gu, down = tensor('gate_up_proj'), tensor('down_proj')
    return lambda i: (*gu[i].chunk(2, dim=0), down[i])


def probe(family, guard):
    import torch
    import cpuinfer_ext
    from . import wc_dali_native as native
    from . import wc_dali_quant as quant
    _, n, inter, k, bits = quant.GEOMETRY[family]
    physical = int(family == 'deepseek')
    api = native.bindings(torch, native=native.native_modules())
    with ExitStack() as stack:
        read = real_layer(family, physical, stack)
        weights = quant.LayerWeights(quant.Codec(), family, physical, read, guard)
    cpu = cpuinfer_ext.CPUInfer(3)
    op = native.operator(api, 0, family, weights, cpu)
    gates = [torch.zeros(n, 2048, device='cuda', dtype=torch.bfloat16)]
    native.configure_policy(api, gates, [], n, k, n//2)
    work = torch.arange(33, dtype=torch.float32)
    api.solver.set_profile(work, work*0.4, 1.)
    for length in (8, 1):
        guard()
        x = torch.randn(length, 2048, device='cuda', dtype=torch.bfloat16)
        ids = torch.arange(k, device='cuda').repeat(length, 1)
        probs = torch.rand(length, k, device='cuda', dtype=torch.float32).softmax(-1)
        outputs = {}
        for mode in ('cpu', 'gpu', 'both'):
            api.cache.init_cache()
            api.rt.config.naive_all_gpu = mode == 'gpu'
            api.rt.config.naive_all_cpu = mode == 'cpu'
            y = op.forward(x, ids, probs, seq_len_in_step=length)
            outputs[mode] = y.float().cpu()
        ref = outputs['cpu']
        errors = {name: float((y - ref).norm()/ref.norm()) for name, y in outputs.items()}
        print(family, bits, length, 'relative L2 vs CPUInfer', errors, flush=True)
        if not all(0 <= err < (0.35 if bits == 4 else 0.08) for err in errors.values()):
            raise ValueError('DALI GPU numerical check failed')
    if not api.rt.total_gpu_cached_assigned or not api.rt.total_gpu_miss_assigned:
        raise ValueError('Expected both cached and staging kernel calls')
    torch.cuda.synchronize()
    guard()


def projection_probe(guard):
    import torch
    from safetensors import safe_open
    from .wc_dali_linear import MarlinLinear
    from .wc_dali_quant import Codec
    from .wc_dali_native import native_modules
    root = wc_run.OLD.MODELS['qwen'][1]
    key = 'model.language_model.layers.3.self_attn.q_proj.weight'
    file = read_json(root/'model.safetensors.index.json')['weight_map'][key]
    with safe_open(str(root/file), framework='pt', device='cpu') as f:
        w = f.get_tensor(key).cuda()
    projected = MarlinLinear(w, Codec(), native_modules(), guard)
    for length in (8, 1):
        x = torch.randn(1, length, 2048, device='cuda', dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(x, w).float()
        y = projected(x).float()
        error = float((y-expected).norm()/expected.norm())
        print('Qwen Q8 attention', length, error, flush=True)
        if y.shape != expected.shape or not 0 <= error < 0.06:
            raise ValueError('Qwen projection check failed')


def short_request(family, guard):
    from types import SimpleNamespace
    from . import wc_dali, wc_data
    # The v2 controller never accepts this diagnostic as a measurement.
    row = wc_data.load('d1')[0]
    emitted = []
    def emit(request, result):
        if request != row or not 1 <= len(result['generated_ids']) <= 3:
            raise RuntimeError('Failed end-to-end DALI generation')
        emitted.append(len(result['generated_ids']))
    ctx = SimpleNamespace(family=family, guard=guard, model_path=wc_run.OLD.MODELS[family][1],
                          rows=[row], max_new_tokens=3, emit=emit, options=wc_run.options(family, "dali"),
                          budget_bytes=wc_run.OLD.MODELS[family][2])
    settings = wc_dali.run(ctx)
    if len(emitted) != 1 or settings['actual_requests'] != 1:
        raise RuntimeError('Incomplete DALI run')
    print('Short request', family, emitted, settings['slots'], settings['profile']['backbone'], flush=True)


def calibration_probe(family, guard):
    """Exercise the real calibration hooks on a decoder prefix, outside wc_run."""
    from itertools import islice
    from pathlib import Path
    from types import SimpleNamespace
    from . import wc_dali, wc_dali_quant as quant, wc_data, aligned_dali
    from .wc_dali_native import PublicPipeline

    # Include the first linear and full attention blocks on Qwen. Keep all
    # 64/256 experts in the selected layers. No generated sequences or timings.
    depth = 2 if family == 'deepseek' else 4
    original_source = quant.deepseek_layers
    install = aligned_dali._install_qwen

    class Prefix(PublicPipeline):
        def __init__(self, model, banks, gates, residual, experts, top_k, slots, offset, guard, **kw):
            with patch.dict(quant.GEOMETRY, {family:(depth, *quant.GEOMETRY[family][1:])}), \
                    patch.object(quant, 'deepseek_layers', lambda root:islice(original_source(root),depth)):
                super().__init__(model, banks[:depth], gates[:depth], residual[:depth-1], experts,
                                 top_k, slots, offset, guard, **kw)
            decoder = model.model if offset else model.model.language_model
            del decoder.layers[depth + offset:]
            decoder.config.num_hidden_layers = depth + offset

    def prefix_install(modules, pipeline, stack):
        install({i: modules[i] for i in range(depth)}, pipeline, stack)

    ctx = SimpleNamespace(family=family, guard=guard, model_path=wc_run.OLD.MODELS[family][1],
                          rows=wc_data.load('d1')[:1], options=wc_run.options(family, 'dali'),
                          budget_bytes=wc_run.OLD.MODELS[family][2])
    samples = wc_dali.checked(ctx)
    cfg = wc_dali.verify(family, Path('/dali'))
    cfg.update(model_directory=str(ctx.model_path), model_path=str(ctx.model_path))

    def init(torch):
        return torch.zeros(depth-1, 2048, device='cuda', dtype=torch.bfloat16), samples

    with ExitStack() as stack, patch.object(wc_dali, 'PublicPipeline', Prefix), \
            patch.object(aligned_dali, '_install_qwen', prefix_install):
        pipe, _, positions = wc_dali._factory(family, init)(ctx, cfg, stack)
        if positions != 3200 or len(pipe.api.prefetch.res_vec_list) != depth-1:
            raise RuntimeError('Invalid prefix calibration')
        print('Calibration probe', family, depth, pipe.profile['calibration'], flush=True)


def worker(lease, mode):
    check_lease(lease)
    from .deepseek_13gb_native_smoke_v5 import SampledMemoryGuard
    from .retrace_qwen_nvml_recovery import nvml_reader
    from .prefetch_p75_cache import enforce_device_limit
    from .native_author_workload import setup_gpu
    import torch
    import gc

    def enforce(snapshot, *, initial=False):
        enforce_device_limit(snapshot, initial=initial)
        if snapshot['used_bytes'] + (1<<20) > 13_000_000_000:
            raise RuntimeError('DALI probe GPU limit reached')

    with ExitStack() as stack, torch.no_grad():
        guard = SampledMemoryGuard(nvml_reader(stack), enforce, lease, fault_path=OUT/'fault.json').start()
        try:
            setup_gpu(dict(allocator_bytes=4_000_000_000))
            if mode.startswith('cal-'):
                calibration_probe(mode[4:], guard)
            elif mode == 'request':
                projection_probe(guard)
                gc.collect()
                torch.cuda.empty_cache()
                guard()
                short_request('deepseek', guard)
            else:
                for family in ('deepseek', 'qwen'):
                    probe(family, guard)
                    gc.collect()
                    torch.cuda.empty_cache()
                    guard()
        finally:
            guard.stop()
        print('Passed, whole-card peak in bytes', guard.max_device_used_bytes)


def run(mode='layers'):
    from coarse1000_sampled_v1 import runtime
    from . import gamma_async_guard as owner
    def budget(extra=0):
        return wc_run.OLD.stream_budget(extra, root=OUT, execution=EX)
    family = 'qwen' if mode == 'cal-qwen' else 'deepseek'
    budget(8 << 20)
    with patch.multiple(runtime, ROOT=OUT, EXECUTION=EX, budget=budget), \
            wc_run.docker_options(family, 'dali', owner.build_gpu_command):
        path = runtime.run_gpu(lambda lease: ['python3', '-B', '-m', ENTRY, 'worker', lease, mode],
                               label='wc-dali-probe')
        print(path)


if __name__ == '__main__':
    modes = ('layers', 'request', 'cal-deepseek', 'cal-qwen')
    if sys.argv[1:] == ['run']:
        run()
    elif len(sys.argv) == 2 and sys.argv[1] in modes:
        run(sys.argv[1])
    elif len(sys.argv) == 4 and sys.argv[1] == 'worker' and sys.argv[3] in modes:
        worker(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit('Usage: python3 -B -m moe_am.wc_dali_probe ' + '|'.join(modes))
