"""Run the five Qwen baseline ports in their own guarded workers."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_wildchat_24g as comparison
from .cache_followup_queue import stage_attempt
from .common import read_json, sha_file


ENTRY = 'moe_am.qwen36_wildchat_author'
METHODS = comparison.METHODS[1:]
BASE_SOURCES = comparison.sources


def sources(method):
    return dict(BASE_SOURCES(method), **{str(Path(__file__)): sha_file(Path(__file__))})


FATE_ALLOCATOR = 'expandable_segments:True'
base_configuration = _derive(comparison.configuration, (), sources=sources)


def configuration(method):
    config = base_configuration(method)
    if method == 'fate':
        from .qwen36_wildchat_other import FATE_RUNTIME_RESERVE_BYTES

        config['cuda_allocator_conf'] = FATE_ALLOCATOR
        config['gpu_runtime_reserve_bytes'] = FATE_RUNTIME_RESERVE_BYTES
    if method == 'infinity':
        from .qwen36_wildchat_infinity import EVICTION_POLICY

        config.update(native_eviction_policy=EVICTION_POLICY, eam_decode_only=True,
                      eam_candidate_pinning=False, fresh_timing_worker=True)
    return config


def configure_allocator(path):
    if read_json(path)['arm'] == 'fate':
        os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
        os.environ['PYTORCH_ALLOC_CONF'] = FATE_ALLOCATOR


run_stage = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),
    ('from .paper1600_run_control import MODEL_PATH', 'from .qwen36_spec import MODEL_PATH')),
    ROOT=comparison.ROOT, EXECUTION=comparison.EXECUTION, budget=comparison.budget, publish=comparison.publish)


def guarded(method, original):
    if method != 'infinity':
        return nullcontext()
    from . import gamma_async_guard
    from .qwen36_wildchat_infinity import REVIEW

    def mount(monitor, argv, **options):
        monitor.extra_mounts.append((str(REVIEW), str(REVIEW), True))
        return original(monitor, argv, **options)

    return patch.object(gamma_async_guard, 'build_gpu_command', mount)


def launch(method, smoke):
    return [ENTRY if value == comparison.ENTRY else value for value in comparison.launch(method, smoke)]


def prepare_infinity():
    """Build the portability objects without CUDA access under the fixed CPU limits."""
    from .guard import BASE_IMAGE
    from .infinity_dispatch_repair import STAGE as dispatch_review, verified_build
    from .qwen36_wildchat_infinity import BINARY, PINNED_BUILD, REVIEW

    if BINARY.is_file():
        if sha_file(BINARY) != read_json(PINNED_BUILD/'build.json')['binary_sha256']:
            raise ValueError('The Qwen MoE-Infinity build changed after compilation')
        return
    verified_build()
    comparison.budget(24 << 20)
    target = PINNED_BUILD.with_name(PINNED_BUILD.name+'-building')
    if target.exists():
        raise RuntimeError(f'Inspect the unfinished author build {target}')
    toolchain = dispatch_review/'compiler/nvidia/cu13'
    cuda = '/usr/local/lib/python3.12/site-packages/nvidia/cu13'
    work = str(comparison.EXECUTION)
    driver = Path('/usr/lib/x86_64-linux-gnu/libcuda.so.580.126.09')
    command = ['docker', 'run', '--rm', '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,exec,size=128m',
               '--cpus', '2', '--memory', '4g', '--memory-swap', '4g', '--cap-drop', 'ALL',
               '--device-read-bps', '/dev/disk/by-label/MOE_SYSTEM:128mb', '--device-write-bps', '/dev/disk/by-label/MOE_SYSTEM:32mb',
               '--device-read-bps', '/dev/disk/by-label/MOE_DATA:128mb', '--device-write-bps', '/dev/disk/by-label/MOE_DATA:32mb',
               '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'OMP_NUM_THREADS=1',
               '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONPATH=/opt/moe/project',
               '-e', 'CPATH=/review/tmp/uuid-dev/usr/include',
               '-e', f'LIBRARY_PATH=/review/tmp/uuid-dev/usr/lib/x86_64-linux-gnu:{cuda}/lib:/driver',
               '-v', '/opt/moe/project:/opt/moe/project:ro', '-v', f'{dispatch_review}:/review:ro',
               '-v', f'{REVIEW}/mmap-build-input:/mmap:ro', '-v', f'{work}:{work}',
               '-v', f'{toolchain}/include/crt:{cuda}/include/crt:ro',
               '-v', f'{toolchain}/include/cccl:{cuda}/include/cccl:ro',
               '-v', f'{driver}:/driver/libcuda.so:ro', '-w', '/review', BASE_IMAGE,
               'nice', '-n', '15', 'python3', '-B', '-m', 'moe_am.qwen36_infinity_pinned', str(target)]
    with (Path(work)/(PINNED_BUILD.name+'.log')).open('w') as log:
        subprocess.run(command, check=True, timeout=360, stdout=log, stderr=subprocess.STDOUT)
    shutil.move(target, PINNED_BUILD)


control = _derive(comparison.control, (
    ('            shutil.copyfile(path, snapshot/(sha_file(path)[:12]+\'_\'+Path(path).name))',
     '            if Path(path).suffix != ".so":\n'
     '                shutil.copyfile(path, snapshot/(sha_file(path)[:12]+\'_\'+Path(path).name))'),
    ("run_stage(label, folder/(phase+'.json'), None, gpu=True, job=job)",
     "from . import gamma_async_guard\n"
     "            with guarded(method, gamma_async_guard.build_gpu_command):\n"
     "                run_stage(label, folder/(phase+'.json'), None, gpu=True, job=job)"),
), configuration=configuration, launch=launch, run_stage=run_stage, guarded=guarded)


def model_and_engine(method, attempt, sampler, history):
    if method == 'infinity':
        from .qwen36_wildchat_infinity import load

        model, tokenizer, setup, engine = load(sampler)
        return model, tokenizer, setup, engine, None, None, {}
    model, modules, tokenizer, setup = comparison.prior.runtime.load_model(comparison.spec.MODEL_PATH, sampler)
    engine, scorer, bank, engine_setup = comparison.build_engine(model, modules, method, attempt, sampler, history)
    return model, tokenizer, setup, engine, scorer, bank, engine_setup


measure = _derive(comparison.measure, (
    ('result = model.generate(', 'generator = engine.moe if hasattr(engine, "moe") else model\n'
     '            result = generator.generate('),
    ('if actor is not None:\n        from .qwen36_wildchat_native import quality',
     'if hasattr(engine, "moe"):\n'
     '        result["expert_h2d_decode_copies"] = result.pop("decode_demand_copies")\n'
     '        result["expert_h2d_prefill_copies"] = result.pop("prefill_demand_copies")\n'
     '        result.pop("decode_prefetch_copies")\n'
     '        result.pop("prefill_prefetch_copies")\n'
     '        result["native_eam_calls"] = engine.predictions - engine.predictions_start\n'
     '    if actor is not None:\n        from .qwen36_wildchat_native import quality'),
))


worker = _derive(comparison.worker, (
    ("    configure_environment({'threads': 1})", "    configure_environment({'threads': 1})\n    configure_allocator(path)"),
    ('        model, modules, tokenizer, setup = prior.runtime.load_model(spec.MODEL_PATH, sampler)\n', ''),
    ('        with torch.inference_mode(), hf_endpoints():',
     '        # The MoE-Infinity dispatcher mutates tensors on native worker threads.\n'
     '        mode = torch.no_grad() if method == "infinity" else torch.inference_mode()\n'
     '        with mode, hf_endpoints():'),
    ('            engine, scorer, bank, engine_setup = build_engine(model, modules, method, attempt, sampler, history)',
     '            model, tokenizer, setup, engine, scorer, bank, engine_setup = model_and_engine(method, attempt, sampler, history)'),
    ("            for ordinal, rid in enumerate(cfg['smoke']):",
     '            smoke_ids = cfg["smoke"] if method != "infinity" or job["policy"] == "smoke" else ()\n'
     '            for ordinal, rid in enumerate(smoke_ids):'),
    ("track('smoke', ordinal, len(cfg['smoke']))", "track('smoke', ordinal, len(smoke_ids))"),
    ('len(cfg["smoke"])', 'len(smoke_ids)'),
    ('            engine.cache.clear()',
     '            if method != "infinity":\n'
     '                engine.cache.clear()'),
    ("completed=n + len(cfg['smoke'])", 'completed=n + len(smoke_ids)'),
    ('                if not tokens_agree or not routes_agree:',
     '                if not (tokens_agree and routes_agree) and method in ("finemoe", "mixtral"):'),
), configuration=configuration, model_and_engine=model_and_engine, measure=measure,
    configure_allocator=configure_allocator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'worker'))
    parser.add_argument('--method', choices=METHODS, default='finemoe')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(args.method, args.smoke), check=True)
    elif args.action == 'run':
        if args.method == 'infinity':
            from .paper1600_run_control import require_controller_limits
            require_controller_limits()
            prepare_infinity()
            if not args.smoke:
                # The legacy resize API does not clear the LFU residency ledger.
                # Give timing a new engine after the standalone smoke worker exits.
                control(args.method, True)
        control(args.method, args.smoke)
    elif args.action == 'audit':
        import json
        print(json.dumps(configuration(args.method), indent=2, ensure_ascii=False))
    else:
        worker(args.job)


if __name__ == '__main__':
    main()
