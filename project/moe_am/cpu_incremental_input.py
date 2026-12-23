"""Incremental fixed-slot D2H: a/m plus first-target residual only.

This opt-in adapter borrows the original GPU snapshots, pinned CPU store and
producer events. Its synchronous native call drains only the existing input
copy stream, then publishes CPU views. No new CUDA storage, stream or event
is created. Installation is Torch/CUDA-lazy; loading happens on first copy.
"""
from contextlib import contextmanager
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

NAME = 'moe_cpu_incremental_input_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_cpu_incremental_z_v1/native_input_build')
COUNTERS = ('d2h_packets', 'd2h_copy_calls', 'd2h_merged_packets',
            'd2h_fallback_packets', 'd2h_logical_vectors')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    from .common import atomic_json, now, sha_file
    from .cpu_native_d2h import _abi_headers

    if torch.cuda.is_initialized():
        raise RuntimeError('Native input build must remain CPU-only')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_suffix('.cpp')
    previous = Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(
            NAME, [str(source)], extra_compile_args=['-O2', '-g0', '-ffp-contract=off'],
            extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory),
                         '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(previous)
    files = list(directory.glob(NAME+'*.so'))
    if len(files) != 1:
        raise RuntimeError('Expected unique native input extension')
    if torch.cuda.is_initialized():
        raise RuntimeError('Native input build initialized CUDA')
    result = {'passed': True, 'torch': torch.__version__, 'source_sha256': sha_file(source),
              'extension': str(files[0]), 'extension_sha256': sha_file(files[0]),
              'cuda_initialized': False, 'abi': _abi_headers(), 'at': now()}
    atomic_json(directory/'build.json', result)
    return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file

    receipt = read_json(Path(directory)/'build.json')
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('source_sha256') != sha_file(Path(__file__).with_suffix('.cpp'))
            or receipt.get('extension_sha256') != sha_file(receipt['extension'])):
        raise RuntimeError('Native input build identity differs')
    spec = importlib.util.spec_from_file_location(NAME, receipt['extension'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _counts(pool):
    if getattr(pool, '_native_input_generation', None) != pool.generation:
        pool._native_input_generation = pool.generation
        pool._native_input_counts = {name: 0 for name in COUNTERS}
        pool._native_input_prepare_wall_ns = 0
        pool._incremental_d2h_bytes = 0
    return pool._native_input_counts


def prepare(pool, packet, *, factory=None, path=None, directory=DEFAULT_BUILD):
    if (not pool.active or packet.generation != pool.generation
            or type(packet.slot_index) is not int
            or not 0 <= packet.slot_index < len(pool.packets)
            or pool.packets[packet.slot_index] is not packet):
        raise RuntimeError('Stale native input packet generation')
    if type(packet.step) is not int or not 0 <= packet.step < pool.max_steps:
        raise ValueError('Invalid native input decode position')
    counts = _counts(pool)
    if packet.kind == 'begin':
        if packet.slot_index != packet.step*27:
            raise ValueError('Begin packet does not own its physical slot')
        return
    if packet.kind not in ('predict', 'finish'):
        raise ValueError('Invalid native input packet kind')
    target = packet.layer if packet.kind == 'predict' else 27
    if (type(target) is not int or not 2 <= target <= 27
            or (packet.kind == 'predict' and target == 27)):
        raise ValueError('Invalid native input target layer')
    expected = packet.step*27 + (26 if target == 27 else target-1)
    if packet.slot_index != expected or packet.ready is None:
        raise ValueError('Native input packet does not own its slot/event')
    started = time.perf_counter_ns()
    ready = int(packet.ready.cuda_event)
    if not ready:
        raise ValueError('Native producer event must already be recorded')
    names = ('m', 'a', 'z') if target == 2 else ('m', 'a')
    if target != 2 and packet.z is not None:
        raise ValueError('Incremental input must not resend a residual after the first target')
    sources = tuple(getattr(packet, name) for name in names)
    copier = getattr(pool, '_incremental_input_copier', None)
    if copier is None:
        from .cpu_native_d2h import loaded_cudart_path
        native_factory = factory or load(directory).Copier
        copier = native_factory(pool.storage, path or loaded_cudart_path(),
                                int(pool.stream.cuda_stream), int(pool.stream.device.index))
        pool._incremental_input_copier = copier
    # C++ checks aliasing/layout and native BF16/device while the source Tensor
    # owners stay alive. Unsupported layouts fail explicitly; no hidden copy.
    submitted, waited = copier.copy(pool.generation, packet.step, target, sources, ready)
    offset = 75 if target == 27 else 3*(target-2)
    # copy() returns only after this dedicated D2H stream is complete. The
    # original copied Events stay unused, so their lazy handles need no init.
    for index, name in enumerate(names):
        object.__setattr__(packet, name, pool.storage[packet.step, offset+index])
    elapsed = time.perf_counter_ns() - started
    # Count only a completed native copy with all CPU views published. This
    # wall interval includes Python/native handoff and first-load costs, while
    # the old worker submit/wait fields retain their native-inner definitions.
    pool._native_input_prepare_wall_ns += elapsed
    pool.copy_submit_ns += submitted
    pool.wait_ns += waited
    counts['d2h_packets'] += 1
    counts['d2h_copy_calls'] += 1
    counts['d2h_merged_packets'] += 1
    counts['d2h_logical_vectors'] += len(sources)
    pool._incremental_d2h_bytes = getattr(pool, '_incremental_d2h_bytes', 0)+len(sources)*4096


@contextmanager
def installed(*, module=None, directory=DEFAULT_BUILD):
    from .cpu_background_actor import InputSlots

    old_prepare, old_stats = InputSlots.prepare, InputSlots.stats

    def replacement(pool, packet):
        return prepare(pool, packet, factory=None if module is None else module.Copier,
                       directory=directory)

    def stats(pool):
        result = old_stats(pool)
        result.update(_counts(pool))
        result['d2h_fallback_reasons'] = {}
        result['incremental_residual'] = True
        result['d2h_input_bytes'] = getattr(pool, '_incremental_d2h_bytes', 0)
        result['d2h_prepare_wall_ns'] = pool._native_input_prepare_wall_ns
        result['d2h_timing_scope'] = 'native_inner_only'
        result['d2h_native_inner_submit_ns'] = pool.copy_submit_ns
        result['d2h_native_inner_wait_ns'] = pool.wait_ns
        return result

    InputSlots.prepare, InputSlots.stats = replacement, stats
    try:
        yield
    finally:
        InputSlots.prepare, InputSlots.stats = old_prepare, old_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('build',))
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args()
    print(json.dumps(build(args.build_dir)))


if __name__ == '__main__':
    main()
