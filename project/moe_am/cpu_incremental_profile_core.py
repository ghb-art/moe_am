"""Independent native CPU-stage diagnostics; never used by formal timing.

Math/order/dtypes and shared historical arrays match cpu_native_kernel.cpp.
The instrumented module only adds steady-clock counters and metadata. Build
under the existing CPU-only resource guard, then install before model/history
construction. No import starts a worker or initializes Torch/CUDA.
"""
from contextlib import contextmanager
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

NAME = 'moe_cpu_incremental_profile_core_v1'
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_cpu_incremental_profile_v1/native_build')
MATCH_KEYS = ('query_pack_convert_scale_ns', 'query_gate_projection_ns',
              'query_center_normalize_ns', 'offline_temp_allocate_ns',
              'offline_gemv_ns', 'offline_filter_select_ns', 'online_temp_allocate_ns',
              'online_gemv_ns', 'online_filter_select_ns', 'match_total_ns')
ROUTE_KEYS = ('route_compose_and_finite_ns', 'route_gamma_multiply_ns',
              'route_gate_and_finite_ns', 'route_softmax_top6_ns', 'route_total_ns')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    from .common import atomic_json, now, sha_file
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU diagnostic build must not initialize CUDA')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source, old = Path(__file__).with_suffix('.cpp'), Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(
            NAME, [str(source)], extra_compile_args=['-O2', '-g0', '-ffp-contract=off'],
            extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory),
                         '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(old)
    files = list(directory.glob(NAME+'*.so'))
    if len(files) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('CPU profile build is absent/ambiguous or initialized CUDA')
    receipt = {'passed': True, 'torch': torch.__version__, 'source_sha256': sha_file(source),
        'baseline_source_sha256': sha_file(source.with_name('cpu_native_kernel.cpp')),
        'extension': str(files[0]), 'extension_sha256': sha_file(files[0]),
        'cflags': ['-O2', '-g0', '-ffp-contract=off'], 'cuda_initialized': False, 'at': now()}
    atomic_json(directory/'build.json', receipt)
    return receipt


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    receipt = read_json(Path(directory)/'build.json')
    source = Path(__file__).with_suffix('.cpp')
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('source_sha256') != sha_file(source)
            or receipt.get('baseline_source_sha256') != sha_file(source.with_name('cpu_native_kernel.cpp'))
            or receipt.get('extension_sha256') != sha_file(receipt['extension'])):
        raise RuntimeError('CPU diagnostic native source/artifact identity changed')
    spec = importlib.util.spec_from_file_location(NAME, receipt['extension'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProfileMatcher:
    """Forward unchanged calls while storing independent diagnostic timings."""
    def __init__(self, native, collector):
        if not isinstance(getattr(collector, 'native_calls', None), list):
            raise ValueError('Profile collector needs a native_calls list')
        self.native, self.collector = native, collector
        self.step = self.layer = None

    def add_layer(self, *args, **kwargs):
        return self.native.add_layer(*args, **kwargs)

    def _record(self, phase, layer, started, finished):
        if getattr(self.collector, 'active', True) is not True:
            return
        keys = MATCH_KEYS if phase == 'match' else ROUTE_KEYS
        profile = self.native.profile()
        values = {key: profile[key] for key in keys}
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError('Native CPU stage time is invalid')
        self.collector.native_calls.append({'phase': phase, 'step': self.step, 'layer': layer,
            'start_ns': started, 'end_ns': finished,
            'cpu_started_ns': started, 'cpu_finished_ns': finished,
            'cpu_wall_ns': finished-started, 'native_profile': values})

    def match(self, layer, a, m, step):
        self.step, self.layer = step, layer
        started = time.perf_counter_ns()
        result = self.native.match(layer, a, m, step)
        finished = time.perf_counter_ns()
        self._record('match', layer, started, finished)
        return result

    def route(self, layer, z, m, a, compose):
        if self.layer is not None and self.layer != layer:
            raise ValueError('Profile route layer does not match its query')
        started = time.perf_counter_ns()
        result = self.native.route(layer, z, m, a, compose)
        finished = time.perf_counter_ns()
        self._record('route', layer, started, finished)
        return result


class ProfileModule:
    def __init__(self, module, collector):
        self.module, self.collector = module, collector

    def Matcher(self, *args, **kwargs):
        return ProfileMatcher(self.module.Matcher(*args, **kwargs), self.collector)


@contextmanager
def installed(collector, *, directory=DEFAULT_BUILD, module=None):
    """Enter inside retained execution, before NativeCpuHistory is built.

    The frozen history/request classes resolve their native load dynamically;
    replacing only this factory leaves candidate resolution, values, online
    commit, BF16 route state and CPU-ID delivery on their original path.
    """
    from . import cpu_native_core as native
    original = native.load
    def diagnostic_load(*_args, **_kwargs):
        return ProfileModule(module if module is not None else load(directory), collector)
    native.load = diagnostic_load
    try:
        yield
    finally:
        native.load = original


def validate(lease_path=None, *, directory=DEFAULT_BUILD):
    """Paired first2 fixed requests x8 decode x25 targets, entirely on CPU.

    One raw history/key/weight source is shared. Only the two small causal
    request states differ. This is diagnostic math equivalence, not real D2H
    or GPU timing. Full50/80k predictor quality is reused by the controller.
    """
    import struct
    from types import SimpleNamespace
    import numpy as np
    import torch
    from .common import check_lease, now, sha_file
    from .cpu_native_core import NativeCpuHistory, NativeCpuRequest, load as baseline_load
    from .gamma_async_accuracy import _prior, _load_records
    from .gamma_async_cpu_index import CpuGammaGate
    from .local_single_cpu_core import CpuGateBank
    from .gamma_async_report import REQUEST_IDS
    if torch.cuda.is_initialized():
        raise RuntimeError('Diagnostic native calibration must remain CPU-only')
    torch.set_num_threads(1)
    check_lease(lease_path)
    manifest, _, _, _ = _prior()
    records = _load_records(manifest, lease_path)
    for record in records.values(): record['dataset'] = 'gsm8k'
    baseline, diagnostic = baseline_load(), load(directory)
    collector = SimpleNamespace(native_calls=[], active=True)
    history = NativeCpuHistory([records[rid] for rid in sorted(records)],
        CpuGammaGate(CpuGateBank.from_checkpoint(manifest['model_path'])),
        native_module=baseline, lease_path=lease_path)

    class Capture:
        def __init__(self, inner): self.inner, self.last_match = inner, None
        def add_layer(self, *args): return self.inner.add_layer(*args)
        def match(self, *args):
            self.last_match = self.inner.match(*args)
            return self.last_match
        def route(self, *args): return self.inner.route(*args)
    class CapturedModule:
        def __init__(self, inner): self.inner = inner
        def Matcher(self, *args): return Capture(self.inner.Matcher(*args))

    checked = 0
    for rid in REQUEST_IDS[:2]:
        check_lease(lease_path)
        record = records[rid]
        history.native_module = CapturedModule(baseline)
        old = NativeCpuRequest(history, record, audit=True)
        history.native_module = CapturedModule(ProfileModule(diagnostic, collector))
        new = NativeCpuRequest(history, record, audit=True)
        with torch.inference_mode():
            for step in range(8):
                for request in (old, new): request.begin_token(step)
                for layer in range(2, 27):
                    for request in (old, new):
                        request.reveal('m', layer-2, record['ffn'][step, layer-2])
                        request.reveal('a', layer-1, record['a'][step, layer-1])
                    z = record['router_residual'][step, layer-2]
                    left, right = old.first(layer, z), new.first(layer, z)
                    for field in ('candidate', 'fallback_reason', 'raw_candidates',
                                  'valid_candidates', 'ids', 'score'):
                        if left[field] != right[field]:
                            raise ValueError(f'Instrumented native {field} differs at {rid}/{step}/{layer}')
                    if not torch.equal(left['state'].view(torch.int16), right['state'].view(torch.int16)):
                        raise ValueError('Instrumented native BF16 prediction state differs')
                    for field in ('query_keys', 'query_valid', 'query_zero'):
                        if not np.array_equal(left[field], right[field]):
                            raise ValueError('Instrumented native query key/mask differs')
                    first, second = old.native.last_match, new.native.last_match
                    if (first.valid != second.valid or first.zero != second.zero
                            or first.valid_candidates != second.valid_candidates
                            or not torch.equal(first.keys.view(torch.int32), second.keys.view(torch.int32))):
                        raise ValueError('Instrumented native match outputs differ')
                    for a, b in zip(first.winners, second.winners):
                        if a.index != b.index or any(struct.pack('f', getattr(a, field)) !=
                                struct.pack('f', getattr(b, field)) for field in ('score', 'a_score', 'm_score')):
                            raise ValueError('Instrumented native region winner/score differs')
                    checked += 1
                for request in (old, new):
                    request.reveal('m', 25, record['ffn'][step, 25])
                    request.reveal('a', 26, record['a'][step, 26]); request.commit_token()
        old.end_request(); new.end_request()
    if checked != 400 or len(collector.native_calls) != 800 or torch.cuda.is_initialized():
        raise ValueError('CPU diagnostic calibration event coverage differs')
    if any(row['native_profile'][row['phase']+'_total_ns'] <= 0 for row in collector.native_calls):
        raise ValueError('Native timing markers were not actually executed')
    return {'passed': True, 'requests': 2, 'decode_per_request': 8, 'events': checked,
        'native_calls': len(collector.native_calls), 'mismatch_events': 0,
        'query_keys_masks_region_winners_and_scores_equal': True,
        'bf16_state_and_ordered_top6_equal': True, 'cuda_initialized': False,
        'baseline_source_sha256': sha_file(Path(__file__).with_name('cpu_native_kernel.cpp')),
        'diagnostic_source_sha256': sha_file(Path(__file__).with_suffix('.cpp')),
        'scope': 'CPU native diagnostic equivalence only, first2 fixed requests x8 decode; no D2H/GPU/model timing.',
        'at': now()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('build',))
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args()
    print(json.dumps(build(args.build_dir)))
