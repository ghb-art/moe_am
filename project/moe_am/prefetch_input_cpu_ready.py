"""Explicit CPU-route-ready D2H leaf; not a publisher or installed runtime.

The old Event-requiring Copier.copy is retained verbatim. Only the separate
copy_after_cpu_route entry omits its producer wait. Its caller must establish
real source-Gate ID delivery to CPU before publishing; the layer argument is
an identity check, never evidence that CUDA work has completed.
"""
from pathlib import Path
import importlib.util
import os


NAME = 'moe_prefetch_input_cpu_ready_v1'
SOURCE = Path(__file__).with_suffix('.cpp')
BASE_SOURCE = Path(__file__).with_name('prefetch_input_event.cpp')
BASE_HELPER = Path(__file__).with_name('prefetch_input_event.py')
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_input_cpu_ready_cpu_v1/native')
REFERENCES = {
    BASE_SOURCE: 'e0b460fc3ad7bb3aaf12760e1e89470c4c4fa7cfb5f44abafafb687f7a8a72df',
    BASE_HELPER: 'db685f7d49c8c7f33337aa022a7904ccceeba6c8b18b1945cebb1015878507a4',
}
OLD_NAMESPACE, NEW_NAMESPACE = 'event_input', 'cpu_route_ready_input'
CFLAGS = ('-O2', '-g0', '-ffp-contract=off')

PROTOCOL = r'''
// Pure scalar geometry, shared by the explicit entry and CPU-only contracts.
// This cannot establish that a model Gate has completed or its IDs reached CPU.
static void checked_cpu_route_protocol(int64_t generation,int64_t previous_generation,
                                      int64_t step,int target,size_t count,
                                      int64_t max_steps,int source_layer) {
    if(target<2 || target>26 || source_layer<1 || source_layer!=target-1)
        throw std::invalid_argument("CPU-route-ready entry requires predict target2..26 and matching source1..25");
    const int expected=target==2 ? 3 : 2;
    const int offset=3*(target-2);
    if(generation<1 || generation<previous_generation || max_steps<1 || max_steps>64 ||
            step<0 || step>=max_steps || count!=size_t(expected) || offset<0 || offset+expected>77)
        throw std::invalid_argument("CPU-route-ready entry requires predict target2..26 and matching source1..25");
}
'''
EXPORT = r'''
    module.def("validate_cpu_route_protocol",[](int64_t generation,int64_t previous_generation,
                                               int64_t step,int target,size_t count,
                                               int64_t max_steps,int source_layer) {
        checked_cpu_route_protocol(generation,previous_generation,step,target,count,max_steps,source_layer);
        return std::make_tuple(3*(target-2),count,count*VectorBytes);
    });
'''
OLD_SIGNATURE = '''    std::tuple<int64_t, int64_t> copy(int64_t generation, int64_t step, int target,
                                     const std::vector<Tensor>& sources, uint64_t ready) {'''
NEW_SIGNATURE = '''    std::tuple<int64_t, int64_t> copy_after_cpu_route(int64_t generation, int64_t step, int target,
                                                     const std::vector<Tensor>& sources, int source_layer) {'''
OLD_VALIDATION = '''        const int count = target == 2 ? 3 : 2;
        const int offset = target == 27 ? 75 : 3*(target-2);
        if (generation < 1 || generation < generation_ || step < 0 || step >= storage_.size(0) ||
                target < 2 || target > 27 || static_cast<int>(sources.size()) != count ||
                offset < 0 || offset+count > 77 || !ready)
            throw std::invalid_argument("Invalid native input generation, slot, target, or producer event");'''
NEW_VALIDATION = '''        checked_cpu_route_protocol(generation,generation_,step,target,sources.size(),
                                   storage_.size(0),source_layer);
        const int count = target == 2 ? 3 : 2;
        const int offset = target == 27 ? 75 : 3*(target-2);'''
PRODUCER_WAIT = '''            checked("cudaStreamWaitEvent", wait_event_(stream_,
                reinterpret_cast<void*>(static_cast<uintptr_t>(ready)), 0));
'''
OLD_BINDING = '''        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>());'''
NEW_BINDING = '''        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>())
        .def("copy_after_cpu_route", &Copier::copy_after_cpu_route, py::call_guard<py::gil_scoped_release>());'''


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def _replace_once(value, before, after):
    require(value.count(before) == 1, 'CPU-ready copier derivation boundary changed')
    return value.replace(before, after, 1)


def original_method(source):
    start = source.index(OLD_SIGNATURE)
    end = source.index('\n};', start)
    return source[start:end]


def ready_method(source):
    original = original_method(source)
    edits = ((OLD_SIGNATURE, NEW_SIGNATURE), (OLD_VALIDATION, NEW_VALIDATION), (PRODUCER_WAIT, ''))
    changed = original
    for before, after in edits:
        changed = _replace_once(changed, before, after)
    restored = changed
    # Reinsert at the original try boundary rather than guessing a ready Event.
    boundary = '        try {\n            // No producer-stream packing copies:'
    restored = _replace_once(restored, boundary, '        try {\n' + PRODUCER_WAIT +
        '            // No producer-stream packing copies:')
    restored = _replace_once(restored, NEW_VALIDATION, OLD_VALIDATION)
    restored = _replace_once(restored, NEW_SIGNATURE, OLD_SIGNATURE)
    require(restored == original, 'Explicit CPU-ready method changed data copies, completion, owners or error drain')
    return changed


def expected_source():
    from .common import sha_file
    from . import prefetch_input_event as baseline
    baseline.verify_source()
    require(all(sha_file(path) == wanted for path, wanted in REFERENCES.items()), 'Frozen input Event source changed')
    original = BASE_SOURCE.read_text(); method = ready_method(original)
    changed = _replace_once(original, '\nclass Copier {', PROTOCOL + '\nclass Copier {')
    old_method = original_method(original)
    changed = _replace_once(changed, old_method, old_method + '\n\n' + method)
    changed = _replace_once(changed, OLD_BINDING, NEW_BINDING)
    last = changed.rfind('}')
    changed = changed[:last] + EXPORT + changed[last:]
    require(original.count(OLD_NAMESPACE) == 3 and NEW_NAMESPACE not in original,
        'Expected one independent registered Copier namespace')
    changed = changed.replace(OLD_NAMESPACE, NEW_NAMESPACE)
    restored = changed.replace(NEW_NAMESPACE, OLD_NAMESPACE)
    restored = _replace_once(restored, EXPORT, '')
    restored = _replace_once(restored, NEW_BINDING, OLD_BINDING)
    restored = _replace_once(restored, old_method + '\n\n' + method, old_method)
    restored = _replace_once(restored, PROTOCOL, '')
    require(restored == original, 'CPU-ready extension changed the original Event copy or constructor')
    return changed


def verify_source():
    require(SOURCE.read_text() == expected_source(), 'CPU-ready copier C++ differs from its exact derivative')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, sha_file, now
    from .cpu_native_d2h import _abi_headers
    verify_source(); require(not torch.cuda.is_initialized(), 'CPU-ready copier build must remain CPU-only')
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True); before = Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(NAME, [str(SOURCE)],
            extra_compile_args=list(CFLAGS), extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory), '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(before)
    files = list(directory.glob(NAME + '*.so'))
    require(len(files) == 1 and not torch.cuda.is_initialized(), 'Expected one CPU-only copier binary')
    value = dict(passed=True, torch=torch.__version__, cuda_initialized=False, cflags=list(CFLAGS),
        sources={str(path): sha_file(path) for path in (*REFERENCES, SOURCE, Path(__file__))},
        source_sha256=sha_file(SOURCE), base_source_sha256=REFERENCES[BASE_SOURCE],
        base_helper_sha256=REFERENCES[BASE_HELPER], extension=str(files[0]), extension_sha256=sha_file(files[0]),
        abi=_abi_headers(), GPU_DMA_and_actual_CPU_route_ready_verified=False,
        scope='CPU build and scalar/source geometry only; explicit publisher and real D2H require later GPU smoke', at=now())
    atomic_json(directory/'build.json', value)
    return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_source(); directory = Path(directory).resolve(); value = read_json(directory/'build.json')
    artifact = Path(value['extension']).resolve()
    expected = {str(path) for path in (*REFERENCES, SOURCE, Path(__file__))}
    require(value['passed'] and value['cuda_initialized'] is False and value['torch'] == torch.__version__
        and value['cflags'] == list(CFLAGS) and value['source_sha256'] == sha_file(SOURCE)
        and value['base_source_sha256'] == REFERENCES[BASE_SOURCE]
        and value['base_helper_sha256'] == REFERENCES[BASE_HELPER]
        and set(value['sources']) == expected
        and all(sha_file(path) == wanted for path, wanted in value['sources'].items())
        and artifact.parent == directory and artifact.name.startswith(NAME) and artifact.suffix == '.so'
        and sha_file(artifact) == value['extension_sha256'], 'CPU-ready copier binary/source identity changed')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
