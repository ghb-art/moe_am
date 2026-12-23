"""Optional postcopy route finite scan; no build or installation on import.

Only the two existing route finite reductions change implementation. Their
positions, fallback, exception and all routing arithmetic stay unchanged.
The fast path reads CPU contiguous BF16/FP32 exponent bits without Tensor
allocation; unsupported dtype/layout/logical views retain the original ATen
operation. Independent full50 equivalence and CPU timings remain required.
"""
from pathlib import Path
import importlib.util
import os

NAME = 'moe_cpu_postcopy_finite_v1'
SOURCE = Path(__file__).with_suffix('.cpp')
BASE_SOURCE = Path(__file__).with_name('cpu_postcopy_complete.cpp')
BASE_PYTHON = Path(__file__).with_name('cpu_postcopy_complete.py')
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_postcopy_finite_cpu_v1/native')
REFERENCES = {BASE_SOURCE: '8833aa16b4d0195309ec93503be3bfc45d5b7b93164b0ce0cbd6081c467bfe1d',
              BASE_PYTHON: '85b26c95e117ff540af7dee7ade746742cc19a19f1c3f9ca6466438d1f8162b8'}

CPP_SCAN = r'''
// Only route's existing state/logits finite checks use this exact predicate.
// No normalization, projection, reduction arithmetic or model output changes.
namespace route_finite_native {
bool fast_path_supported(const Tensor& value) {
    return value.device().type()==at::kCPU && value.layout()==at::kStrided &&
        value.is_contiguous() && !value.is_neg() && !value.is_conj() &&
        (value.scalar_type()==at::kBFloat16 || value.scalar_type()==at::kFloat);
}
bool reference(const Tensor& value) {
    return at::isfinite(value).all().item<bool>();
}
bool all_finite(const Tensor& value) {
    if(!fast_path_supported(value)) return reference(value);
    const int64_t count=value.numel();
    if(value.scalar_type()==at::kBFloat16) {
        static_assert(sizeof(c10::BFloat16)==sizeof(uint16_t),"Unexpected BF16 size");
        const auto* input=value.const_data_ptr<c10::BFloat16>();
        for(int64_t i=0;i<count;++i)
            if((input[i].x & uint16_t(0x7f80))==uint16_t(0x7f80)) return false;
    } else {
        static_assert(sizeof(float)==sizeof(uint32_t),"Unexpected FP32 size");
        const auto* input=value.const_data_ptr<float>();
        for(int64_t i=0;i<count;++i) {
            uint32_t bits;
            // memcpy reads object representation without float evaluation or
            // strict-aliasing UB, including signaling NaNs and subnormals.
            std::memcpy(&bits,input+i,sizeof(bits));
            if((bits & uint32_t(0x7f800000))==uint32_t(0x7f800000)) return false;
        }
    }
    return true;
}
}  // namespace route_finite_native
'''
CPP_EXPORT = r'''
    // Explicit CPU contracts only; production route calls the same predicate.
    m.def("route_finite",&route_finite_native::all_finite,py::call_guard<py::gil_scoped_release>());
    m.def("route_finite_reference",&route_finite_native::reference,py::call_guard<py::gil_scoped_release>());
    m.def("route_finite_fast_path_supported",&route_finite_native::fast_path_supported);
'''
REPLACEMENTS = (
    ('finite=at::isfinite(state).all().item<bool>();', 'finite=route_finite_native::all_finite(state);'),
    ('if(!at::isfinite(logits).all().item<bool>())', 'if(!route_finite_native::all_finite(logits))'),
)


def expected_source():
    from .common import sha_file
    from .cpu_postcopy_complete import verify_source
    verify_source()
    if any(sha_file(path) != wanted for path, wanted in REFERENCES.items()):
        raise ValueError('Frozen postcopy source identity changed')
    original = BASE_SOURCE.read_text()
    changed = original
    for before, after in REPLACEMENTS:
        if changed.count(before) != 1:
            raise ValueError('Original route finite check boundary changed')
        changed = changed.replace(before, after, 1)
    marker = 'namespace finite_commit_native {'
    if changed.count(marker) != 1:
        raise ValueError('Unique source namespace insertion boundary changed')
    changed = changed.replace(marker, CPP_SCAN+'\n'+marker, 1)
    index = changed.rfind('}')
    changed = changed[:index]+CPP_EXPORT+changed[index:]
    # Distinct native types are necessary to import old/new extensions in
    # the same proof worker; pybind class registration must never collide.
    changed = changed.replace('postcopy_complete_native', 'postcopy_finite_native')
    restored = changed.replace('postcopy_finite_native', 'postcopy_complete_native')
    restored = restored.replace(CPP_SCAN+'\n', '', 1).replace(CPP_EXPORT, '', 1)
    for before, after in reversed(REPLACEMENTS):
        if restored.count(after) != 1:
            raise ValueError('Route finite restoration is ambiguous')
        restored = restored.replace(after, before, 1)
    if restored != original:
        raise ValueError('Finite variant changed more than its two predicates, helper and native type namespace')
    return changed


def verify_source():
    if SOURCE.read_text() != expected_source():
        raise ValueError('Postcopy finite source differs from exact declaration')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, now, sha_file
    verify_source()
    if torch.cuda.is_initialized():
        raise RuntimeError('Finite variant build must remain CPU-only')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'], extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:
        os.chdir(previous)
    files = list(directory.glob(NAME+'*.so'))
    if len(files) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('Expected one CPU-only finite extension')
    value = dict(passed=True, torch=torch.__version__, sources={str(p):sha_file(p)
        for p in (SOURCE, Path(__file__), BASE_SOURCE, BASE_PYTHON)}, extension=str(files[0]),
        extension_sha256=sha_file(files[0]), cuda_initialized=False, at=now())
    atomic_json(directory/'build.json', value)
    return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_source()
    directory = Path(directory).resolve()
    value = read_json(directory/'build.json')
    artifact = Path(value['extension']).resolve()
    if (not value['passed'] or value['torch'] != torch.__version__ or value['cuda_initialized'] is not False
            or any(sha_file(p) != wanted for p,wanted in value['sources'].items()) or artifact.parent != directory
            or value['extension_sha256'] != sha_file(artifact)):
        raise ValueError('Compiled postcopy finite identity changed')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_history(base, pool, *, module=None):
    from .cpu_postcopy_complete import make_history as original
    return original(base, pool, module=load() if module is None else module)
