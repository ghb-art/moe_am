"""Optional native finite predicate for Direct's composed BF16 output only.

Matching, every BF16 add, routing and history ownership remain the sealed
DirectComplete implementation. The independent namespace lets both binaries
coexist for actual comparisons. No build, Torch import or scope runs on import.
"""
from pathlib import Path
import importlib.util
import os


NAME = 'moe_cpu_direct_compose_finite_v1'
SOURCE = Path(__file__).with_suffix('.cpp')
BASE_SOURCE = Path(__file__).with_name('cpu_direct_complete.cpp')
BASE_HELPER = Path(__file__).with_name('cpu_direct_complete.py')
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_direct_compose_finite_cpu_v1/native')
REFERENCES = {
    BASE_SOURCE: 'fb4479e95fe6315cd9b8139fadf42fb285dad682e5c752620980c5842c8483e5',
    BASE_HELPER: 'a8b76be4b3b1aeb51881eeda1bb83da1d65e15a0b6f93cf664047d8c55e4d11d',
}
OLD_FINITE = '    const bool finite=at::isfinite(result).all().item<bool>();'
NEW_FINITE = '    const bool finite=route_finite_native::all_finite(result);'
OLD_NAMESPACE = 'direct_complete_native'
NEW_NAMESPACE = 'direct_compose_finite_native'
CFLAGS = ('-O2', '-g0', '-ffp-contract=off')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def expected_source():
    from .common import sha_file
    from . import cpu_direct_complete as baseline
    baseline.verify_source()
    require(all(sha_file(path) == wanted for path, wanted in REFERENCES.items()),
        'Frozen DirectComplete source identity changed')
    original = BASE_SOURCE.read_text()
    require(original.count(OLD_FINITE) == 1 and original.count(NEW_FINITE) == 0,
        'Expected exactly one remaining Direct compose ATen finite predicate')
    require(original.count(OLD_NAMESPACE) == 3 and NEW_NAMESPACE not in original,
        'Expected declaration, close and using for the registered Direct namespace')
    changed = original.replace(OLD_FINITE, NEW_FINITE, 1).replace(OLD_NAMESPACE, NEW_NAMESPACE)
    restored = changed.replace(NEW_NAMESPACE, OLD_NAMESPACE).replace(NEW_FINITE, OLD_FINITE, 1)
    require(restored == original, 'Compose finite changed more than its predicate and native type namespace')
    return changed


def verify_source():
    require(SOURCE.read_text() == expected_source(), 'Direct compose-finite C++ differs from exact derivative')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, sha_file, now
    verify_source(); require(not torch.cuda.is_initialized(), 'Compose-finite build must stay CPU-only')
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
    require(len(files) == 1 and not torch.cuda.is_initialized(), 'Expected one CPU-only compose-finite binary')
    value = dict(passed=True, torch=torch.__version__, cflags=list(CFLAGS), cuda_initialized=False,
        sources={str(path): sha_file(path) for path in (*REFERENCES, SOURCE, Path(__file__))},
        base_source_sha256=REFERENCES[BASE_SOURCE], base_helper_sha256=REFERENCES[BASE_HELPER],
        source_sha256=sha_file(SOURCE), extension=str(files[0]), extension_sha256=sha_file(files[0]),
        definition='One compose finite predicate; same BF16 additions, match, route, history and tensor capacities',
        at=now())
    atomic_json(directory/'build.json', value)
    return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_source(); directory = Path(directory).resolve(); value = read_json(directory/'build.json')
    artifact = Path(value['extension']).resolve()
    expected_paths = {str(path) for path in (*REFERENCES, SOURCE, Path(__file__))}
    require(value['passed'] and value['cuda_initialized'] is False and value['torch'] == torch.__version__
        and value['cflags'] == list(CFLAGS) and artifact.parent == directory
        and artifact.name.startswith(NAME) and artifact.suffix == '.so'
        and value['source_sha256'] == sha_file(SOURCE)
        and value['base_source_sha256'] == REFERENCES[BASE_SOURCE]
        and value['base_helper_sha256'] == REFERENCES[BASE_HELPER]
        and set(value['sources']) == expected_paths
        and all(sha_file(path) == wanted for path, wanted in value['sources'].items())
        and sha_file(artifact) == value['extension_sha256'], 'Compose-finite binary/source/compiler identity changed')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def make_history(base, lead, *, module=None, finite=None):
    """Use the original history implementation and existing bank verbatim."""
    from .cpu_direct_complete import make_history as original
    return original(base, lead, module=load() if module is None else module, finite=finite)
