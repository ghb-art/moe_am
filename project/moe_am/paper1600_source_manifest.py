"""Freeze the complete local Python source inventory for the new study.

Old studies keep their original inventories. This inventory belongs only to
the new 1600-request experiment and is checked again before each worker.
"""
from pathlib import Path
import os
import shutil
import tempfile

from .common import digest, read_json, sha_file

PROJECT = Path('/opt/moe/project')
from .paper_wildchat_supervisor import EXECUTION
NATIVE_BUILDS = (
    ('/opt/moe/data/execution/deepseek_history_bitwidth_v1/native_build', 'history_bitwidth_kernel.cpp'),
    ('/opt/moe/data/execution/deepseek_wildchat_ready_v1/scored_route_build', 'wildchat_ready_cpu.cpp'),
    ('/opt/moe/data/execution/deepseek_prefetch_residual_fused_v1/native', 'prefetch_residual_native.cpp'),
    ('/opt/moe/data/execution/deepseek_prefetch_native_h2d_v1/native_h2d', 'prefetch_native_h2d.cpp'),
    ('/opt/moe/data/execution/deepseek_prefetch_lean_v1/native_inputs', 'prefetch_direct_inputs.cpp'),
)


def current():
    roots = [PROJECT/'moe_am'] + sorted(p for p in PROJECT.glob('coarse1000*') if p.is_dir())
    inventory = {}
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError('Unsafe project package: ' + str(root))
        for path in sorted(root.rglob('*')):
            if path.suffix not in ('.py', '.cpp', '.cc', '.c', '.h', '.hpp', '.cu', '.cuh'): continue
            if '__pycache__' in path.parts: continue
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(PROJECT):
                raise ValueError('Unsafe project source: ' + str(path))
            inventory[str(path)] = sha_file(path)
    tests = PROJECT/'tests'
    test_paths = list(tests.glob('test_paper1600_*.py'))
    for extra in ('__init__.py', 'test_fine_replacement_policy.py'):
        path = tests/extra
        if path.exists() or path.is_symlink(): test_paths.append(path)
    for path in sorted(test_paths):
        if path.is_symlink() or not path.is_file(): raise ValueError('Unsafe contract test source')
        inventory[str(path)] = sha_file(path)
    if not inventory: raise ValueError('Empty source inventory')
    return inventory


def native_artifacts():
    """Bind the exact existing native builds and their source/ABI receipts."""
    result = {}
    for name, source_name in NATIVE_BUILDS:
        directory = Path(name); receipt = directory/'build.json'
        if receipt.is_symlink() or not receipt.is_file(): raise ValueError('Missing native build receipt: '+name)
        value = read_json(receipt)
        artifact = Path(value.get('extension', ''))
        source = PROJECT/'moe_am'/source_name
        if (value.get('passed') is not True or value.get('torch') != '2.11.0+cu130'
                or source.is_symlink() or not source.is_file() or value.get('source_sha256') != sha_file(source)
                or artifact.is_symlink() or not artifact.is_file()
                or not artifact.resolve().is_relative_to(directory.resolve())
                or sha_file(artifact) != value.get('extension_sha256')):
            raise ValueError('Native build identity differs: '+name)
        result[str(receipt)] = sha_file(receipt)
        result[str(artifact)] = sha_file(artifact)
    return result


def freeze(*, budget, source_root=None):
    """Save an immutable copy before any new model experiment is launched."""
    if not callable(budget): raise TypeError('An explicit storage budget is required')
    sources = current(); native = native_artifacts(); identity = digest(sources)
    root = Path(source_root or EXECUTION/'source')/identity
    root.mkdir(parents=True, exist_ok=True)
    missing = sum(Path(name).stat().st_size for name in sources
                  if not (root/Path(name).relative_to(PROJECT)).exists())
    budget(missing + (1 << 20))
    for name, expected in sources.items():
        source = Path(name); target = root/source.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not target.is_file() or sha_file(target) != expected:
                raise ValueError('Existing source snapshot differs: ' + str(target))
            continue
        fd, temporary = tempfile.mkstemp(prefix='.snapshot-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as out, source.open('rb') as inp:
                shutil.copyfileobj(inp, out); out.flush(); os.fsync(out.fileno())
            if sha_file(temporary) != expected: raise ValueError('Source changed while snapshotting: '+name)
            os.link(temporary, target, follow_symlinks=False)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
    if sources != current() or native != native_artifacts():
        raise ValueError('Source or native build inventory changed while snapshotting')
    return {'source_sha256':sources, 'source_identity':identity, 'source_snapshot':str(root),
            'native_artifact_sha256':native}


def verify(config):
    expected = config.get('source_sha256')
    if not isinstance(expected, dict) or not expected or expected != current():
        raise ValueError('Frozen experiment source inventory changed')
    value = digest(expected)
    if config.get('source_identity') != value:
        raise ValueError('Source inventory digest differs')
    if config.get('native_artifact_sha256') != native_artifacts():
        raise ValueError('Frozen native build identity differs')
    root = Path(config.get('source_snapshot', ''))
    if (root.is_symlink() or not root.is_dir()
            or root.resolve() != (EXECUTION/'source'/value).resolve()):
        raise ValueError('Frozen source snapshot path differs')
    for name, expected_sha in expected.items():
        path = root/Path(name).relative_to(PROJECT)
        if path.is_symlink() or not path.is_file() or sha_file(path) != expected_sha:
            raise ValueError('Frozen source snapshot changed: ' + str(path))
    return value
