"""Install and verify the FineMoE-only dependencies. No CUDA device is used here."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

from . import aligned_finemoe as fine
from .common import sha_file
from .spec import BASE_IMAGE


ROOT = Path('/opt/moe/data/execution/wc_author_v2/finemoe_' + fine.COMMIT[:8])
LOCK_SHA = '4ac97570d86ade6395d0247c2b611e1ff2133b01fdb01f7339d84fd2a2113b55'
QWEN_SHA = '0bdb7c74bec211a6f69241342370967f26265753c2a7d8e64f95a9f2b9f3d666'
MODEL_SHA = '42b6ca1cd9a2f0754c3dec97f0708dfa7e97e1b6edd9fac88f3139e4e36316c2'
DEEP_MODEL_SHA = '22c48449baa685cb0d5285232660f2d53517894d795e67294c03c3e9b1332bcf'
SAMPLER_SHA = 'bb558d8676be95457126c82a32600dad206c13e4fb96b4f5d114f1f2483d7f62'
DEEP_SOURCE_SHA = '21a3549c93b3b7744d126286e2d763dcdf957b5f36035a0b61af58ec9d53a28c'
DEEP_NATIVE_SHA = '057248a8da33ddb35281367d5513ac13f1671579d483085b9fb3d69c16acc6ee'
PACKAGES = ('accelerate', 'fla-core', 'flash-linear-attention', 'tokenizers', 'transformers')


def wheels():
    lock = fine.UPSTREAM / 'uv.lock'
    if sha_file(lock) != LOCK_SHA:
        raise ValueError('FineMoE dependency lock changed')
    packages = {}
    for entry in tomllib.loads(lock.read_text())['package']:
        if entry['name'] not in PACKAGES:
            continue
        wheel, = [item for item in entry['wheels'] if item['url'].endswith('py3-none-any.whl')
                  or 'cp310-abi3-manylinux_2_17_x86_64' in item['url']]
        packages[entry['name']] = dict(version=entry['version'], **wheel)
    if set(packages) != set(PACKAGES):
        raise ValueError('Incomplete FineMoE wheel selection')
    return packages


def package_hash(root):
    h = sha256()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected symlink in FineMoE dependencies')
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return h.hexdigest()


def verify(family, root=ROOT):
    """Return the same manifest on the host and inside the guarded worker."""
    if family not in fine.LAYOUTS:
        raise ValueError('Invalid FineMoE family')
    if package_hash(root / 'qwen') != QWEN_SHA:
        raise ValueError('Missing or changed FineMoE Python dependency tree')
    packages = {k: dict(version=v['version'], sha256=v['hash'].removeprefix('sha256:'))
                for k, v in wheels().items()}
    info = dict(image=BASE_IMAGE, torch='2.11.0+cu130', triton='3.6.0', transformers='5.17.0',
                uv_lock_sha256=LOCK_SHA, wheels=packages, packages_sha256=QWEN_SHA,
                generation_sha256=SAMPLER_SHA, einops='0.8.2')
    if family == 'qwen':
        return dict(info, modeling_sha256=MODEL_SHA, causal_conv1d='transformers 5.17.0 unwrapped torch functions',
                    native_sha256=fine.CACHE_HASH, routing_coefficient='bfloat16')
    if (sha_file(root / 'cache.cpp') != DEEP_SOURCE_SHA or sha_file(root / '_cache.so') != DEEP_NATIVE_SHA):
        raise ValueError('Missing or changed FineMoE FP32 cache')
    return dict(info, modeling_sha256=DEEP_MODEL_SHA, cache_source_sha256=DEEP_SOURCE_SHA,
                native_sha256=DEEP_NATIVE_SHA, routing_coefficient='float32',
                yarn_factor=40, mscale_all_dim=0.707)


def _compile(target):
    src = fine.UPSTREAM / 'finemoe/csrc'
    text = (src / 'cache.cpp').read_text()
    before = 'cuda_.copy(workspace_.weight, weight, 2, 3, stream)'
    if text.count(before) != 1:
        raise ValueError('Unexpected FineMoE dispatcher source')
    text = text.replace(before, 'cuda_.copy(workspace_.weight, weight, sizeof(float), 3, stream)')
    if sha256(text.encode()).hexdigest() != DEEP_SOURCE_SHA:
        raise ValueError('Unexpected FP32 routing adaptation')
    (target / 'cache.cpp').write_text(text)
    with TemporaryDirectory(dir='/dev/shm') as tmp:
        shutil.copyfile(target / 'cache.cpp', Path(tmp) / 'cache.cpp')
        recipe = """import shutil, subprocess, sysconfig
shutil.copyfile('/build/cache.cpp', '/tmp/cache.cpp')
subprocess.run(['nice', '-n', '15', 'g++', '-O3', '-g0', '-std=c++17', '-shared', '-fPIC',
                '-I'+sysconfig.get_path('include'), '-I'+src, '/tmp/cache.cpp', src+'/bindings.cpp',
                '-ldl', '-o', '/build/_cache.so'], check=True)
"""
        subprocess.run(['docker', 'run', '--pull=never', '--rm', '--network', 'none', '--read-only',
                        '--tmpfs', '/tmp:rw,nosuid,nodev,size=128m', '--cpus', '2', '--memory', '4g',
                        '--memory-swap', '4g', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
                        '-v', f'{src}:{src}:ro', '-v', f'{tmp}:/build:rw', '--entrypoint', 'python',
                        BASE_IMAGE, '-B', '-c', f'src={str(src)!r}\n' + recipe], check=True)
        shutil.copyfile(Path(tmp) / '_cache.so', target / '_cache.so')


def build():
    from io import BytesIO
    from urllib.request import urlopen

    fine.verify_source(fine.UPSTREAM)
    if not ROOT.exists():
        ROOT.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(ROOT.parent).free < (20 << 30) + (128 << 20):
            raise RuntimeError('Insufficient space for the FineMoE dependencies and disk reserve')
        with TemporaryDirectory(dir=ROOT.parent, prefix='finemoe_install_') as tmp:
            stage = Path(tmp) / 'install'
            stage.mkdir()
            _compile(stage)
            for item in wheels().values():
                with urlopen(item['url'], timeout=45) as req:
                    data = req.read(item['size'] + 1)
                if len(data) != item['size'] or 'sha256:' + sha256(data).hexdigest() != item['hash']:
                    raise ValueError('Unexpected wheel content')
                with ZipFile(BytesIO(data)) as archive:
                    archive.extractall(stage / 'qwen')
            for family in fine.LAYOUTS:
                verify(family, stage)
            stage.rename(ROOT)
    return {family: verify(family) for family in fine.LAYOUTS}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    result = build() if parser.parse_args().action == 'build' else {f: verify(f) for f in fine.LAYOUTS}
    print(json.dumps(result, sort_keys=True))
