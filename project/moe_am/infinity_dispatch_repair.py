"""Build the patched author extension in a separate, CPU-only staging tree."""

import fcntl
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .common import atomic_json, read_json, sha_file
from .native_baselines_13g import STAGE as UPSTREAM
from .paper1600_run_control import require_controller_limits
from .paper_wildchat_supervisor import budget


SOURCE = Path(__file__)
PATCH = SOURCE.with_name('infinity_dispatch_ownership.patch')
TEST = SOURCE.with_name('infinity_dispatch_ownership_test.cpp')
STAGE = UPSTREAM.with_name('moe_inf_a306c25_dispatch_1130')
ROOT = Path('/opt/moe/data/results/deepseek_native_baselines_13g_80_v1')
EXECUTION = Path('/opt/moe/data/execution') / ROOT.name
BUILD = EXECUTION / 'moe_infinity' / 'dispatch_repair'
LIBRARY = Path('moe_infinity/_store.cpython-312-x86_64-linux-gnu.so')
ORIGINAL_SHA = '9eede867eb115b5e1f1fd2fae43491076baf791779b55aea0a3394b41b573741'
BUILD_UNIT = 'moe-infinity-dispatch-build-20261130'


def build_inputs():
    if sha_file(UPSTREAM / LIBRARY) != ORIGINAL_SHA:
        raise ValueError('The pinned native extension changed')
    return dict(upstream_extension_sha256=ORIGINAL_SHA,
                patch_sha256=sha_file(PATCH), test_sha256=sha_file(TEST))


def verified_build():
    receipt = read_json(STAGE / 'dispatch-build.json')
    if (receipt['passed'] is not True or receipt['inputs'] != build_inputs()
            or receipt['extension_sha256'] != sha_file(STAGE / LIBRARY)
            or receipt['extension_sha256'] == ORIGINAL_SHA):
        raise ValueError('MoE-Infinity dispatch build identity differs')
    return receipt


def render_script(stage):
    text = (UPSTREAM / 'build_pinned4.sh').read_text()
    edits = (
        (str(UPSTREAM), str(stage)),
        ('moe-official-lru-pin-build4-20261127', BUILD_UNIT),
        ('python setup.py build_ext --inplace',
         'c++ -std=c++20 -O2 -pthread -I/review/core '
         '/review/dispatch-ownership-test.cpp -o /tmp/dispatch-test && /tmp/dispatch-test && '
         'python setup.py build_ext --inplace'),
        ('; r=$?; cat /sys/fs/cgroup/memory.events',
         '; r=$?; if [ "$r" -eq 0 ]; then python /review/dispatch-build-check.py; r=$?; fi; '
         'cat /sys/fs/cgroup/memory.events'),
    )
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(f'Unexpected pinned build script near {before!r}')
        text = text.replace(before, after)
    return text


def apply_repair(stage):
    subprocess.run(['patch', '--batch', '--forward', '-p1', '-i', str(PATCH)],
                   cwd=stage, check=True)
    path = stage / 'setup.py'
    text = path.read_text()
    marker = '    ext_modules=ext_modules,'
    if text.count(marker) != 1:
        raise ValueError('Unexpected setuptools extension list')
    path.write_text(text.replace(marker,
        '    ext_modules=[ext for ext in ext_modules if ext.name == "moe_infinity._store"],'))
    shutil.copyfile(TEST, stage / 'dispatch-ownership-test.cpp')
    (stage / 'dispatch-build-check.py').write_text(
        'import torch\nfrom moe_infinity import _store\n'
        'assert not torch.cuda.is_initialized() and not torch.cuda.is_available()\n'
        'assert "lfu" in _store.eviction_policy_names()\n'
        'assert hasattr(_store.prefetch_handle, "configure_eviction_policy")\n'
        'print("Patched author extension imported with CUDA hidden")\n')


def prepare():
    require_controller_limits()
    budget(32 << 20, root=ROOT, execution=EXECUTION)
    BUILD.mkdir(parents=True, exist_ok=True)
    with (BUILD / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if STAGE.exists():
            return verified_build()
        inputs = build_inputs()
        with TemporaryDirectory(prefix='moe-infinity-dispatch-', dir=STAGE.parent) as folder:
            stage = Path(folder) / 'source'
            shutil.copytree(UPSTREAM, stage, symlinks=True,
                            ignore=shutil.ignore_patterns('*mmap*', '*.log', '__pycache__'))
            apply_repair(stage)
            script = BUILD / 'build.sh'
            script.write_text(render_script(stage))
            with (BUILD / 'build.log').open('wb') as log:
                subprocess.run(['/bin/bash', str(script)], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            extension = sha_file(stage / LIBRARY)
            if extension == ORIGINAL_SHA:
                raise RuntimeError('Build reused the unpatched extension')
            shutil.copyfile(stage / 'setup-build4.log', BUILD / 'compiler.log')
            receipt = dict(passed=True, inputs=inputs, extension_sha256=extension,
                           patch_sha256=inputs['patch_sha256'])
            atomic_json(stage / 'dispatch-build.json', receipt)
            stage.replace(STAGE)
            atomic_json(BUILD / 'build.json', receipt)
        return verified_build()


if __name__ == '__main__':
    print(prepare(), flush=True)
