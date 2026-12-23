"""Independent optional real-model entry for stream-ordered expert demand.

This adapter reuses the validated native CPU predictor and common fast worker.
Only result namespace, source identity and the stream-cache binding differ.
No command runs automatically, and this module never alters platform services.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

from .common import read_json

ROOT = Path('/opt/moe/data/results/deepseek_cpu_stream_v1')
EXECUTION = Path('/opt/moe/data/execution/deepseek_cpu_stream_v1')
STREAM_FILES = ('cpu_stream_live.py', 'cpu_stream_runtime.py', 'cpu_stream_cache.py')
STREAM_TESTS = ('tests.test_cpu_stream_live', 'tests.test_cpu_stream_runtime',
                'tests.test_cpu_stream_cache')


def redirect_worker_argv(argv):
    """Redirect only the exact parent worker invocation, without mutation."""
    if (not isinstance(argv, (list, tuple)) or len(argv) != 6
            or tuple(argv[:5]) != ('python3', '-m', 'moe_am.cpu_native_live', 'worker', '--job')
            or not isinstance(argv[5], str) or not argv[5]):
        raise ValueError('Unexpected native worker command in stream experiment scope')
    result = list(argv)
    result[2] = 'moe_am.cpu_stream_live'
    return result


@contextmanager
def namespace():
    """Scope existing host guard/identity helpers to this independent run."""
    from . import cpu_native_live as native
    from . import gamma_async_guard as guard
    previous = (native.ROOT, native.EXECUTION, native.NATIVE_FILES,
                native.TEST_MODULES, guard.run_gpu_container)
    original_gpu = guard.run_gpu_container

    def run_gpu_container(monitor, argv, **kwargs):
        return original_gpu(monitor, redirect_worker_argv(argv), **kwargs)

    native.ROOT, native.EXECUTION = ROOT, EXECUTION
    native.NATIVE_FILES = tuple(dict.fromkeys((*native.NATIVE_FILES, *STREAM_FILES)))
    native.TEST_MODULES = tuple(dict.fromkeys((*native.TEST_MODULES, *STREAM_TESTS)))
    guard.run_gpu_container = run_gpu_container
    try:
        yield native
    finally:
        (native.ROOT, native.EXECUTION, native.NATIVE_FILES,
         native.TEST_MODULES, guard.run_gpu_container) = previous


def freeze():
    with namespace() as native:
        return native.freeze()


def tests():
    with namespace() as native:
        return native.tests()


def smoke():
    with namespace() as native:
        return native.smoke()


def benchmark():
    with namespace() as native:
        return native.benchmark()


def status():
    with namespace() as native:
        return native.status()


def worker(job):
    from .cpu_stream_runtime import installed
    # installed(None) changes only lazy cache class bindings. In particular it
    # does not import Torch before the parent worker configures thread settings.
    with namespace() as native, installed():
        return native.worker(job)


def main():
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('tests', 'smoke', 'benchmark', 'worker', 'status', 'freeze'))
    parser.add_argument('--job')
    args = parser.parse_args()
    result = worker(read_json(args.job)) if args.command == 'worker' else globals()[args.command]()
    if result is not None:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
