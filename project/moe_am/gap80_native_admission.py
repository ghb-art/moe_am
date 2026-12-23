"""Build/load the fixed-image native H2D submission for the paired WildChat run."""
import argparse
import importlib.util
import os
from pathlib import Path
import sysconfig
import time

from .common import atomic_json, read_json, sha_file


NAME = "moe_gap80_admission_v1"
DIRECTORY = Path("/opt/moe/data/execution/deepseek_wildchat_native_admission80_v1/native")
SOURCE = Path(__file__).resolve().with_suffix(".cpp")


def load():
    import torch
    receipt = read_json(DIRECTORY / "build.json")
    binary = DIRECTORY / (NAME + sysconfig.get_config_var("EXT_SUFFIX"))
    if (receipt["source_sha256"] != sha_file(SOURCE) or receipt["torch"] != torch.__version__
            or receipt["binary_sha256"] != sha_file(binary)):
        raise RuntimeError("Native admission binary or build identity changed")
    spec = importlib.util.spec_from_file_location(NAME, binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build():
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    if torch.cuda.is_initialized() or torch.__version__ != "2.11.0+cu130":
        raise RuntimeError("Build requires the CPU worker and the fixed Torch wheel")
    site = Path(torch.__file__).resolve().parent.parent
    cuda_pkg = site / "nvidia" / "cu13"
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    binary = DIRECTORY / (NAME + sysconfig.get_config_var("EXT_SUFFIX"))
    previous = Path.cwd()
    try:
        os.chdir(DIRECTORY)
        extension = CppExtension(NAME, [str(SOURCE)], include_dirs=[str(cuda_pkg / "include")],
                                 library_dirs=[str(cuda_pkg / "lib")],
                                 libraries=["torch_cuda", "c10_cuda"],
                                 extra_compile_args=["-O2", "-g0"],
                                 extra_link_args=["-l:libcudart.so.13"])
        setup(name=NAME, py_modules=[], packages=[], ext_modules=[extension],
              cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
              script_args=["build_ext", "--force", "--build-lib", str(DIRECTORY),
                           "--build-temp", str(DIRECTORY / "objects")])
    finally:
        os.chdir(previous)
    receipt = dict(source_sha256=sha_file(SOURCE), binary_sha256=sha_file(binary),
                   torch=torch.__version__, binary=str(binary))
    atomic_json(DIRECTORY / "build.json", receipt)
    module = load()
    for waiters in (0, 1):
        for ready in (False, True):
            for closed in (False, True):
                for reserved in (False, True):
                    for completed in (False, True):
                        expected = (1 if waiters or not ready else 2 if closed else
                                    3 if not reserved else 0 if completed else 4)
                        if module.decision(waiters, ready, closed, reserved, completed) != expected:
                            raise RuntimeError("Native admission contract differs")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU-only admission build initialized CUDA")
    receipt["cpu_decision_cases"] = 32
    receipt["empty_boundary_ns"] = empty_boundary(module)
    atomic_json(DIRECTORY / "build.json", receipt)
    return receipt


def empty_boundary(module):
    """Same no-argument Python caller, alternating order, idle CPU baseline only."""
    times = {"held": [], "released": []}
    count = 20_000
    for turn in range(8):
        for tag in (("held", "released") if turn % 2 == 0 else ("released", "held")):
            call = getattr(module, "empty_" + tag)
            begin = time.perf_counter_ns()
            for _ in range(count):
                call()
            times[tag].append((time.perf_counter_ns() - begin) / count)
    return dict(calls_per_sample=count, ns_per_call=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    print(build())
