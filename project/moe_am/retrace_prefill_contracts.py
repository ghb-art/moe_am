"""Check Prefill cache order and BF16 accumulation on CPU."""

from contextlib import ExitStack
import ctypes
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


CUDA_STUB = r"""
#include <stdlib.h>
#include <string.h>
int cudaMemcpyAsync(void* d, const void* s, size_t n, int k, void* stream) { memcpy(d, s, n); return 0; }
int cudaMemsetAsync(void* d, int x, size_t n, void* s) { memset(d, x, n); return 0; }
int cudaStreamWaitEvent(void* s, void* e, unsigned int f) { return 0; }
int cudaEventRecord(void* e, void* s) { return 0; }
int cudaEventQuery(void* e) { return 0; }
int cudaEventElapsedTime(float* out, void* first, void* last) { *out = 0.125f; return 0; }
int cudaEventCreateWithFlags(void** e, unsigned int flag) { *e = malloc(1); return *e ? 0 : 1; }
int cudaEventDestroy(void* e) { free(e); return 0; }
int cudaGraphLaunch(void* g, void* s) { return 0; }
int cudaGetDevice(int* d) { *d = 0; return 0; }
int cudaSetDevice(int d) { return 0; }
int cudaDeviceSynchronize(void) { return 0; }
const char* cudaGetErrorString(int status) { return "test CUDA error"; }
"""


def check_dispatch(native, path):
    stub = path / 'cuda-test.c'
    library = path / 'cuda-test.so'
    stub.write_text(CUDA_STUB, encoding='utf-8')
    subprocess.run(['cc', '-shared', '-fPIC', str(stub), '-o', str(library)], check=True, timeout=30)
    size = ctypes.sizeof(ctypes.c_uint32)
    weights = (ctypes.c_uint32 * (26 * 64))(*range(26 * 64))
    slots = (ctypes.c_uint32 * 428)()
    src, dst = ctypes.addressof(weights), ctypes.addressof(slots)
    cache = native.create(str(library), 0, 1, size, [(i // 64, src+i*size) for i in range(26 * 64)],
                          [dst+i*size for i in range(428)], (weights, slots))
    native.set_timing_nodes(cache, 5)
    native.mark_gate(cache, 0, 0)
    for expert in range(8, 25):
        slot = native.acquire(cache, expert, None, 2)
        assert slots[slot] == expert
        native.release(cache, slot, 2)
    order = native.begin_prompt(cache, list(range(28)))
    assert order[:17] == list(range(8, 25)) and native.copies(cache) == (17, 0)
    assert native.prefetch_prompt(cache, 64, 0) == 0
    for expert in order:
        slot = native.acquire_prompt(cache, expert, 2)
        assert slots[slot] == expert
        native.release_prompt(cache, slot, 2)
    native.end_prompt(cache)
    assert native.copies(cache) == (28, 0)
    assert native.prefetch_prompt(cache, 64, 0) == 2 and native.prefetch_prompt(cache, 64, 0) == 1
    native.mark_gate(cache, 0, 1)
    assert native.prefetch_prompt(cache, 65, 0) == 4
    native.clear(cache)
    native.mark_gate(cache, 1, 0)
    before = native.copies(cache)[0]
    order = native.begin_prompt(cache, list(range(10)))
    assert native.copies(cache)[0] - before == 3
    for expert in order:
        slot = native.acquire_prompt(cache, expert, 2)
        assert slots[slot] == expert
        native.release_prompt(cache, slot, 2)
    native.end_prompt(cache)
    native.begin_prompt_waits(cache, 1)
    first, pending = native.prepare_prefill(cache, 12, None, 2)
    assert pending
    native.wait_prefill(cache, first, 2)
    native.release(cache, first, 2)
    native.mark_gate(cache, 2, 0)
    second, pending = native.prepare_prefill(cache, 13, None, 2)
    assert pending
    native.wait_prefill(cache, second, 2)
    native.release(cache, second, 2)
    assert native.end_prompt_waits(cache) == (0.125, 1)


def check_math(torch):
    from .retrace_prefill_runtime import base_prompt, rolling_prompt

    generator = torch.Generator().manual_seed(17)
    flat = torch.randn(12, 16, generator=generator, dtype=torch.bfloat16)
    selected = torch.stack([torch.randperm(14, generator=generator)[:6] for _ in range(len(flat))])
    weights = torch.rand(selected.shape, generator=generator, dtype=torch.bfloat16)
    forward = lambda x: x * 0.5
    slots = [SimpleNamespace(compute=lambda x, e=e: x * (e-6)) for e in range(14)]
    cache = SimpleNamespace(_native=object(), _indices={(0, e): e for e in range(14)}, slots=slots, device='cuda:0',
                            compute=lambda key, x, next_key: slots[key[1]].compute(x))
    native = SimpleNamespace(begin_prompt=lambda _, active: active[1::2] + active[::2],
                             acquire_prompt=lambda _, expert, stream: expert, release_prompt=lambda *_: None,
                             end_prompt=lambda _: None)
    a, b = (SimpleNamespace(prompt_routes=[]) for _ in range(2))
    with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=1)):
        old = base_prompt(flat, selected, weights, cache, 0, 6, forward, a, gather=True, first_expert=None)
        new = rolling_prompt(flat, selected, weights, cache, 0, 6, forward, b, native)
    assert a.prompt_routes == b.prompt_routes and all(torch.equal(x.view(torch.uint16), y.view(torch.uint16))
                                                      for x, y in zip(old, new, strict=True))


def verify(binary, author):
    import torch

    from .finemoe_residual_copies import install
    from .retrace_prefill_runtime import expert_forward, install_engine
    from .retrace_unified_prefetch import install_deep

    torch.set_num_threads(1)
    sys.path.insert(0, str(author))
    native = install(binary)
    with TemporaryDirectory(dir=binary.parent) as temporary:
        check_dispatch(native, Path(temporary))
    check_math(torch)
    with ExitStack() as stack:
        install_deep(stack)
        from .finemoe_residual_runtime import author as engine

        for arm in 'ABC':
            with ExitStack() as mode:
                install_engine(mode, native, arm)
                expert_forward(engine.DeepSeekMoE.forward, torch, native, dict(
                    prefill_arm=arm, batch_gather=True, overlap_shared=True))
    assert not torch.cuda.is_initialized()
    return dict(passed=True, cpu_bf16_bitwise=True, native_stub_dispatch=True, cuda_initialized=False)
