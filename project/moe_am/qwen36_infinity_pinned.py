"""Build the author's mmap extension with exact-sized pinning and cooperative bindings."""

import argparse
from pathlib import Path
import shlex
import subprocess

from .common import atomic_json, sha_file
from .finemoe_residual_copies import replace_once


def rebuild(review, mmap_source, output):
    output.mkdir()
    source = review/'core/memory/memory_pool.cpp'
    header = review/'core/memory/memory_pool.h'
    binding = review/'core/python/py_archer_prefetch.cpp'
    expected_compile = review/'build/temp.linux-x86_64-cpython-312/build.ninja'
    log = review/'setup-build4.log'
    repair = review/'dispatch-build.json'
    before = source.read_text()
    after = replace_once(before,
        '  auto allocator = c10::HostCachingAllocator::get();\n  auto data_ptr = allocator->allocate(size);',
        '  void* data_ptr = nullptr;\n'
        '  const auto status = cudaMallocHost(&data_ptr, size);\n'
        '  if (status != cudaSuccess) {\n'
        '    throw std::runtime_error(std::string("Exact pinned Qwen expert allocation failed: ") +\n'
        '                             cudaGetErrorString(status));\n'
        '  }')
    after = replace_once(after, '    auto allocator = c10::HostCachingAllocator::get();\n    allocator->free(data);',
                         '    if (cudaFreeHost(data) != cudaSuccess) return -1;')
    header_after = replace_once(header.read_text(), '#include <c10/cuda/CUDACachingAllocator.h>',
                                '#include <c10/cuda/CUDACachingAllocator.h>\n#include <cuda_runtime_api.h>')
    header_after = replace_once(header_after, '    auto allocator = c10::HostCachingAllocator::get();\n', '')
    header_after = replace_once(header_after, '        allocator->free(data_ptr);', '        cudaFreeHost(data_ptr);')
    memory_root = output/'memory'
    memory_root.mkdir()
    (memory_root/'memory_pool.h').write_text(header_after)
    (memory_root/'memory_pool.cpp').write_text(after)
    # The topology loads all expert weights in one native call. The watchdog
    # must continue sampling throughout that call and the matching teardown.
    binding_after = replace_once(binding.read_text(), 'ArcherPrefetchHandle::SetTopologyV2)',
                                  'ArcherPrefetchHandle::SetTopologyV2, py::call_guard<py::gil_scoped_release>())')
    binding_after = replace_once(binding_after, '&ArcherPrefetchHandle::CleanUpResources)',
                                  '&ArcherPrefetchHandle::CleanUpResources, py::call_guard<py::gil_scoped_release>())')
    (output/'py_archer_prefetch.cpp').write_text(binding_after)
    compile_line, = (line for line in expected_compile.read_text().splitlines() if line.startswith('cflags = '))
    args = shlex.split(compile_line.split(' = ', 1)[1])
    flags = ('-O3', '-std=c++20', '-fopenmp', '-DTORCH_API_INCLUDE_EXTENSION_H', '-DTORCH_EXTENSION_NAME=_store')
    targets = (('core/memory/memory_pool.o', memory_root/'memory_pool.cpp'),
               ('core/prefetch/archer_prefetch_handle.o', review/'core/prefetch/archer_prefetch_handle.cpp'),
               ('core/python/py_archer_prefetch.o', output/'py_archer_prefetch.cpp'),
               ('core/model/model_topology.o', mmap_source))
    commands = []
    replacements = {}
    for obj, src in targets:
        built = output/Path(obj).name
        command = ['g++', '-I'+str(output), '-I'+str(review/'core/memory'), '-I'+str(review/'core/model'), *args,
                   str(src), '-o', str(built), *flags]
        subprocess.run(command, check=True, timeout=180)
        replacements[obj] = str(built)
        commands.append(command)
    line, = (i for i in log.read_text().splitlines() if i.startswith('g++ ') and '/moe_infinity/_store.' in i)
    link = shlex.split(line)
    for obj, built in replacements.items():
        index, = (i for i, value in enumerate(link) if value.endswith('/'+obj))
        link[index] = built
    reused_objects = {path: sha_file(path) for path in link if path.endswith('.o') and path.startswith('/review/')}
    binary = output/Path(link[link.index('-o')+1]).name
    link[link.index('-o')+1] = str(binary)
    subprocess.run(link, check=True, timeout=90)
    atomic_json(output/'build.json', dict(binary_sha256=sha_file(binary), commands=[*commands, link],
                 patch='DeepSeek ownership fix with Qwen mmap, exact pinning and GIL release',
                 input_manifest={str(path): sha_file(path) for path in
                                 (source, header, binding, expected_compile, log, repair, mmap_source)},
                 linked_object_sha256=reused_objects,
                 files={str(p.relative_to(output)): sha_file(p) for p in output.rglob('*') if p.is_file()}))
    return binary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    print(rebuild(Path('/review'), Path('/mmap/model_topology.cpp'), args.output))
