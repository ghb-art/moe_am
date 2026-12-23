"""Count actual H2D submissions in an isolated build of the author cache."""

import importlib.util
import shutil
import subprocess
import sys
import sysconfig

from .common import atomic_json, sha_file


CACHE_FILES = ('cache.cpp', 'cache.h', 'bindings.cpp', 'cuda_runtime.h')


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'FineMoE source marker changed: {before}')
    return source.replace(before, after, 1)


def instrument(name, source):
    if name == 'cache.h':
        source = replace_once(source, '    std::uint64_t hits_ = 0, misses_ = 0;',
                              '    std::uint64_t hits_ = 0, misses_ = 0;\n'
                              '    std::uint64_t demand_copies_ = 0, prefetch_copies_ = 0;')
        return replace_once(source, '    void clear();',
                            '    std::pair<std::uint64_t, std::uint64_t> copies();\n    void clear();')
    if name == 'cache.cpp':
        copy = '    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));'
        source = replace_once(source, copy, copy + '\n'
                              '    if (speculative) ++prefetch_copies_; else ++demand_copies_;')
        return replace_once(source, 'void ExpertCache::clear() {',
                            'std::pair<std::uint64_t, std::uint64_t> ExpertCache::copies() {\n'
                            '    std::lock_guard<std::mutex> lock(mutex_);\n'
                            '    return {demand_copies_, prefetch_copies_};\n}\n\n'
                            'void ExpertCache::clear() {')
    if name == 'bindings.cpp':
        start, stop = source.index('PyObject* stats('), source.index('PyObject* clear(')
        binding = source[start:stop].replace('stats(', 'copies(')
        source = source[:stop] + binding + source[stop:]
        return replace_once(source, '    {"stats", stats, METH_O, nullptr},',
                            '    {"stats", stats, METH_O, nullptr},\n'
                            '    {"copies", copies, METH_O, nullptr},')
    return source


def build(author, output):
    output.mkdir()
    for name in CACHE_FILES:
        source = (author / 'finemoe/csrc' / name).read_text(encoding='utf-8')
        (output / name).write_text(instrument(name, source), encoding='utf-8')
    shutil.copyfile(author / 'LICENSE', output / 'LICENSE')
    binary = output / ('_cache' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = ['g++', '-shared', '-fPIC', '-O3', '-g0', '-std=c++17',
               '-I' + sysconfig.get_path('include'), 'cache.cpp', 'bindings.cpp',
               '-ldl', '-o', binary.name]
    subprocess.run(command, cwd=output, check=True, timeout=90)
    atomic_json(output / 'build.json', dict(command=command,
                files={p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}))
    return binary


def install(path):
    module_name = 'finemoe._cache'
    if module_name in sys.modules:
        raise RuntimeError('The author cache has already been loaded')
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module
