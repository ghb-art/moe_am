"""Add ablation controls to a private copy of the frozen expert cache."""

from pathlib import Path
import shutil
import subprocess
import sysconfig

from .common import atomic_json, sha_file
from .finemoe_residual_copies import CACHE_FILES, install, replace_once


BINDINGS = """void* allocate_storage(PyObject* callback, int slot) {
    const auto state = PyGILState_Ensure();
    PyObject* result = PyObject_CallFunction(callback, "i", slot);
    void* destination = result ? PyLong_AsVoidPtr(result) : nullptr;
    Py_XDECREF(result);
    const bool failed = PyErr_Occurred();
    PyGILState_Release(state);
    if (failed) throw PythonError{};
    return destination;
}

PyObject* set_slot_allocator(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *callback;
        if (!PyArg_ParseTuple(args, "OO", &capsule, &callback)) return nullptr;
        auto& target = handle(capsule);
        if (target.allocator || !PyCallable_Check(callback))
            throw std::invalid_argument("expected one slot allocator");
        target.cache->set_slot_allocator([callback](int slot) { return allocate_storage(callback, slot); });
        target.allocator = Py_NewRef(callback);
        Py_RETURN_NONE;
    });
}

PyObject* start_routed(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        unsigned long long hidden, stream;
        if (!PyArg_ParseTuple(args, "OKK", &capsule, &hidden, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.start_routed(pointer(hidden), pointer(stream)); }
        Py_RETURN_NONE;
    });
}

PyObject* set_routed_weight(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        unsigned long long weight, stream;
        if (!PyArg_ParseTuple(args, "OKK", &capsule, &weight, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.set_routed_weight(pointer(weight), pointer(stream)); }
        Py_RETURN_NONE;
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        edits = (
            ('#include <cstdint>', '#include <cstdint>\n#include <functional>'),
            ('    Workspace workspace_;', '    Workspace workspace_;\n    std::function<void*(int)> allocate_slot_;'),
            ('    std::pair<int, bool> prepare_prefill(int expert, int next, void* stream);',
             '    std::pair<int, bool> prepare_prefill(int expert, int next, void* stream,\n'
             '                                         std::uint64_t protected_ids = 0);\n'
             '    void set_slot_allocator(std::function<void*(int)> allocator);\n'
             '    void start_routed(const void* hidden, void* stream);\n'
             '    void set_routed_weight(const void* weight, void* stream);'),
        )
    elif name == 'cache.cpp':
        copy = '    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));'
        edits = (
            (copy, '    if (allocate_slot_) slot.destination = allocate_slot_(victim);\n' + copy),
            ('std::pair<int, bool> ExpertCache::prepare_prefill(int expert, int next, void* stream) {',
             'std::pair<int, bool> ExpertCache::prepare_prefill(int expert, int next, void* stream,\n'
             '                                                  std::uint64_t protected_ids) {'),
            ('    const int index = acquire_locked(expert, stream, false);\n    try { lookahead_locked(next); }',
             '    const int index = acquire_locked(expert, stream, false, protected_ids);\n'
             '    try { lookahead_locked(next, protected_ids); }'),
            ('void ExpertCache::wait_prefill(',
             'void ExpertCache::set_slot_allocator(std::function<void*(int)> allocator) {\n'
             '    if (slots_.front().destination || allocate_slot_)\n'
             '        throw std::invalid_argument("allocator requires empty destinations");\n'
             '    allocate_slot_ = std::move(allocator);\n'
             '}\n\n'
             'void ExpertCache::start_routed(const void* hidden, void* stream) {\n'
             '    DeviceGuard guard(cuda_, device_);\n'
             '    cuda_.check(cuda_.copy(workspace_.input, hidden, workspace_.bytes, 3, stream));\n'
             '    cuda_.check(cuda_.zero(workspace_.accumulator, 0, workspace_.bytes, stream));\n'
             '}\n\n'
             'void ExpertCache::set_routed_weight(const void* weight, void* stream) {\n'
             '    DeviceGuard guard(cuda_, device_);\n'
             '    cuda_.check(cuda_.copy(workspace_.weight, weight, 2, 3, stream));\n'
             '}\n\n'
             'void ExpertCache::wait_prefill('),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('    PyObject* graphs = nullptr;', '    PyObject* graphs = nullptr;\n    PyObject* allocator = nullptr;'),
            ('        Py_XDECREF(graphs);', '        Py_XDECREF(graphs);\n        Py_XDECREF(allocator);'),
            ('        unsigned long long stream;\n'
             '        if (!PyArg_ParseTuple(args, "OOOK", &capsule, &value, &next, &stream)) return nullptr;\n'
             '        auto& cache = *handle(capsule).cache;\n        const int expert',
             '        unsigned long long stream, protected_ids = 0;\n'
             '        if (!PyArg_ParseTuple(args, "OOOK|K", &capsule, &value, &next, &stream, &protected_ids))\n'
             '            return nullptr;\n'
             '        auto& cache = *handle(capsule).cache;\n        const int expert'),
            ('lease = cache.prepare_prefill(expert, following, pointer(stream));',
             'lease = cache.prepare_prefill(expert, following, pointer(stream), protected_ids);'),
            ('PyObject* wait_prefill(', BINDINGS + 'PyObject* wait_prefill('),
            ('    {"dispatch", dispatch, METH_VARARGS, nullptr},',
             '    {"dispatch", dispatch, METH_VARARGS, nullptr},\n'
             '    {"set_slot_allocator", set_slot_allocator, METH_VARARGS, nullptr},\n'
             '    {"start_routed", start_routed, METH_VARARGS, nullptr},\n'
             '    {"set_routed_weight", set_routed_weight, METH_VARARGS, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


def build(frozen, output):
    output.mkdir(parents=True)
    for name in CACHE_FILES:
        (output / name).write_text(instrument(name, (frozen / name).read_text()), encoding='utf-8')
    shutil.copyfile(frozen / 'LICENSE', output / 'LICENSE')
    binary = output / ('_cache' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = ['g++', '-shared', '-fPIC', '-O3', '-g0', '-std=c++17',
               '-I' + sysconfig.get_path('include'), 'cache.cpp', 'bindings.cpp', '-ldl', '-o', binary.name]
    subprocess.run(command, cwd=output, check=True, timeout=90)
    native = install(binary)
    for name in ('set_slot_allocator', 'start_routed', 'set_routed_weight', 'dispatch', 'copies'):
        if not callable(getattr(native, name)):
            raise ValueError(f'Missing cache method {name}')
    atomic_json(output / 'build.json', dict(command=command,
                original={name: sha_file(frozen / name) for name in CACHE_FILES},
                files={p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}))
    return binary
