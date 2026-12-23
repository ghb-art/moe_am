"""Extend the frozen cache with a deferred wait for the first prompt expert."""

from pathlib import Path

from paper80_v2.resident import _derive

from . import finemoe_prefill_80 as reference
from .common import read_json
from .finemoe_residual_copies import build as original_build, replace_once


CACHE_API = """std::pair<int, bool> ExpertCache::prepare_prefill(int expert, int next, void* stream) {
    DemandGuard demand(demand_);
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    const int index = acquire_locked(expert, stream, false);
    try { lookahead_locked(next); }
    catch (...) { release_locked(index, stream); throw; }
    return {index, !slots_[index].ready_complete};
}

void ExpertCache::wait_prefill(int index, void* stream) {
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    auto& slot = slots_[index];
    if (!slot.leased) throw std::runtime_error("prefill expert slot is not leased");
    wait_locked(slot, stream);
}

"""

BINDINGS = """PyObject* prepare_prefill(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value, *next;
        unsigned long long stream;
        if (!PyArg_ParseTuple(args, "OOOK", &capsule, &value, &next, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        const int expert = index(value, cache.size());
        const int following = next == Py_None ? -1 : index(next, cache.size());
        std::pair<int, bool> lease;
        { ReleaseGIL release; lease = cache.prepare_prefill(expert, following, pointer(stream)); }
        PyObject* result = Py_BuildValue("(iO)", lease.first, lease.second ? Py_True : Py_False);
        if (!result) { ReleaseGIL release; cache.release(lease.first, pointer(stream)); }
        return result;
    });
}

PyObject* wait_prefill(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value;
        unsigned long long stream;
        if (!PyArg_ParseTuple(args, "OOK", &capsule, &value, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        const int slot = index(value, cache.capacity());
        { ReleaseGIL release; cache.wait_prefill(slot, pointer(stream)); }
        Py_RETURN_NONE;
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        signature = '    void release(int slot, void* stream);'
        return replace_once(source, signature,
                            '    std::pair<int, bool> prepare_prefill(int expert, int next, void* stream);\n'
                            '    void wait_prefill(int slot, void* stream);\n' + signature)
    if name == 'cache.cpp':
        signature = 'void ExpertCache::release_locked(int index, void* stream) {'
        return replace_once(source, signature, CACHE_API + signature)
    if name == 'bindings.cpp':
        signature = 'PyObject* release(PyObject*, PyObject* args) {'
        source = replace_once(source, signature, BINDINGS + signature)
        binding = '    {"release", release, METH_VARARGS, nullptr},'
        return replace_once(source, binding,
                            '    {"prepare_prefill", prepare_prefill, METH_VARARGS, nullptr},\n'
                            '    {"wait_prefill", wait_prefill, METH_VARARGS, nullptr},\n' + binding)
    return source


compile_cache = _derive(original_build, (
    ("author / 'finemoe/csrc' / name", 'author / name'),
), instrument=instrument)


def frozen_native():
    proof = read_json(reference.ROOT / 'grouped_next' / 'measurement.json')
    source = Path(proof['attempt']) / 'native'
    reference.previous.checked_outputs(source, read_json(source / 'build.json')['files'])
    return source


def build(_upstream, output):
    return compile_cache(frozen_native(), output)
