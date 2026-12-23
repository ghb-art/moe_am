"""Add Token-local expert residency to a private build of the sealed cache."""

import shutil
import subprocess
import sysconfig

from .common import atomic_json, sha_file
from .finemoe_residual_copies import CACHE_FILES, install, replace_once


EPOCH = """void ExpertCache::begin_weight_epoch(int iteration) {
    DemandGuard demand(demand_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (iteration != weight_epoch_ + 1)
        throw std::invalid_argument("weight epochs must advance with the real model forward");
    for (const auto& slot : slots_)
        if (slot.leased) throw std::runtime_error("an expert lease crossed a Token boundary");
    mark_gate(iteration, -1);
    expire_locked(-1, true);
    for (auto& slot : slots_) {
        if (slot.expert >= 0) experts_[slot.expert].slot = -1;
        slot.expert = -1;
    }
    forecasts_.clear();
    std::fill(demand_scores_.begin(), demand_scores_.end(), std::numeric_limits<double>::infinity());
    std::fill(prefetch_scores_.begin(), prefetch_scores_.end(), std::numeric_limits<double>::infinity());
    pending_demand_ids_ = 0;
    // The next H2D write still waits for this slot's previous GPU use.
    // Keep the outstanding speculative copy and both per-slot CUDA events.
    weight_epoch_ = iteration;
}

int ExpertCache::weight_epoch() {
    std::lock_guard<std::mutex> lock(mutex_);
    return weight_epoch_;
}

"""


BINDINGS = """PyObject* begin_weight_epoch(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int iteration;
        if (!PyArg_ParseTuple(args, "Oi", &capsule, &iteration)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.begin_weight_epoch(iteration); }
        Py_RETURN_NONE;
    });
}

PyObject* weight_epoch(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        return PyLong_FromLong(handle(capsule).cache->weight_epoch());
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        edits = (
            ('    int speculative_slot_ = -1;', '    int speculative_slot_ = -1;\n    int weight_epoch_ = -1;'),
            ('    void clear();', '    void begin_weight_epoch(int iteration);\n'
             '    int weight_epoch();\n    void clear();'),
        )
    elif name == 'cache.cpp':
        edits = (
            ('        if (slot.expert < 0) { victim = i; break; }',
             '        if (slot.expert < 0) {\n'
             '            // Do not re-record the outstanding speculative completion event.\n'
             '            if (i == speculative_slot_) {\n'
             '                if (!cuda_.complete(slot.ready)) continue;\n'
             '                speculative_slot_ = -1;\n'
             '            }\n'
             '            victim = i;\n'
             '            break;\n'
             '        }'),
            ('void ExpertCache::clear() {', EPOCH + 'void ExpertCache::clear() {'),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('PyObject* clear(PyObject*', BINDINGS + 'PyObject* clear(PyObject*'),
            ('    {"clear", clear, METH_O, nullptr},',
             '    {"begin_weight_epoch", begin_weight_epoch, METH_VARARGS, nullptr},\n'
             '    {"weight_epoch", weight_epoch, METH_O, nullptr},\n'
             '    {"clear", clear, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


def build(base, output):
    output.mkdir(parents=True)
    for name in CACHE_FILES:
        (output / name).write_text(instrument(name, (base / name).read_text()), encoding='utf-8')
    shutil.copyfile(base / 'LICENSE', output / 'LICENSE')
    binary = output / ('_cache' + sysconfig.get_config_var('EXT_SUFFIX'))
    command = ['g++', '-shared', '-fPIC', '-O3', '-g0', '-std=c++17',
               '-I' + sysconfig.get_path('include'), 'cache.cpp', 'bindings.cpp', '-ldl', '-o', binary.name]
    subprocess.run(command, cwd=output, check=True, timeout=90)
    native = install(binary)
    if not all(callable(getattr(native, method)) for method in ('begin_weight_epoch', 'weight_epoch', 'dispatch')):
        raise ValueError('Missing native Token-boundary interface')
    atomic_json(output / 'build.json', dict(command=command, original={name: sha_file(base / name)
                for name in CACHE_FILES}, files={p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}))
    return binary
