"""Probability-aware prompt admission on the sealed rolling Prefill cache."""

import ctypes
from pathlib import Path
import struct
import subprocess

from .deepseek_grouped_13g import rebind
from .finemoe_prefill_overlap_native import compile_cache
from .finemoe_residual_copies import replace_once


METHODS = """std::array<std::uint64_t, 26> ExpertCache::prompt_residents() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::array<std::uint64_t, 26> masks{};
    for (const auto& slot : slots_) {
        if (slot.expert >= 0)
            masks[slot.expert / 64] |= std::uint64_t{1} << (slot.expert % 64);
    }
    return masks;
}

// Called under mutex_. The model publishes gate_progress_ without this lock.
// Position zero in an iteration means the first Gate has not been reached.
bool ExpertCache::prompt_gate_pending() const {
    const auto progress = gate_progress_.load(std::memory_order_acquire);
    return (progress & 63) != 0 && progress != prompt_registered_;
}

"""

BINDINGS = """PyObject* prompt_residents(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::array<std::uint64_t, 26> masks;
        { ReleaseGIL release; masks = cache.prompt_residents(); }
        PyObject* result = PyTuple_New(masks.size());
        if (!result) return nullptr;
        for (std::size_t i = 0; i < masks.size(); ++i) {
            auto* item = PyLong_FromUnsignedLongLong(masks[i]);
            if (!item) { Py_DECREF(result); return nullptr; }
            PyTuple_SET_ITEM(result, i, item);
        }
        return result;
    });
}

PyObject* prefetch_prompt_safe(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value, *payload, *protected_ids;
        int iteration;
        if (!PyArg_ParseTuple(args, "OOOOi", &capsule, &value, &payload, &protected_ids, &iteration))
            return nullptr;
        auto& cache = *handle(capsule).cache;
        const int expert = index(value, cache.size());
        const auto mask = integer(protected_ids);
        if (iteration < 0) throw std::invalid_argument("invalid prompt iteration");
        std::array<float, 64> scores;
        if (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) != sizeof(scores))
            throw std::invalid_argument("expected 64 FP32 prompt scores");
        std::memcpy(scores.data(), PyBytes_AS_STRING(payload), sizeof(scores));
        for (float p : scores)
            if (!(p >= 0.f && std::isfinite(p))) throw std::invalid_argument("invalid prompt score");
        int victim = -1;
        finemoe::PrefetchResult result;
        { ReleaseGIL release; result = cache.prefetch_result(
            expert, nullptr, scores.data(), mask, iteration, true, &victim); }
        return Py_BuildValue("(ii)", static_cast<int>(result), victim);
    });
}

"""


def instrument(name, source):
    # A non-null victim output identifies this new entry point. Other callers
    # retain their original priority, admission, deadlines and copy accounting.
    if name == 'cache.h':
        edits = (
            ('    void fill_prompt();',
             '    std::uint64_t prompt_registered_ = 0;\n'
             '    bool prompt_gate_pending() const;\n    void fill_prompt();'),
            ('std::uint64_t deadline = 0);', 'std::uint64_t deadline = 0, int* prompt_victim = nullptr);'),
            ('int iteration = -1, bool prompt = false);',
             'int iteration = -1, bool prompt = false, int* prompt_victim = nullptr);\n'
             '    std::array<std::uint64_t, 26> prompt_residents();'),
        )
    elif name == 'cache.cpp':
        edits = (
            ('void ExpertCache::fill_prompt() {', METHODS + 'void ExpertCache::fill_prompt() {'),
            ('    return order;', '''    const auto progress = gate_progress_.load(std::memory_order_acquire);
    if ((progress & 63) == std::uint64_t(layer + 1)) prompt_registered_ = progress;
    return order;'''),
            ('    clock_ = 0;', '    prompt_registered_ = 0;\n    clock_ = 0;'),
            ('std::uint64_t protected_ids, std::uint64_t deadline) {',
             'std::uint64_t protected_ids, std::uint64_t deadline, int* prompt_victim) {'),
            ('int iteration, bool prompt) {', 'int iteration, bool prompt, int* prompt_victim) {'),
            ('const auto deadline = (timing_nodes_ & gate_cutoff) && iteration >= 0',
             'const auto deadline = (prompt_victim || (timing_nodes_ & gate_cutoff)) && iteration >= 0'),
            ('if (pending_demand_ids_ || (prompt && prompt_next_ < prompt_order_.size())) {',
             'if (pending_demand_ids_ || (prompt && prompt_next_ < prompt_order_.size()) ||\n'
             '            (prompt_victim && prompt_gate_pending())) {'),
            ('int slot = load(expert, true, probabilities, protected_ids, deadline);',
             'int slot = load(expert, true, probabilities, protected_ids, deadline, prompt_victim);\n'
             '    if (prompt_victim && slot == -1) return PrefetchResult::rejected;'),
            # A Gate may advance while load() inspects slot readiness. Recheck
            # before issue, without adding a lock or a wait to the model path.
            ('    if (deadline && deadline_passed(deadline)) return -2;',
             '    if (deadline && deadline_passed(deadline)) return -2;\n'
             '    if (prompt_victim && (demand_.load() || prompt_gate_pending())) return -3;'),
            ('        if (speculative && probabilities) ++probability_evictions_;',
             '        if (prompt_victim) *prompt_victim = slot.expert % 64;\n'
             '        else if (speculative && probabilities) ++probability_evictions_;'),
        )
    elif name == 'bindings.cpp':
        marker = 'PyObject* prefetch_prompt(PyObject*, PyObject* args) {'
        entry = '    {"prefetch_prompt", prefetch_prompt, METH_VARARGS, nullptr},'
        edits = (
            ('#include <cstring>', '#include <cstring>\n#include <cmath>'),
            (marker, BINDINGS + marker),
            (entry, entry + '\n    {"prompt_residents", prompt_residents, METH_O, nullptr},\n'
                            '    {"prefetch_prompt_safe", prefetch_prompt_safe, METH_VARARGS, nullptr},'),
        )
    else:
        return source
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


def build(source, output):
    return rebind(compile_cache, instrument=instrument)(Path(source), Path(output))


def check(native, path):
    """Exercise the compiled binding through a CPU-only, controllable CUDA stub."""
    from .retrace_prefill_contracts import CUDA_STUB

    path = Path(path)
    stub, library = path / 'safe-test.c', path / 'safe-test.so'
    stub.write_text(replace_once(CUDA_STUB, 'int cudaEventQuery(void* e) { return 0; }',
                                 'int pending = 0;\nint cudaEventQuery(void* e) { return pending ? 600 : 0; }'))
    subprocess.run(['cc', '-shared', '-fPIC', str(stub), '-o', str(library)], check=True, timeout=30)
    cuda = ctypes.CDLL(str(library))
    pending = ctypes.c_int.in_dll(cuda, 'pending')
    size = ctypes.sizeof(ctypes.c_uint32)
    weights = (ctypes.c_uint32 * (26 * 64))(*range(26 * 64))
    slots = (ctypes.c_uint32 * 428)()
    src, dst = ctypes.addressof(weights), ctypes.addressof(slots)
    cache = native.create(str(library), 0, 1, size, [(i // 64, src+i*size) for i in range(26 * 64)],
                          [dst+i*size for i in range(428)], (weights, slots))
    native.set_timing_nodes(cache, 5)
    native.mark_gate(cache, 0, -1)
    flat = struct.pack('64f', *([0.25] * 64))

    def offer(index, scores=flat, mask=0, epoch=0):
        return native.prefetch_prompt_safe(cache, index, scores, mask, epoch)

    assert native.prompt_residents(cache) == (0,) * 26
    pending.value = 1
    assert offer(127) == (2, -1)
    assert native.prompt_residents(cache) == (0, 1 << 63) + (0,) * 24
    assert offer(127) == (1, -1) and offer(128) == (0, -1)
    pending.value = 0
    native.mark_gate(cache, 0, 0)
    assert offer(2) == (4, -1) and offer(128) == (0, -1)
    order = native.begin_prompt(cache, [0, 1, 2, 3])
    assert offer(128) == (0, -1)  # Fourth demand still waiting for submission.
    for expert in order:
        slot = native.acquire_prompt(cache, expert, 2)
        native.release_prompt(cache, slot, 2)
        if expert == 0:
            pending.value = 1
            assert offer(128) == (0, -1)  # Tail of the true demand stream.
            pending.value = 0
            assert offer(128) == (2, -1)
    native.end_prompt(cache)
    assert native.copies(cache) == (4, 2)
    native.mark_gate(cache, 0, 1)
    assert offer(129) == (0, -1) and offer(64) == (4, -1)

    native.clear(cache)
    native.mark_gate(cache, 1, -1)
    base = 25 * 64
    ids = [*range(15), 63]  # Last layer has 16 slots.
    for local in ids:
        slot = native.acquire(cache, base + local, None, 2)
        native.release(cache, slot, 2)
    mask = sum(1 << local for local in ids)
    assert native.prompt_residents(cache) == (0,) * 25 + (mask,)
    assert offer(base + 20) == (4, -1)  # Stale prompt iteration.
    before = native.copies(cache)
    assert offer(base + 20, flat, mask, 1) == (3, -1)
    assert native.copies(cache) == before
    for bad in (flat[:-1], struct.pack('f', float('nan')) + flat[4:]):
        try:
            offer(base + 20, bad, 0, 1)
        except ValueError:
            continue
        raise AssertionError('Invalid prompt scores were accepted')
    scores = [0.25] * 64
    scores[63], scores[4], scores[7] = 0., 0.01, 0.01
    assert offer(base + 20, struct.pack('64f', *scores), 1 << 63, 1) == (2, 4)
    assert native.prompt_residents(cache)[25] == (mask ^ (1 << 4)) | (1 << 20)
    assert native.probability_evictions(cache) == 0
    assert native.prefetch_probability(cache, base + 21, flat, 0, None, 1) == 2
    assert native.probability_evictions(cache) == 1
    return dict(prompt_gate_gap=True, prompt_residents=True, prompt_probability_eviction=True,
                demand_first=True, decode_eviction_counter_isolated=True)
