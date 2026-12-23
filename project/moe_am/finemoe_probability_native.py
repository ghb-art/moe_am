"""Use layer-local LRU and direct probability eviction in the author cache."""

from paper80_v2.resident import _derive

from . import finemoe_rank6_native as rank6
from .finemoe_residual_copies import install, replace_once


SELECT = """int ExpertCache::load(int index, bool speculative, const float* probabilities,
                      std::uint64_t protected_ids) {
    auto& expert = experts_[index];
    if (expert.slot >= 0) return expert.slot;
    const int layer = expert.layer;
    const int first = std::min(layer, 22) * 10 + std::max(0, layer - 22) * 9;
    const int stop = first + (layer < 22 ? 10 : 9);
    int victim = -1, fallback = -1;
    std::pair<float, std::uint64_t> best{};
    for (int i = first; i < stop; ++i) {
        auto& slot = slots_[i];
        if (slot.leased) continue;
        if (slot.expert < 0) { victim = i; break; }
        const auto& resident = experts_[slot.expert];
        if (resident.layer != layer) throw std::runtime_error("expert escaped its layer slots");
        const int id = slot.expert % 64;
        if ((protected_ids & (std::uint64_t{1} << id)) ||
                (speculative && resident.protected_copy)) continue;
        if (!speculative && (fallback < 0 || slot.touched < slots_[fallback].touched))
            fallback = i;
        const auto rank = std::make_pair(probabilities ? probabilities[id] : 0.f, slot.touched);
        if (victim >= 0 && rank >= best) continue;
        if (!slot.ready_complete) slot.ready_complete = cuda_.complete(slot.ready);
        if (!slot.ready_complete || (slot.use_recorded && !cuda_.complete(slot.used))) continue;
        victim = i;
        best = rank;
    }
    if (victim < 0 && !speculative) victim = fallback;
"""


PREFETCH = """PyObject* prefetch_probability(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value, *payload, *admission;
        unsigned long long mask, ready;
        if (!PyArg_ParseTuple(args, "OOOKO", &capsule, &value, &payload, &mask, &admission))
            return nullptr;
        finemoe::PrefetchAdmission rule{};
        if (admission != Py_None) {
            if (!PyArg_ParseTuple(admission, "Kddddi", &ready, &rule.window_ns, &rule.probability,
                                 &rule.copy_ns, &rule.threshold_ns, &rule.fallback)) return nullptr;
            rule.ready_ns = ready;
        }
        char* bytes = nullptr;
        Py_ssize_t length = 0;
        if (PyBytes_AsStringAndSize(payload, &bytes, &length) != 0) return nullptr;
        std::array<float, 64> scores{};
        if (length != 0 && length != sizeof(scores))
            throw std::invalid_argument("expected 64 FP32 expert probabilities");
        if (length) std::memcpy(scores.data(), bytes, sizeof(scores));
        auto& cache = *handle(capsule).cache;
        int expert = index(value, cache.size());
        finemoe::PrefetchResult result;
        { ReleaseGIL release; result = cache.prefetch_result(expert,
            admission == Py_None ? nullptr : &rule, length ? scores.data() : nullptr, mask); }
        return PyLong_FromLong(static_cast<long>(result));
    });
}

"""


def instrument(name, source):
    source = rank6.instrument(name, source)
    if name == "cache.h":
        edits = (
            ("    int expert = -1;\n    bool leased", "    int expert = -1;\n    std::uint64_t touched = 0;\n    bool leased"),
            ("    std::size_t free_slot_ = 0;", "    std::uint64_t clock_ = 0, probability_evictions_ = 0;"),
            ("    int load(int expert, bool speculative);",
             "    int load(int expert, bool speculative, const float* probabilities = nullptr, std::uint64_t protected_ids = 0);"),
            ("    int acquire_locked(int expert, void* stream, bool wait);",
             "    int acquire_locked(int expert, void* stream, bool wait, std::uint64_t protected_ids = 0);"),
            ("    void lookahead_locked(int expert);", "    void lookahead_locked(int expert, std::uint64_t protected_ids = 0);"),
            ("    PrefetchResult prefetch_result(int expert, const PrefetchAdmission* rule);",
             "    PrefetchResult prefetch_result(int expert, const PrefetchAdmission* rule,\n"
             "                                 const float* probabilities = nullptr, std::uint64_t protected_ids = 0);\n"
             "    std::uint64_t probability_evictions();"),
        )
    elif name == "cache.cpp":
        start = source.index("int ExpertCache::load(int index, bool speculative) {")
        stop = source.index("    if (victim < 0) return -1;", start)
        source = source[:start] + SELECT + source[stop:]
        edits = (
            ("    if (experts_.empty() || destinations.empty() || !bytes_)\n"
             '        throw std::invalid_argument("expert cache requires weights and slots");',
             "    if (experts_.size() != 26 * 64 || destinations.size() != 256 || !bytes_)\n"
             '        throw std::invalid_argument("expected 26 layers of 64 experts and 256 slots");\n'
             "    for (std::size_t i = 0; i < experts_.size(); ++i)\n"
             "        if (experts_[i].layer != static_cast<int>(i / 64))\n"
             '            throw std::invalid_argument("expert indices must be layer-major");'),
            ("    if (slot.expert >= 0) experts_[slot.expert].slot = -1;",
             "    if (slot.expert >= 0) {\n"
             "        if (speculative && probabilities) ++probability_evictions_;\n"
             "        experts_[slot.expert].slot = -1;\n"
             "    }"),
            ("    if (free) ++free_slot_;", "    slot.touched = ++clock_;"),
            ("PrefetchResult ExpertCache::prefetch_result(int expert, const PrefetchAdmission* rule) {",
             "PrefetchResult ExpertCache::prefetch_result(int expert, const PrefetchAdmission* rule,\n"
             "                                            const float* probabilities, std::uint64_t protected_ids) {"),
            ("    int slot = load(expert, true);\n    if (slot < 0) return PrefetchResult::busy;",
             "    int slot = load(expert, true, probabilities, protected_ids);\n"
             "    if (slot < 0) return PrefetchResult::busy;"),
            ("int ExpertCache::acquire_locked(int expert, void* stream, bool wait) {",
             "int ExpertCache::acquire_locked(int expert, void* stream, bool wait, std::uint64_t protected_ids) {"),
            ("        index = load(expert, false);", "        index = load(expert, false, nullptr, protected_ids);"),
            ("    ++experts_[expert].frequency;", "    ++experts_[expert].frequency;\n    slot.touched = ++clock_;"),
            ("void ExpertCache::lookahead_locked(int expert) {\n"
             "    if (expert >= 0 && experts_[expert].slot < 0 && load(expert, false) >= 0)",
             "void ExpertCache::lookahead_locked(int expert, std::uint64_t protected_ids) {\n"
             "    if (expert >= 0 && experts_[expert].slot < 0 && load(expert, false, nullptr, protected_ids) >= 0)"),
            ("    for (std::size_t i = 0; i < ranked_experts.size(); ++i) {",
             "    std::uint64_t protected_ids = 0;\n"
             "    for (const auto& entry : ranked_experts)\n"
             "        protected_ids |= std::uint64_t{1} << (entry.second % 64);\n"
             "    for (std::size_t i = 0; i < ranked_experts.size(); ++i) {"),
            ("            index = acquire_locked(ranked_experts[i].second, stream, false);",
             "            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);"),
            ("lookahead_locked(ranked_experts[i + 1].second);",
             "lookahead_locked(ranked_experts[i + 1].second, protected_ids);"),
            ("    free_slot_ = 0;", "    clock_ = 0;"),
            ("void ExpertCache::clear() {",
             "std::uint64_t ExpertCache::probability_evictions() {\n"
             "    std::lock_guard<std::mutex> lock(mutex_);\n"
             "    return probability_evictions_;\n}\n\n"
             "void ExpertCache::clear() {"),
        )
    elif name == "bindings.cpp":
        edits = (
            ('#include "cache.h"', '#include "cache.h"\n#include <array>\n#include <cstring>'),
            ("PyObject* expire(", PREFETCH + """PyObject* probability_evictions(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::uint64_t count;
        { ReleaseGIL release; count = cache.probability_evictions(); }
        return PyLong_FromUnsignedLongLong(count);
    });
}

PyObject* expire("""),
            ('    {"prefetch_rank6", prefetch_rank6, METH_VARARGS, nullptr},',
             '    {"prefetch_rank6", prefetch_rank6, METH_VARARGS, nullptr},\n'
             '    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},\n'
             '    {"probability_evictions", probability_evictions, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


build = _derive(rank6.counters.build, (), instrument=instrument)
