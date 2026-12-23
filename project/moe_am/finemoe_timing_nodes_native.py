"""Reuse FineMoE's dispatch, copy completion and Gate progress boundaries."""

from paper80_v2.resident import _derive

from .finemoe_probability_428_80 import instrument as original
from .finemoe_residual_copies import build as native_build, install, replace_once


DEMAND_BATCH = 1
COPY_TAIL = 2
GATE_CUTOFF = 4
COUNTERS = ("demand_batch_busy", "copy_tail_busy", "gate_expired")

NATIVE_STATE = """    enum TimingNode { demand_batch = 1, copy_tail = 2, gate_cutoff = 4 };
    unsigned timing_nodes_ = 0;
    std::uint64_t pending_demand_ids_ = 0;
    void* transfer_tail_ = nullptr;
    std::atomic<std::uint64_t> gate_progress_{0};
    std::array<std::uint64_t, 3> timing_counts_{};

    bool deadline_passed(std::uint64_t deadline) const;
"""

METHODS = """static std::uint64_t position(int iteration, int layer) {
    return (std::uint64_t(iteration + 1LL) << 6) | std::uint64_t(layer + 1);
}

void ExpertCache::set_timing_nodes(unsigned nodes) {
    if (nodes > 7) throw std::invalid_argument("invalid timing node mask");
    timing_nodes_ = nodes;
}

void ExpertCache::mark_gate(int iteration, int layer) {
    if (iteration < -1 || layer < -1 || layer > 26)
        throw std::invalid_argument("invalid native Gate position");
    gate_progress_.store(position(iteration, layer), std::memory_order_release);
}

bool ExpertCache::deadline_passed(std::uint64_t deadline) const {
    if (!deadline) return false;
    const auto progress = gate_progress_.load(std::memory_order_acquire);
    return (progress >> 6) != (deadline >> 6) || progress >= deadline;
}

std::array<std::uint64_t, 3> ExpertCache::timing_counts() {
    std::lock_guard<std::mutex> lock(mutex_);
    return timing_counts_;
}

"""

BINDINGS = """PyObject* set_timing_nodes(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        unsigned nodes;
        if (!PyArg_ParseTuple(args, "OI", &capsule, &nodes)) return nullptr;
        handle(capsule).cache->set_timing_nodes(nodes);
        Py_RETURN_NONE;
    });
}

PyObject* mark_gate(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int iteration, layer;
        if (!PyArg_ParseTuple(args, "Oii", &capsule, &iteration, &layer)) return nullptr;
        handle(capsule).cache->mark_gate(iteration, layer);
        Py_RETURN_NONE;
    });
}

PyObject* timing_counts(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::array<std::uint64_t, 3> counts;
        { ReleaseGIL release; counts = cache.timing_counts(); }
        return Py_BuildValue("(KKK)", static_cast<unsigned long long>(counts[0]),
                             static_cast<unsigned long long>(counts[1]),
                             static_cast<unsigned long long>(counts[2]));
    });
}

"""


def instrument(name, source):
    source = original(name, source)
    if name == "cache.h":
        edits = (
            ("#include <atomic>", "#include <atomic>\n#include <array>"),
            ("enum class PrefetchResult { busy, present, started, rejected };",
             "enum class PrefetchResult { busy, present, started, rejected, expired };"),
            ("    int speculative_slot_ = -1;", "    int speculative_slot_ = -1;\n" + NATIVE_STATE),
            ("const float* probabilities = nullptr, std::uint64_t protected_ids = 0);\n    void refresh",
             "const float* probabilities = nullptr, std::uint64_t protected_ids = 0,\n"
             "             std::uint64_t deadline = 0);\n    void refresh"),
            ("const float* probabilities = nullptr, std::uint64_t protected_ids = 0);\n"
             "    std::uint64_t probability_evictions();",
             "const float* probabilities = nullptr, std::uint64_t protected_ids = 0,\n"
             "                                 int iteration = -1);\n"
             "    std::uint64_t probability_evictions();\n"
             "    void set_timing_nodes(unsigned nodes);\n"
             "    void mark_gate(int iteration, int layer);\n"
             "    std::array<std::uint64_t, 3> timing_counts();"),
        )
    elif name == "cache.cpp":
        edits = (
            ("int ExpertCache::load(int index, bool speculative, const float* probabilities,\n"
             "                      std::uint64_t protected_ids) {",
             METHODS + "int ExpertCache::load(int index, bool speculative, const float* probabilities,\n"
             "                      std::uint64_t protected_ids, std::uint64_t deadline) {"),
            ("    auto& slot = slots_[victim];\n    if (slot.use_recorded)",
             "    auto& slot = slots_[victim];\n"
             "    if (deadline && deadline_passed(deadline)) return -2;\n"
             "    if (slot.use_recorded)"),
            ("    cuda_.check(cuda_.record(slot.ready, transfer_stream_));",
             "    cuda_.check(cuda_.record(slot.ready, transfer_stream_));\n"
             "    if (timing_nodes_ & copy_tail) transfer_tail_ = slot.ready;"),
            ("const float* probabilities, std::uint64_t protected_ids) {\n    if (demand_.load())",
             "const float* probabilities, std::uint64_t protected_ids,\n"
             "                                            int iteration) {\n    if (demand_.load())"),
            ("    if (experts_[expert].slot >= 0) return PrefetchResult::present;\n"
             "    if (speculative_slot_ >= 0 && !cuda_.complete(slots_[speculative_slot_].ready)) return PrefetchResult::busy;",
             """    const auto deadline = (timing_nodes_ & gate_cutoff) && iteration >= 0
        ? position(iteration, experts_[expert].layer) : 0;
    if (deadline && deadline_passed(deadline)) {
        ++timing_counts_[2];
        return PrefetchResult::expired;
    }
    if (experts_[expert].slot >= 0) return PrefetchResult::present;
    if (pending_demand_ids_) {
        ++timing_counts_[0];
        return PrefetchResult::busy;
    }
    if (timing_nodes_ & copy_tail) {
        // All the weights use this one transfer stream. Its current tail
        // covers demand copies as well as speculation.
        if (transfer_tail_ && !cuda_.complete(transfer_tail_)) {
            ++timing_counts_[1];
            return PrefetchResult::busy;
        }
        transfer_tail_ = nullptr;
    } else if (speculative_slot_ >= 0 && !cuda_.complete(slots_[speculative_slot_].ready)) {
        return PrefetchResult::busy;
    }"""),
            ("    int slot = load(expert, true, probabilities, protected_ids);",
             "    int slot = load(expert, true, probabilities, protected_ids, deadline);\n"
             "    if (slot == -2) {\n"
             "        ++timing_counts_[2];\n"
             "        return PrefetchResult::expired;\n"
             "    }"),
            ("            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);",
             """            if ((timing_nodes_ & demand_batch) && i == 0) {
                for (const auto& entry : ranked_experts)
                    if (experts_[entry.second].slot < 0)
                        pending_demand_ids_ |= std::uint64_t{1} << (entry.second % 64);
            }
            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);"""),
            ("                if (i + 1 < ranked_experts.size()) lookahead_locked(ranked_experts[i + 1].second, protected_ids);",
             """                if (i + 1 < ranked_experts.size())
                    lookahead_locked(ranked_experts[i + 1].second, protected_ids);
                if (pending_demand_ids_) {
                    pending_demand_ids_ &= ~(std::uint64_t{1} << (ranked_experts[i].second % 64));
                    if (i + 1 < ranked_experts.size()) {
                        const int next = ranked_experts[i + 1].second;
                        if (experts_[next].slot >= 0)
                            pending_demand_ids_ &= ~(std::uint64_t{1} << (next % 64));
                    }
                }"""),
            ("    clock_ = 0;\n    speculative_slot_ = -1;",
             "    clock_ = 0;\n    speculative_slot_ = -1;\n"
             "    pending_demand_ids_ = 0;\n    transfer_tail_ = nullptr;"),
        )
    elif name == "bindings.cpp":
        edits = (
            ("        if (!PyArg_ParseTuple(args, \"OOOKO\", &capsule, &value, &payload, &mask, &admission))",
             "        int iteration;\n"
             "        if (!PyArg_ParseTuple(args, \"OOOKOi\", &capsule, &value, &payload, &mask, &admission, &iteration))"),
            ("length ? scores.data() : nullptr, mask); }",
             "length ? scores.data() : nullptr, mask, iteration); }"),
            ("PyObject* probability_evictions(", BINDINGS + "PyObject* probability_evictions("),
            ('    {"probability_evictions", probability_evictions, METH_O, nullptr},',
             '    {"probability_evictions", probability_evictions, METH_O, nullptr},\n'
             '    {"set_timing_nodes", set_timing_nodes, METH_VARARGS, nullptr},\n'
             '    {"mark_gate", mark_gate, METH_VARARGS, nullptr},\n'
             '    {"timing_counts", timing_counts, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


build = _derive(native_build, (), instrument=instrument)
