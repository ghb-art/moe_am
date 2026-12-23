"""Measure displaced demand and add a bounded recent-use bonus to FineMoE."""

from paper80_v2.resident import _derive

from . import finemoe_probability_native as direct
from .finemoe_residual_copies import install, replace_once


COUNTERS = ("gate_events", "prefetch_evictions", "evicted_and_selected", "evicted_and_missing",
            "evicted_and_demand_reloaded", "evictions_after_gate")

HISTORY = """struct LayerHistory {
    static constexpr unsigned window = 16;
    std::array<std::uint64_t, window> routes{};
    std::array<std::uint64_t, 64> last_use{};
    std::array<unsigned char, 64> frequency{};
    std::uint64_t gates = 0, evictions = 0, selected = 0, missing = 0, reloaded = 0, late = 0;
    std::uint64_t displaced = 0, awaiting_reload = 0;

    float bonus(int id) const {
        auto age = last_use[id] ? gates - last_use[id] : window;
        float recent = age < window ? float(window - age) : 0.f;
        // One uniformly distributed expert's probability caps the total bonus.
        return (recent + frequency[id]) / (128.f * window);
    }

    void evict(int id, std::uint64_t step) {
        ++evictions;
        if (step == gates) displaced |= std::uint64_t{1} << id;
        else ++late;
    }

    void observe(std::uint64_t ids, std::uint64_t absent) {
        selected += __builtin_popcountll(displaced & ids);
        missing += __builtin_popcountll(absent);
        displaced = 0;
        awaiting_reload = absent;
        auto& old = routes[gates % window];
        for (auto bits = old; bits; bits &= bits - 1) --frequency[__builtin_ctzll(bits)];
        old = ids;
        ++gates;
        for (auto bits = ids; bits; bits &= bits - 1) {
            const int id = __builtin_ctzll(bits);
            ++frequency[id];
            last_use[id] = gates;
        }
    }

    void load(int id, bool speculative) {
        const auto bit = std::uint64_t{1} << id;
        if (!speculative && (awaiting_reload & bit)) ++reloaded;
        awaiting_reload &= ~bit;
    }

    std::array<std::uint64_t, 6> counters() const {
        return {gates, evictions, selected, missing, reloaded, late};
    }
};

using HistoryCounts = std::array<std::array<std::uint64_t, 6>, 26>;

"""

METHODS = """void ExpertCache::begin_eviction_request(bool enable, bool single_token_prefill) {
    std::lock_guard<std::mutex> lock(mutex_);
    use_history_ = enable;
    prefill_dispatches_ = single_token_prefill ? (std::uint32_t{1} << history_.size()) - 1 : 0;
}

void ExpertCache::observe_route(const std::vector<std::pair<int, int>>& ranked, std::uint64_t ids) {
    const int layer = experts_[ranked.front().second].layer;
    const auto flag = std::uint32_t{1} << layer;
    if (prefill_dispatches_ & flag) {
        prefill_dispatches_ &= ~flag;
        return;
    }
    auto& history = history_[layer];
    std::uint64_t absent = 0;
    for (const auto& entry : ranked) {
        auto bit = std::uint64_t{1} << (entry.second % 64);
        if ((history.displaced & bit) && experts_[entry.second].slot < 0) absent |= bit;
    }
    history.observe(ids, absent);
}

HistoryCounts ExpertCache::history_counts() {
    std::lock_guard<std::mutex> lock(mutex_);
    HistoryCounts counts{};
    for (std::size_t layer = 0; layer < history_.size(); ++layer)
        counts[layer] = history_[layer].counters();
    return counts;
}

"""

BINDINGS = """PyObject* begin_eviction_request(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int enable, single_token_prefill;
        if (!PyArg_ParseTuple(args, "Opp", &capsule, &enable, &single_token_prefill)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.begin_eviction_request(enable, single_token_prefill); }
        Py_RETURN_NONE;
    });
}

PyObject* history_counts(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        finemoe::HistoryCounts counts;
        { ReleaseGIL release; counts = cache.history_counts(); }
        PyObject* result = PyTuple_New(counts.size());
        if (!result) return nullptr;
        for (std::size_t layer = 0; layer < counts.size(); ++layer) {
            const auto& c = counts[layer];
            PyObject* item = Py_BuildValue("(KKKKKK)",
                (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[2],
                (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5]);
            if (!item) { Py_DECREF(result); return nullptr; }
            PyTuple_SET_ITEM(result, layer, item);
        }
        return result;
    });
}

"""


def instrument(name, source):
    source = direct.instrument(name, source)
    if name == "cache.h":
        edits = (
            ("#include <atomic>", "#include <array>\n#include <atomic>"),
            ("class ExpertCache {", HISTORY + "class ExpertCache {"),
            ("    Workspace workspace_;", "    Workspace workspace_;\n"
             "    std::array<LayerHistory, 26> history_{};\n    bool use_history_ = false;\n"
             "    std::uint32_t prefill_dispatches_ = 0;\n"
             "    void observe_route(const std::vector<std::pair<int, int>>& ranked, std::uint64_t ids);"),
            ("    int load(int expert, bool speculative, const float* probabilities = nullptr, std::uint64_t protected_ids = 0);",
             "    int load(int expert, bool speculative, const float* probabilities = nullptr,\n"
             "             std::uint64_t protected_ids = 0, std::uint64_t decode_step = UINT64_MAX);"),
            ("const float* probabilities = nullptr, std::uint64_t protected_ids = 0);\n    std::uint64_t probability_evictions();",
             "const float* probabilities = nullptr, std::uint64_t protected_ids = 0,\n"
             "                                 std::uint64_t decode_step = UINT64_MAX);\n"
             "    void begin_eviction_request(bool enable, bool single_token_prefill);\n"
             "    HistoryCounts history_counts();\n"
             "    std::uint64_t probability_evictions();"),
        )
    elif name == "cache.cpp":
        edits = (
            ("std::uint64_t protected_ids) {\n    auto& expert = experts_[index];",
             "std::uint64_t protected_ids, std::uint64_t decode_step) {\n    auto& expert = experts_[index];"),
            ("    const int layer = expert.layer;", "    const int layer = expert.layer;\n"
             "    auto& history = history_[layer];\n"
             "    if (probabilities && decode_step > history.gates)\n"
             '        throw std::runtime_error("forecast preceded its native decode step");\n'
             "    const bool add_history = probabilities && use_history_ && decode_step == history.gates;"),
            ("        const auto rank = std::make_pair(probabilities ? probabilities[id] : 0.f, slot.touched);",
             "        const float score = probabilities ? probabilities[id] : 0.f;\n"
             "        const auto rank = std::make_pair(score + (add_history ? history.bonus(id) : 0.f), slot.touched);"),
            ("        if (speculative && probabilities) ++probability_evictions_;",
             "        if (speculative && probabilities) {\n"
             "            ++probability_evictions_;\n"
             "            history.evict(slot.expert % 64, decode_step);\n        }"),
            ("    slot.expert = index;", "    history.load(index % 64, speculative);\n    slot.expert = index;"),
            ("const float* probabilities, std::uint64_t protected_ids) {\n    if (demand_.load())",
             "const float* probabilities, std::uint64_t protected_ids,\n"
             "                                            std::uint64_t decode_step) {\n    if (demand_.load())"),
            ("    int slot = load(expert, true, probabilities, protected_ids);",
             "    int slot = load(expert, true, probabilities, protected_ids, decode_step);"),
            ("            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);",
             "            if (i == 0) observe_route(ranked_experts, protected_ids);\n"
             "            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);"),
            ("void ExpertCache::clear() {", METHODS + "void ExpertCache::clear() {"),
            ("    clock_ = 0;", "    clock_ = 0;\n    history_ = {};\n    prefill_dispatches_ = 0;"),
        )
    elif name == "bindings.cpp":
        edits = (
            ('unsigned long long mask, ready;\n        if (!PyArg_ParseTuple(args, "OOOKO", &capsule, &value, &payload, &mask, &admission))',
             'unsigned long long mask, ready, step;\n'
             '        if (!PyArg_ParseTuple(args, "OOOKOK", &capsule, &value, &payload, &mask, &admission, &step))'),
            ("length ? scores.data() : nullptr, mask);", "length ? scores.data() : nullptr, mask, step);"),
            ("PyObject* probability_evictions(", BINDINGS + "PyObject* probability_evictions("),
            ('    {"probability_evictions", probability_evictions, METH_O, nullptr},',
             '    {"probability_evictions", probability_evictions, METH_O, nullptr},\n'
             '    {"begin_eviction_request", begin_eviction_request, METH_VARARGS, nullptr},\n'
             '    {"history_counts", history_counts, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


build = _derive(direct.rank6.counters.build, (), instrument=instrument)
