"""Stage speculative prompt weights outside FineMoE's persistent LRU."""

from pathlib import Path

from . import finemoe_prompt_predict_80 as reference
from .common import read_json
from .finemoe_prefill_overlap_native import compile_cache
from .finemoe_residual_copies import replace_once


STAGE_COUNT = 2

STAGE_FIELDS = """    struct PromptStage {
        void* destination = nullptr;
        void* ready = nullptr;
        int expert = -1;
        std::uint64_t deadline = 0;
    };
    std::array<PromptStage, 2> prompt_stages_{};
    std::uint64_t prompt_promoted_ = 0, prompt_ready_ = 0;
    std::uint64_t prompt_trace_epoch_ = 0;
    std::vector<std::array<int, 3>> prompt_trace_;

    PrefetchResult stage_prompt(int expert, std::uint64_t deadline);
    bool promote_prompt(int expert, void* destination);
    void trace_prompt(int kind, int expert, int victim);

"""

STAGE_API = """    void configure_prompt_stages(const std::array<void*, 2>& destinations);
    std::array<std::uint64_t, 2> prompt_stage_counts();
    void begin_prompt_trace(int iteration);
    std::vector<std::array<int, 3>> end_prompt_trace();
"""

STAGE_CODE = """void ExpertCache::configure_prompt_stages(const std::array<void*, 2>& destinations) {
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (prompt_stages_[0].ready || !destinations[0] || !destinations[1] || destinations[0] == destinations[1])
        throw std::invalid_argument("expected two distinct prompt staging buffers, configured once");
    for (std::size_t i = 0; i < prompt_stages_.size(); ++i) {
        cuda_.check(cuda_.create_event(&prompt_stages_[i].ready, 2));
        prompt_stages_[i].destination = destinations[i];
    }
}

PrefetchResult ExpertCache::stage_prompt(int expert, std::uint64_t deadline) {
    const auto progress = gate_progress_.load(std::memory_order_acquire);
    if (!deadline || (deadline >> 6) != (progress >> 6) || progress >= deadline) {
        ++timing_counts_[2];
        return PrefetchResult::expired;
    }
    PromptStage* available = nullptr;
    for (auto& stage : prompt_stages_) {
        if (stage.expert == expert && stage.deadline == deadline) return PrefetchResult::present;
        if (!available && (stage.expert < 0 || (stage.deadline >> 6) != (progress >> 6) || stage.deadline < progress))
            available = &stage;
    }
    if (!available) return PrefetchResult::busy;
    // The caller holds the cache mutex and has checked the single transfer stream's tail.
    cuda_.check(cuda_.copy(available->destination, experts_[expert].source, bytes_, 1, transfer_stream_));
    cuda_.check(cuda_.record(available->ready, transfer_stream_));
    transfer_tail_ = available->ready;
    available->expert = expert;
    available->deadline = deadline;
    ++prefetch_copies_;
    trace_prompt(2, expert, -1);
    return PrefetchResult::started;
}

bool ExpertCache::promote_prompt(int expert, void* destination) {
    const auto progress = gate_progress_.load(std::memory_order_acquire);
    for (auto& stage : prompt_stages_) {
        if (stage.expert != expert || stage.deadline != progress) continue;
        const bool ready = cuda_.complete(stage.ready);
        // The single stream orders promotion after the H2D and before any buffer reuse.
        cuda_.check(cuda_.copy(destination, stage.destination, bytes_, 3, transfer_stream_));
        stage.expert = -1;
        ++prompt_promoted_;
        prompt_ready_ += ready;
        return true;
    }
    return false;
}

std::array<std::uint64_t, 2> ExpertCache::prompt_stage_counts() {
    std::lock_guard<std::mutex> lock(mutex_);
    return {prompt_promoted_, prompt_ready_};
}

void ExpertCache::trace_prompt(int kind, int expert, int victim) {
    if (prompt_trace_epoch_ && (gate_progress_.load(std::memory_order_relaxed) >> 6) == prompt_trace_epoch_)
        prompt_trace_.push_back({kind, expert, victim});
}

void ExpertCache::begin_prompt_trace(int iteration) {
    std::lock_guard<std::mutex> lock(mutex_);
    prompt_trace_.clear();
    prompt_trace_epoch_ = position(iteration, -1) >> 6;
}

std::vector<std::array<int, 3>> ExpertCache::end_prompt_trace() {
    std::lock_guard<std::mutex> lock(mutex_);
    prompt_trace_epoch_ = 0;
    return std::move(prompt_trace_);
}

"""

CACHE_COPY = """    const bool promoted = !speculative && prompt_stages_[0].destination && promote_prompt(index, slot.destination);
    if (!promoted) {
        cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));
        if (speculative) ++prefetch_copies_; else ++demand_copies_;
    }
    trace_prompt(promoted ? 3 : (speculative ? 1 : 0), index, slot.expert);"""

STAGE_BINDINGS = """PyObject* configure_prompt_stages(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *owner;
        unsigned long long first, second;
        if (!PyArg_ParseTuple(args, "OKKO", &capsule, &first, &second, &owner)) return nullptr;
        auto& target = handle(capsule);
        // Preserve raw CUDA addresses until the cache's destructor has synchronized.
        if (target.prompt_owner) throw std::invalid_argument("prompt staging already configured");
        Py_INCREF(owner);
        target.prompt_owner = owner;
        { ReleaseGIL release; target.cache->configure_prompt_stages({pointer(first), pointer(second)}); }
        Py_RETURN_NONE;
    });
}

PyObject* prompt_stage_counts(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::array<std::uint64_t, 2> counts;
        { ReleaseGIL release; counts = cache.prompt_stage_counts(); }
        return Py_BuildValue("(KK)", static_cast<unsigned long long>(counts[0]),
                            static_cast<unsigned long long>(counts[1]));
    });
}

PyObject* begin_prompt_trace(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int iteration;
        if (!PyArg_ParseTuple(args, "Oi", &capsule, &iteration)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.begin_prompt_trace(iteration); }
        Py_RETURN_NONE;
    });
}

PyObject* end_prompt_trace(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::vector<std::array<int, 3>> entries;
        { ReleaseGIL release; entries = cache.end_prompt_trace(); }
        PyObject* result = PyList_New(entries.size());
        if (!result) return nullptr;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const auto& row = entries[i];
            PyObject* value = Py_BuildValue("(iii)", row[0], row[1], row[2]);
            if (!value) { Py_DECREF(result); return nullptr; }
            PyList_SET_ITEM(result, i, value);
        }
        return result;
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        edits = (
            ('    bool deadline_passed(', STAGE_FIELDS + '    bool deadline_passed('),
            ('    void clear();', STAGE_API + '    void clear();'),
        )
    elif name == 'cache.cpp':
        edits = (
            ('void ExpertCache::destroy_events() noexcept {', 'void ExpertCache::destroy_events() noexcept {\n'
             '    for (const auto& stage : prompt_stages_)\n'
             '        if (stage.ready) cuda_.destroy_event(stage.ready);'),
            ('    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));\n'
             '    if (speculative) ++prefetch_copies_; else ++demand_copies_;', CACHE_COPY),
            ('    int slot = load(expert, true, probabilities, protected_ids, deadline);',
             '    if (prompt && prompt_stages_[0].destination) return stage_prompt(expert, deadline);\n'
             '    int slot = load(expert, true, probabilities, protected_ids, deadline);'),
            ('void ExpertCache::clear() {', STAGE_CODE + 'void ExpertCache::clear() {'),
            ('    for (auto& slot : slots_) slot.expert = -1;',
             '    for (auto& stage : prompt_stages_) stage.expert = -1;\n'
             '    for (auto& slot : slots_) slot.expert = -1;'),
        )
    elif name == 'bindings.cpp':
        methods = ''.join(f'    {{"{key}", {key}, {flag}, nullptr}},\n' for key, flag in (
            ('configure_prompt_stages', 'METH_VARARGS'), ('prompt_stage_counts', 'METH_O'),
            ('begin_prompt_trace', 'METH_VARARGS'), ('end_prompt_trace', 'METH_O'),
        ))
        edits = (
            ('    PyObject* graphs = nullptr;', '    PyObject* graphs = nullptr;\n    PyObject* prompt_owner = nullptr;'),
            ('        Py_XDECREF(graphs);', '        Py_XDECREF(graphs);\n        Py_XDECREF(prompt_owner);'),
            ('PyObject* prefetch_prompt(', STAGE_BINDINGS + 'PyObject* prefetch_prompt('),
            ('    {"prefetch_prompt",', methods + '    {"prefetch_prompt",'),
        )
    else:
        return source
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


compile_staged_cache = reference.rebind(compile_cache, instrument=instrument)


def source_folder():
    parent = reference.ROOT / 'prompt'
    proof = read_json(parent / 'measurement.json')
    source = Path(proof['attempt']) / 'native'
    reference.previous.checked_outputs(source, read_json(source / 'build.json')['files'])
    return source


def build(_upstream, output):
    return compile_staged_cache(source_folder(), output)
