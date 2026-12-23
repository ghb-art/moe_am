"""Add prompt dispatch and an opt-in wait probe to the sealed DeepSeek cache."""

from .deepseek_grouped_13g import rebind
from .finemoe_prefill_overlap_native import compile_cache
from .finemoe_prompt_predict_native import instrument as add_prompt_prefetch
from .finemoe_residual_copies import replace_once
from .qwen36_prefill_cache import PROMPT_BINDINGS


FIELDS = """    std::vector<int> prompt_order_;
    std::uint64_t prompt_protect_ = 0, prompt_probe_epoch_ = 0;
    std::size_t prompt_resident_ = 0, prompt_done_ = 0, prompt_next_ = 0;
    std::vector<std::pair<void*, void*>> prompt_wait_events_;
    void fill_prompt();
    void clear_prompt_waits() noexcept;
"""

API = """    std::vector<int> begin_prompt(const std::vector<int>& active);
    int acquire_prompt(int expert, void* stream);
    void release_prompt(int slot, void* stream);
    void end_prompt();
    void begin_prompt_waits(int iteration);
    std::pair<double, std::uint64_t> end_prompt_waits();
"""

DISPATCH = """void ExpertCache::fill_prompt() {
    const auto stop = std::min(prompt_order_.size(), std::max(prompt_resident_, prompt_done_) + 3);
    while (prompt_next_ < stop && load(prompt_order_[prompt_next_], false, nullptr, prompt_protect_) >= 0)
        ++prompt_next_;
}

std::vector<int> ExpertCache::begin_prompt(const std::vector<int>& active) {
    DemandGuard demand(demand_);
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (active.empty() || !prompt_order_.empty() || pending_demand_ids_)
        throw std::runtime_error("invalid prompt dispatch lifetime");
    const int layer = experts_[active.front()].layer;
    std::array<int, 64> readiness{};
    std::size_t resident = 0;
    std::uint64_t protect = 0;
    int prior = -1;
    for (int expert : active) {
        if (expert <= prior || experts_[expert].layer != layer)
            throw std::invalid_argument("expected unique ordered true experts for one layer");
        prior = expert;
        const int local = expert % 64;
        protect |= std::uint64_t{1} << local;
        const int index = experts_[expert].slot;
        if (index < 0) readiness[local] = 2;
        else {
            auto& slot = slots_[index];
            slot.ready_complete = slot.ready_complete || cuda_.complete(slot.ready);
            readiness[local] = slot.ready_complete ? 0 : 1;
            ++resident;
        }
    }
    auto order = active;
    std::stable_sort(order.begin(), order.end(),
                     [&](int left, int right) { return readiness[left % 64] < readiness[right % 64]; });
    prompt_order_ = order;
    prompt_protect_ = protect;
    prompt_done_ = 0;
    prompt_resident_ = prompt_next_ = resident;
    try { fill_prompt(); }
    catch (...) { prompt_order_.clear(); prompt_protect_ = 0; throw; }
    return order;
}

int ExpertCache::acquire_prompt(int expert, void* stream) {
    DemandGuard demand(demand_);
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (prompt_done_ >= prompt_order_.size() || prompt_order_[prompt_done_] != expert)
        throw std::runtime_error("prompt experts must be acquired in dispatch order");
    return acquire_locked(expert, stream, true, prompt_protect_);
}

void ExpertCache::release_prompt(int index, void* stream) {
    DemandGuard demand(demand_);
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& slot = slots_[index];
    if (!slot.leased || prompt_done_ >= prompt_order_.size() || slot.expert != prompt_order_[prompt_done_])
        throw std::runtime_error("prompt experts must be released in dispatch order");
    release_locked(index, stream);
    prompt_protect_ &= ~(std::uint64_t{1} << (slot.expert % 64));
    ++prompt_done_;
    prompt_next_ = std::max(prompt_next_, prompt_done_);
    fill_prompt();
}

void ExpertCache::end_prompt() {
    std::lock_guard<std::mutex> lock(mutex_);
    prompt_order_.clear();
    prompt_protect_ = 0;
    prompt_next_ = 0;
}

void ExpertCache::begin_prompt_waits(int iteration) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (iteration < 0 || prompt_probe_epoch_ || !prompt_wait_events_.empty())
        throw std::runtime_error("invalid prompt wait probe lifetime");
    prompt_probe_epoch_ = position(iteration, -1) >> 6;
}

void ExpertCache::clear_prompt_waits() noexcept {
    for (const auto& edge : prompt_wait_events_) {
        if (edge.first) cuda_.destroy_event(edge.first);
        if (edge.second) cuda_.destroy_event(edge.second);
    }
    prompt_wait_events_.clear();
    prompt_probe_epoch_ = 0;
}

std::pair<double, std::uint64_t> ExpertCache::end_prompt_waits() {
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!prompt_probe_epoch_) throw std::runtime_error("prompt wait probe is not running");
    double total = 0.;
    for (const auto& edge : prompt_wait_events_) {
        float elapsed;
        cuda_.check(cuda_.elapsed(&elapsed, edge.first, edge.second));
        total += elapsed;
    }
    const auto count = prompt_wait_events_.size();
    clear_prompt_waits();
    return {total, std::uint64_t(count)};
}

"""

WAIT_EDGE = """        if (prompt_probe_epoch_ && prompt_probe_epoch_ == (gate_progress_.load(std::memory_order_acquire) >> 6)) {
            auto& edge = prompt_wait_events_.emplace_back(nullptr, nullptr);
            cuda_.check(cuda_.create_event(&edge.first, 0));
            cuda_.check(cuda_.create_event(&edge.second, 0));
            cuda_.check(cuda_.record(edge.first, stream));
            cuda_.check(cuda_.wait(stream, slot.ready, 0));
            cuda_.check(cuda_.record(edge.second, stream));
        } else cuda_.check(cuda_.wait(stream, slot.ready, 0));"""

BINDINGS = """PyObject* acquire_prompt(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value;
        unsigned long long stream;
        if (!PyArg_ParseTuple(args, "OOK", &capsule, &value, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        const int expert = index(value, cache.size());
        int slot;
        { ReleaseGIL release; slot = cache.acquire_prompt(expert, pointer(stream)); }
        return PyLong_FromLong(slot);
    });
}

PyObject* begin_prompt_waits(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int iteration;
        if (!PyArg_ParseTuple(args, "Oi", &capsule, &iteration)) return nullptr;
        handle(capsule).cache->begin_prompt_waits(iteration);
        Py_RETURN_NONE;
    });
}

PyObject* end_prompt_waits(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        const auto [elapsed, count] = handle(capsule).cache->end_prompt_waits();
        return Py_BuildValue("(dK)", elapsed, static_cast<unsigned long long>(count));
    });
}

"""


def instrument(name, source):
    source = add_prompt_prefetch(name, source)
    if name == 'cache.h':
        source = replace_once(source, '    Workspace workspace_;', '    Workspace workspace_;\n' + FIELDS)
        marker = '    void wait_prefill(int slot, void* stream);\n'
        return replace_once(source, marker, marker + API)
    if name == 'cache.cpp':
        edits = (
            ('    transfer_tail_ = slot.ready;\n    if (slot.expert >= 0)',
             '    if ((timing_nodes_ & copy_tail) || !prompt_order_.empty()) transfer_tail_ = slot.ready;\n'
             '    if (slot.expert >= 0)'),
            ('    if (pending_demand_ids_) {\n        ++timing_counts_[0];',
             '    if (pending_demand_ids_ || (prompt && prompt_next_ < prompt_order_.size())) {\n'
             '        ++timing_counts_[0];'),
            ('    speculative_slot_ = slot;\n    protect(expert);\n    return PrefetchResult::started;',
             '    speculative_slot_ = slot;\n    if (prompt) transfer_tail_ = slots_[slot].ready;\n'
             '    protect(expert);\n    return PrefetchResult::started;'),
            ('    if (!slot.ready_complete && (!slot.wait_recorded || slot.waited_stream != stream)) {\n'
             '        cuda_.check(cuda_.wait(stream, slot.ready, 0));',
             '    if (!slot.ready_complete && (!slot.wait_recorded || slot.waited_stream != stream)) {\n' + WAIT_EDGE),
            ('void ExpertCache::destroy_events() noexcept {',
             'void ExpertCache::destroy_events() noexcept {\n    clear_prompt_waits();'),
            ('void ExpertCache::release_locked(int index, void* stream) {',
             DISPATCH + 'void ExpertCache::release_locked(int index, void* stream) {'),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('PyObject* release(PyObject*, PyObject* args) {', PROMPT_BINDINGS + BINDINGS +
             'PyObject* release(PyObject*, PyObject* args) {'),
            ('    {"release", release, METH_VARARGS, nullptr},',
             '    {"begin_prompt", begin_prompt, METH_VARARGS, nullptr},\n'
             '    {"acquire_prompt", acquire_prompt, METH_VARARGS, nullptr},\n'
             '    {"release_prompt", release_prompt, METH_VARARGS, nullptr},\n'
             '    {"end_prompt", end_prompt, METH_O, nullptr},\n'
             '    {"begin_prompt_waits", begin_prompt_waits, METH_VARARGS, nullptr},\n'
             '    {"end_prompt_waits", end_prompt_waits, METH_O, nullptr},\n'
             '    {"release", release, METH_VARARGS, nullptr},'),
        )
    elif name == 'cuda_runtime.h':
        edits = (
            ('    int (*query)(void*);', '    int (*query)(void*);\n    int (*elapsed)(float*, void*, void*);'),
            ('            query = bind<decltype(query)>("cudaEventQuery");',
             '            query = bind<decltype(query)>("cudaEventQuery");\n'
             '            elapsed = bind<decltype(elapsed)>("cudaEventElapsedTime");'),
        )
    else:
        return source
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


build = rebind(compile_cache, instrument=instrument)
