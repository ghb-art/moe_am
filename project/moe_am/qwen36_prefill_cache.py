"""Reserve each true prompt route and pipeline its missing Qwen experts."""

from functools import partial

from paper80_v2.resident import _derive

from . import qwen36_finemoe_cache as base
from .finemoe_residual_copies import replace_once


PROMPT_HEADER = """    std::vector<int> prompt_order_;
    std::size_t prompt_hits_ = 0, prompt_done_ = 0, prompt_next_ = 0;
    void fill_prompt();
    void reset_prompt() noexcept;
"""

PROMPT_METHODS = """    std::vector<int> begin_prompt(const std::vector<int>& active);
    void release_prompt(int slot, void* stream);
    void end_prompt();
"""

PROMPT_CPP = """void ExpertCache::fill_prompt() {
    // Four exchange buffers in Mixtral leave room for three queued misses.
    const auto stop = std::min(prompt_order_.size(), std::max(prompt_hits_, prompt_done_) + 3);
    while (prompt_next_ < stop && load(prompt_order_[prompt_next_], false) >= 0)
        ++prompt_next_;
}

void ExpertCache::reset_prompt() noexcept {
    for (int expert : prompt_order_) experts_[expert].current_demand = false;
    prompt_order_.clear();
}

std::vector<int> ExpertCache::begin_prompt(const std::vector<int>& active) {
    DemandGuard demand(demand_);
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!local_ || active.empty() || !prompt_order_.empty() || dispatch_pending_)
        throw std::runtime_error("invalid prompt batch lifetime");
    const int layer = experts_[active.front()].layer;
    int prior = -1;
    for (int expert : active) {
        if (expert <= prior || experts_[expert].layer != layer || experts_[expert].current_demand)
            throw std::invalid_argument("expected sorted unique experts for one prompt layer");
        prior = expert;
    }
    std::vector<int> order = active;
    const auto first_miss = std::stable_partition(order.begin(), order.end(),
        [&](int expert) { return experts_[expert].slot >= 0; });
    prompt_hits_ = first_miss - order.begin();
    prompt_order_ = order;
    prompt_done_ = 0;
    prompt_next_ = prompt_hits_;
    for (int expert : order) experts_[expert].current_demand = true;
    try { fill_prompt(); }
    catch (...) { reset_prompt(); throw; }
    return order;
}

void ExpertCache::release_prompt(int index, void* stream) {
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& slot = slots_[index];
    if (!slot.leased || prompt_done_ >= prompt_order_.size() ||
            slot.expert != prompt_order_[prompt_done_])
        throw std::runtime_error("prompt experts must be released in dispatch order");
    release_locked(index, stream);
    experts_[slot.expert].current_demand = false;
    ++prompt_done_;
    prompt_next_ = std::max(prompt_next_, prompt_done_);
    fill_prompt();
}

void ExpertCache::end_prompt() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_prompt();
}

"""

PROMPT_BINDINGS = """PyObject* begin_prompt(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *values;
        if (!PyArg_ParseTuple(args, "OO", &capsule, &values)) return nullptr;
        auto& cache = *handle(capsule).cache;
        Sequence items(values);
        std::vector<int> experts;
        experts.reserve(items.size());
        for (Py_ssize_t n = 0; n < items.size(); ++n)
            experts.push_back(index(items[n], cache.size()));
        std::vector<int> order;
        { ReleaseGIL release; order = cache.begin_prompt(experts); }
        PyObject* result = PyList_New(order.size());
        if (result) {
            for (std::size_t n = 0; n < order.size(); ++n) {
                PyObject* expert = PyLong_FromLong(order[n]);
                if (!expert) { Py_CLEAR(result); break; }
                PyList_SET_ITEM(result, n, expert);
            }
        }
        if (!result) { ReleaseGIL release; cache.end_prompt(); }
        return result;
    });
}

PyObject* release_prompt(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *slot;
        unsigned long long stream;
        if (!PyArg_ParseTuple(args, "OOK", &capsule, &slot, &stream)) return nullptr;
        auto& cache = *handle(capsule).cache;
        const auto index_value = index(slot, cache.capacity());
        { ReleaseGIL release; cache.release_prompt(index_value, pointer(stream)); }
        Py_RETURN_NONE;
    });
}

PyObject* end_prompt(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.end_prompt(); }
        Py_RETURN_NONE;
    });
}

"""

DIRECT_COPY = """    if (!prompt_order_.empty()) {
        // Qwen checkpoint stores the two expert projections separately.
        const std::size_t gate_bytes = bytes_ * 2 / 3;
        if (slot.use_recorded) cuda_.check(cuda_.wait(transfer_stream_, slot.used, 0));
        cuda_.check(cuda_.copy(slot.destination, expert.source, gate_bytes, 1, transfer_stream_));
        cuda_.check(cuda_.copy(static_cast<char*>(slot.destination) + gate_bytes,
                              expert.down, bytes_ - gate_bytes, 1, transfer_stream_));
    } else {
"""


def instrument(name, source, *, direct):
    source = base.instrument(name, source)
    if name == 'cache.h':
        field = '    Workspace workspace_;\n'
        source = replace_once(source, field, field + PROMPT_HEADER)
        decl = '    void wait_prefill(int slot, void* stream);\n'
        return replace_once(source, decl, decl + PROMPT_METHODS)
    if name == 'cache.cpp':
        before = 'void ExpertCache::release_locked(int index, void* stream) {'
        source = replace_once(source, before, PROMPT_CPP + before)
        if direct:
            first = '    auto& stage = stages_[next_stage_];'
            wrapped = base.PACK_COPY[base.PACK_COPY.index(first):]
            staged = '\n'.join('    ' + line for line in wrapped.splitlines())
            source = replace_once(source, wrapped, DIRECT_COPY + staged + '\n    }')
        return source
    if name == 'bindings.cpp':
        before = 'PyObject* release(PyObject*, PyObject* args) {'
        source = replace_once(source, before, PROMPT_BINDINGS + before)
        binding = '    {"release", release, METH_VARARGS, nullptr},\n'
        return replace_once(source, binding,
            '    {"begin_prompt", begin_prompt, METH_VARARGS, nullptr},\n'
            '    {"release_prompt", release_prompt, METH_VARARGS, nullptr},\n'
            '    {"end_prompt", end_prompt, METH_O, nullptr},\n' + binding)
    return source


def build(author, output, *, direct):
    compile_cache = _derive(base.original_build, (), instrument=partial(instrument, direct=direct))
    return compile_cache(author, output)


def pin_projections(modules, guard):
    """Pin each Qwen projection in place without duplicating anonymous CPU tensors."""
    import torch

    total = 0
    for _, _, block, _ in modules.values():
        guard()
        for name in ('gate_up_proj', 'down_proj'):
            source = getattr(block.experts, name)
            pinned = torch.empty_like(source, pin_memory=True)
            pinned.copy_(source)
            if not pinned.is_pinned() or not pinned.is_contiguous():
                raise ValueError('Expected contiguous pinned Qwen master storage')
            setattr(block.experts, name, torch.nn.Parameter(pinned, requires_grad=False))
            total += pinned.nbytes
    return total
