"""Use the existing pinned Qwen weights for decode and queue true misses early."""

from paper80_v2.resident import _derive

from . import qwen36_prefill_cache as prefill
from .finemoe_residual_copies import replace_once


MODE_CPP = """void ExpertCache::set_decode_mode(int mode) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (mode < 0 || mode > 2 || !prompt_order_.empty() || dispatch_pending_)
        throw std::invalid_argument("invalid Qwen decode mode or active dispatch");
    decode_mode_.store(mode, std::memory_order_relaxed);
}

"""

MODE_BINDING = """PyObject* set_decode_mode(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int mode;
        if (!PyArg_ParseTuple(args, "Oi", &capsule, &mode)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.set_decode_mode(mode); }
        Py_RETURN_NONE;
    });
}

"""

BATCH_DEMAND = """    const bool batch_load = decode_mode_.load(std::memory_order_relaxed) == 2 && in_decode();
    if (batch_load) {
        DemandGuard demand(demand_);
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& request : ranked_experts) lookahead_locked(request.second);
    }

"""


def instrument(name, source):
    source = prefill.instrument(name, source, direct=True)
    if name == 'cache.h':
        marker = '    std::vector<int> prompt_order_;\n'
        source = replace_once(source, marker, marker +
            '    std::atomic<int> decode_mode_{0};\n'
            '    bool in_decode() const { return progress_.load(std::memory_order_acquire) >= 64; }\n')
        signature = '    void end_prompt();\n'
        return replace_once(source, signature, signature + '    void set_decode_mode(int mode);\n')
    if name == 'cache.cpp':
        begin = 'void ExpertCache::fill_prompt() {'
        source = replace_once(source, begin, MODE_CPP + begin)
        direct = '    if (!prompt_order_.empty()) {\n        // Qwen checkpoint'
        source = replace_once(source, direct,
            '    if (!prompt_order_.empty() || (decode_mode_.load(std::memory_order_relaxed) && in_decode())) {\n'
            '        // Qwen checkpoint')
        first_copy = '    cuda_.check(cuda_.copy(workspace_.input, hidden, workspace_.bytes, 3, stream));\n'
        source = replace_once(source, first_copy, BATCH_DEMAND + first_copy)
        prefetch = 'if (i + 1 < ranked_experts.size()) lookahead_locked(ranked_experts[i + 1].second);'
        return replace_once(source, prefetch,
                            'if (!batch_load && i + 1 < ranked_experts.size()) '
                            'lookahead_locked(ranked_experts[i + 1].second);')
    if name == 'bindings.cpp':
        begin = 'PyObject* end_prompt(PyObject*, PyObject* capsule) {'
        source = replace_once(source, begin, MODE_BINDING + begin)
        marker = '    {"end_prompt", end_prompt, METH_O, nullptr},\n'
        return replace_once(source, marker,
            marker + '    {"set_decode_mode", set_decode_mode, METH_VARARGS, nullptr},\n')
    return source


compile_cache = _derive(prefill.base.original_build, (), instrument=instrument)


def build(author, output, *, direct):
    if not direct:
        raise ValueError('Qwen decode direct copies require the frozen pinned weight setup')
    return compile_cache(author, output)
