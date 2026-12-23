"""Add Q7-only missing-at-ingestion and in-lock admission receipts to the sealed B cache."""
from .finemoe_residual_copies import replace_once

MISSING = """
int ExpertCache::q7_missing(const std::array<int,6>& candidates, int iteration) {
    // The slot mapping covers both completed and in-flight copies. No event synchronization.
    std::lock_guard<std::mutex> lock(mutex_);
    const int layer = experts_[candidates[0]].layer;
    if (!(timing_nodes_ & gate_cutoff) || iteration < 0)
        throw std::invalid_argument("Q7 needs an active Gate cutoff");
    if (deadline_passed(position(iteration, layer))) return -1;
    int missing = 0;
    for (int rank = 0; rank < 6; ++rank) {
        const auto& item = experts_[candidates[rank]];
        if (item.layer != layer) throw std::invalid_argument("mixed-layer offer");
        if (item.slot < 0) missing |= 1 << rank;
    }
    return missing;
}

"""
BIND = """
PyObject* q7_missing(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *values;
        int iteration;
        if (!PyArg_ParseTuple(args, "OOi", &capsule, &values, &iteration)) return nullptr;
        auto& cache = *handle(capsule).cache;
        Sequence seq(values);
        if (seq.size() != 6) throw std::invalid_argument("expected all six original ranks");
        std::array<int,6> candidates{};
        for (int i = 0; i < 6; ++i) candidates[i] = index(seq[i], cache.size());
        int mask;
        { ReleaseGIL release; mask = cache.q7_missing(candidates, iteration); }
        return PyLong_FromLong(mask);
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        source = replace_once(source, '    int fallback;', '    int fallback;\n    mutable double remaining_ns = -1.;')
        return replace_once(source, '    bool contains(int expert);',
                             '    int q7_missing(const std::array<int,6>&, int);\n    bool contains(int expert);')
    if name == 'cache.cpp':
        # fallback=2 is the disabled arm: record the opportunity window, skip the score test.
        source = replace_once(source, 'if (rule.fallback >= 0)', 'if (rule.fallback >= 0 && rule.fallback != 2)')
        source = replace_once(source, '    return rule.probability *',
                             '    rule.remaining_ns = remaining;\n'
                             '    if (rule.fallback == 2) return true;\n'
                             '    return rule.probability *')
        return replace_once(source, 'bool ExpertCache::contains(int expert) {',
                            MISSING+'bool ExpertCache::contains(int expert) {')
    if name == 'bindings.cpp':
        a = source.index('PyObject* prefetch_probability(')
        b = source.index('PyObject* set_timing_nodes(',a)
        block = source[a:b].replace('prefetch_probability(', 'q7_submit(')
        block = replace_once(block, 'return PyLong_FromLong(static_cast<long>(result));',
                'return Py_BuildValue("(id)", static_cast<int>(result), rule.remaining_ns);')
        source = source[:b]+BIND+block+source[b:]
        mark = '    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},'
        return replace_once(source, mark, mark+'\n    {"q7_missing", q7_missing, METH_VARARGS, nullptr},'
                            '\n    {"q7_submit", q7_submit, METH_VARARGS, nullptr},')
    return source
