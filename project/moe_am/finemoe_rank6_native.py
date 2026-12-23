"""Apply the rank-six copy admission rule inside FineMoE's native cache."""

from paper80_v2.resident import _derive

from . import finemoe_residual_copies as counters
from .finemoe_residual_copies import install, replace_once


ADMISSION = '''struct PrefetchAdmission {
    std::uint64_t ready_ns;
    double window_ns, probability, copy_ns, threshold_ns;
    int fallback;
};

enum class PrefetchResult { busy, present, started, rejected };

'''

CHECK = '''bool admit(const PrefetchAdmission& rule) {
    if (rule.fallback >= 0) return rule.fallback != 0;
    timespec timestamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0)
        throw std::runtime_error("cannot read the monotonic prefetch clock");
    const std::uint64_t now = std::uint64_t(timestamp.tv_sec) * 1000000000 + timestamp.tv_nsec;
    const double remaining = std::max(0., rule.window_ns - double(now - rule.ready_ns));
    return rule.probability * std::min(remaining, rule.copy_ns) >= rule.threshold_ns;
}

'''

RANK6_BINDING = '''PyObject* prefetch_rank6(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value;
        unsigned long long ready;
        finemoe::PrefetchAdmission rule{};
        if (!PyArg_ParseTuple(args, "OOKddddi", &capsule, &value, &ready, &rule.window_ns,
                             &rule.probability, &rule.copy_ns, &rule.threshold_ns,
                             &rule.fallback)) return nullptr;
        rule.ready_ns = ready;
        auto& cache = *handle(capsule).cache;
        int expert = index(value, cache.size());
        finemoe::PrefetchResult result;
        { ReleaseGIL release; result = cache.prefetch_result(expert, &rule); }
        return PyLong_FromLong(static_cast<long>(result));
    });
}

'''


def instrument(name, source):
    source = counters.instrument(name, source)
    if name == 'cache.h':
        source = replace_once(source, 'class ExpertCache {', ADMISSION + 'class ExpertCache {')
        return replace_once(source, '    bool prefetch(int expert);', '    bool prefetch(int expert);\n'
                            '    PrefetchResult prefetch_result(int expert, const PrefetchAdmission* rule);')
    if name == 'cache.cpp':
        source = replace_once(source, '#include <limits>', '#include <limits>\n#include <ctime>')
        source = replace_once(source, 'class DemandGuard {', CHECK + 'class DemandGuard {')
        start, end = source.index('bool ExpertCache::prefetch('), source.index('void ExpertCache::expire_locked(')
        method = source[start:end]
        method = replace_once(method, 'bool ExpertCache::prefetch(int expert) {', '''bool ExpertCache::prefetch(int expert) {
    return prefetch_result(expert, nullptr) != PrefetchResult::busy;
}

PrefetchResult ExpertCache::prefetch_result(int expert, const PrefetchAdmission* rule) {''')
        method = method.replace('return false;', 'return PrefetchResult::busy;')
        method = replace_once(method, 'if (experts_[expert].slot >= 0) return true;',
                              'if (experts_[expert].slot >= 0) return PrefetchResult::present;')
        method = replace_once(method, '    int slot = load(expert, true);',
                              '    if (rule && !admit(*rule)) return PrefetchResult::rejected;\n'
                              '    int slot = load(expert, true);')
        method = replace_once(method, '    return true;', '    return PrefetchResult::started;')
        return source[:start] + method + source[end:]
    if name == 'bindings.cpp':
        source = replace_once(source, 'PyObject* expire(', RANK6_BINDING + 'PyObject* expire(')
        return replace_once(source, '    {"prefetch", prefetch, METH_VARARGS, nullptr},',
                            '    {"prefetch", prefetch, METH_VARARGS, nullptr},\n'
                            '    {"prefetch_rank6", prefetch_rank6, METH_VARARGS, nullptr},')
    return source


build = _derive(counters.build, (), instrument=instrument)
