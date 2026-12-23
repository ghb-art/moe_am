"""Use the existing Gate deadline and transfer-tail check for prompt forecasts."""

from pathlib import Path

from paper80_v2.resident import _derive

from . import finemoe_prefill_overlap_80 as baseline
from .common import read_json
from .finemoe_prefill_overlap_native import compile_cache
from .finemoe_residual_copies import replace_once


ENTRY = """PyObject* prefetch_prompt(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *value;
        int iteration;
        if (!PyArg_ParseTuple(args, "OOi", &capsule, &value, &iteration)) return nullptr;
        auto& cache = *handle(capsule).cache;
        const int expert = index(value, cache.size());
        finemoe::PrefetchResult result;
        { ReleaseGIL release; result = cache.prefetch_result(expert, nullptr, nullptr, 0, iteration, true); }
        return PyLong_FromLong(static_cast<long>(result));
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        return replace_once(source, 'int iteration = -1);', 'int iteration = -1, bool prompt = false);')
    if name == 'cache.cpp':
        edits = (
            ('if (timing_nodes_ & copy_tail) transfer_tail_ = slot.ready;', 'transfer_tail_ = slot.ready;'),
            ('int iteration) {\n    if (demand_.load())', 'int iteration, bool prompt) {\n    if (demand_.load())'),
            ('    if (timing_nodes_ & copy_tail) {', '    if (prompt || (timing_nodes_ & copy_tail)) {'),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('PyObject* prefetch_probability(', ENTRY + 'PyObject* prefetch_probability('),
            ('    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},',
             '    {"prefetch_prompt", prefetch_prompt, METH_VARARGS, nullptr},\n'
             '    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},'),
        )
    else:
        return source
    for old, new in edits:
        source = replace_once(source, old, new)
    return source


compile_prompt_cache = baseline.rebind(compile_cache, instrument=instrument)


def source_folder():
    proof = read_json(baseline.ROOT / 'combined' / 'measurement.json')
    source = Path(proof['attempt']) / 'native'
    baseline.previous.checked_outputs(source, read_json(source / 'build.json')['files'])
    return source


def build(_upstream, output):
    return compile_prompt_cache(source_folder(), output)
