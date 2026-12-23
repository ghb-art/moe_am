"""Build review-only cache variants from the frozen DeepSeek cache source."""

from functools import partial
from pathlib import Path
import subprocess
import sys

from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .finemoe_residual_copies import replace_once


SNAPSHOT = """std::vector<int> ExpertCache::resident_lru() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slots_.size() != 428) throw std::runtime_error("unexpected shadow cache geometry");
    std::vector<int> ids;
    ids.reserve(slots_.size());
    int first = 0;
    for (int layer = 0; layer < 26; ++layer) {
        const int capacity = layer < 12 ? 17 : 16;
        std::vector<std::pair<std::uint64_t, int>> ordered;
        for (int i = first; i < first + capacity; ++i) {
            const auto& slot = slots_[i];
            if (slot.expert >= 0) {
                if (experts_[slot.expert].layer != layer)
                    throw std::runtime_error("expert escaped its layer slots");
                ordered.emplace_back(slot.touched, slot.expert % 64);
            }
        }
        std::sort(ordered.begin(), ordered.end());
        for (const auto& entry : ordered) ids.push_back(entry.second);
        ids.resize(first + capacity, -1);
        first += capacity;
    }
    return ids;
}

"""

BIND_SNAPSHOT = """PyObject* resident_lru(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        std::vector<int> ids;
        { ReleaseGIL release; ids = cache.resident_lru(); }
        auto* tuple = PyTuple_New(ids.size());
        if (!tuple) return nullptr;
        for (std::size_t index = 0; index < ids.size(); ++index) {
            auto* id = PyLong_FromLong(ids[index]);
            if (!id) { Py_DECREF(tuple); return nullptr; }
            PyTuple_SET_ITEM(tuple, index, id);
        }
        return tuple;
    });
}

"""


def instrument(name, source, *, trace=False):
    if trace:
        from .finemoe_428_trace_native import instrument as trace_edits

        source = rebind(trace_edits, original=lambda _name, body: body)(name, source)
    if name == 'cache.h':
        edits = (
            ('copy_tail = 2, gate_cutoff = 4', 'copy_tail = 2, gate_cutoff = 4, submit_batch = 8'),
            ('    void clear();', '    std::vector<int> resident_lru();\n    void clear();'),
        )
    elif name == 'cache.cpp':
        edits = (
            ('if (nodes > 7)', 'if (nodes > 15)'),
            ('void ExpertCache::clear() {', SNAPSHOT + 'void ExpertCache::clear() {'),
            ('            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);',
             '            if (i == 0 && (timing_nodes_ & submit_batch)) {\n'
             '                for (const auto& entry : ranked_experts)\n'
             '                    lookahead_locked(entry.second, protected_ids);\n'
             '                pending_demand_ids_ = 0;\n'
             '            }\n'
             '            index = acquire_locked(ranked_experts[i].second, stream, false, protected_ids);'),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('PyObject* copies(', BIND_SNAPSHOT + 'PyObject* copies('),
            ('    {"copies", copies, METH_O, nullptr},',
             '    {"copies", copies, METH_O, nullptr},\n'
             '    {"resident_lru", resident_lru, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


def compile_variant(reference, destination, name):
    from .cache_followup_queue import checked_outputs
    from .deepseek_token_cache_native import build as compile_cache

    source = Path(read_json(reference)['cache_extension']).parent
    checked_outputs(source, read_json(source / 'build.json')['files'])
    binary = rebind(compile_cache, instrument=partial(instrument, trace=name == 'trace'))(source, destination)
    manifest = binary.parent / 'build.json'
    return dict(path=str(binary), sha256=sha_file(binary),
                manifest=str(manifest), manifest_sha256=sha_file(manifest))


def freeze_build(reference, native, receipt):
    native.mkdir(parents=True)
    receipts = {}
    for name in ('formal', 'trace'):
        contract = native / (name + '.json')
        subprocess.run([sys.executable, '-B', '-m', 'moe_am.retrace_review_native', str(reference),
                        str(native / name), name, str(contract)], check=True, timeout=120)
        receipts[name] = read_json(contract)
    atomic_json(receipt, dict(passed=True, builds=receipts))


if __name__ == '__main__':
    _, reference, directory, mode, receipt = sys.argv
    if mode not in ('formal', 'trace'):
        raise ValueError('Unknown cache binary variant')
    atomic_json(Path(receipt), compile_variant(Path(reference), Path(directory), mode))

