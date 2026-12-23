"""Timestamp the original FineMoE dispatch, copies and explicit weight waits."""

from paper80_v2.resident import _derive

from .finemoe_probability_428_80 import instrument as original
from .finemoe_residual_copies import build as native_build, install, replace_once


TRACE = """struct DecodeTrace {
    struct Mark { int step, layer, kind, event; std::uint64_t cpu; };
    struct Copy { int step, layer, expert, speculative, begin, end; };
    struct Wait { int step, layer, expert, copy, begin, end; };

    std::vector<void*> events;
    std::vector<Mark> marks;
    std::vector<Copy> copies;
    std::vector<Wait> waits;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> active{false};
    std::atomic<int> step{-1};
    void* stream = nullptr;

    int record(CudaRuntime& cuda, void* on) {
        const auto i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= events.size()) throw std::runtime_error("decode trace event capacity exceeded");
        cuda.check(cuda.record(events[i], on));
        return static_cast<int>(i);
    }

    void mark(CudaRuntime& cuda, int t, int layer, int kind) {
        timespec stamp{};
        if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0)
            throw std::runtime_error("cannot read model submission clock");
        const auto cpu = std::uint64_t(stamp.tv_sec) * 1000000000 + stamp.tv_nsec;
        marks.push_back({t, layer, kind, record(cuda, stream), cpu});
    }

    void destroy(CudaRuntime& cuda) noexcept {
        for (auto event : events) cuda.destroy_event(event);
        events.clear();
    }
};

using DecodeTraceData = std::array<std::vector<double>, 3>;

"""

METHODS = """void ExpertCache::prepare_trace(void* stream, int steps) {
    if (steps < 1 || steps > 64 || !trace_.events.empty())
        throw std::invalid_argument("invalid single decode trace reservation");
    DeviceGuard guard(cuda_, device_);
    trace_.stream = stream;
    // Token markers, dense markers, seven Python and three native marks per MoE layer,
    // at most 12 copies and six stream waits per layer per decoded Token.
    const std::size_t count = steps * (2 + 4 + 26 * (10 + 24 + 12));
    trace_.events.reserve(count);
    trace_.marks.reserve(steps * (2 + 4 + 26 * 10));
    trace_.copies.reserve(steps * 26 * 12);
    trace_.waits.reserve(steps * 26 * 6);
    for (std::size_t i = 0; i < count; ++i) {
        void* event = nullptr;
        cuda_.check(cuda_.create_event(&event, 0));
        trace_.events.push_back(event);
    }
}

void ExpertCache::begin_trace() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (trace_.active || trace_.events.empty()) throw std::runtime_error("decode trace already open or unprepared");
    for (auto& slot : slots_) slot.trace_copy = -1;
    trace_.marks.clear();
    trace_.copies.clear();
    trace_.waits.clear();
    trace_.next = 0;
    trace_.step = -1;
    trace_.active = true;
}

void ExpertCache::mark_trace(int step, int layer, int kind) {
    if (!trace_.active) throw std::runtime_error("decode trace not open");
    if (layer == -1 && kind == 0) trace_.step = step;
    trace_.mark(cuda_, step, layer, kind);
}

DecodeTraceData ExpertCache::read_trace() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!trace_.active || trace_.marks.empty()) throw std::runtime_error("no decode trace");
    trace_.active = false;
    const auto& start = trace_.marks.front();
    auto us = [&](int event) {
        float ms = 0.f;
        cuda_.check(cuda_.elapsed(&ms, trace_.events[start.event], trace_.events[event]));
        return double(ms) * 1000.;
    };
    DecodeTraceData data;
    data[0].reserve(trace_.marks.size() * 5);
    data[1].reserve(trace_.copies.size() * 6);
    data[2].reserve(trace_.waits.size() * 6);
    for (const auto& m : trace_.marks)
        data[0].insert(data[0].end(), {double(m.step), double(m.layer), double(m.kind), us(m.event),
                                      double(m.cpu - start.cpu) / 1000.});
    for (const auto& c : trace_.copies)
        data[1].insert(data[1].end(), {double(c.step), double(c.layer), double(c.expert),
                                      double(c.speculative), us(c.begin), us(c.end)});
    for (const auto& w : trace_.waits)
        data[2].insert(data[2].end(), {double(w.step), double(w.layer), double(w.expert),
                                      double(w.copy), us(w.begin), us(w.end)});
    return data;
}

"""

BINDINGS = """PyObject* prepare_trace(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        unsigned long long stream;
        int steps;
        if (!PyArg_ParseTuple(args, "OKi", &capsule, &stream, &steps)) return nullptr;
        auto& cache = *handle(capsule).cache;
        { ReleaseGIL release; cache.prepare_trace(pointer(stream), steps); }
        Py_RETURN_NONE;
    });
}

PyObject* begin_trace(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        handle(capsule).cache->begin_trace();
        Py_RETURN_NONE;
    });
}

PyObject* mark_trace(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int step, layer, kind;
        if (!PyArg_ParseTuple(args, "Oiii", &capsule, &step, &layer, &kind)) return nullptr;
        handle(capsule).cache->mark_trace(step, layer, kind);
        Py_RETURN_NONE;
    });
}

PyObject* read_trace(PyObject*, PyObject* capsule) {
    return api([&]() -> PyObject* {
        auto& cache = *handle(capsule).cache;
        finemoe::DecodeTraceData data;
        { ReleaseGIL release; data = cache.read_trace(); }
        return Py_BuildValue("(y#y#y#)",
            reinterpret_cast<const char*>(data[0].data()), Py_ssize_t(data[0].size() * sizeof(double)),
            reinterpret_cast<const char*>(data[1].data()), Py_ssize_t(data[1].size() * sizeof(double)),
            reinterpret_cast<const char*>(data[2].data()), Py_ssize_t(data[2].size() * sizeof(double)));
    });
}

"""


def instrument(name, source):
    source = original(name, source)
    if name == "cuda_runtime.h":
        body = (
            ("    int (*query)(void*);", "    int (*query)(void*);\n    int (*elapsed)(float*, void*, void*);"),
            ('            query = bind<decltype(query)>("cudaEventQuery");',
             '            query = bind<decltype(query)>("cudaEventQuery");\n'
             '            elapsed = bind<decltype(elapsed)>("cudaEventElapsedTime");'),
        )
    elif name == "cache.h":
        body = (
            ("#include <atomic>", "#include <array>\n#include <atomic>\n#include <ctime>"),
            ("    std::uint64_t touched = 0;", "    std::uint64_t touched = 0;\n    int trace_copy = -1;"),
            ("class ExpertCache {", TRACE + "class ExpertCache {"),
            ("    Workspace workspace_;", "    Workspace workspace_;\n    DecodeTrace trace_;"),
            ("    void clear();", "    void prepare_trace(void* stream, int steps);\n    void begin_trace();\n"
             "    void mark_trace(int step, int layer, int kind);\n    DecodeTraceData read_trace();\n    void clear();"),
        )
    elif name == "cache.cpp":
        body = (
            ("        cuda_.synchronize();\n        destroy_events();",
             "        cuda_.synchronize();\n        trace_.destroy(cuda_);\n        destroy_events();"),
            ("    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));",
             "    const bool observed = trace_.active.load(std::memory_order_relaxed);\n"
             "    const int copy_start = observed ? trace_.record(cuda_, transfer_stream_) : -1;\n"
             "    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));\n"
             "    slot.trace_copy = -1;\n"
             "    if (observed) {\n"
             "        slot.trace_copy = static_cast<int>(trace_.copies.size());\n"
             "        trace_.copies.push_back({trace_.step.load(), layer + 1, index % 64, speculative,\n"
             "                                  copy_start, trace_.record(cuda_, transfer_stream_)});\n    }"),
            ("        cuda_.check(cuda_.wait(stream, slot.ready, 0));",
             "        const bool observed = trace_.active.load(std::memory_order_relaxed) && stream == trace_.stream;\n"
             "        const int before = observed ? trace_.record(cuda_, stream) : -1;\n"
             "        cuda_.check(cuda_.wait(stream, slot.ready, 0));\n"
             "        if (observed) trace_.waits.push_back({trace_.step.load(), experts_[slot.expert].layer + 1,\n"
             "            slot.expert % 64, slot.trace_copy, before, trace_.record(cuda_, stream)});"),
            ('    if (!workspace_.input) throw std::runtime_error("expert graphs have not been warmed up");',
             '    if (!workspace_.input) throw std::runtime_error("expert graphs have not been warmed up");\n'
             "    const bool observed = trace_.active.load(std::memory_order_relaxed) && !ranked_experts.empty();\n"
             "    const int physical = observed ? experts_[ranked_experts.front().second].layer + 1 : -1;\n"
             "    if (observed) trace_.mark(cuda_, trace_.step.load(), physical, 7);"),
            ("            if (i == 0) cuda_.check(cuda_.launch(shared_graph, stream));",
             "            if (i == 0) {\n"
             "                if (observed) trace_.mark(cuda_, trace_.step.load(), physical, 8);\n"
             "                cuda_.check(cuda_.launch(shared_graph, stream));\n            }"),
            ("    }\n}\n\nstd::pair<std::uint64_t, std::uint64_t> ExpertCache::stats()",
             "    }\n    if (observed) trace_.mark(cuda_, trace_.step.load(), physical, 9);\n}\n\n"
             "std::pair<std::uint64_t, std::uint64_t> ExpertCache::stats()"),
            ("void ExpertCache::clear() {", METHODS + "void ExpertCache::clear() {"),
        )
    elif name == "bindings.cpp":
        body = (
            ("PyObject* stats(", BINDINGS + "PyObject* stats("),
            ('    {"clear", clear, METH_O, nullptr},',
             '    {"prepare_trace", prepare_trace, METH_VARARGS, nullptr},\n'
             '    {"begin_trace", begin_trace, METH_O, nullptr},\n'
             '    {"mark_trace", mark_trace, METH_VARARGS, nullptr},\n'
             '    {"read_trace", read_trace, METH_O, nullptr},\n'
             '    {"clear", clear, METH_O, nullptr},'),
        )
    else:
        return source
    for before, after in body:
        source = replace_once(source, before, after)
    return source


build = _derive(native_build, (), instrument=instrument)
