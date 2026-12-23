"""FineMoE's native dispatcher with a bounded host pack buffer for Qwen BF16."""

from pathlib import Path

from paper80_v2.resident import _derive

from .finemoe_prefill_overlap_native import instrument as overlap_prefill
from .finemoe_residual_copies import build as original_build, install, instrument as count_copies, replace_once


AUTHOR = Path('/opt/moe/project/data/five_paper_author_13g_80_v1/execution/finemoe-release')
EXPERT_BYTES = 6_291_456
SLOTS = 2400
STAGES = 16

LOCAL_SELECTION = '''    int victim = -1;
    const bool free = !local_ && free_slot_ < slots_.size();
    if (free) victim = static_cast<int>(free_slot_);
    else {
        const std::size_t width = local_ ? slots_.size() / 40 : slots_.size();
        const std::size_t first = local_ ? width * expert.layer : 0;
        const auto& scores = speculative ? prefetch_scores_ : demand_scores_;
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t i = first; i < first + width; ++i) {
            const auto& candidate = slots_[i];
            if (candidate.expert < 0) { victim = static_cast<int>(i); break; }
            const auto& resident = experts_[candidate.expert];
            if (candidate.leased || resident.current_demand || (speculative && resident.protected_copy)) continue;
            const double score = local_ ? (speculative ? resident.probability : 0.) : scores[i];
            const bool older = victim >= 0 && (local_ ? candidate.touched < slots_[victim].touched
                                                        : candidate.expert < slots_[victim].expert);
            if (score < best || (score == best && older)) {
                best = score;
                victim = static_cast<int>(i);
            }
        }
    }
'''

PACK_COPY = '''    auto& slot = slots_[victim];
    if (late(step, expert.layer)) return -1;
    auto& stage = stages_[next_stage_];
    if (stage.used && !cuda_.complete(stage.ready)) {
        if (speculative) return -1;
        cuda_.check(cuda_.sync_event(stage.ready));
    }
    const std::size_t gate_bytes = bytes_ * 2 / 3;
    std::memcpy(stage.storage, expert.source, gate_bytes);
    std::memcpy(static_cast<char*>(stage.storage) + gate_bytes, expert.down, bytes_ - gate_bytes);
    if (late(step, expert.layer)) return -1;
    if (slot.use_recorded) cuda_.check(cuda_.wait(transfer_stream_, slot.used, 0));
    cuda_.check(cuda_.copy(slot.destination, stage.storage, bytes_, 1, transfer_stream_));
    cuda_.check(cuda_.record(stage.ready, transfer_stream_));
    stage.used = true;
    next_stage_ = (next_stage_ + 1) % stages_.size();'''

DEMAND_BATCH = '''    struct Batch {
        ExpertCache& cache;
        const std::vector<std::pair<int, int>>& ranked;
        Batch(ExpertCache& c, const std::vector<std::pair<int, int>>& ranks) : cache(c), ranked(ranks) {
            if (!cache.local_) return;
            std::lock_guard<std::mutex> lock(cache.mutex_);
            for (const auto& pair : ranked) cache.experts_[pair.second].current_demand = true;
            cache.dispatch_pending_ = true;
        }
        ~Batch() {
            if (!cache.local_) return;
            std::lock_guard<std::mutex> lock(cache.mutex_);
            for (const auto& pair : ranked) cache.experts_[pair.second].current_demand = false;
            cache.dispatch_pending_ = false;
        }
    } batch(*this, ranked_experts);
'''

POSITION = '''static std::int64_t position(int step, int layer) {
    return std::int64_t(step + 1) * 64 + layer + 1;
}

void ExpertCache::mark_gate(int step, int layer) {
    if (step < -1 || layer < -1 || layer >= 40) throw std::invalid_argument("invalid Qwen Gate position");
    progress_.store(position(step, layer), std::memory_order_release);
}

bool ExpertCache::late(int step, int layer) const {
    if (step < 0) return false;
    const auto progress = progress_.load(std::memory_order_acquire);
    const auto target = position(step, layer);
    return (progress / 64 != target / 64) || progress >= target;
}

'''

MARK_GATE = '''PyObject* mark_gate(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject* capsule;
        int step, layer;
        if (!PyArg_ParseTuple(args, "Oii", &capsule, &step, &layer)) return nullptr;
        handle(capsule).cache->mark_gate(step, layer);
        Py_RETURN_NONE;
    });
}

'''


def adapt(name, source):
    signature = 'const std::vector<void*>& destinations)'
    parameters = 'const std::vector<void*>& destinations, const std::vector<void*>& stages, bool local)'
    if name == 'cache.h':
        edits = (
            ('    const void* source;', '    const void* source;\n    const void* down;'),
            ('    bool protection_tracked = false;', '    bool protection_tracked = false;\n    bool current_demand = false;'),
            ('    int expert = -1;', '    int expert = -1;\n    std::uint64_t touched = 0;'),
            ('    Workspace workspace_;', '    Workspace workspace_;\n'
             '    struct Stage { void* storage; void* ready = nullptr; bool used = false; };\n'
             '    std::vector<Stage> stages_;\n    std::size_t next_stage_ = 0;\n'
             '    bool local_, dispatch_pending_ = false;\n    std::uint64_t clock_ = 0;\n'
             '    std::atomic<std::int64_t> progress_{0};\n    bool late(int step, int layer) const;'),
            ('    int load(int expert, bool speculative);', '    int load(int expert, bool speculative, int step = -1);'),
            ('    bool prefetch(int expert);', '    bool prefetch(int expert, int step = -1);\n'
             '    void mark_gate(int step, int layer);'),
            (signature, parameters),
        )
    elif name == 'cuda_runtime.h':
        edits = (
            ('    int (*query)(void*);', '    int (*query)(void*);\n    int (*sync_event)(void*);'),
            ('            query = bind<decltype(query)>("cudaEventQuery");',
             '            query = bind<decltype(query)>("cudaEventQuery");\n'
             '            sync_event = bind<decltype(sync_event)>("cudaEventSynchronize");'),
        )
    elif name == 'cache.cpp':
        start = source.index('    const bool free = free_slot_')
        end = source.index('    if (victim < 0) return -1;', start)
        source = source[:start] + LOCAL_SELECTION + source[end:]
        edits = (
            ('#include <limits>', '#include <limits>\n#include <cstring>'),
            (signature, parameters),
            ('experts_(std::move(experts)) {', 'experts_(std::move(experts)), local_(local) {'),
            ('    if (experts_.empty() || destinations.empty() || !bytes_)',
             '    if (experts_.size() != 40 * 256 || destinations.empty() || stages.empty() ||\n'
             '            bytes_ != 6291456 || (local_ && destinations.size() % 40))'),
            ('    try {\n        for (void* destination : destinations)',
             '    try {\n        for (void* source : stages) {\n'
             '            stages_.push_back(Stage{source});\n'
             '            cuda_.check(cuda_.create_event(&stages_.back().ready, 2));\n'
             '        }\n        for (void* destination : destinations)'),
            ('void ExpertCache::destroy_events() noexcept {', 'void ExpertCache::destroy_events() noexcept {\n'
             '    for (const auto& stage : stages_) if (stage.ready) cuda_.destroy_event(stage.ready);'),
            ('int ExpertCache::load(int index, bool speculative) {',
             POSITION + 'int ExpertCache::load(int index, bool speculative, int step) {'),
            ('    auto& slot = slots_[victim];\n'
             '    if (slot.use_recorded) cuda_.check(cuda_.wait(transfer_stream_, slot.used, 0));\n'
             '    cuda_.check(cuda_.copy(slot.destination, expert.source, bytes_, 1, transfer_stream_));', PACK_COPY),
            ('    if (free) ++free_slot_;', '    if (free) ++free_slot_;\n    slot.touched = ++clock_;'),
            ('    ++experts_[expert].frequency;', '    ++experts_[expert].frequency;\n    slot.touched = ++clock_;'),
            ('bool ExpertCache::prefetch(int expert) {', 'bool ExpertCache::prefetch(int expert, int step) {'),
            ('    if (experts_[expert].slot >= 0) return true;',
             '    if (experts_[expert].slot >= 0 || late(step, experts_[expert].layer)) return true;\n'
             '    if (dispatch_pending_) return false;'),
            ('    int slot = load(expert, true);\n    if (slot < 0) return false;',
             '    int slot = load(expert, true, step);\n    if (slot < 0) return late(step, experts_[expert].layer);'),
            ('    if (!workspace_.input) throw std::runtime_error("expert graphs have not been warmed up");',
             '    if (!workspace_.input) throw std::runtime_error("expert graphs have not been warmed up");\n' + DEMAND_BATCH),
            ('    free_slot_ = 0;', '    free_slot_ = 0;\n    clock_ = 0;'),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('        PyObject *sources, *destinations, *owners;',
             '        PyObject *sources, *destinations, *owners, *pinned;\n        int local;'),
            ('"siKKOOO"', '"siKKOOOOp"'),
            ('&sources, &destinations, &owners))', '&sources, &destinations, &owners, &pinned, &local))'),
            ('        std::vector<void*> slots;', '        std::vector<void*> slots, stages;\n'
             '        Sequence stage_list(pinned);\n'
             '        for (Py_ssize_t i = 0; i < stage_list.size(); ++i)\n'
             '            stages.push_back(pointer(integer(stage_list[i])));'),
            ('            if (entry.size() != 2) throw std::invalid_argument("expected layer and host address");\n'
             '            experts.push_back(finemoe::Expert{index(entry[0], INT_MAX), pointer(integer(entry[1]))});',
             '            if (entry.size() != 3) throw std::invalid_argument("expected layer, gate-up and down addresses");\n'
             '            experts.push_back(finemoe::Expert{index(entry[0], 40), pointer(integer(entry[1])),\n'
             '                                             pointer(integer(entry[2]))});'),
            ('std::move(experts), slots);', 'std::move(experts), slots, stages, local != 0);'),
            ('PyObject* prefetch(PyObject*, PyObject* args) {\n    return api([&]() -> PyObject* {\n'
             '        PyObject *capsule, *value;\n'
             '        if (!PyArg_ParseTuple(args, "OO", &capsule, &value)) return nullptr;',
             MARK_GATE + 'PyObject* prefetch(PyObject*, PyObject* args) {\n    return api([&]() -> PyObject* {\n'
             '        PyObject *capsule, *value;\n        int step = -1;\n'
             '        if (!PyArg_ParseTuple(args, "OO|i", &capsule, &value, &step)) return nullptr;'),
            ('result = cache.prefetch(expert);', 'result = cache.prefetch(expert, step);'),
            ('    {"prefetch", prefetch, METH_VARARGS, nullptr},',
             '    {"prefetch", prefetch, METH_VARARGS, nullptr},\n'
             '    {"mark_gate", mark_gate, METH_VARARGS, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


def instrument(name, source):
    return overlap_prefill(name, adapt(name, count_copies(name, source)))


build = _derive(original_build, (), instrument=instrument)


def construct(modules, native, *, local, slots=SLOTS):
    import torch
    from finemoe.runtime.expert_cache import ExpertCache, ExpertSlot

    class BoundedExpertCache(ExpertCache):
        def __init__(self):
            self.device = torch.device('cuda:0')
            self.capacity = slots
            self.expert_bytes, self.weight_bytes = EXPERT_BYTES, slots * EXPERT_BYTES
            self.transfer_stream = torch.cuda.Stream(device=self.device)
            self.storage = torch.empty((slots, EXPERT_BYTES // 2), dtype=torch.bfloat16, device=self.device)
            self.staging = torch.empty((STAGES, EXPERT_BYTES // 2), dtype=torch.bfloat16, pin_memory=True)
            weights = tuple((parts[2].experts.gate_up_proj.detach(), parts[2].experts.down_proj.detach())
                            for parts in modules.values())
            shapes = [v.shape[1:] for v in weights[0]]
            self.slots = [ExpertSlot(shapes, row) for row in self.storage]
            self._indices = {(layer, expert): layer * 256 + expert for layer in range(40) for expert in range(256)}
            self._layers = {layer: list(range(layer * 256, (layer + 1) * 256)) for layer in range(40)}
            self.workspace = self._capture_stream = None
            self._graphs_ready = False
            if any(v.device.type != 'cpu' or v.dtype != torch.bfloat16 or not v.is_contiguous()
                   for pair in weights for v in pair):
                raise ValueError('Qwen requires contiguous, mmap-backed BF16 expert masters')
            self._native = native.create(f'libcudart.so.{torch.version.cuda.split(".")[0]}', 0,
                self.transfer_stream.cuda_stream, EXPERT_BYTES,
                [(layer, a[e].data_ptr(), b[e].data_ptr()) for layer, (a, b) in enumerate(weights) for e in range(256)],
                [slot.storage.data_ptr() for slot in self.slots],
                (weights, self.storage, self.staging, self.transfer_stream),
                [row.data_ptr() for row in self.staging], local)

        def copies(self):
            return native.copies(self._native)

        def mark_gate(self, step, layer):
            native.mark_gate(self._native, step, layer)

        def prefetch_at(self, key, step):
            return native.prefetch(self._native, self._indices[key], step)

        def compute_routed(self, ranked_keys, hidden, routing_weights, shared_graph, shared_output):
            # The pinned author dispatcher expects a contiguous FP32 coefficient vector.
            return super().compute_routed(ranked_keys, hidden, routing_weights.float().contiguous(),
                                          shared_graph, shared_output)

    return BoundedExpertCache()
