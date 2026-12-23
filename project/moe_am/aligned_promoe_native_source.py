"""Build the CPU parts of ProMoE against the experiment's libtorch.

The C++ input consists of checked upstream definitions plus the bindings below.
No generated files or model tensors are stored in the source checkout.
"""
from hashlib import sha256
from pathlib import Path

from .aligned_promoe_train import SOURCE

SOURCE_DIR = Path('/opt/moe/data/execution/wc_author_v2') / ('promoe-' + SOURCE) / 'src/cpp_worker'
HASHES = {
    'cache.cpp': '4424643b10e3a2c217885e6a239488cca1c0ac2aed81f0a2d7406ac7560491cb',
    'cache.hpp': 'e7ef7c18167d79805625fa32d6544e8443291873c101ce5768ee17c3af705247',
    'predictor.cpp': '3f4dcb24bd315c30dbb5f4df580695622ea2926f539b376cd494b769beb96426',
    'predictor.hpp': '01e3fccfbcc4a72e92854ebb1cefb6ddd3e9d68f0d11234084105569d9473056',
    'prefetcher.cpp': '202c1791a030f2a1d2604667a02521e4633456f456cc897b5b08b9d42bdbceae',
    'prefetcher.hpp': 'b3d4aaea29551173bc242deb663ecf0fd82e591cc35642b446ce7a366813eccc',
    'utils.hpp': '7794751c3d94cfac6a9a4df0502145150f348383869f9a419abd87b008e0863f',
    'worker.hpp': 'b2639d511d1a86331246ee1573268e763a47cb00ddf1171e46ed664008a8dd80',
}


def sources():
    result = {}
    for name, expected in HASHES.items():
        data = (SOURCE_DIR / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'ProMoE {SOURCE} source mismatch at {name}')
        result[name] = data.decode()
    return result


def source_hashes():
    sources()
    return dict(HASHES)


def translation_unit():
    files = sources()

    def block(file, start, stop):
        data = files[file]
        i = data.index(start)
        return data[i:data.index(stop, i)] + '\n'

    def definition(file, signature):
        data = files[file]
        i = data.index(signature)
        return data[i:data.index('\n}', i) + 2] + '\n'

    predictor = definition('predictor.cpp', 'PredictOutput SepPredictor::predict_one_job(')
    # The Python executor has already synchronized the stream event before handing
    # over its CPU pointer. The device event cannot be shared as an ATen CPU input.
    sync = 'CUDA_CALL(cudaEventSynchronize(logits_record_event[input_layer_id]));'
    if predictor.count(sync) != 1:
        raise ValueError('Ambiguous predictor synchronization point')
    predictor = predictor.replace(sync, 'CHECK(moe_layer_logits_buffer_list.at(input_layer_id).is_cpu());')
    return '\n'.join((
        PRELUDE,
        block('utils.hpp', '\nenum ExpertStatus {', 'class AtomicLock {'),
        block('utils.hpp', 'enum PredictInputMode {', 'enum PredictorType {'),
        block('utils.hpp', 'template<typename DATA_T>\nstruct DoubleLinkedList', 'template<typename DATA_T>\nstruct MinHeap'),
        block('utils.hpp', 'struct DummyStruct{};', 'inline std::string string_to_lower'),
        MODELS,
        block('cache.hpp', 'class CacheMngr;', 'class CachePolicyFIFO'),
        block('cache.hpp', 'class CachePolicyLRU', 'class CachePolicyStatic'),
        block('cache.hpp', 'struct CacheSlot {', 'class CacheMngr {'),
        CACHE,
        definition('cache.cpp', 'void bi_traverse('),
        definition('cache.cpp', 'void CacheMngr::hit('),
        definition('cache.cpp', 'CacheMngr::CacheLineOccupancyWaiter CacheMngr::miss('),
        definition('cache.cpp', 'void CachePolicyLRU::access_on_hit('),
        definition('cache.cpp', 'void CachePolicyLRU::access_on_miss('),
        block('worker.hpp', 'class CopyTask :', 'class FetchScheduleWorker;'),
        WORKERS,
        block('prefetcher.hpp', 'class FetchScheduleTaskBase {', 'class PrefetchMngr :')
            .replace('friend class FetchWorker;', 'friend class FetchWorker; friend struct Controller;'),
        block('prefetcher.cpp', 'void FetchScheduleWorker::reorder_experts(', 'void PrefetchMngr::init_gpu_mem_buffer('),
        block('prefetcher.cpp', 'void FetchScheduleWorker::do_one_task_impl(FetchScheduleTaskBase',
              'void PrefetchMngr::reload_env('),
        definition('predictor.cpp', 'std::vector<std::pair<int, int>> build_predict_layer_mapping('),
        block('predictor.hpp', 'struct PredictOutput {', 'class PredictorBase {'),
        'struct SepPredictor {',
        block('predictor.hpp', '  struct PredictSepModel {', '  std::unordered_map<int, cudaEvent_t>'),
        PREDICTOR,
        definition('predictor.cpp', 'void SepPredictor::load_model_from('),
        predictor,
        BINDINGS,
    ))


PRELUDE = r"""
#include <torch/script.h>
#include <sys/stat.h>
#include <queue>
#include <atomic>
#include <numeric>
#include <chrono>
#include <sstream>
#include <stdexcept>

namespace wc_promoe {
#ifdef CHECK
#undef CHECK
#endif
#ifdef LOG
#undef LOG
#endif
struct Sink { template<class T> Sink& operator<<(const T&) { return *this; } };
#define CHECK(x) if (!(x)) throw std::runtime_error(#x); else Sink()
#define LOG(...) if(true) {} else Sink()
#define LOG_BLOCK(...)
#define TRACE_EVENT_GURAD(...)
#define TRACE_EVENT_GURAD_NAME(...)
"""

MODELS = r"""
struct ModuleMeta {
    int num_layer, num_expert, limit_layer_0_window;
    int layer_predict_interval = 1, layer_predict_max_window = 3;
    bool layer_predict_replace_first_input_with_last_output = true;
    int predict_input_mode = kMoeLayerLogits, num_per_expert_param = 3;
    bool reorder_experts = true, early_preempt = true, promote_hit_in_prefetch = true, chunk_prefetch = true;
};
struct ExpertMemHanlderBase { int index; };
struct ExpertHandler {
    int layer_idx, expert_idx, num_ready = 0;
    ExpertMemHanlderBase *gpu_data = nullptr;
    AtomicMultiStatusLock expert_status;
    std::string toString() const { return std::to_string(layer_idx) + "/" + std::to_string(expert_idx); }
};
struct ModelLoader {
    int width;
    std::vector<ExpertHandler> experts;
    ModelLoader(int n, int e): width(e), experts(n*e) {
        for (int i=0; i<n*e; ++i) {
            experts[i].layer_idx = i/e;
            experts[i].expert_idx = i%e;
        }
    }
    ExpertHandler *get_source(int layer, int id) {
        CHECK(layer >= 0 && id >= 0 && id < width);
        return &experts.at(layer*width + id);
    }
};
"""

CACHE = r"""
// The logical addresses are stable indices into the preallocated BF16 arena.
struct CacheMngr {
    using CacheLineOccupancyWaiter = std::function<void()>;
    std::vector<ExpertMemHanlderBase> memory;
    std::unordered_map<ExpertHandler*, ExpertMemHanlderBase*> prefetched_experts;
    std::shared_ptr<SlotMapper> cache_slots = std::make_shared<SlotMapperPerLayer>();
    float max_priority = 0;
    void priority_set_fn(ExpertHandler*, float) {} // unused by LRU
    void handle_hit(ExpertHandler*) {}
    bool is_in_cache(ExpertHandler *e) { return prefetched_experts.count(e) != 0; }
    void hit(ExpertHandler*, bool);
    CacheLineOccupancyWaiter miss(ExpertHandler*, bool);
    CacheMngr(int n, int64_t *counts) {
        memory.resize(std::accumulate(counts, counts+n, 0));
        cache_slots->slots.resize(n);
        int index=0;
        for(int i=0; i<n; ++i) {
            auto &slot = cache_slots->slots[i];
            slot.policy = std::make_shared<CachePolicyLRU>(this);
            slot.full_len = counts[i];
            for(int j=0; j<counts[i]; ++j, ++index) {
                memory[index].index = index;
                slot.unused_mems.push_back(&memory[index]);
            }
        }
    }
};
struct BaseTask {};
"""

WORKERS = r"""
struct CacheStatistics {};
struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    int64_t dur_us() { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count(); }
};
struct TimeProfiler {
    enum Type {kHitCnt, kMissCnt, kPrefetchHitCnt, kPrefetchMissCnt, kPredictTime};
    int64_t counts[5] = {};
    void add(Type type, int64_t delta) { counts[type] += delta; }
    void push(Type type, int64_t delta) { add(type, delta); }
};
// This bridge is event driven. Idle tasks are pumped by the copy thread under
// the condition lock. Only the actual memory transfer runs outside that lock.
template<class Task> struct WorkerThread {
    void add_one_task(Task) {}
};
struct FetchWorker {
    CopyTask *issued = nullptr;
    void add_one_task(CopyTask *task) { issued = task; }
};
struct PredictWorker {
    int available;
    void add_prefetch_layer_budget() { ++available; }
};
"""

PREDICTOR = r"""
    std::unordered_map<int, PredictSepModel> predict_models;
    std::shared_ptr<ModuleMeta> metas;
    TimeProfiler stats;
    TimeProfiler *profiler=&stats;
    bool layer_predict_enabled(int layer) {return predict_models.at(layer).enabled_output_layers.size() > 0;}
    void load_model_from(std::string);
    PredictOutput predict_one_job(int, int);
};
"""

BINDINGS = r"""
struct Controller {
    ModuleMeta meta;
    ModelLoader models;
    CacheMngr cache;
    FetchScheduleWorker fetch;
    FetchWorker copies;
    PredictWorker forecasts;
    TimeProfiler stats;
    CopyTask pending;
    bool blocked=false;
    int64_t evictions=0;
    Controller(int n, int e, int64_t *counts) : meta{n,e,1}, models(n,e), cache(n,counts), forecasts{std::max(1,n-1)} {
        fetch.init(&meta, &models, &cache, &copies, &forecasts, nullptr, &stats);
    }
    void done() { fetch.do_one_task_impl(&fetch.copy_done_task); }
    bool idle() {
        if(blocked || fetch.current_task.expert || !fetch.precise_job_queue.empty()) return false;
        for(auto &queue: fetch.per_layer_job_queues) if(!queue.empty()) return false;
        return true;
    }
    void demand(int layer, int size, int64_t *data) {
        for(int i=0; i<size; ++i) {
            auto *e=models.get_source(layer,data[i]);
            int kind = !cache.is_in_cache(e) ? 3 : (e==fetch.current_task.expert ? 1 : (e->num_ready==3 ? 0 : 2));
            ++data[size+kind];
        }
        PreemptTask task;
        task.layer_idx=layer;
        task.expert_idxs=data;
        task.num_expert=size;
        fetch.do_one_task_impl(&task);
    }
    void predict(int layer, int size, int64_t *data) {
        CHECK(forecasts.available>0);
        --forecasts.available;
        PrefetchLayerTask task;
        task.layer_idx=layer;
        task.expert_idxs=data;
        task.num_expert=size;
        fetch.do_one_task_impl(&task);
    }
    void next(int64_t *out) {
        CHECK(!fetch.current_task.expert);
        out[0] = -1;
        while (true) {
            if (!blocked) {
                bool found=false;
                fetch.pop_next_task(pending,found);
                if(!found) return;
            }
            auto *e=pending.expert;
            auto *slot=cache.cache_slots->to_slot(e);
            if(!e->gpu_data && slot->unused_mems.empty()) {
                auto *old=slot->policy->select_for_evict(e);
                auto status=old->expert_status.get();
                // The fused module needs its slot until release. Do not unmap a
                // live view. Transfer.copy waits on that slot's CUDA use event.
                if(status==kLaunching || status==kUsing) {
                    blocked=true;
                    return;
                }
                ++evictions;
            }
            blocked=false;
            if (!fetch.send_one_job(&pending)) continue;
            auto *job=copies.issued;
            CHECK(job==&fetch.current_task && job->expert==e);
            job->lambda_wait();
            out[0]=e->layer_idx;
            out[1]=e->expert_idx;
            out[2]=e->gpu_data->index;
            out[3]=job->start_mem_buf_idx;
            out[4]=job->stop_mem_buf_idx;
            out[5]=job->is_precise;
            return;
        }
    }
};

#define API extern "C" __attribute__((visibility("default")))
#define END_CALL return nullptr; } catch(const std::exception &ex) { error=ex.what(); return error.c_str(); }
thread_local std::string error;

API const char *scheduler(Controller **handle, int code, int a, int b, int64_t *data) {
    try {
        if(code==0) {
            *handle = new Controller(a,b,data);
            return nullptr;
        }
        Controller &s = **handle;
        switch (code) {
            case 1: s.predict(a,b,data); break;
            case 2: s.demand(a,b,data); break;
            case 3: s.next(data); break;
            case 4: s.done(); break;
            case 5: {
                auto *e=s.models.get_source(a,b);
                data[0]=-1;
                if(e->expert_status.get()==kLaunching) {
                    CHECK(e->gpu_data && e->num_ready==3);
                    e->expert_status.transfer(kLaunching,kUsing);
                    data[0]=e->gpu_data->index;
                }
                break;
            }
            case 6: {
                auto *e=s.models.get_source(a,b);
                CHECK(e->gpu_data && e->num_ready==3);
                data[0]=e->gpu_data->index;
                e->expert_status.transfer(kUsing,kReady);
                break;
            }
            case 7: {
                data[0]=s.idle();
                data[1]=s.cache.prefetched_experts.size();
                data[2]=s.evictions;
                std::copy_n(s.stats.counts,4,data+3);
                break;
            }
            case 8: delete *handle; *handle=nullptr; break;
            default: throw std::runtime_error("invalid scheduler operation");
        }
    END_CALL
}

API const char *heads(SepPredictor **handle, int n, int experts, int prefix, const char *path, int64_t *spans) {
    try {
        if(!path && !spans) {
            delete *handle;
            *handle=nullptr;
            return nullptr;
        }
        auto predictor=std::make_unique<SepPredictor>();
        predictor->metas=std::make_shared<ModuleMeta>(ModuleMeta{n,experts,prefix});
        auto mapping=build_predict_layer_mapping(predictor->metas.get());
        for(int i=0; i<=n; ++i) {
            spans[2*i]=mapping.at(i).first;
            spans[2*i+1]=mapping.at(i).second;
        }
        if(!path) return nullptr;
        predictor->load_model_from(path);
        *handle=predictor.release();
    END_CALL
}

API const char *predict(SepPredictor *model, int src, int job, int target, int k, void *state, int64_t *ids) {
    try {
        if(job==0) model->moe_layer_logits_buffer_list[src]=torch::from_blob(state,{1,2048},torch::kBFloat16);
        CHECK(model->predict_models.at(src).enabled_output_layers.at(job)==target);
        auto result=model->predict_one_job(src,job);
        CHECK(result.num_output_layer()==1 && result.num_output_expert()==model->metas->num_expert);
        CHECK(result.prob.isfinite().all().item<bool>());
        result.rank_experts(k);
        CHECK(result.num_top_experts()==k);
        std::copy_n(result.top_experts(0),k,ids);
    END_CALL
}

API const char *layout(int n, int total, int64_t *counts) {
    try {
        std::vector<int> indices(n), order{0,1};
        std::iota(indices.begin(),indices.end(),0);
        bi_traverse(indices.data(),2,n,order);
        std::fill_n(counts,n,total/n);
        for(int i=0; i<total%n; ++i) ++counts[order.at(i)];
    END_CALL
}
} // namespace wc_promoe
"""
