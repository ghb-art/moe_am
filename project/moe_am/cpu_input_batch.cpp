// Borrow independent immutable native outputs and existing pinned CPU slots.
// Fixed CUDA13 host headers; no CUDA compiler, kernels, streams or data buffers. Original blocking Event.
#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace batch_input {
using Tensor = at::Tensor;
using Clock = std::chrono::steady_clock;
using SetDevice = int (*)(int);
using StreamDevice = int (*)(void*, int*);
using WaitEvent = int (*)(void*, void*, unsigned int);
using BatchCopy=decltype(&::cudaMemcpyBatchAsync);
using StreamSync = int (*)(void*);
using RecordEvent = int (*)(void*, void*);
using EventSync = int (*)(void*);
using ErrorString = const char* (*)(int);
constexpr int64_t Hidden = 2048;
constexpr size_t VectorBytes = Hidden * sizeof(at::BFloat16);

static size_t checked_sources(const std::vector<Tensor>& sources, bool cuda, int device) {
    if (sources.size() != 2 && sources.size() != 3)
        throw std::invalid_argument("Expected two or three independent native vectors");
    for (const auto& source : sources) {
        if (source.device().type() != (cuda ? at::kCUDA : at::kCPU) ||
                (cuda && source.get_device() != device) ||
                source.scalar_type() != at::kBFloat16 || source.numel() != Hidden ||
                !source.is_contiguous() || source.is_conj() || source.is_neg() ||
                source.storage_offset() != 0 || source.storage().nbytes() != VectorBytes)
            throw std::invalid_argument("Expected independently owned contiguous BF16[2048] storage");
    }
    return sources.size() * VectorBytes;
}


// Host scalar metadata only. No Tensor payload, packing or staging storage.
static_assert(CUDART_VERSION==13000,"This optional ABI is pinned to CUDA13.0");
struct BatchDescriptor {
    std::array<void*,3> dsts{};
    std::array<const void*,3> srcs{};
    std::array<size_t,3> sizes{};
    size_t count=0;
    cudaMemcpyAttributes attrs{};
    size_t attrs_index=0;
};
static bool overlap(uintptr_t a,uintptr_t b) {
    if(a>UINTPTR_MAX-VectorBytes || b>UINTPTR_MAX-VectorBytes)
        throw std::invalid_argument("Batch input pointer extent overflow");
    return a<b+VectorBytes && b<a+VectorBytes;
}
static void independent(const BatchDescriptor& batch) {
    if(batch.count!=2 && batch.count!=3) throw std::invalid_argument("Expected two or three batch inputs");
    for(size_t i=0;i<batch.count;++i) {
        if(!batch.dsts[i] || !batch.srcs[i] || batch.sizes[i]!=VectorBytes)
            throw std::invalid_argument("Invalid batch pointer/4096-byte extent");
        for(size_t j=0;j<batch.count;++j) {
            if(overlap(reinterpret_cast<uintptr_t>(batch.dsts[i]),reinterpret_cast<uintptr_t>(batch.srcs[j])))
                throw std::invalid_argument("Batch destinations must not overlap sources");
            if(i!=j && (overlap(reinterpret_cast<uintptr_t>(batch.dsts[i]),reinterpret_cast<uintptr_t>(batch.dsts[j])) ||
                        overlap(reinterpret_cast<uintptr_t>(batch.srcs[i]),reinterpret_cast<uintptr_t>(batch.srcs[j]))))
                throw std::invalid_argument("Batch sources and destinations must be independent");
        }
    }
}
static BatchDescriptor describe(at::BFloat16* destination,const std::vector<Tensor>& sources) {
    BatchDescriptor batch;batch.count=sources.size();
    for(size_t i=0;i<batch.count && i<3;++i) {
        batch.dsts[i]=destination+i*Hidden;batch.srcs[i]=sources[i].const_data_ptr();batch.sizes[i]=VectorBytes;
    }
    batch.attrs.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
    batch.attrs.flags=0;independent(batch);return batch;
}

class Copier {
    Tensor storage_;
    void* library_ = nullptr;
    void* stream_ = nullptr;
    void* completion_ = nullptr;
    int device_ = 0;
    int64_t generation_ = -1;
    std::thread::id owner_;
    std::mutex mutex_;
    SetDevice set_device_ = nullptr;
    StreamDevice stream_device_ = nullptr;
    WaitEvent wait_event_ = nullptr;
    BatchCopy copy_batch_ = nullptr;
    int64_t batch_api_calls_=0,logical_vectors_=0,bytes_submitted_=0,completed_packets_=0;
    StreamSync synchronize_ = nullptr;
    RecordEvent record_ = nullptr;
    EventSync event_sync_ = nullptr;
    ErrorString error_string_ = nullptr;

    template<typename F> F resolve(const char* name) {
        auto result = reinterpret_cast<F>(dlsym(library_, name));
        if (!result) throw std::invalid_argument(std::string("Missing loaded CUDA runtime symbol: ")+name);
        return result;
    }
    std::string error(const char* operation, int code) const {
        const char* description = error_string_ ? error_string_(code) : nullptr;
        return std::string(operation)+" failed ("+std::to_string(code)+"): "+
            (description ? description : "unknown CUDA runtime error");
    }
    void checked(const char* operation, int code) const {
        if (code) throw std::runtime_error(error(operation, code));
    }
public:
    Copier(Tensor storage, const std::string& path, uint64_t stream, int device, uint64_t completion)
        : storage_(std::move(storage)),
          stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))),
          completion_(reinterpret_cast<void*>(static_cast<uintptr_t>(completion))), device_(device) {
        static_assert(sizeof(void*) == sizeof(uint64_t), "The reviewed CUDA handle ABI is 64 bit");
        if (storage_.device().type() != at::kCPU || storage_.scalar_type() != at::kBFloat16 ||
                !storage_.is_contiguous() || storage_.dim() != 3 ||
                storage_.size(0) < 1 || storage_.size(0) > 64 || storage_.size(1) != 77 ||
                storage_.size(2) != Hidden || storage_.storage_offset() != 0)
            throw std::invalid_argument("Expected original CPU BF16[max_steps,77,2048] input store");
        if (!storage_.is_pinned()) throw std::invalid_argument("Input store must already be pinned");
        if (!stream_ || !completion_ || device_ != 0)
            throw std::invalid_argument("Expected explicit input-copy stream on visible CUDA device 0");
        library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!library_) throw std::invalid_argument("CUDA runtime must already be loaded");
        try {
            set_device_ = resolve<SetDevice>("cudaSetDevice");
            stream_device_ = resolve<StreamDevice>("cudaStreamGetDevice");
            wait_event_ = resolve<WaitEvent>("cudaStreamWaitEvent");
            copy_batch_ = resolve<BatchCopy>("cudaMemcpyBatchAsync");
            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");
            record_ = resolve<RecordEvent>("cudaEventRecord");
            event_sync_ = resolve<EventSync>("cudaEventSynchronize");
            error_string_ = resolve<ErrorString>("cudaGetErrorString");
        } catch (...) {
            dlclose(library_); library_ = nullptr; throw;
        }
    }
    ~Copier() { if (library_) dlclose(library_); }

    py::dict counters() {
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        if(!lock.owns_lock()) throw std::runtime_error("Read batch counters only after the CPU copier has drained");
        py::dict value;
        value["batch_api_calls"]=batch_api_calls_;
        value["logical_vectors_submitted"]=logical_vectors_;
        value["bytes_submitted"]=bytes_submitted_;
        value["completed_packets"]=completed_packets_;
        value["added_counter_metadata_bytes"]=sizeof(batch_api_calls_)*4;
        return value;
    }


    std::tuple<int64_t, int64_t> copy(int64_t generation, int64_t step, int target,
                                     const std::vector<Tensor>& sources, uint64_t ready) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) throw std::runtime_error("Concurrent native input copier use");
        const auto start = Clock::now();
        const int count = target == 2 ? 3 : 2;
        const int offset = target == 27 ? 75 : 3*(target-2);
        if (generation < 1 || generation < generation_ || step < 0 || step >= storage_.size(0) ||
                target < 2 || target > 27 || static_cast<int>(sources.size()) != count ||
                offset < 0 || offset+count > 77 || !ready)
            throw std::invalid_argument("Invalid native input generation, slot, target, or producer event");
        checked_sources(sources, true, device_);
        if (generation == generation_ && owner_ != std::this_thread::get_id())
            throw std::runtime_error("Native input worker changed within one generation");
        if (generation != generation_) {
            checked("cudaSetDevice", set_device_(device_));
            int actual = -1;
            checked("cudaStreamGetDevice", stream_device_(stream_, &actual));
            if (actual != device_) throw std::runtime_error("Input stream belongs to another CUDA device");
            generation_ = generation; owner_ = std::this_thread::get_id();
        }
        auto* destination = storage_.mutable_data_ptr<at::BFloat16>() + (step*77+offset)*Hidden;
        BatchDescriptor batch; // Keep descriptor metadata alive through completion/error drain.
        try {
            checked("cudaStreamWaitEvent", wait_event_(stream_,
                reinterpret_cast<void*>(static_cast<uintptr_t>(ready)), 0));
            // No producer-stream packing copies: borrow each original source
            // until all D2H work below has completed on the same input stream.
            batch=describe(destination,sources);
            ++batch_api_calls_;
            checked("cudaMemcpyBatchAsync(DtoH inputs)", copy_batch_(batch.dsts.data(),batch.srcs.data(),
                batch.sizes.data(),batch.count,&batch.attrs,&batch.attrs_index,1,reinterpret_cast<cudaStream_t>(stream_)));
            logical_vectors_+=batch.count;bytes_submitted_+=batch.count*VectorBytes;
            checked("cudaEventRecord(DtoH completion)", record_(completion_, stream_));
        } catch (const std::exception& original) {
            // Both source Tensor owners and the pinned store remain live while
            // attempting to drain a partially submitted operation.
            std::string message = original.what();
            const int code = synchronize_(stream_);
            if (code) message += "; "+error("Native input error drain", code);
            throw std::runtime_error(message);
        }
        const auto submitted = Clock::now();
        try {
            checked("cudaEventSynchronize(DtoH completion)", event_sync_(completion_));
        } catch (const std::exception& original) {
            std::string message = original.what();
            const int code = synchronize_(stream_);
            if (code) message += "; "+error("Native input Event-wait error drain", code);
            throw std::runtime_error(message);
        }
        ++completed_packets_;
        const auto finished = Clock::now();
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(submitted-start).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished-submitted).count()};
    }
};

} // namespace batch_input

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    using namespace batch_input;
    py::class_<Copier>(module, "Copier")
        .def(py::init<Tensor, const std::string&, uint64_t, int, uint64_t>())
        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>())
        .def("counters",&Copier::counters);
    // CPU-only verification of the exact production layout checks, with no
    // CUDA runtime lookup or initialization. It returns no new Tensor/storage.
    module.def("validate_cpu_sources", [](const std::vector<Tensor>& sources) {
        return checked_sources(sources, false, 0);
    });

    module.def("cpu_abi",[]() {
        py::dict value;value["CUDART_VERSION"]=CUDART_VERSION;
        value["attrs_size"]=sizeof(cudaMemcpyAttributes);value["attrs_align"]=alignof(cudaMemcpyAttributes);
        value["srcAccessOrder_offset"]=offsetof(cudaMemcpyAttributes,srcAccessOrder);
        value["srcLocHint_offset"]=offsetof(cudaMemcpyAttributes,srcLocHint);
        value["dstLocHint_offset"]=offsetof(cudaMemcpyAttributes,dstLocHint);
        value["flags_offset"]=offsetof(cudaMemcpyAttributes,flags);
        value["stream_order"]=int(cudaMemcpySrcAccessOrderStream);
        value["descriptor_stack_bytes"]=sizeof(BatchDescriptor);value["new_Tensor_GPU_pinned_bytes"]=0;
        return value;
    });
    module.def("validate_cpu_ranges",[](const std::vector<uintptr_t>& dsts,const std::vector<uintptr_t>& srcs,
                                        const std::vector<size_t>& sizes) {
        if(dsts.size()!=srcs.size() || dsts.size()!=sizes.size() || (dsts.size()!=2 && dsts.size()!=3))
            throw std::invalid_argument("Expected equal two or three range metadata entries");
        BatchDescriptor batch;batch.count=dsts.size();
        for(size_t i=0;i<batch.count;++i) {
            batch.dsts[i]=reinterpret_cast<void*>(dsts[i]);batch.srcs[i]=reinterpret_cast<const void*>(srcs[i]);
            batch.sizes[i]=sizes[i];
        }
        independent(batch);return true; // Metadata only: never dereference pointers or call CUDA.
    });
    module.def("describe_cpu_batch",[](Tensor storage,int64_t step,int target,const std::vector<Tensor>& sources) {
        if(storage.device().type()!=at::kCPU || storage.scalar_type()!=at::kBFloat16 || !storage.is_contiguous() ||
           storage.dim()!=3 || storage.size(0)!=64 || storage.size(1)!=77 || storage.size(2)!=Hidden ||
           storage.storage_offset()!=0 || step<0 || step>=64 || target<2 || target>27 ||
           sources.size()!=(target==2?3:2)) throw std::invalid_argument("Invalid original batch geometry");
        checked_sources(sources,false,0);
        int offset=target==27?75:3*(target-2);
        auto batch=describe(storage.mutable_data_ptr<at::BFloat16>()+(step*77+offset)*Hidden,sources);
        py::list dst,src,sizes;
        for(size_t i=0;i<batch.count;++i) {
            dst.append(reinterpret_cast<uintptr_t>(batch.dsts[i]));src.append(reinterpret_cast<uintptr_t>(batch.srcs[i]));
            sizes.append(batch.sizes[i]);
        }
        py::dict out;out["dsts"]=dst;out["srcs"]=src;out["sizes"]=sizes;
        out["count"]=batch.count;out["srcAccessOrder"]=int(batch.attrs.srcAccessOrder);
        out["flags"]=batch.attrs.flags;out["attrs_index"]=batch.attrs_index;return out;
    });
}
