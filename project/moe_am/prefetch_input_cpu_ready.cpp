// Borrow independent immutable native outputs and existing pinned CPU slots.
// No CUDA compiler/headers, new kernels, streams, or buffers. One replacement blocking Event.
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
namespace cpu_route_ready_input {
using Tensor = at::Tensor;
using Clock = std::chrono::steady_clock;
using SetDevice = int (*)(int);
using StreamDevice = int (*)(void*, int*);
using WaitEvent = int (*)(void*, void*, unsigned int);
using CopyAsync = int (*)(void*, const void*, size_t, int, void*);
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

// Pure scalar geometry, shared by the explicit entry and CPU-only contracts.
// This cannot establish that a model Gate has completed or its IDs reached CPU.
static void checked_cpu_route_protocol(int64_t generation,int64_t previous_generation,
                                      int64_t step,int target,size_t count,
                                      int64_t max_steps,int source_layer) {
    if(target<2 || target>26 || source_layer<1 || source_layer!=target-1)
        throw std::invalid_argument("CPU-route-ready entry requires predict target2..26 and matching source1..25");
    const int expected=target==2 ? 3 : 2;
    const int offset=3*(target-2);
    if(generation<1 || generation<previous_generation || max_steps<1 || max_steps>64 ||
            step<0 || step>=max_steps || count!=size_t(expected) || offset<0 || offset+expected>77)
        throw std::invalid_argument("CPU-route-ready entry requires predict target2..26 and matching source1..25");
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
    CopyAsync copy_async_ = nullptr;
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
            copy_async_ = resolve<CopyAsync>("cudaMemcpyAsync");
            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");
            record_ = resolve<RecordEvent>("cudaEventRecord");
            event_sync_ = resolve<EventSync>("cudaEventSynchronize");
            error_string_ = resolve<ErrorString>("cudaGetErrorString");
        } catch (...) {
            dlclose(library_); library_ = nullptr; throw;
        }
    }
    ~Copier() { if (library_) dlclose(library_); }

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
        try {
            checked("cudaStreamWaitEvent", wait_event_(stream_,
                reinterpret_cast<void*>(static_cast<uintptr_t>(ready)), 0));
            // No producer-stream packing copies: borrow each original source
            // until all D2H work below has completed on the same input stream.
            for (size_t i=0; i<sources.size(); ++i)
                checked("cudaMemcpyAsync(DtoH source)", copy_async_(destination+i*Hidden,
                    sources[i].const_data_ptr(), VectorBytes, 2, stream_));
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
        const auto finished = Clock::now();
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(submitted-start).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished-submitted).count()};
    }

    std::tuple<int64_t, int64_t> copy_after_cpu_route(int64_t generation, int64_t step, int target,
                                                     const std::vector<Tensor>& sources, int source_layer) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) throw std::runtime_error("Concurrent native input copier use");
        const auto start = Clock::now();
        checked_cpu_route_protocol(generation,generation_,step,target,sources.size(),
                                   storage_.size(0),source_layer);
        const int count = target == 2 ? 3 : 2;
        const int offset = target == 27 ? 75 : 3*(target-2);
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
        try {
            // No producer-stream packing copies: borrow each original source
            // until all D2H work below has completed on the same input stream.
            for (size_t i=0; i<sources.size(); ++i)
                checked("cudaMemcpyAsync(DtoH source)", copy_async_(destination+i*Hidden,
                    sources[i].const_data_ptr(), VectorBytes, 2, stream_));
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
        const auto finished = Clock::now();
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(submitted-start).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished-submitted).count()};
    }
};

} // namespace cpu_route_ready_input

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    using namespace cpu_route_ready_input;
    py::class_<Copier>(module, "Copier")
        .def(py::init<Tensor, const std::string&, uint64_t, int, uint64_t>())
        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>())
        .def("copy_after_cpu_route", &Copier::copy_after_cpu_route, py::call_guard<py::gil_scoped_release>());
    // CPU-only verification of the exact production layout checks, with no
    // CUDA runtime lookup or initialization. It returns no new Tensor/storage.
    module.def("validate_cpu_sources", [](const std::vector<Tensor>& sources) {
        return checked_sources(sources, false, 0);
    });

    module.def("validate_cpu_route_protocol",[](int64_t generation,int64_t previous_generation,
                                               int64_t step,int target,size_t count,
                                               int64_t max_steps,int source_layer) {
        checked_cpu_route_protocol(generation,previous_generation,step,target,count,max_steps,source_layer);
        return std::make_tuple(3*(target-2),count,count*VectorBytes);
    });
}
