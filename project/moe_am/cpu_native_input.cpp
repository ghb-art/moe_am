// Borrow existing fixed input storage and the already-loaded CUDA runtime.
// No CUDA compiler/headers, new kernels, streams, events, or buffers required.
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
using Tensor = at::Tensor;
using Clock = std::chrono::steady_clock;
using SetDevice = int (*)(int);
using StreamDevice = int (*)(void*, int*);
using WaitEvent = int (*)(void*, void*, unsigned int);
using CopyAsync = int (*)(void*, const void*, size_t, int, void*);
using StreamSync = int (*)(void*);
using ErrorString = const char* (*)(int);
constexpr int64_t Hidden = 2048;
constexpr size_t VectorBytes = Hidden * sizeof(at::BFloat16);

static size_t checked_span(const std::vector<Tensor>& sources, bool cuda, int device) {
    if (sources.size() != 2 && sources.size() != 3)
        throw std::invalid_argument("Expected exactly two or three native input vectors");
    const auto& first = sources[0];
    for (const auto& source : sources) {
        if (source.device().type() != (cuda ? at::kCUDA : at::kCPU) ||
                (cuda && source.get_device() != device) ||
                source.scalar_type() != at::kBFloat16 || source.numel() != Hidden ||
                !source.is_contiguous() || source.is_conj() || source.is_neg())
            throw std::invalid_argument("Expected contiguous native BF16 vectors on the owning device");
    }
    const auto offset = first.storage_offset();
    const auto bytes = sources.size() * VectorBytes;
    if (offset < 0 || static_cast<uint64_t>(offset) > first.storage().nbytes()/sizeof(at::BFloat16) ||
            bytes > first.storage().nbytes() - static_cast<size_t>(offset)*sizeof(at::BFloat16))
        throw std::invalid_argument("Native input span exceeds the first owned storage");
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& source = sources[i];
        if (source.storage().unsafeGetStorageImpl() != first.storage().unsafeGetStorageImpl() ||
                source.storage_offset() != offset + static_cast<int64_t>(i)*Hidden ||
                source.const_data_ptr() != static_cast<const char*>(first.const_data_ptr()) + i*VectorBytes)
            throw std::invalid_argument("Native input vectors must be consecutive rows of the same storage");
    }
    return bytes;
}

class Copier {
    Tensor storage_;
    void* library_ = nullptr;
    void* stream_ = nullptr;
    int device_ = 0;
    int64_t generation_ = -1;
    std::thread::id owner_;
    std::mutex mutex_;
    SetDevice set_device_ = nullptr;
    StreamDevice stream_device_ = nullptr;
    WaitEvent wait_event_ = nullptr;
    CopyAsync copy_async_ = nullptr;
    StreamSync synchronize_ = nullptr;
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
    Copier(Tensor storage, const std::string& path, uint64_t stream, int device)
        : storage_(std::move(storage)),
          stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))), device_(device) {
        static_assert(sizeof(void*) == sizeof(uint64_t), "The reviewed CUDA handle ABI is 64 bit");
        if (storage_.device().type() != at::kCPU || storage_.scalar_type() != at::kBFloat16 ||
                !storage_.is_contiguous() || storage_.dim() != 3 ||
                storage_.size(0) < 1 || storage_.size(0) > 64 || storage_.size(1) != 77 ||
                storage_.size(2) != Hidden || storage_.storage_offset() != 0)
            throw std::invalid_argument("Expected original CPU BF16[max_steps,77,2048] input store");
        if (!storage_.is_pinned()) throw std::invalid_argument("Input store must already be pinned");
        if (!stream_ || device_ != 0)
            throw std::invalid_argument("Expected explicit input-copy stream on visible CUDA device 0");
        library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!library_) throw std::invalid_argument("CUDA runtime must already be loaded");
        try {
            set_device_ = resolve<SetDevice>("cudaSetDevice");
            stream_device_ = resolve<StreamDevice>("cudaStreamGetDevice");
            wait_event_ = resolve<WaitEvent>("cudaStreamWaitEvent");
            copy_async_ = resolve<CopyAsync>("cudaMemcpyAsync");
            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");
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
        const int count = target == 27 ? 2 : 3;
        const int offset = target == 27 ? 75 : 3*(target-2);
        if (generation < 1 || generation < generation_ || step < 0 || step >= storage_.size(0) ||
                target < 2 || target > 27 || static_cast<int>(sources.size()) != count ||
                offset < 0 || offset+count > 77 || !ready)
            throw std::invalid_argument("Invalid native input generation, slot, target, or producer event");
        const auto bytes = checked_span(sources, true, device_);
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
            // One copy of the verified span; no view/packing storage is created.
            checked("cudaMemcpyAsync(DtoH span)", copy_async_(destination,
                sources[0].const_data_ptr(), bytes, 2, stream_));
        } catch (const std::exception& original) {
            // Both source Tensor owners and the pinned store remain live while
            // attempting to drain a partially submitted operation.
            std::string message = original.what();
            const int code = synchronize_(stream_);
            if (code) message += "; "+error("Native input error drain", code);
            throw std::runtime_error(message);
        }
        const auto submitted = Clock::now();
        checked("cudaStreamSynchronize(DtoH span)", synchronize_(stream_));
        const auto finished = Clock::now();
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(submitted-start).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished-submitted).count()};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    py::class_<Copier>(module, "Copier")
        .def(py::init<Tensor, const std::string&, uint64_t, int>())
        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>());
    // CPU-only verification of the exact production layout checks, with no
    // CUDA runtime lookup or initialization. It returns no new Tensor/storage.
    module.def("validate_cpu_span", [](const std::vector<Tensor>& sources) {
        return checked_span(sources, false, 0);
    });
}
