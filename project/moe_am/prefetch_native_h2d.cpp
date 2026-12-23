// Optional exact two-tensor pinned BF16 H2D submission. No CUDA compilation.
// Success is asynchronous: Python retains the original owners until its
// existing completion Event is synchronized. No Tensor/storage is allocated.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace native_h2d {
using Tensor = at::Tensor;
using SetDevice = int (*)(int);
using StreamDevice = int (*)(void*, int*);
using CopyAsync = int (*)(void*, const void*, size_t, int, void*);
using StreamSync = int (*)(void*);
using ErrorString = const char* (*)(int);
constexpr int64_t Hidden = 2048;
constexpr int64_t Intermediate = 1408;
constexpr size_t PayloadBytes = 17'301'504;

static size_t validate(const std::vector<Tensor>& sources,
                       const std::vector<Tensor>& targets, bool cuda) {
    if (sources.size() != 2 || targets.size() != 2)
        throw std::invalid_argument("Expected exactly gate_up and down tensors");
    for (size_t i=0; i<2; ++i) {
        const auto& source = sources[i];
        const auto& target = targets[i];
        const int64_t rows = i == 0 ? 2*Intermediate : Hidden;
        const int64_t cols = i == 0 ? Hidden : Intermediate;
        if (source.device().type() != at::kCPU ||
                target.device().type() != (cuda ? at::kCUDA : at::kCPU) ||
                (cuda && (target.get_device() != 0 || !source.is_pinned())) ||
                source.scalar_type() != at::kBFloat16 || target.scalar_type() != at::kBFloat16 ||
                source.dim() != 2 || target.dim() != 2 ||
                source.size(0) != rows || source.size(1) != cols ||
                target.size(0) != rows || target.size(1) != cols ||
                !source.is_contiguous() || !target.is_contiguous() ||
                source.is_conj() || source.is_neg() || target.is_conj() || target.is_neg())
            throw std::invalid_argument("Expected contiguous pinned CPU BF16 expert and matching CUDA0 slot");
    }
    // All physical slots may be views into one preallocated arena. Permit
    // nonzero offsets and shared backing storage, but never overlapping writes.
    const auto a = reinterpret_cast<uintptr_t>(targets[0].const_data_ptr());
    const auto b = reinterpret_cast<uintptr_t>(targets[1].const_data_ptr());
    const size_t na = targets[0].numel()*sizeof(at::BFloat16);
    const size_t nb = targets[1].numel()*sizeof(at::BFloat16);
    if (a < b+nb && b < a+na)
        throw std::invalid_argument("Expert destination ranges overlap");
    return na+nb;
}

class Copier {
    void* library_ = nullptr;
    void* stream_ = nullptr;
    int device_ = 0;
    SetDevice set_device_ = nullptr;
    StreamDevice stream_device_ = nullptr;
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
    Copier(const std::string& path, uint64_t stream, int device)
        : stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))), device_(device) {
        static_assert(sizeof(void*) == sizeof(uint64_t), "Reviewed CUDA handle ABI is 64 bit");
        if (!stream_ || device_ != 0)
            throw std::invalid_argument("Expected explicit expert-copy stream on visible CUDA device0");
        library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!library_) throw std::invalid_argument("CUDA runtime must already be loaded");
        try {
            set_device_ = resolve<SetDevice>("cudaSetDevice");
            stream_device_ = resolve<StreamDevice>("cudaStreamGetDevice");
            copy_async_ = resolve<CopyAsync>("cudaMemcpyAsync");
            synchronize_ = resolve<StreamSync>("cudaStreamSynchronize");
            error_string_ = resolve<ErrorString>("cudaGetErrorString");
        } catch (...) {
            dlclose(library_); library_ = nullptr; throw;
        }
    }
    ~Copier() { if (library_) dlclose(library_); }

    size_t copy(const std::vector<Tensor>& sources, const std::vector<Tensor>& targets) const {
        // The unchanged cache submission lock serializes demand and prefetch.
        // No second lock or scheduler is introduced by this immutable handle.
        const size_t bytes = validate(sources, targets, true);
        if (bytes != PayloadBytes) throw std::invalid_argument("Expert payload differs");
        // The model and prefetch submitters may be different CPU threads.
        checked("cudaSetDevice", set_device_(device_));
        int actual = -1;
        checked("cudaStreamGetDevice", stream_device_(stream_, &actual));
        if (actual != device_) throw std::runtime_error("Expert stream device differs");
        try {
            for (size_t i=0; i<2; ++i)
                checked("cudaMemcpyAsync(HtoD expert)", copy_async_(
                    targets[i].mutable_data_ptr(), sources[i].const_data_ptr(),
                    sources[i].numel()*sizeof(at::BFloat16), 1, stream_));
        } catch (const std::exception& original) {
            // Keep native Tensor owners through a partial-submission drain.
            // Python additionally retains them if this drain itself fails.
            std::string message = original.what();
            const int code = synchronize_(stream_);
            if (code) message += "; "+error("Expert error drain", code);
            throw std::runtime_error(message);
        }
        return bytes;
    }
};
} // namespace native_h2d

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    using namespace native_h2d;
    py::class_<Copier>(module, "Copier")
        .def(py::init<const std::string&, uint64_t, int>())
        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>());
    // Geometry-only CPU validation calls no CUDA API and allocates no Tensor.
    // Real pinning and CUDA0 destination checks remain production-only.
    module.def("validate_cpu_geometry", [](const std::vector<Tensor>& sources,
                                           const std::vector<Tensor>& targets) {
        return validate(sources, targets, false);
    });
}
