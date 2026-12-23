// FineMoE-inspired execution boundary, implemented for our own fixed-image cache.
// The caller retains the authoritative slot ticket and serializes H2D submission.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/cuda/Event.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
namespace {
using Pair = std::array<at::Tensor, 2>;
using Event = at::cuda::CUDAEvent;

enum Outcome { Submitted, DemandPriority, Deadline, ReservationChanged, InFlight };

int decision(int waiters, bool batch_ready, bool closed, bool reserved,
             bool previous_complete) {
    if (waiters < 0) throw std::invalid_argument("Negative demand waiter count");
    if (waiters || !batch_ready) return DemandPriority;
    if (closed) return Deadline;
    if (!reserved) return ReservationChanged;
    return previous_complete ? Submitted : InFlight;
}

void validate(const Pair& sources, const Pair& targets, int device) {
    // Same two original pinned matrices and contiguous slot views used by demand.
    constexpr std::array<int64_t, 2> rows{2816, 2048}, cols{2048, 1408};
    for (size_t i = 0; i < 2; ++i) {
        const auto& src = sources[i];
        const auto& dst = targets[i];
        if (!src.device().is_cpu() || !dst.is_cuda() || dst.get_device() != device ||
            src.scalar_type() != at::kBFloat16 || dst.scalar_type() != at::kBFloat16 ||
            src.dim() != 2 || src.size(0) != rows[i] || src.size(1) != cols[i] ||
            src.sizes() != dst.sizes() || !src.is_contiguous() || !dst.is_contiguous() ||
            !src.is_pinned() || src.is_neg() || dst.is_neg() || src.is_conj() || dst.is_conj())
            throw std::invalid_argument("Expected pinned BF16 expert and matching device slot");
    }
    const auto a = reinterpret_cast<uintptr_t>(targets[0].const_data_ptr());
    const auto b = reinterpret_cast<uintptr_t>(targets[1].const_data_ptr());
    if (a < b + targets[1].nbytes() && b < a + targets[0].nbytes())
        throw std::invalid_argument("Overlapping slot matrices");
}

class Submitter {
    c10::cuda::CUDAStream stream_;
    py::object event_type_;

    // The frozen wheel's _CudaEventBase owns this exact struct. Keep a Python
    // reference to every passed owner until after reacquiring the GIL.
    Event* event(const py::object& obj) const {
        if (!PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(event_type_.ptr())))
            throw std::invalid_argument("Expected torch.cuda.Event");
        return &reinterpret_cast<THCPEvent*>(obj.ptr())->cuda_event;
    }

    static c10::cuda::CUDAStream checked_stream(uintptr_t address, int device) {
        if (!address || device != 0) throw std::invalid_argument("Expected existing CUDA0 H2D stream");
        auto stream = reinterpret_cast<cudaStream_t>(address);
        int actual = -1;
        C10_CUDA_CHECK(cudaStreamGetDevice(stream, &actual));
        if (actual != device) throw std::invalid_argument("H2D stream device mismatch");
        return c10::cuda::getStreamFromExternal(stream, device);
    }

public:
    Submitter(uintptr_t address, int device)
        : stream_(checked_stream(address, device)),
          event_type_(py::module_::import("torch._C").attr("_CudaEventBase")) {
        if (!PyType_Check(event_type_.ptr()) ||
            reinterpret_cast<PyTypeObject*>(event_type_.ptr())->tp_basicsize != sizeof(THCPEvent))
            throw std::runtime_error("Installed CUDA Event ABI differs from build headers");
    }

    int attempt(int waiters, bool batch_ready, bool closed, bool reserved,
                const py::object& previous, const Pair& sources, const Pair& targets,
                const py::object& start_obj, const py::object& end_obj) const {
        Event* prior = previous.is_none() ? nullptr : event(previous);
        Event* start = event(start_obj);
        Event* end = event(end_obj);
        py::gil_scoped_release release;
        const int preliminary = decision(waiters, batch_ready, closed, reserved, true);
        if (preliminary != Submitted) return preliminary;
        if (prior) {
            if (!prior->isCreated()) throw std::runtime_error("Unrecorded previous copy");
            if (!prior->query()) return InFlight;
        }
        if (start == end || start->isCreated() || end->isCreated())
            throw std::invalid_argument("Timing events must be distinct and fresh");
        validate(sources, targets, stream_.device_index());
        c10::cuda::CUDAGuard device(stream_.device_index());
        start->record(stream_);
        try {
            for (size_t i = 0; i < 2; ++i) {
                C10_CUDA_CHECK(cudaMemcpyAsync(targets[i].mutable_data_ptr(),
                    sources[i].const_data_ptr(), sources[i].nbytes(),
                    cudaMemcpyHostToDevice, stream_.stream()));
            }
            end->record(stream_);
        } catch (...) {
            // Python also retains both owners and poisons the request on error.
            // A failure after issuing just the first matrix is a real in-flight copy.
            C10_CUDA_CHECK(cudaStreamSynchronize(stream_.stream()));
            throw;
        }
        return Submitted;
    }
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    py::class_<Submitter>(module, "Submitter")
        .def(py::init<uintptr_t, int>())
        .def("attempt", &Submitter::attempt);
    module.def("decision", &decision, py::call_guard<py::gil_scoped_release>());
    // Matched empty-boundary controls, never called by the admission path.
    module.def("empty_held", []() {});
    module.def("empty_released", []() {}, py::call_guard<py::gil_scoped_release>());
}
