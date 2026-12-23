// Optional CPU-only finite-mask batching. No matching, route, copies or CUDA.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Tensor = at::Tensor;

namespace finite_commit_native {
constexpr const char* unsupported = "finite_batch_requires_cpu_bf16_2048";

void validate(const Tensor& value) {
    if (value.device().type() != at::kCPU || value.scalar_type() != at::kBFloat16 ||
            value.numel() != 2048)
        throw std::invalid_argument(unsupported);
}

bool reference(const Tensor& value) {
    return at::isfinite(value).all().item<bool>();
}

std::vector<bool> reference_batch(const std::vector<Tensor>& values) {
    c10::InferenceMode inference;
    std::vector<bool> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        validate(value);
        result.push_back(reference(value));
    }
    return result;
}

std::vector<bool> finite_batch(const std::vector<Tensor>& values) {
    c10::InferenceMode inference;
    static_assert(sizeof(c10::BFloat16) == sizeof(uint16_t), "Unexpected BF16 size");
    std::vector<bool> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        validate(value);
        if (!value.is_contiguous() || value.is_neg() || value.is_conj()) {
            // Preserve the old ATen semantics for logical and strided views.
            // Production borrowed inputs are contiguous and non-logical.
            result.push_back(reference(value));
            continue;
        }
        const auto* input = value.const_data_ptr<c10::BFloat16>();
        bool finite = true;
        for (int i = 0; i < 2048; ++i) {
            if ((input[i].x & uint16_t(0x7f80)) == uint16_t(0x7f80)) {
                finite = false;
                break;
            }
        }
        result.push_back(finite);
    }
    return result;
}
}  // namespace finite_commit_native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("finite_batch", &finite_commit_native::finite_batch,
               py::call_guard<py::gil_scoped_release>());
    module.def("reference_batch", &finite_commit_native::reference_batch,
               py::call_guard<py::gil_scoped_release>());
}
