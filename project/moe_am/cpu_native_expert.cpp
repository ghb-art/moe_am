// ATen-only expert submission: same operators/dtypes/stream, fewer Python/GIL
// transitions. CPU CppExtension; no CUDA headers, kernels, graph or workspace.
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>

namespace py = pybind11;
using Tensor = at::Tensor;

void expert(const Tensor& hidden, const Tensor& gate_up, const Tensor& down,
            const Tensor& route_weight, Tensor output, const Tensor& token_index) {
    c10::InferenceMode inference(true);
    TORCH_CHECK(hidden.layout() == at::kStrided && gate_up.layout() == at::kStrided &&
                down.layout() == at::kStrided && output.layout() == at::kStrided &&
                route_weight.layout() == at::kStrided && token_index.layout() == at::kStrided,
                "Native expert requires existing strided tensors");
    TORCH_CHECK(hidden.dim() == 2 && hidden.size(0) == 1 && hidden.size(1) > 0 &&
                gate_up.dim() == 2 && gate_up.size(1) == hidden.size(1) &&
                gate_up.size(0) > 0 && gate_up.size(0) % 2 == 0 &&
                down.dim() == 2 && down.size(0) == hidden.size(1) &&
                down.size(1) * 2 == gate_up.size(0) && output.sizes() == hidden.sizes() &&
                route_weight.dim() == 2 && route_weight.size(0) == 1 && route_weight.size(1) == 1 &&
                token_index.dim() == 1 && token_index.numel() == 1,
                "Native expert requires one token and the original expert/weight-view shapes");
    TORCH_CHECK(hidden.scalar_type() == at::kBFloat16 && gate_up.scalar_type() == at::kBFloat16 &&
                down.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16 &&
                (route_weight.scalar_type() == at::kBFloat16 || route_weight.scalar_type() == at::kFloat) &&
                token_index.scalar_type() == at::kLong,
                "Native expert requires BF16 math and original BF16/FP32 route weights");
    TORCH_CHECK(gate_up.device() == hidden.device() && down.device() == hidden.device() &&
                output.device() == hidden.device() && route_weight.device() == hidden.device() &&
                token_index.device() == hidden.device(), "Native expert devices differ");
    at::assert_no_internal_overlap(output);
    for (const auto* input : {&hidden, &gate_up, &down, &route_weight, &token_index})
        at::assert_no_overlap(output, *input);

    auto branches = at::chunk(at::linear(hidden, gate_up), 2, -1);
    // Reassign the same Tensor handle at each stage. In particular SiLU's
    // temporary is released after mul, and the product after linear, matching
    // Python's temporary lifetimes rather than retaining extra intermediates.
    Tensor value = at::silu(branches[0]);
    value = at::mul(value, branches[1]);
    value = at::linear(value, down);
    // Keep FP32 promotion when the native routing view is FP32. Casting it to
    // BF16 before this multiplication would change the experiment's rounding.
    value = at::mul(value, route_weight);
    output.index_add_(0, token_index, value.to(output.scalar_type()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("expert", &expert, py::call_guard<py::gil_scoped_release>());
}
