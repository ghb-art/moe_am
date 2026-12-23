// Exact-geometry candidate for the existing CPU projection.  The NumPy
// normalization remains in Python and is deliberately not fused here.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <ATen/ops/linear.h>
#include <c10/core/InferenceMode.h>
#include <vector>

at::Tensor project_rows(const std::vector<at::Tensor>& rows,
                        const at::Tensor& gamma,
                        const at::Tensor& weight) {
    TORCH_CHECK(rows.size() == 2 || rows.size() == 5, "Expected two or five rows");
    TORCH_CHECK(gamma.device().is_cpu() && gamma.scalar_type() == at::kBFloat16 && gamma.dim() == 1,
                "Expected native CPU BF16 gamma");
    TORCH_CHECK(weight.device().is_cpu() && weight.scalar_type() == at::kFloat && weight.dim() == 2,
                "Expected existing CPU FP32 Gate matrix");
    TORCH_CHECK(weight.size(1) == gamma.numel(), "Gate and gamma hidden dimensions differ");
    c10::InferenceMode inference;
    std::vector<at::Tensor> flattened;
    flattened.reserve(rows.size());
    for (const auto& row : rows) {
        TORCH_CHECK(row.device().is_cpu() && row.scalar_type() == at::kBFloat16 && row.numel() == gamma.numel(),
                    "Expected native CPU BF16 branch vector");
        flattened.push_back(row.reshape({-1}));
    }
    auto stacked = at::stack(flattened, 0);
    auto input_f32 = stacked.to(at::kFloat);
    auto gamma_f32 = gamma.to(at::kFloat);
    auto scaled = input_f32 * gamma_f32;
    return at::linear(scaled, weight);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("project_rows", &project_rows, pybind11::call_guard<pybind11::gil_scoped_release>());
}
