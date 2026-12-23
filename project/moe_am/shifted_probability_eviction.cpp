// Preserve the original projected Gate Top-6 and return its probabilities.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace {
constexpr int experts = 64;
constexpr int top_k = 6;

std::tuple<at::Tensor, at::Tensor, pybind11::bytes> rank_with_probabilities(
        const at::Tensor& anchor, const at::Tensor& delta, float scale) {
    c10::InferenceMode inference;
    if (!anchor.device().is_cpu() || anchor.scalar_type() != at::kFloat ||
            anchor.sizes() != at::IntArrayRef({1, 1, experts}) || !anchor.is_contiguous() ||
            delta.device() != anchor.device() || delta.scalar_type() != at::kFloat ||
            delta.numel() != experts || !std::isfinite(scale)) {
        throw std::invalid_argument("Expected a single anchor and a finite scale for its paired contribution");
    }
    auto logits = scale == 0 ? anchor : at::add(anchor, delta, scale);
    const auto* values = logits.const_data_ptr<float>();
    if (!std::all_of(values, values + experts, [](float x) { return std::isfinite(x); })) {
        return {at::Tensor(), at::Tensor(), pybind11::bytes("")};
    }
    auto probabilities = at::softmax(logits, -1, at::kFloat);
    auto selected = at::topk(probabilities, top_k, -1, true, false);
    const auto* data = reinterpret_cast<const char*>(probabilities.const_data_ptr<float>());
    return {std::get<1>(selected).reshape({top_k}), std::get<0>(selected).reshape({top_k}),
            pybind11::bytes(data, experts * sizeof(float))};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rank_with_probabilities", &rank_with_probabilities);
}
