// Keep the original projected Gate calculation and expose small retention bands.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace {
constexpr int experts = 64;
constexpr int top_k = 6;
constexpr int band_count = 8;

std::tuple<at::Tensor, at::Tensor, pybind11::bytes> rank_with_bands(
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
    auto ids = std::get<1>(selected).reshape({top_k});
    auto scores = std::get<0>(selected).reshape({top_k});
    const auto* top = scores.const_data_ptr<float>();
    const float boundary = *std::min_element(top, top + top_k);
    std::array<char, experts> bands{};
    if (boundary > 0) {
        const auto* p = probabilities.const_data_ptr<float>();
        for (int expert = 0; expert < experts; ++expert) {
            bands[expert] = static_cast<char>(
                std::min(float(band_count - 1), band_count * (p[expert] / boundary)));
        }
    }
    return {ids, scores, pybind11::bytes(bands.data(), bands.size())};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rank_with_bands", &rank_with_bands);
}
