// Build the non-head keys of one completed token with the original FP32 math.
// The eight-accumulator reduction matches history_bitwidth_kernel.cpp.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {
constexpr int hidden = 2048;
constexpr int experts = 64;
constexpr int layers = 26;
using FloatRows = py::array_t<float, py::array::c_style>;
using Flags = py::array_t<bool, py::array::c_style>;
using at::Tensor;

bool shape(const Tensor& value, at::ScalarType dtype, at::IntArrayRef sizes) {
    return value.device().is_cpu() && value.scalar_type() == dtype &&
        value.sizes() == sizes && value.is_contiguous();
}

template <class Array>
bool rows(const Array& value, int width) {
    return value.ndim() == 2 && value.shape(0) == layers && value.shape(1) == width;
}

float sum64(const float* input) {
    float lanes[8];
    std::copy_n(input, 8, lanes);
    for (int base = 8; base < experts; base += 8)
        for (int k = 0; k < 8; ++k) lanes[k] += input[base + k];
    const float left = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const float right = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    return left + right;
}

void normalize(const float* source, float* out, bool& valid, bool& zero) {
    bool finite = std::all_of(source, source + experts, [](float x) { return std::isfinite(x); });
    const float mean = sum64(source) / static_cast<float>(experts);
    float centered[experts], squares[experts];
    for (int i = 0; i < experts; ++i) {
        centered[i] = source[i] - mean;
        squares[i] = centered[i] * centered[i];
    }
    const float length = std::sqrt(sum64(squares));
    finite = finite && std::isfinite(length);
    zero = finite && length == 0;
    valid = finite && !zero;
    if (valid)
        for (int i = 0; i < experts; ++i) out[i] = centered[i] / length;
    else
        std::fill_n(out, experts, 0.0f);
}

struct Layer {
    int target;
    Tensor gamma;
    Tensor weight;
};

class FineKeyBuilder {
    std::vector<Layer> work_;

public:
    void add_layer(int target, Tensor gamma, Tensor weight) {
        if (target < 1 || target > layers || (!work_.empty() && target <= work_.back().target) ||
            !shape(gamma, at::kBFloat16, {hidden}) ||
            !shape(weight, at::kFloat, {experts, hidden}))
            throw std::invalid_argument("Expected increasing targets and original CPU Gate parameters");
        // Only retain handles to the original parameters.
        work_.push_back({target, std::move(gamma), std::move(weight)});
    }

    void fill(const Tensor& embedding, const Tensor& attention, const Tensor& moe,
              FloatRows ka, FloatRows km, Flags valid, Flags zero) const {
        if (!shape(embedding, at::kBFloat16, {hidden}) ||
            !shape(attention, at::kBFloat16, {layers + 1, hidden}) ||
            !shape(moe, at::kBFloat16, {layers + 1, hidden}) ||
            !rows(ka, experts) || !rows(km, experts) || !rows(valid, 2) || !rows(zero, 2))
            throw std::invalid_argument("Expected a completed CPU BF16 token and original key arrays");
        auto* ka_out = ka.mutable_data();
        auto* km_out = km.mutable_data();
        auto* valid_out = valid.mutable_data();
        auto* zero_out = zero.mutable_data();
        const auto* a = attention.const_data_ptr<at::BFloat16>();
        const auto* m = moe.const_data_ptr<at::BFloat16>();
        const auto* e = embedding.const_data_ptr<at::BFloat16>();

        py::gil_scoped_release release;
        c10::InferenceMode inference;
        // Match the previous two-row linear shape. Fuse BF16-to-FP32 and
        // gamma multiplication into one transient buffer reused across layers.
        auto inputs = at::empty({2, hidden}, attention.options().dtype(at::kFloat));
        float* input = inputs.mutable_data_ptr<float>();
        for (const auto& layer : work_) {
            const int row = layer.target - 1;
            const auto* qa = a + row * hidden;
            const auto* qm = row == 0 ? e : m + (row - 1) * hidden;
            const auto* gamma = layer.gamma.const_data_ptr<at::BFloat16>();
            for (int i = 0; i < hidden; ++i) {
                const float gain = static_cast<float>(gamma[i]);
                input[i] = static_cast<float>(qa[i]) * gain;
                input[hidden + i] = static_cast<float>(qm[i]) * gain;
            }
            const auto projected = at::linear(inputs, layer.weight);
            const float* score = projected.const_data_ptr<float>();
            normalize(score, ka_out + row * experts, valid_out[row * 2], zero_out[row * 2]);
            normalize(score + experts, km_out + row * experts, valid_out[row * 2 + 1], zero_out[row * 2 + 1]);
        }
    }
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    py::class_<FineKeyBuilder>(module, "FineKeyBuilder")
        .def(py::init<>())
        .def("add_layer", &FineKeyBuilder::add_layer)
        .def("fill", &FineKeyBuilder::fill, py::arg("embedding"), py::arg("attention"),
             py::arg("moe"), py::arg("keys_a").noconvert(), py::arg("keys_m").noconvert(),
             py::arg("valid").noconvert(), py::arg("zero").noconvert());
}
