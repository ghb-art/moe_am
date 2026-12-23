// Selective Gate projection, bounded two-key search, and projected corrections.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;
using at::Tensor;

namespace {
constexpr int experts = 64;
constexpr int hidden = 2048;
constexpr int tile = 8;
constexpr double max_key_norm = 1.0001;
constexpr float rounding_margin = 0.00002f;
constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
using Floats = py::array_t<float, py::array::c_style>;
using Bools = py::array_t<bool, py::array::c_style>;
using Gemv = void (*)(int, int, int64_t, int64_t, float, const float*, int64_t,
                      const float*, int64_t, float, float*, int64_t);

// The same eight-lane FP32 reduction order as the original 64-direction keys.
float sum(const float* input, int width) {
    float lanes[8];
    std::copy_n(input, 8, lanes);
    for (int i = 8; i < width; i += 8) {
        for (int j = 0; j < 8; ++j) lanes[j] += input[i+j];
    }
    return ((lanes[0]+lanes[1])+(lanes[2]+lanes[3]))
         + ((lanes[4]+lanes[5])+(lanes[6]+lanes[7]));
}

void bf16(const Tensor& x) {
    if (!x.device().is_cpu() || x.scalar_type() != at::kBFloat16 || x.numel() != hidden)
        throw std::invalid_argument("Expected a CPU BF16 hidden vector");
}

using Keys = std::tuple<Tensor, std::array<bool, 2>, std::array<bool, 2>>;

std::pair<bool, bool> normalize(const float* source, float* output, int width) {
    float mean = sum(source, width) / static_cast<float>(width);
    float centered[experts], squares[experts];
    for (int j = 0; j < width; ++j) {
        centered[j] = source[j] - mean;
        squares[j] = centered[j] * centered[j];
    }
    float length = std::sqrt(sum(squares, width));
    if (!std::isfinite(length) || length == 0) return {false, length == 0};
    for (int j = 0; j < width; ++j) output[j] = centered[j] / length;
    return {true, false};
}

class Projection {
    Tensor gamma_, weight_, compact_weight_;
    std::vector<int64_t> directions_;

public:
    Projection(Tensor gamma, Tensor weight, std::vector<int64_t> directions, bool compact_dual)
        : gamma_(std::move(gamma)), weight_(std::move(weight)), directions_(std::move(directions)) {
        bf16(gamma_);
        if (!weight_.device().is_cpu() || weight_.scalar_type() != at::kFloat ||
                !weight_.is_contiguous() || weight_.sizes() != at::IntArrayRef({experts, hidden}) ||
                (directions_.size() != 32 && directions_.size() != 48 && directions_.size() != 64) ||
                directions_.front() < 0 || directions_.back() >= experts ||
                !std::is_sorted(directions_.begin(), directions_.end()) ||
                std::adjacent_find(directions_.begin(), directions_.end()) != directions_.end())
            throw std::invalid_argument("Invalid selective projection weights or directions");
        if (compact_dual)
            compact_weight_ = directions_.size() == experts ? weight_ :
                weight_.index_select(0, at::tensor(directions_, at::TensorOptions().dtype(at::kLong)));
    }

    Keys dual(const Tensor& a, const Tensor& m) const {
        c10::InferenceMode inference;
        if (!compact_weight_.defined()) throw std::logic_error("This layer only prepares residual keys");
        bf16(a);
        bf16(m);
        const int width = directions_.size();
        auto rows = at::stack({a.reshape({hidden}), m.reshape({hidden})});
        auto logits = at::linear(rows.to(at::kFloat) * gamma_.to(at::kFloat), compact_weight_);
        auto keys = at::zeros({2, experts}, logits.options());
        const float* in = logits.const_data_ptr<float>();
        float* out = keys.mutable_data_ptr<float>();
        std::array<bool, 2> valid{}, zero{};
        for (int row = 0; row < 2; ++row)
            std::tie(valid[row], zero[row]) = normalize(in + row*width, out + row*experts, width);
        return {keys, valid, zero};
    }

    Tensor base(const Tensor& z) const {
        c10::InferenceMode inference;
        bf16(z);
        // Same BF16 gamma multiplication and shape as the anchor-only route.
        return at::linear((gamma_ * z.reshape({1, 1, hidden})).to(at::kFloat), weight_);
    }

    Keys residual_key(const Tensor& base) const {
        c10::InferenceMode inference;
        if (!base.device().is_cpu() || base.scalar_type() != at::kFloat ||
                base.numel() != experts || !base.is_contiguous())
            throw std::invalid_argument("Expected the 64 FP32 anchor logits");
        auto keys = at::zeros({2, experts}, base.options());
        const float* in = base.const_data_ptr<float>();
        float* out = keys.mutable_data_ptr<float>();
        float chosen[experts];
        int width = directions_.size();
        for (int j = 0; j < width; ++j) chosen[j] = in[directions_[j]];
        auto [valid, zero] = normalize(chosen, out, width);
        std::copy_n(out, experts, out + experts);
        return {keys, {valid, valid}, {zero, zero}};
    }

    Tensor contribution(const Tensor& m, const Tensor& a) const {
        c10::InferenceMode inference;
        // FP32 W Gamma (m + a), with no intervening BF16 rounding.
        return at::linear((m.to(at::kFloat) + a.to(at::kFloat)) * gamma_.to(at::kFloat), weight_);
    }
};

class TokenContributions {
    Tensor gamma_;
    std::vector<Tensor> weights_;
public:
    TokenContributions(const std::vector<Tensor>& gamma, std::vector<Tensor> weights)
        : gamma_(at::stack(gamma).to(at::kFloat)), weights_(std::move(weights)) {
        if (weights_.size() != gamma.size()) throw std::invalid_argument("Mismatched Gate layers");
    }

    Tensor project(const Tensor& m, const Tensor& a) const {
        c10::InferenceMode inference;
        auto input = (m.to(at::kFloat) + a.to(at::kFloat)) * gamma_;
        auto output = at::empty({static_cast<int64_t>(weights_.size()), experts}, input.options());
        for (size_t i = 0; i < weights_.size(); ++i)
            output[i].copy_(at::linear(input[i], weights_[i]));
        return output;
    }
};

std::tuple<Tensor, Tensor> rank(const Tensor& anchor, const Tensor& delta, float scale) {
    c10::InferenceMode inference;
    if (!anchor.device().is_cpu() || anchor.scalar_type() != at::kFloat ||
            anchor.sizes() != at::IntArrayRef({1, 1, experts}) || !anchor.is_contiguous() ||
            delta.device() != anchor.device() || delta.scalar_type() != at::kFloat ||
            delta.numel() != experts || !std::isfinite(scale))
        throw std::invalid_argument("Expected a single anchor and a finite scale for its paired contribution");
    auto logits = scale == 0 ? anchor : at::add(anchor, delta, scale);
    const auto* values = logits.const_data_ptr<float>();
    if (!std::all_of(values, values + experts, [](float x) { return std::isfinite(x); }))
        return {Tensor(), Tensor()};
    auto selected = at::topk(at::softmax(logits, -1, at::kFloat), 6, -1, true, false);
    return {std::get<1>(selected).reshape({6}), std::get<0>(selected).reshape({6})};
}

class DotProducts {
    void* library_;
    Gemv gemv_;

    void score(const float* matrix, const float* query, int width, int rows, float* result) const {
        // The physical row pitch stays 64 to share Request26 and the layer-1 keys.
        gemv_(102, 112, width, rows, 1.f, matrix, experts, query, 1, 0.f, result, 1);
    }

    static float weighted(float inner_a, float inner_m) {
        return .4f * inner_a + .6f * inner_m;
    }

    static void check(const Floats& matrix, const Floats& query, int width, const Floats& out) {
        if ((width != 32 && width != 48 && width != 64) || matrix.ndim() != 2 ||
                matrix.shape(1) != experts || query.ndim() != 1 || query.shape(0) != experts ||
                out.ndim() != 1 || out.shape(0) != matrix.shape(0))
            throw std::invalid_argument("Invalid padded FP32 history keys or score buffer");
    }

    static void check_pair(const Floats& a, const Floats& m, const Floats& qa, const Floats& qm,
                           int width, const Floats& wa, const Floats& wm, const Floats& out) {
        check(a, qa, width, wa);
        check(m, qm, width, wm);
        if (m.shape(0) != a.shape(0) || out.ndim() != 1 || out.shape(0) != a.shape(0))
            throw std::invalid_argument("Mismatched row counts in two-key scores");
    }

public:
    DotProducts(const std::string& path, const std::string& symbol) : library_(nullptr), gemv_(nullptr) {
        library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!library_) throw std::invalid_argument("The verified NumPy OpenBLAS library is not loaded");
        gemv_ = reinterpret_cast<Gemv>(dlsym(library_, symbol.c_str()));
        if (!gemv_) {
            dlclose(library_);
            throw std::invalid_argument("NumPy's SGEMV symbol is unavailable");
        }
    }
    DotProducts(const DotProducts&) = delete;
    DotProducts& operator=(const DotProducts&) = delete;
    ~DotProducts() { dlclose(library_); }

    void single(const Floats& a, const Floats& qa, int width, Floats& out) const {
        check(a, qa, width, out);
        score(a.data(), qa.data(), width, a.shape(0), out.mutable_data());
    }

    void dual(const Floats& a, const Floats& m, const Floats& qa, const Floats& qm, int width,
              Floats& work_a, Floats& work_m, Floats& out) const {
        check_pair(a, m, qa, qm, width, work_a, work_m, out);
        int rows = a.shape(0);
        auto* left = work_a.mutable_data();
        auto* right = work_m.mutable_data();
        score(a.data(), qa.data(), width, rows, left);
        score(m.data(), qm.data(), width, rows, right);
        auto* dest = out.mutable_data();
        for (int i = 0; i < rows; ++i) dest[i] = weighted(left[i], right[i]);
    }

    int prune(const Floats& a, const Floats& m, const Floats& qa, const Floats& qm,
              int width, const Bools& legal, float incumbent, Floats& work_a, Floats& work_m,
              Floats& out) const {
        check_pair(a, m, qa, qm, width, work_a, work_m, out);
        if (legal.ndim() != 1 || legal.shape(0) != a.shape(0))
            throw std::invalid_argument("Expected one eligibility flag per row");
        int rows = a.shape(0);
        const float* query = qa.data();
        double norm2 = 0;
        for (int j = 0; j < width; ++j) norm2 += double(query[j])*query[j];
        if (!(norm2 <= max_key_norm * max_key_norm)) {
            dual(a, m, qa, qm, width, work_a, work_m, out);
            return rows;
        }
        const float upper_a = static_cast<float>(std::sqrt(norm2) * max_key_norm) + rounding_margin;
        auto* right = work_m.mutable_data();
        auto* dest = out.mutable_data();
        score(m.data(), qm.data(), width, rows, right);
        std::fill_n(dest, rows, negative_infinity);
        const bool* eligible = legal.data();
        int seed = -1, evaluated = 0;
        for (int i = 0; i < rows; ++i) {
            if (eligible[i] && (seed < 0 || right[i] > right[seed])) seed = i;
        }
        if (seed < 0) return 0;
        const float* matrix = a.data();
        auto* left = work_a.mutable_data();
        auto evaluate_tile = [&](int begin) {
            int end = std::min(begin + tile, rows);
            score(matrix + begin*experts, query, width, end - begin, left + begin);
            evaluated += end - begin;
            for (int i = begin; i < end; ++i) {
                if (eligible[i]) {
                    dest[i] = weighted(left[i], right[i]);
                    incumbent = std::max(incumbent, dest[i]);
                }
            }
        };
        // Cauchy-Schwarz gives a bound on the uncomputed attention dot product.
        // Retain equality and an extra FP32 margin, including cross-bank ties.
        if (weighted(upper_a, right[seed]) < incumbent - rounding_margin) return 0;
        int first_tile = seed - seed % tile;
        evaluate_tile(first_tile);
        for (int begin = 0; begin < rows; begin += tile) {
            if (begin == first_tile) continue;
            int end = std::min(begin + tile, rows);
            for (int i = begin; i < end; ++i) {
                if (eligible[i] && weighted(upper_a, right[i]) >= incumbent - rounding_margin) {
                    evaluate_tile(begin);
                    break;
                }
            }
        }
        return evaluated;
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Projection>(m, "Projection")
        .def(py::init<Tensor, Tensor, std::vector<int64_t>, bool>())
        .def("dual", &Projection::dual)
        .def("base", &Projection::base)
        .def("residual_key", &Projection::residual_key)
        .def("contribution", &Projection::contribution);
    py::class_<TokenContributions>(m, "TokenContributions")
        .def(py::init<const std::vector<Tensor>&, std::vector<Tensor>>())
        .def("project", &TokenContributions::project);
    py::class_<DotProducts>(m, "DotProducts")
        .def(py::init<const std::string&, const std::string&>())
        .def("single", &DotProducts::single)
        .def("dual", &DotProducts::dual)
        .def("prune", &DotProducts::prune);
    m.def("rank", &rank);
}
