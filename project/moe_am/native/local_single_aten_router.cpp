// Independent candidate: Python-call consolidation, not algebraic fusion.
// Keep the exact CPU reference operation order, dtypes and TopK semantics.
#include <torch/extension.h>
#include <c10/core/InferenceMode.h>
#include <tuple>

namespace {
using at::Tensor;
Tensor normalize(const Tensor& gamma, const Tensor& state, double epsilon) {
  auto x = state.reshape({1,1,-1}).to(at::kFloat);
  auto variance = x.pow(2).mean(-1, true);
  auto unit = x * at::rsqrt(variance + epsilon);
  return gamma * unit.to(at::kBFloat16);
}
std::tuple<Tensor,Tensor,Tensor,Tensor,Tensor> route_details(
    const Tensor& gamma, const Tensor& weight, const Tensor& state,
    double epsilon, int64_t top_k, double scaling) {
  c10::InferenceMode inference_guard;
  auto norm = normalize(gamma, state, epsilon);
  auto logits = at::linear(norm.to(at::kFloat), weight);
  auto probabilities = at::softmax(logits, -1, at::kFloat);
  auto top = at::topk(probabilities, top_k, -1, true, false);
  auto selected_weights = std::get<0>(top) * scaling;
  return {norm, logits, probabilities, selected_weights, std::get<1>(top)};
}
Tensor route_ids(const Tensor& gamma, const Tensor& weight, const Tensor& state,
                 double epsilon, int64_t top_k, double scaling) {
  c10::InferenceMode inference_guard;
  // In the production path do not keep the 2048-element norm alive for the
  // remainder of routing; only the separate diagnostic API returns it.
  auto logits = at::linear(normalize(gamma, state, epsilon).to(at::kFloat), weight);
  auto probabilities = at::softmax(logits, -1, at::kFloat);
  auto top = at::topk(probabilities, top_k, -1, true, false);
  auto selected_weights = std::get<0>(top) * scaling;
  return std::get<1>(top);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("route_details", &route_details, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("route_ids", &route_ids, pybind11::call_guard<pybind11::gil_scoped_release>());
}
