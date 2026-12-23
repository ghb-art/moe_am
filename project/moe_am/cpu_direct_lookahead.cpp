// Direct-history path composition only. No search, parameters, CUDA or cache.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Tensor = at::Tensor;

namespace direct_lookahead_native {
Tensor vector(const Tensor& value) {
    if (value.device().type()!=at::kCPU || value.scalar_type()!=at::kBFloat16 || value.numel()!=2048)
        throw std::invalid_argument("Direct paths require CPU BF16[2048] vectors");
    return value.detach().reshape({2048});
}

std::tuple<Tensor,bool> compose(const Tensor& source,const std::vector<Tensor>& values,
                               const std::optional<Tensor>& output) {
    c10::InferenceMode inference;
    Tensor z=vector(source);
    if (values.empty()) return {z,true};
    if (values.size()%2 || values.size()>6)
        throw std::invalid_argument("A direct path contains one to three ordered m/a pairs");
    std::vector<Tensor> increments;
    increments.reserve(values.size());
    for (const auto& value:values) increments.push_back(vector(value));
    if (output && (!output->is_contiguous() || output->is_neg() || output->is_conj()))
        throw std::invalid_argument("Direct output must be a dedicated contiguous BF16 row");
    Tensor result=output ? vector(*output) : at::empty({2048},z.options());
    if (!result.is_contiguous() || result.is_neg() || result.is_conj())
        throw std::invalid_argument("Direct output must be a dedicated contiguous BF16 row");
    const auto lo=reinterpret_cast<uintptr_t>(result.const_data_ptr());
    const auto hi=lo+result.numel()*result.element_size();
    auto no_overlap=[&](const Tensor& value) {
        const auto start=reinterpret_cast<uintptr_t>(value.const_data_ptr());
        const auto end=start+((value.numel()-1)*value.stride(0)+1)*value.element_size();
        if (lo<end && start<hi)
            throw std::invalid_argument("Direct output must not overwrite a real residual or historical value");
    };
    no_overlap(z);
    for (const auto& increment:increments) no_overlap(increment);
    // Preserve every native BF16 addition and its intermediate rounding.
    at::add_out(result,z,increments[0]);
    for (size_t i=1;i<increments.size();++i) at::add_out(result,result,increments[i]);
    const bool finite=at::isfinite(result).all().item<bool>();
    return {finite ? result : z,finite};
}
} // namespace direct_lookahead_native

PYBIND11_MODULE(TORCH_EXTENSION_NAME,module) {
    module.def("compose",&direct_lookahead_native::compose,
               py::arg("source"),py::arg("values"),py::arg("output")=std::nullopt,
               py::call_guard<py::gil_scoped_release>());
}
