// CPU residual reconstruction only. No routing, lookup, CUDA, buffers or cache.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace py = pybind11;
using Tensor = at::Tensor;

namespace residual_native {
Tensor vector(const Tensor& value) {
    if (value.device().type() != at::kCPU || value.scalar_type() != at::kBFloat16 ||
            value.numel() != 2048 || !value.is_contiguous() || value.is_neg() || value.is_conj())
        throw std::invalid_argument("Expected one contiguous real CPU BF16[2048] vector");
    return value.detach().view({-1});
}

Tensor accept(int target, const Tensor& m, const Tensor& a,
              const std::optional<Tensor>& current,
              const std::optional<Tensor>& seed,
              const std::optional<Tensor>& out) {
    if (target < 2 || target > 26)
        throw std::invalid_argument("Incremental residual target is missing, duplicated, or out of order");
    // The frozen implementation validates both increments even for target2.
    Tensor vm = vector(m);
    Tensor va = vector(a);
    if (target == 2) {
        if (!seed)
            throw std::invalid_argument("The first prediction of every Token needs real z1");
        // m0/a1 already contributed to this native seed. Ignore out/current,
        // including aliases: target2 must not write or add the increments.
        return vector(*seed);
    }
    if (seed || !current)
        throw std::invalid_argument("Later predictions accept increments, never another z");
    Tensor previous = vector(*current);
    if (!out)
        return at::add(at::add(previous, vm), va);
    Tensor value = vector(*out);
    const auto lo = reinterpret_cast<uintptr_t>(value.const_data_ptr());
    const auto hi = lo+value.numel()*value.element_size();
    for (const Tensor* source : {&previous,&vm,&va}) {
        const auto start = reinterpret_cast<uintptr_t>(source->const_data_ptr());
        const auto end = start+source->numel()*source->element_size();
        if (lo < end && start < hi)
            throw std::invalid_argument("Residual workspace must not overwrite real input vectors");
    }
    // Two distinct original ATen BF16 operations: never combine FP32 sums or
    // move the rounding boundary. out is the existing dedicated pinned row.
    at::add_out(value, previous, vm);
    at::add_out(value, value, va);
    return value;
}
} // namespace residual_native

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("accept", &residual_native::accept,
               py::call_guard<py::gil_scoped_release>());
}
