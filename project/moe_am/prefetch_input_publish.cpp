// Tensor metadata only: no CUDA headers/runtime, ATen arithmetic, data reads,
// new Tensor or returned Tensor wrapper. CPU contracts use the same predicate
// with require_cuda=false; production always requires CUDA device zero.
#include <ATen/ATen.h>
#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/pybind11.h>

namespace py=pybind11;

namespace input_publish {
bool metadata(const at::Tensor& value,bool require_cuda) {
    const auto device=value.device();
    const bool device_ok=require_cuda
        ? device.type()==at::kCUDA && device.index()==0
        : device.type()==at::kCPU;
    return device_ok && value.layout()==at::kStrided &&
        value.scalar_type()==at::kBFloat16 && value.dim()==3 &&
        value.size(0)==1 && value.size(1)==1 && value.size(2)==2048 &&
        value.is_contiguous() && !value.is_neg() && !value.is_conj() &&
        value.storage_offset()==0 && value.storage().nbytes()==4096;
}

int classify(const py::object& object,bool require_cuda) {
    // 0: invalid ordinary Tensor metadata; 1: use exact legacy Python path;
    // 2: native immutable inference output can retain its original PyObject.
    if(!THPVariable_Check(object.ptr())) return 0;
    // Tensor subclasses retain their Python metadata/detach behavior. Do not
    // silently bypass subclass overrides through TensorImpl inspection.
    if(!THPVariable_CheckExact(object.ptr())) return 1;
    const at::Tensor& value=THPVariable_Unpack(object.ptr());
    if(!metadata(value,require_cuda)) return 0;
    if(!c10::InferenceMode::is_enabled() || c10::GradMode::is_enabled() ||
            !value.is_inference() || value.requires_grad()) return 1;
    return 2;
}
}  // namespace input_publish

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("classify_source",&input_publish::classify,py::arg("source"),py::arg("require_cuda")=true,
        "Metadata classification only; false device mode is solely a CPU contract.");
}
