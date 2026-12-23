// The retained BF16 gamma-only route, exposing values from the SAME Top-k.
// No prediction query arithmetic, history lookup or native model code is here.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <tuple>

namespace py = pybind11;
using Tensor = at::Tensor;

namespace wildchat_ready_cpu {
constexpr int E = 64;

void cpu_bf16(const Tensor& x, const char* label) {
    if (x.device().type()!=at::kCPU || x.scalar_type()!=at::kBFloat16 || x.numel()!=2048)
        throw std::invalid_argument(std::string(label)+" must be CPU BF16[2048]");
}

class ScoredRoute {
    Tensor gamma_, weight_;
public:
    ScoredRoute(Tensor gamma,Tensor weight):gamma_(std::move(gamma)),weight_(std::move(weight)) {
        cpu_bf16(gamma_,"gamma");
        if (weight_.device().type()!=at::kCPU || weight_.scalar_type()!=at::kFloat ||
                weight_.sizes()!=at::IntArrayRef({E,2048}) || !weight_.is_contiguous() || !gamma_.is_contiguous())
            throw std::invalid_argument("Expected original CPU FP32 Gate[64,2048]");
    }
    std::tuple<Tensor,Tensor,bool,Tensor> route(const Tensor& z,const Tensor& m,const Tensor& a,bool compose) const {
        c10::InferenceMode inference;cpu_bf16(z,"residual");
        Tensor state=z;
        bool finite=true;
        if(compose) {
            cpu_bf16(m,"historical MoE");cpu_bf16(a,"historical attention");
            state=(z+m)+a;
            finite=at::isfinite(state).all().item<bool>();
            if(!finite) state=z;
        }
        Tensor input=gamma_*state.reshape({1,1,2048});
        Tensor logits=at::linear(input.to(at::kFloat),weight_);
        if(!at::isfinite(logits).all().item<bool>()) throw std::invalid_argument("Nonfinite gamma-only router logits");
        Tensor probability=at::softmax(logits,-1,at::kFloat);
        auto selected=at::topk(probability,6,-1,true,false);
        return {state,std::get<1>(selected).reshape({6}),finite,std::get<0>(selected).reshape({6})};
    }
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    py::class_<wildchat_ready_cpu::ScoredRoute>(m,"ScoredRoute")
        .def(py::init<Tensor,Tensor>())
        .def("route",&wildchat_ready_cpu::ScoredRoute::route,py::call_guard<py::gil_scoped_release>());
}
