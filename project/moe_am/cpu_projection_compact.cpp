// CPU-only parameterized-K routing; matching is copied from the frozen native core.
// Native model routing is unchanged; K controls prediction candidates only.
// The fixed-width reduction follows NumPy's eight-accumulator pairwise order:
// numpy/_core/src/umath/loops_utils.h.src (BSD-3-Clause), not a new statistic.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using Tensor = at::Tensor;
using Gemv = void (*)(int, int, int64_t, int64_t, float, const float*, int64_t,
                     const float*, int64_t, float, float*, int64_t);

namespace compact_projection_native {
namespace {
constexpr int E = 64;
float sum64(const float* input) {
    float lanes[8];
    for (int k=0;k<8;++k) lanes[k]=input[k];
    for (int base=8;base<E;base+=8)
        for (int k=0;k<8;++k) lanes[k]=lanes[k]+input[base+k];
    float left=(lanes[0]+lanes[1])+(lanes[2]+lanes[3]);
    float right=(lanes[4]+lanes[5])+(lanes[6]+lanes[7]);
    return left+right;
}
void cpu_bf16(const Tensor& x, const char* label) {
    if (x.device().type()!=at::kCPU || x.scalar_type()!=at::kBFloat16 || x.numel()!=2048)
        throw std::invalid_argument(std::string(label)+" must be CPU BF16[2048]");
}

void project_inputs(const Tensor& a,const Tensor& m,const Tensor& gamma,const Tensor& weight) {
    cpu_bf16(a,"attention query");cpu_bf16(m,"MoE query");cpu_bf16(gamma,"gamma");
    if (weight.device().type()!=at::kCPU || weight.scalar_type()!=at::kFloat ||
            weight.sizes()!=at::IntArrayRef({64,2048}) || !weight.is_contiguous())
        throw std::invalid_argument("Projection requires CPU FP32 Gate[64,2048]");
}
Tensor reference_project(const Tensor& a,const Tensor& m,const Tensor& gamma,const Tensor& weight) {
    c10::InferenceMode inference;
    project_inputs(a,m,gamma,weight);
    Tensor rows=at::stack({a.reshape({2048}),m.reshape({2048})});
    return at::linear(rows.to(at::kFloat)*gamma.to(at::kFloat),weight);
}
Tensor compact_project_impl(const Tensor& a,const Tensor& m,const Tensor& gamma,const Tensor& weight) {
    c10::InferenceMode inference;
    Tensor qa=(a.is_neg() ? a.resolve_neg() : a).reshape({2048}).contiguous();
    Tensor qm=(m.is_neg() ? m.resolve_neg() : m).reshape({2048}).contiguous();
    Tensor gain=(gamma.is_neg() ? gamma.resolve_neg() : gamma).reshape({2048}).contiguous();
    Tensor input=at::empty({2,2048},weight.options());
    auto* destination=input.mutable_data_ptr<float>();
    const auto* pa=qa.const_data_ptr<c10::BFloat16>();
    const auto* pm=qm.const_data_ptr<c10::BFloat16>();
    const auto* pg=gain.const_data_ptr<c10::BFloat16>();
    for(int i=0;i<2048;++i) {
        // Same exact BF16->FP32 conversions and individual FP32 multiply as
        // the reference. No combined reduction, cached gain or FMA.
        const float g=static_cast<float>(pg[i]);
        destination[i]=static_cast<float>(pa[i])*g;
        destination[2048+i]=static_cast<float>(pm[i])*g;
    }
    return at::linear(input,weight);
}
Tensor compact_project(const Tensor& a,const Tensor& m,const Tensor& gamma,const Tensor& weight) {
    project_inputs(a,m,gamma,weight);
    return compact_project_impl(a,m,gamma,weight);
}

struct Area {
    // Keep existing NumPy owners, never forcecast or copy the arrays.
    std::vector<py::array> owners;
    const float* a=nullptr;
    const float* m=nullptr;
    std::array<const uint8_t*,5> masks{};
    int64_t capacity=0;
    Area()=default;
    explicit Area(const py::tuple& values) {
        if (values.size()!=7) throw std::invalid_argument("Expected two matrices and five boolean masks");
        owners.reserve(7);
        for (size_t i=0;i<7;++i) {
            py::array array=py::cast<py::array>(values[i]);
            if (!(array.flags() & py::array::c_style))
                throw std::invalid_argument("Native matching requires existing C-contiguous arrays");
            if (i<2) {
                if (!array.dtype().is(py::dtype::of<float>()) || array.ndim()!=2 || array.shape(1)!=E)
                    throw std::invalid_argument("Expected CPU FP32 key matrix with64 experts");
                if (i==0) capacity=array.shape(0);
                else if (array.shape(0)!=capacity) throw std::invalid_argument("Key row counts differ");
            } else if (!array.dtype().is(py::dtype::of<bool>()) || array.ndim()!=1 || array.shape(0)!=capacity)
                throw std::invalid_argument("Expected existing row-aligned NumPy bool mask");
            owners.push_back(std::move(array));
        }
        a=static_cast<const float*>(owners[0].data());
        m=static_cast<const float*>(owners[1].data());
        for (int i=0;i<5;++i) masks[i]=static_cast<const uint8_t*>(owners[i+2].data());
    }
};
struct Layer {
    Tensor gamma,weight;
    Area offline,online;
};
}

struct Winner {
    int64_t index=-1;
    float score=-std::numeric_limits<float>::infinity();
    float a_score=0,m_score=0;
};
struct Match {
    Tensor keys;
    std::array<bool,2> valid{},zero{};
    std::array<Winner,2> winners;
    int64_t valid_candidates=0;
};

class Matcher {
    void* handle_=nullptr;
    Gemv gemv_=nullptr;
    int top_k_=6;
    std::unordered_map<int,Layer> layers_;
    Winner search(const Area& area,int64_t n,bool online,const float* qa,const float* qm,
                  bool query_valid,int64_t& total) const {
        if (n<0 || n>area.capacity) throw std::invalid_argument("Invalid online causal cutoff");
        Winner result;
        if (!n) return result;
        // Same two FP32 GEMV operations as NumPy keys @ query; two temporary
        // arrays replace the original sa,sm,summed-score arrays, not a cache.
        std::vector<float> sa,sm;
        if (query_valid) {
            sa.resize(n);sm.resize(n);
            // NumPy matmul's contiguous matrix-vector path interprets the
            // row-major buffer as a transposed column-major matrix.
            gemv_(102,112,E,n,1.0f,area.a,E,qa,1,0.0f,sa.data(),1);
            gemv_(102,112,E,n,1.0f,area.m,E,qm,1,0.0f,sm.data(),1);
        }
        for (int64_t i=0;i<n;++i) {
            bool valid=!(online && i==0);
            for (int mask=0;mask<5;++mask) valid=valid && area.masks[mask][i];
            if (!valid) continue;
            ++total;
            if (!query_valid) continue;
            float sum=sa[i]+sm[i];
            float score=0.5f*sum;
            if (std::isfinite(score) && (result.index<0 || score>result.score))
                result={i,score,sa[i],sm[i]};
        }
        return result;
    }
public:
    Matcher(const std::string& path,const std::string& symbol,int top_k):top_k_(top_k) {
        if(top_k_!=5 && top_k_!=6) throw std::invalid_argument("Prediction K must be5 or6");
        handle_=dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD);
        if (!handle_) throw std::invalid_argument("NumPy OpenBLAS must already be loaded");
        gemv_=reinterpret_cast<Gemv>(dlsym(handle_,symbol.c_str()));
        if (!gemv_) {dlclose(handle_);handle_=nullptr;throw std::invalid_argument("Missing exact NumPy ILP64 SGEMV symbol");}
    }
    ~Matcher() {if(handle_)dlclose(handle_);}
    void add_layer(int id,Tensor gamma,Tensor weight,py::tuple offline,py::tuple online) {
        cpu_bf16(gamma,"gamma");
        if (weight.device().type()!=at::kCPU || weight.scalar_type()!=at::kFloat ||
                weight.sizes()!=at::IntArrayRef({E,2048}) || !weight.is_contiguous() || !gamma.is_contiguous())
            throw std::invalid_argument("Expected original CPU FP32 Gate[64,2048]");
        if (layers_.count(id)) throw std::invalid_argument("Duplicate target layer");
        layers_.emplace(id,Layer{std::move(gamma),std::move(weight),Area(offline),Area(online)});
    }
    Match match(int id,const Tensor& a,const Tensor& m,int64_t step) const {
        c10::InferenceMode inference;
        cpu_bf16(a,"attention query");cpu_bf16(m,"MoE query");
        const auto& layer=layers_.at(id);
        Tensor projected=compact_project_impl(a,m,layer.gamma,layer.weight);
        Match result;result.keys=at::zeros({2,E},projected.options());
        const float* p=projected.const_data_ptr<float>();
        float* out=result.keys.mutable_data_ptr<float>();
        for(int row=0;row<2;++row) {
            const float* source=p+row*E;
            bool finite=true;
            for(int i=0;i<E;++i) finite=finite && std::isfinite(source[i]);
            float mean=sum64(source)/static_cast<float>(E);
            float centered[E],squares[E];
            for(int i=0;i<E;++i) {centered[i]=source[i]-mean;squares[i]=centered[i]*centered[i];}
            float length=std::sqrt(sum64(squares));
            finite=finite && std::isfinite(length);
            result.zero[row]=finite && length==0;
            result.valid[row]=finite && !result.zero[row];
            if(result.valid[row]) for(int i=0;i<E;++i) out[row*E+i]=centered[i]/length;
        }
        bool valid=result.valid[0] && result.valid[1];
        result.winners[0]=search(layer.offline,layer.offline.capacity,false,out,out+E,valid,result.valid_candidates);
        result.winners[1]=search(layer.online,step,true,out,out+E,valid,result.valid_candidates);
        return result;
    }
    std::tuple<Tensor,Tensor,bool> route(int id,const Tensor& z,const Tensor& m,const Tensor& a,bool compose) const {
        c10::InferenceMode inference;cpu_bf16(z,"residual");
        const auto& layer=layers_.at(id);
        Tensor state=z;
        bool finite=true;
        if(compose) {
            cpu_bf16(m,"historical MoE");cpu_bf16(a,"historical attention");
            state=(z+m)+a;
            finite=at::isfinite(state).all().item<bool>();
            if(!finite) state=z;
        }
        Tensor input=layer.gamma*state.reshape({1,1,2048});
        Tensor logits=at::linear(input.to(at::kFloat),layer.weight);
        if(!at::isfinite(logits).all().item<bool>()) throw std::invalid_argument("Nonfinite gamma-only router logits");
        Tensor probability=at::softmax(logits,-1,at::kFloat);
        auto selected=at::topk(probability,top_k_,-1,true,true);
        return {state,std::get<1>(selected).reshape({top_k_}),finite};
    }
};

}  // namespace compact_projection_native
using namespace compact_projection_native;
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("project_reference",&reference_project,py::call_guard<py::gil_scoped_release>());
    m.def("project_compact",&compact_project,py::call_guard<py::gil_scoped_release>());

    py::class_<Winner>(m,"Winner")
        .def_readonly("index",&Winner::index).def_readonly("score",&Winner::score)
        .def_readonly("a_score",&Winner::a_score).def_readonly("m_score",&Winner::m_score);
    py::class_<Match>(m,"Match")
        .def_readonly("keys",&Match::keys).def_readonly("valid",&Match::valid)
        .def_readonly("zero",&Match::zero).def_readonly("winners",&Match::winners)
        .def_readonly("valid_candidates",&Match::valid_candidates);
    py::class_<Matcher>(m,"Matcher")
        .def(py::init<const std::string&,const std::string&,int>())
        .def("add_layer",&Matcher::add_layer)
        .def("match",&Matcher::match,py::call_guard<py::gil_scoped_release>())
        .def("route",&Matcher::route,py::call_guard<py::gil_scoped_release>());
}
