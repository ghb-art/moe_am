// Qwen3.6 text decoder: FP32 history keys, INT8 branch values, CPU gamma-only Top8.
// NumPy's pairwise reduction follows numpy/_core/src/umath/loops_utils.h.src
// (BSD-3-Clause): eight accumulators through128, recursive aligned split above128.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py=pybind11;
using Tensor=at::Tensor;
using Gemv=void(*)(int,int,int64_t,int64_t,float,const float*,int64_t,const float*,int64_t,float,float*,int64_t);
namespace qwen36_cpu {
constexpr int E=256,H=2048,K=8;
float pairwise(const float* x,int n) {
    if(n<8) {float result=-0.0f;for(int i=0;i<n;++i)result=result+x[i];return result;}
    if(n<=128) {
        float r[8];for(int k=0;k<8;++k)r[k]=x[k];
        int i=8;for(;i<n-(n%8);i+=8)for(int k=0;k<8;++k)r[k]=r[k]+x[i+k];
        float result=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
        for(;i<n;++i)result=result+x[i];return result;
    }
    int half=n/2;half-=half%8;return pairwise(x,half)+pairwise(x+half,n-half);
}
void bf16(const Tensor& x,const char* label) {
    if(x.device().type()!=at::kCPU || x.scalar_type()!=at::kBFloat16 || x.numel()!=H || !x.is_contiguous())
        throw std::invalid_argument(std::string(label)+" must be contiguous CPU BF16[2048]");
}
struct Area {
    std::vector<py::array> owners;
    const float *a=nullptr,*m=nullptr;
    const uint8_t *state=nullptr,*allowed=nullptr;
    int64_t capacity=0;
    explicit Area(const py::tuple& values) {
        if(values.size()!=4)throw std::invalid_argument("Expected two FP32 key matrices, packed status, packed eligibility");
        for(size_t i=0;i<4;++i) {
            auto array=py::cast<py::array>(values[i]);
            if(!(array.flags()&py::array::c_style))throw std::invalid_argument("History arrays must be C contiguous");
            if(i<2) {
                if(!array.dtype().is(py::dtype::of<float>()) || array.ndim()!=2 || array.shape(1)!=E)
                    throw std::invalid_argument("Expected FP32[N,256] history keys");
                if(i==0)capacity=array.shape(0);else if(array.shape(0)!=capacity)throw std::invalid_argument("Key rows differ");
            } else if(!array.dtype().is(py::dtype::of<uint8_t>()) || array.ndim()!=1 ||
                      array.shape(0)!=(i==2?capacity:(capacity+7)/8))
                throw std::invalid_argument("Packed history flags have wrong capacity");
            owners.push_back(std::move(array));
        }
        a=static_cast<const float*>(owners[0].data());m=static_cast<const float*>(owners[1].data());
        state=static_cast<const uint8_t*>(owners[2].data());allowed=static_cast<const uint8_t*>(owners[3].data());
    }
};
struct Layer {Tensor gamma,weight;Area offline,online;};
struct Winner {int64_t index=-1;float score=-std::numeric_limits<float>::infinity(),a_score=0,m_score=0;};
struct Match {Tensor keys;std::array<bool,2> valid{},zero{};std::array<Winner,2>winners;int64_t valid_candidates=0;};
class Matcher {
    void* handle_=nullptr;Gemv gemv_=nullptr;
    std::unordered_map<int,Layer> layers_;
    mutable int64_t score_peak_=0;
    Winner search(const Area& area,int64_t n,bool online,const float* qa,const float* qm,bool query_valid,int64_t& total)const {
        if(n<0 || n>area.capacity)throw std::invalid_argument("Online history cutoff exceeds capacity");
        Winner best;if(!n)return best;
        std::vector<float> sa,sm;
        if(query_valid) {
            sa.resize(n);sm.resize(n);score_peak_=std::max(score_peak_,n*8);
            gemv_(102,112,E,n,1.f,area.a,E,qa,1,0.f,sa.data(),1);
            gemv_(102,112,E,n,1.f,area.m,E,qm,1,0.f,sm.data(),1);
        }
        for(int64_t i=0;i<n;++i) {
            const uint8_t s=area.state[i];const int av=(s>>4)&3,mv=(s>>6)&3;
            const bool valid=!(online&&i==0) && ((area.allowed[i/8]>>(i%8))&1) &&
                (s&3)==1 && ((s>>2)&3)==1 && (av==1||av==2) && (mv==1||mv==2);
            if(!valid)continue;++total;if(!query_valid)continue;
            const float score=.5f*(sa[i]+sm[i]);
            if(std::isfinite(score)&&(best.index<0||score>best.score))best={i,score,sa[i],sm[i]};
        }
        return best;
    }
    static const int8_t* value_pointer(const py::array& array,float scale) {
        if(array.ndim()!=1 || array.shape(0)!=H || !(array.flags()&py::array::c_style)
                || !array.dtype().is(py::dtype::of<int8_t>()) || !std::isfinite(scale) || scale<=0)
            throw std::invalid_argument("Expected INT8[2048] value and finite positive FP32 scale");
        return static_cast<const int8_t*>(array.data());
    }
    static Tensor decode_value(const int8_t* source,float scale) {
        Tensor out=at::empty({H},at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU));
        auto* dst=out.mutable_data_ptr<c10::BFloat16>();
        for(int i=0;i<H;++i)dst[i]=c10::BFloat16(static_cast<float>(source[i])*scale);
        return out;
    }
public:
    Matcher(const std::string& path,const std::string& symbol) {
        handle_=dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD);
        if(!handle_)throw std::invalid_argument("Existing NumPy OpenBLAS provider must already be loaded");
        gemv_=reinterpret_cast<Gemv>(dlsym(handle_,symbol.c_str()));
        if(!gemv_){dlclose(handle_);handle_=nullptr;throw std::invalid_argument("NumPy ILP64 SGEMV symbol missing");}
    }
    ~Matcher(){if(handle_)dlclose(handle_);}
    void add_layer(int id,Tensor gamma,Tensor weight,py::tuple offline,py::tuple online) {
        if(id<2||id>=40 || layers_.count(id))throw std::invalid_argument("Duplicate or invalid Qwen target layer");
        if(gamma.device().type()!=at::kCPU || gamma.scalar_type()!=at::kFloat || gamma.numel()!=H || !gamma.is_contiguous()
                || weight.device().type()!=at::kCPU || weight.scalar_type()!=at::kFloat
                || weight.sizes()!=at::IntArrayRef({E,H}) || !weight.is_contiguous())
            throw std::invalid_argument("Expected gamma_eff CPU FP32[2048] and Gate CPU FP32[256,2048]");
        layers_.emplace(id,Layer{std::move(gamma),std::move(weight),Area(offline),Area(online)});
    }
    Match match(int id,const Tensor& a,const Tensor& m,int64_t step)const {
        c10::InferenceMode inference;bf16(a,"attention query");bf16(m,"FFN query");
        const auto& layer=layers_.at(id);
        Tensor rows=at::stack({a.reshape({H}),m.reshape({H})});
        Tensor projected=at::linear(rows.to(at::kFloat)*layer.gamma,layer.weight);
        Match result;result.keys=at::zeros({2,E},projected.options());
        const float* input=projected.const_data_ptr<float>();float* output=result.keys.mutable_data_ptr<float>();
        for(int row=0;row<2;++row) {
            const float* p=input+row*E;bool finite=true;
            for(int j=0;j<E;++j)finite=finite&&std::isfinite(p[j]);
            const float mean=(0.f+pairwise(p,E))/static_cast<float>(E);float centered[E],squared[E];
            for(int j=0;j<E;++j){centered[j]=p[j]-mean;squared[j]=centered[j]*centered[j];}
            const float norm=std::sqrt(0.f+pairwise(squared,E));finite=finite&&std::isfinite(norm);
            result.zero[row]=finite&&norm==0;result.valid[row]=finite&&!result.zero[row];
            if(result.valid[row])for(int j=0;j<E;++j)output[row*E+j]=centered[j]/norm;
        }
        const bool valid=result.valid[0]&&result.valid[1];
        result.winners[0]=search(layer.offline,layer.offline.capacity,false,output,output+E,valid,result.valid_candidates);
        result.winners[1]=search(layer.online,step,true,output,output+E,valid,result.valid_candidates);
        return result;
    }
    std::tuple<Tensor,Tensor,bool> route(int id,const Tensor& z,const Tensor& m,const Tensor& a,bool compose)const {
        c10::InferenceMode inference;bf16(z,"real residual");const auto& layer=layers_.at(id);
        Tensor state=z;bool finite=true;
        if(compose){bf16(m,"historical m");bf16(a,"historical a");state=(z+m)+a;finite=at::isfinite(state).all().item<bool>();if(!finite)state=z;}
        // Qwen zero-centered RMS gain is FP32(1+native_weight), applied before
        // one BF16 rounding. The actual model's normalization/router are untouched.
        Tensor scaled=(state.reshape({1,1,H}).to(at::kFloat)*layer.gamma).to(at::kBFloat16);
        Tensor logits=at::linear(scaled.to(at::kFloat),layer.weight);
        if(!at::isfinite(logits).all().item<bool>())throw std::invalid_argument("Nonfinite CPU gamma-only Gate logits");
        Tensor probability=at::softmax(logits,-1,at::kFloat);
        return {state,std::get<1>(at::topk(probability,K,-1,true,false)).reshape({K}),finite};
    }
    std::tuple<Tensor,Tensor,bool> route_packed(int id,const Tensor& z,py::array m,py::array a,float ms,float as,bool compose)const {
        const int8_t* mp=compose?value_pointer(m,ms):nullptr;const int8_t* ap=compose?value_pointer(a,as):nullptr;
        py::gil_scoped_release release;
        return compose?route(id,z,decode_value(mp,ms),decode_value(ap,as),true):route(id,z,z,z,false);
    }
    int64_t workspace_bytes()const{return score_peak_;}
};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    using namespace qwen36_cpu;
    py::class_<Winner>(m,"Winner").def_readonly("index",&Winner::index).def_readonly("score",&Winner::score)
        .def_readonly("a_score",&Winner::a_score).def_readonly("m_score",&Winner::m_score);
    py::class_<Match>(m,"Match").def_readonly("keys",&Match::keys).def_readonly("valid",&Match::valid)
        .def_readonly("zero",&Match::zero).def_readonly("winners",&Match::winners).def_readonly("valid_candidates",&Match::valid_candidates);
    py::class_<Matcher>(m,"Matcher").def(py::init<const std::string&,const std::string&>())
        .def("add_layer",&Matcher::add_layer).def("match",&Matcher::match,py::call_guard<py::gil_scoped_release>())
        .def("route",&Matcher::route,py::call_guard<py::gil_scoped_release>()).def("route_packed",&Matcher::route_packed)
        .def("workspace_bytes",&Matcher::workspace_bytes);
    m.def("sum_experts",[](py::array_t<float,py::array::c_style> x){
        if(x.ndim()!=1||x.shape(0)!=E)throw std::invalid_argument("Expected contiguous FP32[256]");return 0.f+pairwise(x.data(),E);
    });
}
