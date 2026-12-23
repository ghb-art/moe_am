// Hardware-only FP16 history decode; all other frozen predictor mathematics unchanged.
// Derived from the SHA-bound history_bitwidth_kernel.cpp; no global ISA flags.
// Native model routing is unchanged; K controls prediction candidates only.
// The fixed-width reduction follows NumPy's eight-accumulator pairwise order:
// numpy/_core/src/umath/loops_utils.h.src (BSD-3-Clause), not a new statistic.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <chrono>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <cstring>
#include <c10/util/Half.h>
#include <ATen/ops/from_blob.h>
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

namespace hardware_half_history {
namespace {
constexpr int E = 64;
bool hardware_available() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}
void require_hardware() {
    if(!hardware_available()) throw std::runtime_error("AVX/F16C FP16 decode is required; no scalar fallback is allowed");
}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx,f16c"),noinline))
void decode_half_rows_hardware(const uint16_t* source,const float* factor,int64_t rows,float* output) {
    for(int64_t row=0;row<rows;++row) {
        const __m256 scale=_mm256_set1_ps(factor[row]);
        for(int j=0;j<E;j+=8) {
            const __m128i packed=_mm_loadu_si128(reinterpret_cast<const __m128i*>(source+row*E+j));
            const __m256 values=_mm256_cvtph_ps(packed);
            _mm256_storeu_ps(output+row*E+j,_mm256_mul_ps(values,scale));
        }
    }
}
#else
void decode_half_rows_hardware(const uint16_t*,const float*,int64_t,float*) {
    throw std::runtime_error("AVX/F16C FP16 decode is unavailable");
}
#endif
// Used only by the independent decoder microbenchmark, never as a runtime fallback.
__attribute__((noinline))
void decode_half_rows_scalar_reference(const uint16_t* source,const float* factor,int64_t rows,float* output) {
    const auto* half=reinterpret_cast<const c10::Half*>(source);
    for(int64_t row=0;row<rows;++row)
        for(int j=0;j<E;++j) output[row*E+j]=static_cast<float>(half[row*E+j])*factor[row];
}
py::dict hardware_info() {
    py::dict result;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    result["avx"]=bool(__builtin_cpu_supports("avx"));
    result["f16c"]=bool(__builtin_cpu_supports("f16c"));
#else
    result["avx"]=false;result["f16c"]=false;
#endif
    result["available"]=hardware_available();result["hardware_only"]=true;
    result["kernel"]="AVX/F16C8-half conversion and separate FP32 multiplication";
    result["vector_lanes"]=8;result["global_isa_flags"]=false;
    return result;
}
int64_t half_arrays(const py::array& data,const py::array& factor) {
    if(data.ndim()!=2 || data.shape(1)!=E || !(data.flags()&py::array::c_style)
            || !data.dtype().is(py::dtype("float16")) || factor.ndim()!=1
            || factor.shape(0)!=data.shape(0) || !(factor.flags()&py::array::c_style)
            || !factor.dtype().is(py::dtype::of<float>()))
        throw std::invalid_argument("Expected contiguous FP16[N,64] and FP32[N] factors");
    return data.shape(0);
}
py::array_t<float> decode_fp16(const py::array& data,const py::array& factor) {
    require_hardware();const int64_t rows=half_arrays(data,factor);
    py::array_t<float> result({static_cast<py::ssize_t>(rows),static_cast<py::ssize_t>(E)});
    const auto* source=static_cast<const uint16_t*>(data.data());
    const auto* scales=static_cast<const float*>(factor.data());float* out=result.mutable_data();
    {py::gil_scoped_release release;decode_half_rows_hardware(source,scales,rows,out);}
    return result;
}
py::dict decode_benchmark(const py::array& data,const py::array& factor,int iterations,int warmup) {
    require_hardware();const int64_t rows=half_arrays(data,factor);
    if(rows<=0 || iterations<1 || iterations>100000 || warmup<0 || warmup>10000)
        throw std::invalid_argument("Invalid decoder microbenchmark size/repetition count");
    const auto* source=static_cast<const uint16_t*>(data.data());
    const auto* scales=static_cast<const float*>(factor.data());
    std::vector<float> workspace(rows*E);
    std::vector<int64_t> hardware_ns(iterations),scalar_ns(iterations);
    volatile float sink=0;
    bool equal_bits=true;int64_t unequal_elements=0;
    {
        py::gil_scoped_release release;
        decode_half_rows_hardware(source,scales,rows,workspace.data());
        const auto* half=reinterpret_cast<const c10::Half*>(source);
        for(int64_t row=0;row<rows;++row) for(int j=0;j<E;++j) {
            const float expected=static_cast<float>(half[row*E+j])*scales[row];
            uint32_t wanted,got;std::memcpy(&wanted,&expected,sizeof(float));
            std::memcpy(&got,workspace.data()+row*E+j,sizeof(float));
            if(wanted!=got) {equal_bits=false;++unequal_elements;}
        }
        for(int i=0;i<warmup;++i) {
            decode_half_rows_scalar_reference(source,scales,rows,workspace.data());
            decode_half_rows_hardware(source,scales,rows,workspace.data());
        }
        for(int i=0;i<iterations;++i) {
            for(int order=0;order<2;++order) {
                const bool hardware=((i+order)&1)==0;
                const auto begin=std::chrono::steady_clock::now();
                if(hardware) decode_half_rows_hardware(source,scales,rows,workspace.data());
                else decode_half_rows_scalar_reference(source,scales,rows,workspace.data());
                const auto end=std::chrono::steady_clock::now();
                const int64_t duration=std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
                (hardware?hardware_ns:scalar_ns)[i]=duration;
                sink=workspace[(static_cast<int64_t>(i)*E)%(rows*E)];
            }
        }
    }
    double hardware_mean=0,software_mean=0;
    for(int64_t value:hardware_ns) hardware_mean+=static_cast<double>(value)/iterations;
    for(int64_t value:scalar_ns) software_mean+=static_cast<double>(value)/iterations;
    py::dict result;result["hardware_ns_per_iteration"]=hardware_mean;
    result["software_ns_per_iteration"]=software_mean;
    result["hardware_samples_ns"]=hardware_ns;result["software_samples_ns"]=scalar_ns;
    result["equal_bits"]=equal_bits;result["unequal_elements"]=unequal_elements;
    result["rows"]=rows;result["columns"]=E;result["iterations"]=iterations;result["warmup"]=warmup;
    result["workspace_bytes"]=static_cast<int64_t>(workspace.capacity()*sizeof(float));
    result["allocation_in_timing"]=false;result["alternating_order"]=true;
    result["sink_finite"]=std::isfinite(sink);result["clock"]="steady_clock nanoseconds";
    return result;
}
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
struct Area {
    std::vector<py::array> owners;
    const void* a=nullptr; const void* m=nullptr;
    const float* fa=nullptr; const float* fm=nullptr;
    const uint8_t* states=nullptr; const uint8_t* allowed=nullptr;
    int bits=32; int64_t capacity=0;
    Area()=default;
    Area(const py::tuple& values,int width_bits):bits(width_bits) {
        if(values.size()!=6) throw std::invalid_argument("Expected two packed keys, two norm factors, packed states and eligibility bits");
        owners.reserve(6);
        for(size_t i=0;i<6;++i) {
            py::array array=py::cast<py::array>(values[i]);
            if(!(array.flags() & py::array::c_style)) throw std::invalid_argument("Packed arrays must be C contiguous");
            if(i<2) {
                bool dtype=(bits==32 && array.dtype().is(py::dtype::of<float>())) ||
                    (bits==16 && array.dtype().is(py::dtype("float16"))) ||
                    (bits==8 && array.dtype().is(py::dtype::of<int8_t>())) ||
                    (bits==4 && array.dtype().is(py::dtype::of<uint8_t>()));
                if(!dtype || array.ndim()!=2 || array.shape(1)!=(bits==4?32:64)) throw std::invalid_argument("Packed key dtype/shape differs");
                if(i==0) capacity=array.shape(0); else if(array.shape(0)!=capacity) throw std::invalid_argument("Key row counts differ");
            } else if(i<4) {
                if(!array.dtype().is(py::dtype::of<float>()) || array.ndim()!=1 || array.shape(0)!=(bits==32?0:capacity)) throw std::invalid_argument("Norm factor shape differs");
            } else if(!array.dtype().is(py::dtype::of<uint8_t>()) || array.ndim()!=1 || array.shape(0)!=(i==4?capacity:(capacity+7)/8))
                throw std::invalid_argument("Packed flags/eligibility size differs");
            owners.push_back(std::move(array));
        }
        a=owners[0].data();m=owners[1].data();fa=static_cast<const float*>(owners[2].data());fm=static_cast<const float*>(owners[3].data());
        states=static_cast<const uint8_t*>(owners[4].data());allowed=static_cast<const uint8_t*>(owners[5].data());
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
    int key_bits_=32;
    mutable std::vector<float> decoded_a_,decoded_m_;
    mutable int64_t score_peak_=0;
    std::unordered_map<int,Layer> layers_;
    static int signed4(uint8_t x) { return (x & 8)?static_cast<int>(x)-16:static_cast<int>(x); }
    const float* decode(const Area& area,bool attention,int64_t n,std::vector<float>& out) const {
        const void* raw=attention?area.a:area.m;
        const float* factor=attention?area.fa:area.fm;
        if(area.bits==32) return static_cast<const float*>(raw);
        out.resize(n*E);
        if(area.bits==16) {
            decode_half_rows_hardware(static_cast<const uint16_t*>(raw),factor,n,out.data());
            return out.data();
        }
        for(int64_t row=0;row<n;++row) {
            float* dst=out.data()+row*E; const float f=factor[row];
            if(area.bits==8) {
                const auto* source=static_cast<const int8_t*>(raw)+row*E;
                for(int j=0;j<E;++j) dst[j]=static_cast<float>(source[j])*f;
            } else {
                const auto* source=static_cast<const uint8_t*>(raw)+row*(E/2);
                for(int j=0;j<E/2;++j) {
                    dst[2*j]=static_cast<float>(signed4(source[j]&15))*f;
                    dst[2*j+1]=static_cast<float>(signed4(source[j]>>4))*f;
                }
            }
        }
        return out.data();
    }
    Winner search(const Area& area,int64_t n,bool online,const float* qa,const float* qm,
                  bool query_valid,int64_t& total) const {
        if(n<0 || n>area.capacity) throw std::invalid_argument("Invalid causal cutoff");
        Winner result;if(!n) return result;
        std::vector<float> sa,sm;
        if(query_valid) {
            const float* a=decode(area,true,n,decoded_a_);
            const float* m=decode(area,false,n,decoded_m_);
            sa.resize(n);sm.resize(n);score_peak_=std::max(score_peak_,n*8);
            // Preserve the frozen provider and complete matrix geometry.
            gemv_(102,112,E,n,1.0f,a,E,qa,1,0.0f,sa.data(),1);
            gemv_(102,112,E,n,1.0f,m,E,qm,1,0.0f,sm.data(),1);
        }
        for(int64_t i=0;i<n;++i) {
            uint8_t state=area.states[i];
            int va=(state>>4)&3,vm=(state>>6)&3;
            bool valid=!(online && i==0) && ((area.allowed[i/8]>>(i%8))&1) &&
                ((state&3)==1) && (((state>>2)&3)==1) && (va==1 || va==2) && (vm==1 || vm==2);
            if(!valid) continue; ++total;if(!query_valid) continue;
            float sum=sa[i]+sm[i];float score=.5f*sum;
            if(std::isfinite(score) && (result.index<0 || score>result.score)) result={i,score,sa[i],sm[i]};
        }
        return result;
    }
    static const void* value_pointer(const py::array& data,float scale,int bits) {
        if(data.ndim()!=1 || !(data.flags() & py::array::c_style) ||
           data.shape(0)!=(bits==4?1024:2048) || !std::isfinite(scale) || scale<0)
            throw std::invalid_argument("Bad packed2048 value");
        bool dtype=(bits==16 && data.dtype().is(py::dtype::of<uint16_t>())) ||
            (bits==8 && data.dtype().is(py::dtype::of<int8_t>())) ||
            (bits==4 && data.dtype().is(py::dtype::of<uint8_t>()));
        if(!dtype) throw std::invalid_argument("Bad packed value dtype");
        return data.data();
    }
    static Tensor decode_value(const void* data,float scale,int bits) {
        auto options=at::TensorOptions().dtype(at::kBFloat16).device(at::kCPU);
        if(bits==16) return at::from_blob(const_cast<void*>(data),{2048},options);
        Tensor value=at::empty({2048},options);auto* out=value.mutable_data_ptr<c10::BFloat16>();
        if(bits==8) {
            const auto* src=static_cast<const int8_t*>(data);
            for(int i=0;i<2048;++i) out[i]=c10::BFloat16(static_cast<float>(src[i])*scale);
        } else {
            const auto* src=static_cast<const uint8_t*>(data);
            for(int i=0;i<1024;++i) {
                out[2*i]=c10::BFloat16(static_cast<float>(signed4(src[i]&15))*scale);
                out[2*i+1]=c10::BFloat16(static_cast<float>(signed4(src[i]>>4))*scale);
            }
        }
        return value;
    }

public:
    Matcher(const std::string& path,const std::string& symbol,int key_bits):key_bits_(key_bits) {
        if(key_bits_!=32 && key_bits_!=16 && key_bits_!=8 && key_bits_!=4) throw std::invalid_argument("Bad key bitwidth");
        if(key_bits_==16) require_hardware();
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
        layers_.emplace(id,Layer{std::move(gamma),std::move(weight),Area(offline,key_bits_),Area(online,key_bits_)});
    }
    Match match(int id,const Tensor& a,const Tensor& m,int64_t step) const {
        c10::InferenceMode inference;
        cpu_bf16(a,"attention query");cpu_bf16(m,"MoE query");
        const auto& layer=layers_.at(id);
        Tensor rows=at::stack({a.reshape({2048}),m.reshape({2048})});
        Tensor projected=at::linear(rows.to(at::kFloat)*layer.gamma.to(at::kFloat),layer.weight);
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
        auto selected=at::topk(probability,6,-1,true,false);
        return {state,std::get<1>(selected).reshape({6}),finite};
    }
    std::tuple<Tensor,Tensor,bool> route_packed(int id,const Tensor& z,py::array m,py::array a,
            float sm,float sa,int bits,bool compose) const {
        // Validate NumPy metadata while holding the GIL. PyArray owners live
        // through the entire synchronous ATen call, including BF16 views.
        const void* mp=compose?value_pointer(m,sm,bits):nullptr;
        const void* ap=compose?value_pointer(a,sa,bits):nullptr;
        py::gil_scoped_release release;
        Tensor mv,av;
        if(compose) {mv=decode_value(mp,sm,bits);av=decode_value(ap,sa,bits);}
        return route(id,z,compose?mv:z,compose?av:z,compose);
    }
    int64_t workspace_bytes() const {
        return static_cast<int64_t>((decoded_a_.capacity()+decoded_m_.capacity())*sizeof(float))+score_peak_;
    }

};

}  // namespace hardware_half_history
using namespace hardware_half_history;
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("hardware_info",&hardware_info);
    m.def("decode_fp16",&decode_fp16,py::arg("data"),py::arg("factor"));
    m.def("decode_benchmark",&decode_benchmark,py::arg("data"),py::arg("factor"),
          py::arg("iterations")=30,py::arg("warmup")=5);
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
        .def("route",&Matcher::route,py::call_guard<py::gil_scoped_release>())
        .def("route_packed",&Matcher::route_packed)
        .def("workspace_bytes",&Matcher::workspace_bytes);
}
