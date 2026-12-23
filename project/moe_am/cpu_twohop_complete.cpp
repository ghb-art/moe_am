// CPU-only parameterized-K routing; matching is copied from the frozen native core.
// Native model routing is unchanged; K controls prediction candidates only.
// The fixed-width reduction follows NumPy's eight-accumulator pairwise order:
// numpy/_core/src/umath/loops_utils.h.src (BSD-3-Clause), not a new statistic.
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstring>
#include <optional>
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

namespace rolling_two_complete_native {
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


// Additional request metadata borrows existing Tensor storage. No current
// request's future trace is registered: online values arrive only at commit.
struct ValueSpan {
    std::string id;
    int64_t begin=0,length=0;
    Tensor attention,ffn;  // undefined for self/same-document history
};
struct OnlineValues {
    std::array<Tensor,26> attention,ffn;
};
struct WriteArea {
    std::vector<py::array> owners;
    std::array<float*,2> keys{};
    std::array<uint8_t*,2> valid{},zero{};
    int64_t capacity=0;
    explicit WriteArea(const py::tuple& values) {
        if(values.size()!=6) throw std::invalid_argument("Expected two existing keys, validity and zero masks");
        owners.reserve(6);
        for(size_t i=0;i<6;++i) {
            auto value=py::cast<py::array>(values[i]);
            if(!(value.flags() & py::array::c_style) || !value.writeable())
                throw std::invalid_argument("Online publication arrays must be writable and contiguous");
            if(i<2) {
                if(!value.dtype().is(py::dtype::of<float>()) || value.ndim()!=2 || value.shape(1)!=E)
                    throw std::invalid_argument("Expected original FP32 online keys");
                if(i==0) capacity=value.shape(0);
                else if(value.shape(0)!=capacity) throw std::invalid_argument("Online row counts differ");
            } else if(!value.dtype().is(py::dtype::of<bool>()) || value.ndim()!=1 || value.shape(0)!=capacity)
                throw std::invalid_argument("Expected original online boolean masks");
            owners.push_back(std::move(value));
        }
        for(int i=0;i<2;++i) {
            keys[i]=static_cast<float*>(owners[i].mutable_data());
            valid[i]=static_cast<uint8_t*>(owners[2+i].mutable_data());
            zero[i]=static_cast<uint8_t*>(owners[4+i].mutable_data());
        }
    }
};
struct CompleteResult {
    Match match;
    Tensor state,ids,selected_m,selected_a;
    std::string candidate_id,reason;
    int64_t candidate_step=-1,raw=0;
    float score=0;
    bool selected=false;
};
class CompleteMatcher : public Matcher {
protected:
    std::vector<ValueSpan> spans_;
    std::vector<int64_t> ends_;
    std::array<OnlineValues,64> online_values_;
    std::unordered_map<int,WriteArea> writes_;
    std::string request_id_;
    int64_t capacity_=0,published_=0,allowed_count_=0;
    uint32_t predicted_=0;
    bool bound_=false,closed_=false;
public:
    using Matcher::Matcher;
    void bind_history(const std::string& request_id,const std::vector<std::string>& ids,
            const std::vector<int64_t>& lengths,const std::vector<bool>& allowed,
            const std::vector<std::optional<Tensor>>& attention,
            const std::vector<std::optional<Tensor>>& ffn,int64_t allowed_count,int64_t capacity) {
        if(bound_ || closed_ || ids.size()!=lengths.size() || ids.size()!=allowed.size() ||
                ids.size()!=attention.size() || ids.size()!=ffn.size() || capacity!=64 || request_id.empty())
            throw std::invalid_argument("Invalid one-time historical value registration");
        int64_t offset=0,count=0;
        spans_.reserve(ids.size());ends_.reserve(ids.size());
        for(size_t i=0;i<ids.size();++i) {
            if(ids[i].empty() || (i && ids[i-1]>=ids[i]) || lengths[i]<0 || lengths[i]>64)
                throw std::invalid_argument("History coordinates must use sorted unique IDs and real decode lengths");
            if(allowed[i] != bool(attention[i]) || allowed[i] != bool(ffn[i]))
                throw std::invalid_argument("Excluded raw trajectories must not be exposed to native prediction");
            Tensor a,m;
            if(allowed[i]) {
                a=*attention[i];m=*ffn[i];
                if(a.device().type()!=at::kCPU || m.device().type()!=at::kCPU ||
                        a.scalar_type()!=at::kBFloat16 || m.scalar_type()!=at::kBFloat16 ||
                        a.dim()!=3 || m.dim()!=3 || a.size(0)!=lengths[i] || m.size(0)!=lengths[i] ||
                        a.size(1)<27 || m.size(1)<26 || a.size(2)!=2048 || m.size(2)!=2048 || ids[i]==request_id)
                    throw std::invalid_argument("Expected eligible original CPU BF16 branch trajectories");
                count+=std::max<int64_t>(0,lengths[i]-1);
            }
            spans_.push_back(ValueSpan{ids[i],offset,lengths[i],a,m});
            offset+=std::max<int64_t>(0,lengths[i]-1);ends_.push_back(offset);
        }
        if(count!=allowed_count) throw std::invalid_argument("Historical identity mask and value spans differ");
        request_id_=request_id;allowed_count_=allowed_count;capacity_=capacity;bound_=true;
    }
    void bind_online(int id,py::tuple values) {
        if(closed_ || id<2 || id>26 || writes_.count(id))
            throw std::invalid_argument("Invalid or duplicate online target registration");
        WriteArea area(values);
        if(area.capacity!=64) throw std::invalid_argument("Existing online capacity must remain64");
        writes_.emplace(id,std::move(area));
    }
    void publish_completed(int64_t step,const std::vector<Tensor>& attention,const std::vector<Tensor>& ffn) {
        if(!bound_ || closed_ || step!=published_ || step>=capacity_ || attention.size()!=26 || ffn.size()!=26 ||
                predicted_!=((uint32_t(1)<<25)-1))
            throw std::invalid_argument("Cannot register incomplete, duplicate or future true Token");
        for(int i=0;i<26;++i) {
            cpu_bf16(attention[i],"completed attention");cpu_bf16(ffn[i],"completed FFN");
        }
        for(int i=0;i<26;++i) {
            online_values_[step].attention[i]=attention[i];online_values_[step].ffn[i]=ffn[i];
        }
        ++published_;predicted_=0;
    }
    CompleteResult first_complete(int id,const Tensor& a,const Tensor& m,const Tensor& z,int64_t step) {
        c10::InferenceMode inference;
        if(!bound_ || closed_ || step!=published_ || step<0 || step>=capacity_ || id<2 || id>26 ||
                (predicted_ & (uint32_t(1)<<(id-2))) || writes_.size()!=25)
            throw std::invalid_argument("Expected one causal complete E0 prediction");
        CompleteResult result;result.match=Matcher::match(id,a,m,step);
        for(int i=0;i<2;++i) if(!result.match.valid[i]) {
            result.reason=result.match.zero[i]?"zero_query":"nonfinite_query";break;
        }
        result.raw=allowed_count_+std::max<int64_t>(0,step-1);
        int selected_area=-1;int64_t selected_index=-1;
        std::pair<std::string,int64_t> coordinate;
        if(result.reason.empty()) for(int area=0;area<2;++area) {
            const auto& winner=result.match.winners[area];if(winner.index<0) continue;
            std::pair<std::string,int64_t> candidate;
            if(area==0) {
                auto it=std::upper_bound(ends_.begin(),ends_.end(),winner.index);
                if(it==ends_.end()) throw std::runtime_error("Native winner exceeds canonical history coordinates");
                const auto& span=spans_[it-ends_.begin()];
                if(!span.attention.defined() || !span.ffn.defined())
                    throw std::runtime_error("Excluded historical record reached prediction");
                candidate={span.id,winner.index-span.begin+1};
            } else {
                if(winner.index<1 || winner.index>=step || winner.index>=published_)
                    throw std::runtime_error("Unpublished online history reached prediction");
                candidate={request_id_,winner.index};
            }
            if(selected_area<0 || winner.score>result.score || (winner.score==result.score && candidate<coordinate)) {
                selected_area=area;selected_index=winner.index;coordinate=std::move(candidate);result.score=winner.score;
            }
        }
        if(result.reason.empty() && selected_area<0)
            result.reason=result.raw==0?"no_history":"no_valid_candidate";
        Tensor selected_m=z,selected_a=z;
        if(selected_area>=0) {
            if(selected_area==0) {
                auto it=std::upper_bound(ends_.begin(),ends_.end(),selected_index);
                const auto& span=spans_[it-ends_.begin()];
                selected_m=span.ffn.select(0,coordinate.second).select(0,id-1);
                selected_a=span.attention.select(0,coordinate.second).select(0,id);
            } else {
                selected_m=online_values_[selected_index].ffn[id-1];
                selected_a=online_values_[selected_index].attention[id-1];
            }
        }
        bool finite;std::tie(result.state,result.ids,finite)=Matcher::route(id,z,selected_m,selected_a,selected_area>=0);
        if(!finite) {result.reason="nonfinite_composed_state";selected_area=-1;}
        if(selected_area>=0) {
            result.selected=true;result.candidate_id=coordinate.first;result.candidate_step=coordinate.second;
            result.selected_m=selected_m;result.selected_a=selected_a;
        }
        if(result.ids.numel()!=6 || result.ids.scalar_type()!=at::kLong)
            throw std::runtime_error("Prediction routing returned invalid Top-K shape");
        const auto* ids=result.ids.const_data_ptr<int64_t>();uint64_t seen=0;
        for(int i=0;i<6;++i) {
            if(ids[i]<0 || ids[i]>=64 || (seen & (uint64_t(1)<<ids[i])))
                throw std::runtime_error("Prediction routing returned invalid Top-K IDs");
            seen|=uint64_t(1)<<ids[i];
        }
        if(step>=1) {
            auto& out=writes_.at(id);const float* keys=result.match.keys.const_data_ptr<float>();
            for(int i=0;i<2;++i) {
                std::memcpy(out.keys[i]+step*E,keys+i*E,E*sizeof(float));
                out.valid[i][step]=result.match.valid[i];out.zero[i][step]=result.match.zero[i];
            }
        }
        predicted_|=uint32_t(1)<<(id-2);
        return result;
    }
    void close_values() {
        if(closed_) return;
        for(auto& token:online_values_) for(int i=0;i<26;++i) {
            token.attention[i]=Tensor();token.ffn[i]=Tensor();
        }
        for(auto& span:spans_) {span.attention=Tensor();span.ffn=Tensor();}
        closed_=true;
    }
    py::dict metadata_summary() const {
        py::dict result;
        result["offline_spans"]=spans_.size();result["offline_tensor_handles"]=
            std::count_if(spans_.begin(),spans_.end(),[](const ValueSpan& v){return v.attention.defined();})*2;
        result["online_token_capacity"]=64;result["online_handle_capacity"]=64*52;
        result["published_tokens"]=published_;result["online_tensor_handles"]=closed_?0:published_*52;
        result["native_metadata_capacity_bytes"]=sizeof(CompleteMatcher)+spans_.capacity()*sizeof(ValueSpan)+
            ends_.capacity()*sizeof(int64_t)+writes_.size()*sizeof(WriteArea)+writes_.size()*6*sizeof(py::array);
        result["metadata_bytes_are_estimate_not_rss_peak"]=true;
        result["new_tensor_payload_bytes"]=0;result["new_gpu_storage_bytes"]=0;
        return result;
    }
};

py::dict complete_result_dict(CompleteResult&& result,bool audit) {
    py::dict out;py::list ids;
    const auto* p=result.ids.const_data_ptr<int64_t>();for(int i=0;i<6;++i) ids.append(p[i]);
    out["ids"]=std::move(ids);out["state"]=result.state;
    if(result.selected) {
        py::dict coordinate;coordinate["request_id"]=result.candidate_id;coordinate["decode_step"]=result.candidate_step;
        out["candidate"]=std::move(coordinate);out["score"]=result.score;
    } else {out["candidate"]=py::none();out["score"]=py::none();}
    out["fallback_reason"]=result.reason.empty()?py::object(py::none()):py::object(py::str(result.reason));
    out["raw_candidates"]=result.raw;out["valid_candidates"]=result.match.valid_candidates;
    out["mode"]="local_cpu_gamma";out["trigger"]="E0";
    if(audit) {
        out["query_keys"]=result.match.keys;out["query_valid"]=result.match.valid;out["query_zero"]=result.match.zero;
        out["winners"]=result.match.winners;
        out["selected_values"]=result.selected?py::make_tuple(result.selected_m,result.selected_a):py::tuple();
    }
    return out;
}



// Move existing rolling control/value selection across one GIL-free entry.
// Mathematical Matcher::match/route above remain byte-for-byte unchanged.
struct RollingHop {
    int layer=0;
    Match match;
    Tensor state,m,a;
    std::string candidate_id,reason;
    int64_t candidate_step=-1,raw=0;
    float score=0;
    bool selected=false,matched=true;
};
struct RollingResult {
    std::array<RollingHop,2> hops;
    Tensor ids;
    int packet=0;
    int failed_hop=0;
};
class RollingTwoMatcher : public CompleteMatcher {
    std::array<std::array<Tensor,2>,64> first_values_;
    bool first_real_seen_=false;
    uint32_t delivered_=0;
    int64_t audit_matches_=0,audit_routes_=0,audit_chains_=0,audit_maintenance_=0;

    RollingHop lookup(int id,const Tensor& a,const Tensor& m,int64_t step,bool audit) {
        RollingHop result;result.layer=id;
        if(audit) ++audit_matches_;
        result.match=Matcher::match(id,a,m,step);
        result.raw=allowed_count_+std::max<int64_t>(0,step-1);
        for(int i=0;i<2;++i) if(!result.match.valid[i]) {
            result.reason=result.match.zero[i]?"zero_query":"nonfinite_query";break;
        }
        int selected_area=-1;int64_t selected_index=-1;
        std::pair<std::string,int64_t> coordinate;
        if(result.reason.empty()) for(int area=0;area<2;++area) {
            const auto& winner=result.match.winners[area];if(winner.index<0) continue;
            std::pair<std::string,int64_t> candidate;
            if(area==0) {
                auto it=std::upper_bound(ends_.begin(),ends_.end(),winner.index);
                if(it==ends_.end()) throw std::runtime_error("Rolling winner exceeds canonical historical coordinates");
                const auto& span=spans_[it-ends_.begin()];
                if(!span.attention.defined() || !span.ffn.defined())
                    throw std::runtime_error("Excluded raw history reached rolling lookup");
                candidate={span.id,winner.index-span.begin+1};
            } else {
                if(winner.index<1 || winner.index>=step || winner.index>=published_)
                    throw std::runtime_error("Unpublished true online output reached rolling lookup");
                candidate={request_id_,winner.index};
            }
            if(selected_area<0 || winner.score>result.score || (winner.score==result.score && candidate<coordinate)) {
                selected_area=area;selected_index=winner.index;coordinate=std::move(candidate);result.score=winner.score;
            }
        }
        if(result.reason.empty() && selected_area<0)
            result.reason=result.raw==0?"no_history":"no_valid_candidate";
        if(selected_area>=0) {
            if(selected_area==0) {
                auto it=std::upper_bound(ends_.begin(),ends_.end(),selected_index);
                const auto& span=spans_[it-ends_.begin()];
                result.m=span.ffn.select(0,coordinate.second).select(0,id-1);
                result.a=span.attention.select(0,coordinate.second).select(0,id);
            } else if(id==1) {
                // Preserve the ORIGINAL FirstLayerRequest online value source,
                // which may be a different view/storage from inner's m0/a1.
                result.m=first_values_[selected_index][0];result.a=first_values_[selected_index][1];
            } else {
                result.m=online_values_[selected_index].ffn[id-1];
                result.a=online_values_[selected_index].attention[id-1];
            }
            result.selected=true;result.candidate_id=coordinate.first;result.candidate_step=coordinate.second;
        }
        return result;
    }
    void fail_composition(RollingHop& hop,const Tensor& prefix) {
        hop.state=prefix;hop.reason="nonfinite_composed_state";hop.selected=false;
        hop.m=Tensor();hop.a=Tensor();hop.candidate_id.clear();hop.candidate_step=-1;
    }
    void validate_step(int id,int64_t step) const {
        if(!bound_ || closed_ || step!=published_ || step<0 || step>=capacity_ || id<1 || id>26 || writes_.size()!=26)
            throw std::invalid_argument("Expected one causal rolling source packet");
        const bool seen=id==1?first_real_seen_:bool(predicted_ & (uint32_t(1)<<(id-2)));
        if(seen) throw std::invalid_argument("Real rolling source packet was published twice");
    }
    void publish_real(int id,int64_t step,const Match& match) {
        if(step>=1) {
            auto& out=writes_.at(id);const auto* keys=match.keys.const_data_ptr<float>();
            for(int i=0;i<2;++i) {
                std::memcpy(out.keys[i]+step*E,keys+i*E,E*sizeof(float));
                out.valid[i][step]=match.valid[i];out.zero[i][step]=match.zero[i];
            }
        }
        if(id==1) first_real_seen_=true;
        else predicted_|=uint32_t(1)<<(id-2);
    }
public:
    using CompleteMatcher::CompleteMatcher;
    void bind_online(int id,py::tuple values) {
        if(closed_ || id<1 || id>26 || writes_.count(id))
            throw std::invalid_argument("Invalid or duplicate rolling online layer");
        WriteArea area(values);
        if(area.capacity!=64) throw std::invalid_argument("Existing online capacity must remain64");
        writes_.emplace(id,std::move(area));
    }
    RollingResult chain_complete(int packet,const Tensor& query_a,const Tensor& query_m,
                                 const Tensor& z,int64_t step,bool audit) {
        c10::InferenceMode inference;cpu_bf16(z,"real rolling source residual");
        validate_step(packet,step);
        if(packet>25 || (delivered_ & (uint32_t(1)<<(packet-1))))
            throw std::invalid_argument("Expected one previously undelivered two-hop target");
        if(audit) ++audit_chains_;
        RollingResult result;result.packet=packet;
        auto& first=result.hops[0];first=lookup(packet,query_a,query_m,step,audit);first.state=z;
        if(first.selected) {
            first.state=(z+first.m)+first.a;
            if(!at::isfinite(first.state).all().item<bool>()) fail_composition(first,z);
        }
        // Only this first, true-source query may populate unpublished keys.
        // No estimated second-hop key is ever written to the online banks.
        publish_real(packet,step,first.match);
        // The old first-hop function drops its key Tensor before hop2. Retain
        // it only for separate audit, never add a quiet-path key workspace.
        if(!audit) first.match.keys=Tensor();
        auto& last=result.hops[1];const int target=packet+1;
        if(!first.selected) {
            result.failed_hop=1;last.layer=target;last.matched=false;
            last.reason="first_hop_"+first.reason;last.raw=first.raw;
            if(audit) ++audit_routes_;
            bool finite;std::tie(last.state,result.ids,finite)=Matcher::route(target,first.state,first.state,first.state,false);
        } else {
            last=lookup(target,first.a,first.m,step,audit);
            if(audit) ++audit_routes_;
            bool finite;std::tie(last.state,result.ids,finite)=Matcher::route(target,first.state,
                last.selected?last.m:first.state,last.selected?last.a:first.state,last.selected);
            if(!finite) fail_composition(last,first.state);
            if(!last.selected) result.failed_hop=2;
        }
        if(result.ids.scalar_type()!=at::kLong || result.ids.numel()!=6)
            throw std::runtime_error("Rolling final router must return ranked6 CPU IDs");
        const auto* ids=result.ids.const_data_ptr<int64_t>();uint64_t seen=0;
        for(int i=0;i<6;++i) {
            if(ids[i]<0 || ids[i]>=64 || (seen & (uint64_t(1)<<ids[i])))
                throw std::runtime_error("Rolling final router returned invalid ranked6 IDs");
            seen|=uint64_t(1)<<ids[i];
        }
        delivered_|=uint32_t(1)<<(target-2);return result;
    }
    Match maintain_real(int packet,const Tensor& a,const Tensor& m,int64_t step,bool audit) {
        c10::InferenceMode inference;validate_step(packet,step);
        if(packet!=26 || delivered_!=((uint32_t(1)<<25)-1))
            throw std::invalid_argument("Final real query maintenance follows all25 predictions");
        if(audit) {++audit_maintenance_;++audit_matches_;}
        Match matched=Matcher::match(packet,a,m,step);publish_real(packet,step,matched);return matched;
    }
    void publish_completed(int64_t step,const std::vector<Tensor>& a,const std::vector<Tensor>& m,
                           const Tensor& first_m0,const Tensor& first_a1) {
        if(!first_real_seen_ || delivered_!=((uint32_t(1)<<25)-1))
            throw std::invalid_argument("Rolling commit requires source0 and every delivered target");
        cpu_bf16(first_m0,"completed first-bank m0");cpu_bf16(first_a1,"completed first-bank a1");
        CompleteMatcher::publish_completed(step,a,m);
        first_values_[step][0]=first_m0;first_values_[step][1]=first_a1;
        first_real_seen_=false;delivered_=0;
    }
    void close_values() {
        CompleteMatcher::close_values();
        for(auto& values:first_values_) {values[0]=Tensor();values[1]=Tensor();}
    }
    py::dict metadata_summary() const {
        py::dict result=CompleteMatcher::metadata_summary();
        result["extra_first_bank_handle_capacity"]=128;
        result["first_bank_online_handles"]=closed_?0:published_*2;
        result["rolling_online_handle_capacity"]=64*54;
        result["rolling_total_published_handles"]=closed_?0:published_*54;
        result["rolling_metadata_capacity_bytes_estimate"]=sizeof(RollingTwoMatcher)+spans_.capacity()*sizeof(ValueSpan)+
            ends_.capacity()*sizeof(int64_t)+writes_.size()*sizeof(WriteArea)+writes_.size()*6*sizeof(py::array);
        result["new_history_keys_or_values_copied"]=false;
        result["actual_audit_match_calls"]=audit_matches_;result["actual_audit_route_calls"]=audit_routes_;
        result["actual_audit_chain_calls"]=audit_chains_;result["actual_audit_maintenance_calls"]=audit_maintenance_;
        result["audit_counter_scope"]="Only actual audit=True calls; no quiet counters";
        return result;
    }
};

py::dict rolling_hop_dict(const RollingHop& hop) {
    py::dict out;out["layer"]=hop.layer;
    if(hop.selected) {
        py::dict candidate;candidate["request_id"]=hop.candidate_id;candidate["decode_step"]=hop.candidate_step;
        out["candidate"]=std::move(candidate);out["score"]=hop.score;
    } else {out["candidate"]=py::none();out["score"]=py::none();}
    out["fallback_reason"]=hop.reason.empty()?py::object(py::none()):py::object(py::str(hop.reason));
    out["raw_candidates"]=hop.raw;out["valid_candidates"]=hop.matched?hop.match.valid_candidates:0;
    out["matched"]=hop.matched;return out;
}
py::dict rolling_result_dict(RollingResult&& result,bool audit) {
    const auto& first=result.hops[0];const auto& last=result.hops[1];auto out=rolling_hop_dict(last);
    out.attr("pop")("layer");out.attr("pop")("matched");
    py::list ids;const auto* p=result.ids.const_data_ptr<int64_t>();for(int i=0;i<6;++i) ids.append(p[i]);
    out["ids"]=std::move(ids);out["state"]=last.state;
    out["mode"]="local_cpu_gamma_twoahead";out["trigger"]="E0";
    out["target_layer"]=result.packet+1;out["source_layer"]=result.packet-1;
    out["distance"]=2;out["max_lead"]=2;
    const auto middle=rolling_hop_dict(first);
    out["intermediate_candidate"]=middle["candidate"];out["intermediate_fallback_reason"]=middle["fallback_reason"];
    out["hop_records"]=py::make_tuple(middle,rolling_hop_dict(last));
    out["failed_hop"]=result.failed_hop?py::object(py::int_(result.failed_hop)):py::object(py::none());
    if(audit) {
        out["intermediate_states"]=py::make_tuple(first.state);out["intermediate_state"]=first.state;
        py::tuple keys(2),valid(2),zero(2),pairs(2);
        for(int i=0;i<2;++i) {
            const auto& hop=result.hops[i];
            if(hop.matched) {keys[i]=hop.match.keys;valid[i]=py::cast(hop.match.valid);zero[i]=py::cast(hop.match.zero);}
            else {keys[i]=py::none();valid[i]=py::none();zero[i]=py::none();}
            pairs[i]=hop.selected?py::make_tuple(hop.m,hop.a):py::tuple();
        }
        out["hop_query_keys"]=std::move(keys);out["hop_query_valid"]=std::move(valid);
        out["hop_query_zero"]=std::move(zero);out["hop_selected_values"]=std::move(pairs);
    }
    return out;
}

}  // namespace rolling_two_complete_native
using namespace rolling_two_complete_native;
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
    py::class_<Matcher>(m,"ReferenceMatcher")
        .def(py::init<const std::string&,const std::string&,int>())
        .def("add_layer",&Matcher::add_layer)
        .def("match",&Matcher::match,py::call_guard<py::gil_scoped_release>())
        .def("route",&Matcher::route,py::call_guard<py::gil_scoped_release>());

    py::class_<CompleteMatcher,Matcher>(m,"FirstCompleteReference")
        .def(py::init<const std::string&,const std::string&,int>())
        .def("bind_history",&CompleteMatcher::bind_history)
        .def("bind_online",&CompleteMatcher::bind_online)
        .def("publish_completed",&CompleteMatcher::publish_completed)
        .def("close_values",&CompleteMatcher::close_values)
        .def("metadata_summary",&CompleteMatcher::metadata_summary)
        .def("first_complete",[](CompleteMatcher& self,int id,const Tensor& a,const Tensor& m,
                                  const Tensor& z,int64_t step,bool audit) {
            CompleteResult result;
            { py::gil_scoped_release release;result=self.first_complete(id,a,m,z,step); }
            return complete_result_dict(std::move(result),audit);
        },py::arg("target"),py::arg("query_a"),py::arg("query_m"),py::arg("z"),
          py::arg("step"),py::arg("audit")=false);

    py::class_<RollingTwoMatcher,CompleteMatcher>(m,"Matcher")
        .def(py::init<const std::string&,const std::string&,int>())
        .def("bind_online",&RollingTwoMatcher::bind_online)
        .def("publish_completed",&RollingTwoMatcher::publish_completed)
        .def("close_values",&RollingTwoMatcher::close_values)
        .def("metadata_summary",&RollingTwoMatcher::metadata_summary)
        .def("chain_complete",[](RollingTwoMatcher& self,int packet,const Tensor& a,const Tensor& m,
                                 const Tensor& z,int64_t step,bool audit) {
            RollingResult result;
            {py::gil_scoped_release release;result=self.chain_complete(packet,a,m,z,step,audit);}
            return rolling_result_dict(std::move(result),audit);
        },py::arg("packet"),py::arg("query_a"),py::arg("query_m"),py::arg("z"),
          py::arg("step"),py::arg("audit")=false)
        .def("maintain_real",[](RollingTwoMatcher& self,int packet,const Tensor& a,const Tensor& m,
                               int64_t step,bool audit) {
            Match matched;
            {py::gil_scoped_release release;matched=self.maintain_real(packet,a,m,step,audit);}
            if(audit) return py::object(py::cast(matched));
            return py::object(py::none());
        },py::arg("packet"),py::arg("query_a"),py::arg("query_m"),py::arg("step"),py::arg("audit")=false);
}
