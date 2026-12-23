"""Optional single-native-entry ORIGINAL rolling two-hop CPU prediction.

This is source preparation only. It preserves the two different layer Gates,
each hop's own paired winner, BF16 rounding, original banks and true commits.
No direct one-row approximation, intermediate Gate, CUDA work or import action.
Actual build/full50/quiet/model validation must precede any scientific claim.
"""
from pathlib import Path
import importlib.util
import os

from .prefetch_multihop_core import MultiHopRequest

NAME='moe_cpu_twohop_complete_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('cpu_first_complete.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_twohop_complete_cpu_v1/native')

CPP_EXTRA=r'''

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
'''

CPP_EXPORT=r'''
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
'''


def expected_source():
    from .cpu_first_complete import verify_source as verify_first
    verify_first();original=BASE_SOURCE.read_text()
    access='class CompleteMatcher : public Matcher {\n'
    marker='}  // namespace first_complete_native'
    exported='py::class_<CompleteMatcher,Matcher>(m,"Matcher")'
    if original.count(access)!=1 or original.count(marker)!=1 or original.count(exported)!=1:
        raise ValueError('Frozen FirstComplete extension boundaries differ')
    result=original.replace(access,access+'protected:\n',1)
    result=result.replace(marker,CPP_EXTRA+'\n'+marker,1)
    result=result.replace('first_complete_native','rolling_two_complete_native')
    result=result.replace(exported,'py::class_<CompleteMatcher,Matcher>(m,"FirstCompleteReference")',1)
    index=result.rfind('}')
    return result[:index]+CPP_EXPORT+result[index:]


def verify_source():
    if SOURCE.read_text()!=expected_source():
        raise ValueError('Rolling D2 native source differs from the declared exact extension')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    verify_source()
    if torch.cuda.is_initialized():raise RuntimeError('Rolling D2 build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Invalid rolling D2 CPU extension build')
    value=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),
        base_source_sha256=sha_file(BASE_SOURCE),extension=str(files[0]),extension_sha256=sha_file(files[0]),
        cuda_initialized=False,cflags=['-O2','-g0','-ffp-contract=off'],at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();value=read_json(directory/'build.json')
    artifact=Path(value['extension']).resolve()
    if (not value['passed'] or value['torch']!=torch.__version__ or value['cuda_initialized'] is not False
            or value['source_sha256']!=sha_file(SOURCE) or value['base_source_sha256']!=sha_file(BASE_SOURCE)
            or artifact.parent!=directory or value['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Compiled rolling D2 identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class RollingTwoHistory:
    """Borrow both ORIGINAL D2 banks; do not rebuild or copy historical data."""
    max_lead=2
    def __init__(self,original,module):
        from .cpu_first_complete import FirstCompleteHistory
        if original.max_lead!=2 or original.first.base is not original.base:
            raise ValueError('Expected the existing true rolling D2 history and shared first-layer bank')
        self.original,self.base,self.first,self.module=original,original.base,original.first,module
        self.identity=FirstCompleteHistory(self.base,module)
        if tuple(self.base.layers)!=tuple(range(2,27)) or self.base.capacity!=64:
            raise ValueError('Expected original physical targets2..26 and64-Token history')

    def for_request(self,record,*,audit=False):return RollingTwoRequest(self,record,audit=audit)

    def inventory(self):
        return dict(mechanism='original_two_hop_rolling_one_native_entry',max_lead=2,
            original_normal_key_bank_shared=True,original_first_layer_key_bank_shared=True,
            history_rows=len(self.base.coordinates),online_capacity=64,online_handle_capacity=64*54,
            added_history_key_or_value_payload_bytes=0,added_gpu_storage_bytes=0,
            native_metadata='Original offline raw spans plus54 borrowed true handles/committed Token; actual capacity in request.metadata_summary()',
            intermediate_Gate=False,direct_one_row_method=False)


class RollingTwoRequest(MultiHopRequest):
    def __init__(self,history,record,*,audit=False):
        import numpy as np
        from .cpu_native_core import _area
        from .first_layer_prefetch_core import area
        # Preserve real reveal, dense/source0 boundaries and both original
        # commit paths. Their temporary native matchers are released below.
        super().__init__(history,record,audit=audit)
        self.native=history.module.Matcher(*history.base.numpy_blas,6)
        for layer in history.base.layers:
            gamma,weight=history.base.gate.layers[layer]
            part=self.inner.online[layer]
            self.native.add_layer(layer,gamma,weight,_area(history.base.keys[layer],self.inner.allowed),
                                  _area(part,part['value_a']))
            self.native.bind_online(layer,(part['a'][0],part['old'][0],part['a'][1],part['old'][1],part['a'][2],part['old'][2]))
        first=self.first_layer
        if not np.array_equal(first.allowed,self.inner.allowed):
            raise ValueError('First and normal banks have different request/group eligibility')
        self.native.add_layer(1,*history.base.gate.layers[1],area(history.first.keys,first.allowed),
                              area(first.online,first.online['value_a']))
        part=first.online
        self.native.bind_online(1,(part['a'][0],part['old'][0],part['a'][1],part['old'][1],part['a'][2],part['old'][2]))
        allowed=[];attention=[];ffn=[]
        for rid in history.identity.record_ids:
            source=history.base.records[rid]
            keep=rid!=self.ref['id'] and source['document_group']!=self.ref['document_group']
            allowed.append(keep);attention.append(source['a'] if keep else None);ffn.append(source['ffn'] if keep else None)
        self.native.bind_history(self.ref['id'],history.identity.record_ids,history.identity.record_lengths,
            allowed,attention,ffn,self.inner.allowed_count,history.base.capacity)
        # One native owner shares the SAME existing arrays from both banks.
        # No unused original native matcher is retained for the request.
        self.inner.native=self.first_layer.native=self.native
        self.poisoned=False

    def begin_token(self,step):
        if self.poisoned:raise RuntimeError('Rolling native publication failed; abandon worker')
        return super().begin_token(step)

    def advance(self,packet,z):
        if (self.poisoned or self._chain_open or self._chain_incomplete or type(packet) is not int
                or packet!=self.next_packet or not 1<=packet<=26):
            raise ValueError('Missing, incomplete or out-of-order real D2 source packet')
        self.inner._cpu_vector(z)
        if packet==1:
            current=self.first_layer.current
            if not {'a0','e'}<=current.keys():raise ValueError('Source0 requires real a0 and embedding')
            qa,qm=current['a0'],current['e']
        else:
            current=self.inner.current;required=(('a',packet-1),('ffn',packet-2))
            if any(key not in current for key in required):raise ValueError('Missing actual rolling source query')
            qa,qm=(current[key] for key in required)
        self.next_packet+=1;self._chain_open=True;complete=False
        try:
            if packet==26:
                self.native.maintain_real(packet,qa,qm,self.inner.step,self.audit)
                self.inner.predicted.add(packet)
            else:
                value=self.native.chain_complete(packet,qa,qm,z,self.inner.step,self.audit)
                if packet==1:self.first_layer.predicted=True
                else:self.inner.predicted.add(packet)
                target=packet+1
                if target in self.delivered:raise ValueError('Duplicate rolling target prediction')
                self.delivered.add(target);yield value
            complete=True
        finally:
            self._chain_open=False
            if not complete:self._chain_incomplete=True

    def finish_token(self):
        if self.poisoned:raise RuntimeError('Rolling native publication failed; abandon worker')
        step=self.inner.step;current=self.inner.current;first=self.first_layer.current
        try:
            super().finish_token()
            self.native.publish_completed(step,[current['a',i] for i in range(1,27)],
                [current['ffn',i] for i in range(26)],first['m0'],first['a1'])
        except BaseException:
            self.poisoned=True;raise

    def metadata_summary(self):return self.native.metadata_summary()

    def end_request(self):
        result=super().end_request();self.native.close_values();return result


def make_history(original,*,module=None):
    if getattr(original,'max_lead',None)!=2:
        raise ValueError('Only the existing true rolling D2 history is supported')
    return RollingTwoHistory(original,module if module is not None else load())


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','verify'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    print(json.dumps(build(args.build_dir) if args.command=='build' else verify_source()))
