"""One native entry for the sealed single-row Direct lookahead mathematics.

The original Direct key rebuild, true reveal/advance/whole-path commit and
retirement are reused. The fused entry resolves one row, performs its ordered
BF16 additions and calls only the final Gate. This module never installs an
actor, builds automatically, copies a history bank or initializes CUDA.
"""
from pathlib import Path
import importlib.util
import os

from .cpu_direct_lookahead import DirectRequest

NAME='moe_cpu_direct_complete_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('cpu_postcopy_finite.cpp')
COMPOSE_SOURCE=Path(__file__).with_name('cpu_direct_lookahead.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_direct_complete_cpu_v1/native')
REFERENCES={BASE_SOURCE:'db53498dbc32251d82b00cc7ed197ade26fb01104959787daedab6c005329eac',
    COMPOSE_SOURCE:'bf5cc89c193eb8d5f8164dbffc8c78181882f4a518e870ba83d5155a31db2bd7',
    Path(__file__).with_name('cpu_direct_lookahead.py'):'f516840e5953f01147df6348b4755f6b6fb263f8ebb1e263c7e9d801947792f4'}

OLD_PAIR=r'''        Tensor selected_m=z,selected_a=z;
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
'''
NEW_PATH=r'''        Tensor state=z;
        if(selected_area>=0) {
            output.path.reserve(2*(id-source));
            for(int layer=source;layer<id;++layer) {
                if(selected_area==0) {
                    auto it=std::upper_bound(ends_.begin(),ends_.end(),selected_index);
                    const auto& span=spans_[it-ends_.begin()];
                    output.path.push_back(span.ffn.select(0,coordinate.second).select(0,layer));
                    output.path.push_back(span.attention.select(0,coordinate.second).select(0,layer+1));
                } else {
                    output.path.push_back(online_values_[selected_index].ffn[layer]);
                    output.path.push_back(online_values_[selected_index].attention[layer]);
                }
            }
            if(audit) {++audit_compose_;audit_adds_+=output.path.size();}
            bool finite;
            std::tie(state,finite)=direct_complete_path_native::compose(z,output.path,std::nullopt);
            if(!finite) {result.reason="nonfinite_composed_state";selected_area=-1;output.path.clear();}
        }
        if(audit) ++audit_route_;
        std::tie(result.state,result.ids,std::ignore)=Matcher::route(id,state,state,state,false);
        if(selected_area>=0) {
            result.selected=true;result.candidate_id=coordinate.first;result.candidate_step=coordinate.second;
        }
'''

CPP_HEADER=r'''
// Only borrowed path handles and counters are added; all raw arrays/weights
// remain the one existing Direct bank. Online values use the original52 slots.
struct DirectResult {CompleteResult complete;std::vector<Tensor> path;};
class DirectCompleteMatcher : public CompleteMatcher {
    int lead_;
    int64_t audit_direct_=0,audit_match_=0,audit_compose_=0,audit_route_=0,audit_adds_=0;
    int64_t audit_publish_=0,audit_close_=0;
public:
    DirectCompleteMatcher(const std::string& path,const std::string& symbol,int k,int lead)
        :CompleteMatcher(path,symbol,k),lead_(lead) {
        if(k!=6 || lead<1 || lead>3) throw std::invalid_argument("DirectComplete requires ranked6 and lead1..3");
    }
'''
CPP_FOOTER=r'''
    void publish_direct(int64_t step,const std::vector<Tensor>& attention,
                        const std::vector<Tensor>& ffn,bool audit) {
        CompleteMatcher::publish_completed(step,attention,ffn);
        if(audit) ++audit_publish_;
    }
    void close_direct(bool audit) {
        const bool first=!closed_;CompleteMatcher::close_values();
        if(audit && first) ++audit_close_;
    }
    py::dict direct_metadata() const {
        auto result=CompleteMatcher::metadata_summary();
        const size_t extra=sizeof(DirectCompleteMatcher)-sizeof(CompleteMatcher);
        result["native_metadata_capacity_bytes"]=py::cast<size_t>(result["native_metadata_capacity_bytes"])+extra;
        result["direct_extra_scalar_metadata_bytes"]=extra;result["closed"]=closed_;
        result["direct_result_extra_metadata_bytes"]=sizeof(DirectResult)-sizeof(CompleteResult);
        result["direct_temporary_path_handle_bytes_max"]=6*sizeof(Tensor);
        result["direct_temporary_composer_handle_bytes_max"]=6*sizeof(Tensor);
        result["direct_temporary_composer_vector_header_bytes"]=sizeof(std::vector<Tensor>);
        result["direct_composer_BF16_output_bytes"]=2048*sizeof(c10::BFloat16);
        result["lead"]=lead_;result["actual_audit_direct_calls"]=audit_direct_;
        result["actual_audit_match_calls"]=audit_match_;result["actual_audit_compose_calls"]=audit_compose_;
        result["actual_audit_route_calls"]=audit_route_;result["actual_audit_bf16_additions"]=audit_adds_;
        result["actual_audit_publish_calls"]=audit_publish_;result["actual_audit_close_calls"]=audit_close_;
        result["audit_counter_scope"]="Actual audit=True entry/call sites only; quiet is not counted";
        result["direct_same_row"]=true;result["additional_history_payload_bytes"]=0;
        return result;
    }
};
py::dict direct_result_dict(DirectResult&& output,bool audit) {
    auto& value=output.complete;
    auto out=complete_result_dict(std::move(value),false);
    out["mode"]="direct_local_cpu_gamma";out["trigger"]="real_source_attention_E0";
    if(audit) {
        out["query_keys"]=value.match.keys;out["query_valid"]=value.match.valid;out["query_zero"]=value.match.zero;
        out["winners"]=value.match.winners;
        py::tuple path(output.path.size());
        for(size_t i=0;i<output.path.size();++i) path[i]=output.path[i];
        out["selected_values"]=std::move(path);
    }
    return out;
}
'''
CPP_EXPORT=r'''
    py::class_<DirectCompleteMatcher,CompleteMatcher>(m,"DirectMatcher")
        .def(py::init<const std::string&,const std::string&,int,int>())
        .def("publish_completed",&DirectCompleteMatcher::publish_direct,
             py::arg("step"),py::arg("attention"),py::arg("ffn"),py::arg("audit")=false)
        .def("close_values",&DirectCompleteMatcher::close_direct,py::arg("audit")=false)
        .def("metadata_summary",&DirectCompleteMatcher::direct_metadata)
        .def("direct_complete",[](DirectCompleteMatcher& self,int target,int source,const Tensor& a,
                                  const Tensor& m,const Tensor& z,int64_t step,bool audit) {
            DirectResult result;
            {py::gil_scoped_release release;result=self.direct_complete(target,source,a,m,z,step,audit);}
            return direct_result_dict(std::move(result),audit);
        },py::arg("target"),py::arg("source"),py::arg("query_a"),py::arg("query_m"),
          py::arg("real_z"),py::arg("step"),py::arg("audit")=false);
'''


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _replace(value,before,after):
    require(value.count(before)==1,'DirectComplete derivation boundary changed')
    return value.replace(before,after,1)


def _direct_function(original):
    start=original.index('    CompleteResult first_complete(')
    end=original.index('    void close_values()',start);function=original[start:end]
    edits=(
        ('CompleteResult first_complete(int id,const Tensor& a,const Tensor& m,const Tensor& z,int64_t step)',
         'DirectResult direct_complete(int id,int source,const Tensor& a,const Tensor& m,const Tensor& z,int64_t step,bool audit)'),
        ('if(!bound_ || closed_ || step!=published_',
         'if(source!=std::max(0,id-lead_) || !bound_ || closed_ || step!=published_'),
        ('        CompleteResult result;result.match=Matcher::match(id,a,m,step);',
         '        DirectResult output;auto& result=output.complete;\n        if(audit) {++audit_direct_;++audit_match_;}\n        result.match=Matcher::match(id,a,m,step);'),
        ('if(winner.index<0) continue;','if(winner.index<0 || !std::isfinite(winner.score)) continue;'),
        (OLD_PAIR,NEW_PATH),('        return result;\n','        return output;\n'))
    changed=function
    for before,after in edits:changed=_replace(changed,before,after)
    restored=changed
    for before,after in reversed(edits):restored=_replace(restored,after,before)
    require(restored==function,'DirectComplete changed more than declared signature/path/final-route/counters')
    return changed


def expected_source():
    from .common import sha_file
    from .cpu_postcopy_finite import verify_source as verify_base
    verify_base();require(all(sha_file(path)==wanted for path,wanted in REFERENCES.items()),'Frozen Direct/finite source changed')
    original=BASE_SOURCE.read_text();compose=COMPOSE_SOURCE.read_text()
    start=compose.index('namespace direct_lookahead_native {');end=compose.index('} // namespace direct_lookahead_native',start)
    path=compose[start:end+len('} // namespace direct_lookahead_native')]
    path=path.replace('direct_lookahead_native','direct_complete_path_native')
    extra=CPP_HEADER+_direct_function(original)+CPP_FOOTER
    changed=_replace(original,'namespace postcopy_finite_native {',path+'\n\nnamespace postcopy_finite_native {')
    changed=_replace(changed,'}  // namespace postcopy_finite_native',extra+'\n}  // namespace postcopy_finite_native')
    index=changed.rfind('}');changed=changed[:index]+CPP_EXPORT+changed[index:]
    changed=changed.replace('postcopy_finite_native','direct_complete_native')
    restored=changed.replace('direct_complete_native','postcopy_finite_native')
    restored=_replace(restored,path+'\n\n','');restored=_replace(restored,extra+'\n','');restored=_replace(restored,CPP_EXPORT,'')
    require(restored==original,'DirectComplete changed the base match/projection/route implementation')
    return changed


def verify_source():require(SOURCE.read_text()==expected_source(),'DirectComplete C++ differs from its exact declaration')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    verify_source();require(not torch.cuda.is_initialized(),'DirectComplete build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);before=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(before)
    files=list(directory.glob(NAME+'*.so'));require(len(files)==1 and not torch.cuda.is_initialized(),'Expected one CPU native output')
    value=dict(passed=True,torch=torch.__version__,sources={str(path):sha_file(path) for path in (*REFERENCES,SOURCE,Path(__file__))},
        extension=str(files[0]),extension_sha256=sha_file(files[0]),cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();value=read_json(directory/'build.json');artifact=Path(value['extension']).resolve()
    require(value['passed'] and value['cuda_initialized'] is False and value['torch']==torch.__version__
        and artifact.parent==directory and sha_file(artifact)==value['extension_sha256']
        and all(sha_file(path)==wanted for path,wanted in value['sources'].items()),'DirectComplete binary/source identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class _ConfiguredModule:
    def __init__(self,module,lead):self.module,self.lead=module,lead
    def Matcher(self,path,symbol):return self.module.DirectMatcher(path,symbol,6,self.lead)
    def __getattr__(self,name):return getattr(self.module,name)


class DirectCompleteHistory:
    def __init__(self,original,module):
        self.original,self.base,self.lead=original,original.base,original.lead
        self.native_module=_ConfiguredModule(module,self.lead)
        self.record_ids=tuple(sorted(self.records));self.record_lengths=tuple(len(self.records[rid]['a']) for rid in self.record_ids)
        expected=[(rid,u) for rid,n in zip(self.record_ids,self.record_lengths) for u in range(1,n)]
        require(expected==self.coordinates,'DirectComplete raw spans must use the original canonical coordinate order')
    def __getattr__(self,name):return getattr(self.original,name)
    def for_request(self,record,*,audit=False):return DirectCompleteRequest(self,record,audit=audit)
    def inventory(self):
        return dict(mechanism='same_Direct_math_one_native_entry',lead=self.lead,original_key_and_value_bank_shared=True,
            original_history_rows=len(self.coordinates),online_handle_capacity=64*52,
            additional_history_payload_bytes=0,additional_weight_payload_bytes=0,additional_GPU_storage_bytes=0,
            temporary_path_handles_max=6,composer_BF16_output_bytes=4096,
            metadata_scope='Native scalar and temporary handle sizes reported by request.metadata_summary; CPU RSS/peak must be measured, not inferred as zero')


def make_history(base,lead,*,module=None,finite=None):
    from .cpu_direct_lookahead import make_history as original
    return DirectCompleteHistory(original(base,lead,finite=finite),load() if module is None else module)


class DirectCompleteRequest(DirectRequest):
    def __init__(self,history,record,*,audit=False):
        super().__init__(history,record,audit=audit);self.poisoned=False
        allowed=[];attention=[];ffn=[]
        for rid in history.record_ids:
            source=history.records[rid];keep=rid!=self.ref['id'] and source['document_group']!=self.ref['document_group']
            allowed.append(keep);attention.append(source['a'] if keep else None);ffn.append(source['ffn'] if keep else None)
        self.native.bind_history(self.ref['id'],history.record_ids,history.record_lengths,allowed,attention,ffn,
            self.allowed_count,history.capacity)
        for target in history.layers:
            part=self.online[target]
            self.native.bind_online(target,(part['a'][0],part['old'][0],part['a'][1],part['old'][1],part['a'][2],part['old'][2]))
    def begin_token(self,step):
        if self.poisoned:raise RuntimeError('Native Direct publication failed; discard request')
        return super().begin_token(step)
    def _one(self,target,source,z,query_a,query_m):
        from .cpu_direct_lookahead import path_for
        if self.poisoned or target in self.predicted:raise RuntimeError('A direct target was predicted twice or failed')
        try:value=self.native.direct_complete(target,source,query_a,query_m,z,self.step,self.return_audit)
        except BaseException:self.poisoned=True;raise
        ids=value['ids']
        if len(ids)!=6 or len(set(ids))!=6 or any(type(i) is not int or not 0<=i<64 for i in ids):
            self.poisoned=True;raise ValueError('Direct prediction returned invalid ranked Top6')
        self.predicted.add(target)
        value.update(target_layer=target,source_layer=source,distance=target-source,max_lead=self.bank.lead,
            history_path=path_for(target,self.bank.lead),matching_calls=1,composition_backend='native')
        if self.return_audit:
            import numpy as np
            value['query_keys']=value['query_keys'].numpy().copy()
            value['query_valid']=np.asarray(value['query_valid'],dtype=bool);value['query_zero']=np.asarray(value['query_zero'],dtype=bool)
        return value
    def finish_token(self):
        if self.poisoned:raise RuntimeError('Native Direct publication failed; discard request')
        step,values=self.step,self.current
        super().finish_token()
        try:self.native.publish_completed(step,[values['a',i] for i in range(1,27)],
            [values['ffn',i] for i in range(26)],self.return_audit)
        except BaseException:self.poisoned=True;raise
    commit_token=finish_token
    def metadata_summary(self):return self.native.metadata_summary()
    def end_request(self):
        if self.poisoned or self.step is not None or self._open or self._broken or self._retired:
            raise RuntimeError('Native Direct cannot retire incomplete/failed state')
        self.native.close_values(self.return_audit)
        return super().end_request()
