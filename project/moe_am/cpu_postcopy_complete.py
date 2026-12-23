"""Optional CPU-only post-D2H packet core, not installed into any actor.

The original Python FIFO and Copier remain outside this core. A future live
bridge MUST perform the original CachedLease checks before and after D2H,
then invoke postcopy_predict. This module never waits for GPU work, starts a
thread, changes a hook, or builds on import. Actual full50 and live validation
are still required; source/host tests alone establish no numerical or speed
claim.
"""
from pathlib import Path
import importlib.util
import os

from .cpu_first_complete import FirstCompleteHistory,FirstCompleteRequest

NAME='moe_cpu_postcopy_complete_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('cpu_first_complete.cpp')
FINITE_SOURCE=Path(__file__).with_name('cpu_finite_commit.cpp')
RESIDUAL_SOURCE=Path(__file__).with_name('prefetch_residual_native.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_postcopy_complete_cpu_v1/native')


CPP_EXTRA=r'''

// Borrow the existing CPU input store. Only rows whose original D2H operation
// and post-wait lease check have completed may be consumed by this interface.
// No native worker, queue, staging Tensor, key bank or Gate copy is added.
class PostcopyMatcher : public CompleteMatcher {
    Tensor input_store_,real_state_;
    std::array<std::array<uint8_t*,2>,25> value_flags_{};
    int64_t active_step_=-1;
    int next_target_=2;
    bool input_bound_=false,poisoned_=false;
    int64_t audit_predictions_=0,audit_residual_=0,audit_first_=0;
    int64_t audit_finish_=0,audit_finite_batches_=0,audit_finite_vectors_=0;
    int64_t audit_real_inputs_=0;

    Tensor row(int64_t step,int offset) const {
        return input_store_.select(0,step).select(0,offset);
    }
    void active(int64_t step) const {
        if(!input_bound_ || poisoned_ || closed_ || !bound_ || step!=active_step_ || step!=published_)
            throw std::invalid_argument("Expected an active causal postcopy Token");
    }
public:
    using CompleteMatcher::CompleteMatcher;
    void bind_input_store(const Tensor& storage) {
        if(input_bound_ || closed_ || !bound_ || published_ || predicted_ || writes_.size()!=25 ||
                storage.device().type()!=at::kCPU || storage.scalar_type()!=at::kBFloat16 ||
                storage.sizes()!=at::IntArrayRef({64,77,2048}) || !storage.is_contiguous() ||
                storage.is_neg() || storage.is_conj() || storage.requires_grad() || storage.storage_offset()!=0 ||
                storage.storage().nbytes()!=64*77*2048*sizeof(c10::BFloat16))
            throw std::invalid_argument("Expected the original dedicated CPU BF16[64,77,2048] input store");
        // Reuse owners already registered by Matcher::add_layer; only400
        // bytes of pointer metadata are added, never another mask/index bank.
        for(int target=2;target<=26;++target) {
            auto& area=layers_.at(target).online;
            if(area.capacity!=64 || !area.owners[4].writeable() || !area.owners[5].writeable())
                throw std::invalid_argument("Original online value masks must remain writable64-row arrays");
            value_flags_[target-2][0]=static_cast<uint8_t*>(area.owners[4].mutable_data());
            value_flags_[target-2][1]=static_cast<uint8_t*>(area.owners[5].mutable_data());
        }
        input_store_=storage;input_bound_=true;
    }
    void begin_token(int64_t step) {
        if(!input_bound_ || poisoned_ || closed_ || !bound_ || active_step_>=0 ||
                step!=published_ || step<0 || step>=capacity_ || predicted_)
            throw std::invalid_argument("Postcopy requires consecutive complete Tokens");
        active_step_=step;next_target_=2;real_state_=Tensor();
    }
    CompleteResult postcopy_predict(int64_t step,int target,bool audit) {
        c10::InferenceMode inference;active(step);
        if(target!=next_target_ || target<2 || target>26)
            throw std::invalid_argument("Postcopy target is missing, duplicated or out of order");
        try {
            const int offset=3*(target-2),position=target-2;
            Tensor m=row(step,offset),a=row(step,offset+1),out=row(step,offset+2);
            // Existing52 handle slots double as unpublished true storage.
            // published_ and all existing key/value masks still exclude them.
            online_values_[step].ffn[position]=m;
            online_values_[step].attention[position]=a;
            real_state_=residual_native::accept(target,m,a,
                target==2?std::optional<Tensor>():std::optional<Tensor>(real_state_),
                target==2?std::optional<Tensor>(out):std::optional<Tensor>(),
                target==2?std::optional<Tensor>():std::optional<Tensor>(out));
            if(audit) {++audit_predictions_;++audit_residual_;++audit_first_;audit_real_inputs_+=target==2?3:2;}
            // The original complete math, candidate/tie rules and key writes
            // are untouched. Only true query a/m enter the unpublished row.
            auto result=CompleteMatcher::first_complete(target,a,m,real_state_,step);
            ++next_target_;return result;
        } catch(...) {poisoned_=true;throw;}
    }
    std::vector<bool> finish_token(int64_t step,bool audit) {
        c10::InferenceMode inference;active(step);
        if(next_target_!=27 || predicted_!=((uint32_t(1)<<25)-1))
            throw std::invalid_argument("Cannot commit incomplete postcopy true branches");
        try {
            online_values_[step].ffn[25]=row(step,75);
            online_values_[step].attention[25]=row(step,76);
            std::vector<bool> flags;
            if(step>=1) {
                std::vector<Tensor> values;values.reserve(50);
                for(int target=2;target<=26;++target) {
                    values.push_back(online_values_[step].attention[target-1]);
                    values.push_back(online_values_[step].ffn[target-1]);
                }
                // Exact existing BF16 exponent check, once per completeToken.
                flags=finite_commit_native::finite_batch(values);
                for(int target=2;target<=26;++target) {
                    value_flags_[target-2][0][step]=flags[2*(target-2)];
                    value_flags_[target-2][1][step]=flags[2*(target-2)+1];
                }
                if(audit) {++audit_finite_batches_;audit_finite_vectors_+=50;}
            }
            // The original registration implementation validates every one
            // of52 true handles. Its vectors are metadata, never Tensor data.
            const auto& token=online_values_[step];
            CompleteMatcher::publish_completed(step,
                std::vector<Tensor>(token.attention.begin(),token.attention.end()),
                std::vector<Tensor>(token.ffn.begin(),token.ffn.end()));
            active_step_=-1;next_target_=2;real_state_=Tensor();
            if(audit) {++audit_finish_;audit_real_inputs_+=2;}
            return audit?flags:std::vector<bool>();
        } catch(...) {poisoned_=true;throw;}
    }
    void end_request() {
        if(poisoned_ || active_step_>=0 || predicted_)
            throw std::runtime_error("Postcopy CPU state is incomplete; abandon worker after transport drain");
        CompleteMatcher::close_values();input_store_=Tensor();real_state_=Tensor();input_bound_=false;
    }
    Tensor real_state() const {return real_state_;}
    std::vector<Tensor> true_values(int64_t step) const {
        if(closed_ || step<0 || step>=published_)
            throw std::invalid_argument("Only fully committed true Token values may be inspected");
        std::vector<Tensor> values;values.reserve(52);
        for(int i=0;i<26;++i) {values.push_back(online_values_[step].attention[i]);values.push_back(online_values_[step].ffn[i]);}
        return values;
    }
    py::dict metadata_summary() const {
        auto result=CompleteMatcher::metadata_summary();
        result["active_step"]=active_step_;result["next_target"]=next_target_;result["poisoned"]=poisoned_;
        result["input_store_bound"]=input_bound_;result["borrowed_input_store_tensor_handles"]=input_store_.defined()?1:0;
        result["input_store_bytes"]=input_store_.defined()?input_store_.storage().nbytes():0;
        result["input_store_payload_shared"]=true;result["additional_value_flag_pointer_bytes"]=sizeof(value_flags_);
        result["postcopy_native_metadata_bytes_estimate"]=sizeof(PostcopyMatcher)+spans_.capacity()*sizeof(ValueSpan)+
            ends_.capacity()*sizeof(int64_t)+writes_.size()*sizeof(WriteArea)+writes_.size()*6*sizeof(py::array);
        result["actual_audit_postcopy_calls"]=audit_predictions_;result["actual_audit_residual_calls"]=audit_residual_;
        result["actual_audit_first_complete_calls"]=audit_first_;result["actual_audit_finish_calls"]=audit_finish_;
        result["actual_audit_finite_batches"]=audit_finite_batches_;result["actual_audit_finite_vectors"]=audit_finite_vectors_;
        result["actual_audit_real_input_vectors"]=audit_real_inputs_;
        result["audit_counter_scope"]="Actual audit=True calls only; quiet does not count";
        return result;
    }
};
'''

CPP_EXPORT=r'''
    py::class_<PostcopyMatcher,CompleteMatcher>(m,"Matcher")
        .def(py::init<const std::string&,const std::string&,int>())
        .def("bind_input_store",&PostcopyMatcher::bind_input_store)
        .def("begin_token",&PostcopyMatcher::begin_token)
        .def("postcopy_predict",[](PostcopyMatcher& self,int64_t step,int target,bool audit) {
            CompleteResult result;
            {py::gil_scoped_release release;result=self.postcopy_predict(step,target,audit);}
            auto out=complete_result_dict(std::move(result),audit);
            if(audit) out["real_state"]=self.real_state();
            return out;
        },py::arg("step"),py::arg("target"),py::arg("audit")=false)
        .def("finish_token",&PostcopyMatcher::finish_token,py::call_guard<py::gil_scoped_release>(),
             py::arg("step"),py::arg("audit")=false)
        .def("end_request",&PostcopyMatcher::end_request)
        .def("true_values",&PostcopyMatcher::true_values)
        .def("metadata_summary",&PostcopyMatcher::metadata_summary);
'''


def _namespace(path,name):
    text=path.read_text();start=text.index('namespace '+name+' {')
    end=text.index('PYBIND11_MODULE(',start)
    return text[start:end]


def expected_source():
    from .cpu_first_complete import verify_source
    verify_source();original=BASE_SOURCE.read_text()
    if (original.count('class Matcher {\n    void*')!=1
            or original.count('class CompleteMatcher : public Matcher {\n    std::vector')!=1
            or original.count('py::class_<CompleteMatcher,Matcher>(m,"Matcher")')!=1):
        raise ValueError('Frozen FirstComplete source boundaries differ')
    result=original.replace('class Matcher {\n    void*','class Matcher {\nprotected:\n    void*',1)
    result=result.replace('class CompleteMatcher : public Matcher {\n    std::vector',
        'class CompleteMatcher : public Matcher {\nprotected:\n    std::vector',1)
    # Borrow exact verified CPU mathematical functions, not Python callbacks
    # to old shared libraries from inside a nominally single native call.
    extra=_namespace(FINITE_SOURCE,'finite_commit_native')+_namespace(RESIDUAL_SOURCE,'residual_native')
    marker='namespace first_complete_native {'
    result=result.replace(marker,extra+'\n'+marker,1)
    result=result.replace('}  // namespace first_complete_native',CPP_EXTRA+'\n}  // namespace first_complete_native',1)
    result=result.replace('first_complete_native','postcopy_complete_native')
    result=result.replace('py::class_<CompleteMatcher,Matcher>(m,"Matcher")',
        'py::class_<CompleteMatcher,Matcher>(m,"FirstCompleteReference")',1)
    index=result.rfind('}');return result[:index]+CPP_EXPORT+result[index:]


def verify_source():
    if SOURCE.read_text()!=expected_source():raise ValueError('Postcopy derivation differs from exact declaration')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    verify_source()
    if torch.cuda.is_initialized():raise RuntimeError('Postcopy build must remain CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Expected one CPU-only postcopy extension')
    value=dict(passed=True,torch=torch.__version__,sources={str(p):sha_file(p) for p in (SOURCE,BASE_SOURCE,FINITE_SOURCE,RESIDUAL_SOURCE)},
        extension=str(files[0]),extension_sha256=sha_file(files[0]),cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();value=read_json(directory/'build.json');artifact=Path(value['extension']).resolve()
    if (not value['passed'] or value['torch']!=torch.__version__ or value['cuda_initialized'] is not False
            or any(sha_file(p)!=wanted for p,wanted in value['sources'].items()) or artifact.parent!=directory
            or value['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Postcopy compiled identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def validate_pool(pool):
    """Production binding only; CPU numerical tests exercise native geometry."""
    import torch
    value=getattr(pool,'storage',None)
    if (not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.dtype!=torch.bfloat16
            or tuple(value.shape)!=(64,77,2048) or not value.is_contiguous() or value.is_neg() or value.is_conj()
            or value.requires_grad or value.storage_offset()!=0 or value.untyped_storage().nbytes()!=64*77*2048*2
            or not value.is_pinned() or pool.max_steps!=64 or len(pool.packets)!=64*27):
        raise ValueError('Postcopy production adapter requires the original pinned input pool')
    return value


class PostcopyHistory(FirstCompleteHistory):
    """Lazy shared-bank factory; deliberately not an old actor drop-in."""
    def __init__(self,base,pool,module):
        super().__init__(base,module);validate_pool(pool);self.pool=pool
    def for_request(self,record,*,audit=False):return PostcopyRequest(self,record,audit=audit)
    def inventory(self):
        value=super().inventory();value.update(mechanism='post_D2H_real_residual_and_first_complete',
            original_python_FIFO=True,max_messages=8192,new_threads=0,new_data_queues=0,
            original_input_store_shared=True,post_D2H_lease_check_required=True,actor_integration_implemented=False,
            completed_values_native=True,Python_completed_entries='bounded lifecycle markers; no second true-vector dictionary')
        return value


class PostcopyRequest(FirstCompleteRequest):
    def __init__(self,history,record,*,audit=False):
        super().__init__(history,record,audit=audit);self.pool=history.pool;self.input_generation=self.pool.generation
        self.native.bind_input_store(validate_pool(self.pool))
    def _owned(self):
        if not self.pool.active or self.pool.generation!=self.input_generation:
            raise RuntimeError('Postcopy pool request generation changed before drain')
    def begin_token(self,step):
        self._owned();super().begin_token(step)
        try:self.native.begin_token(step)
        except BaseException:self.poisoned=True;raise
    def reveal(self,*args,**kwargs):raise RuntimeError('Postcopy requires the explicit completed-D2H packet interface')
    def first(self,*args,**kwargs):raise RuntimeError('Postcopy is not installed into the old actor automatically')
    predict=first
    def postcopy_predict(self,target):
        self._owned()
        if self.poisoned or self.closed or self.step is None or type(target) is not int or target in self.predicted:
            raise ValueError('Expected one active causal postcopy target')
        try:value=self.native.postcopy_predict(self.step,target,self.return_audit)
        except BaseException:self.poisoned=True;raise
        self.predicted.add(target)
        if self.return_audit:
            import numpy as np
            value['query_keys']=value['query_keys'].numpy().copy()
            value['query_valid']=np.asarray(value['query_valid'],dtype=bool);value['query_zero']=np.asarray(value['query_zero'],dtype=bool)
        return value
    def finish_token(self):
        from .common import check_lease
        self._owned();check_lease(self.bank.lease_path)
        if self.poisoned or self.step is None or self.predicted!=set(self.bank.layers):
            raise ValueError('Cannot commit incomplete postcopy Token')
        try:result=self.native.finish_token(self.step,self.return_audit)
        except BaseException:self.poisoned=True;raise
        self.completed.append(None);self.version+=1;self.step,self.current=None,{}
        return result
    commit_token=finish_token
    def end_request(self):
        from .cpu_prefetch_core import CpuRequest
        if self.poisoned:raise RuntimeError('Failed postcopy CPU state cannot be reused')
        self.native.end_request();return CpuRequest.end_request(self)


def make_history(base,pool,*,module=None):return PostcopyHistory(base,pool,module if module is not None else load())


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','verify'));parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD)
    args=parser.parse_args();print(json.dumps(build(args.build_dir) if args.command=='build' else verify_source()))
