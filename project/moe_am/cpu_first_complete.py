"""Opt-in complete first prediction in one CPU native entry.

The exact compact match and ranked gamma router are retained verbatim. Only
Python winner/value resolution and unpublished-key writes move into their
GIL-free native caller. Actor, reveal, real residual, D2H and true-token commit
remain the existing implementation. No build or installation occurs on import.
"""
from pathlib import Path
import importlib.util
import os

from .cpu_borrowed_inputs import BorrowedNativeCpuRequest

NAME = 'moe_cpu_first_complete_v1'
SOURCE = Path(__file__).with_suffix('.cpp')
BASE_SOURCE = Path(__file__).with_name('cpu_projection_compact.cpp')
DEFAULT_BUILD = Path('/opt/moe/data/execution/deepseek_first_complete_cpu_v1/native')

CPP_EXTRA = r'''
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
'''

CPP_EXPORT = r'''
    py::class_<CompleteMatcher,Matcher>(m,"Matcher")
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
'''


def expected_source():
    from .cpu_projection_compact import verify_source
    verify_source()
    original = BASE_SOURCE.read_text()
    marker = '}  // namespace compact_projection_native'
    if original.count(marker) != 1 or original.count('py::class_<Matcher>(m,"Matcher")') != 1:
        raise ValueError('Sealed compact native boundaries differ')
    result = original.replace('#include <array>', '#include <algorithm>\n#include <cstring>\n#include <optional>\n#include <array>', 1)
    result = result.replace(marker, CPP_EXTRA + '\n' + marker, 1)
    result = result.replace('compact_projection_native', 'first_complete_native')
    result = result.replace('py::class_<Matcher>(m,"Matcher")', 'py::class_<Matcher>(m,"ReferenceMatcher")', 1)
    index = result.rfind('}')
    return result[:index] + CPP_EXPORT + result[index:]


def verify_source():
    if SOURCE.read_text() != expected_source():
        raise ValueError('Complete-first native changes exceed the declared exact extension')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension, BuildExtension
    from .common import atomic_json, now, sha_file
    verify_source()
    if torch.cuda.is_initialized():
        raise RuntimeError('First-complete compilation must remain CPU-only')
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME, packages=[], py_modules=[], ext_modules=[CppExtension(NAME, [str(SOURCE)],
            extra_compile_args=['-O2', '-g0', '-ffp-contract=off'], extra_link_args=['-ldl'])],
            cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext', '--build-lib', str(directory), '--build-temp', str(directory/'objects')])
    finally:
        os.chdir(previous)
    files = list(directory.glob(NAME+'*.so'))
    if len(files) != 1 or torch.cuda.is_initialized():
        raise RuntimeError('Expected one CPU-built first-complete extension')
    result = dict(passed=True, torch=torch.__version__, source_sha256=sha_file(SOURCE),
                  base_source_sha256=sha_file(BASE_SOURCE), extension=str(files[0]),
                  extension_sha256=sha_file(files[0]), cuda_initialized=False,
                  cflags=['-O2', '-g0', '-ffp-contract=off'], at=now())
    atomic_json(directory/'build.json', result)
    return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json, sha_file
    verify_source(); directory = Path(directory).resolve(); receipt = read_json(directory/'build.json')
    artifact = Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt.get('torch') != torch.__version__
            or receipt.get('source_sha256') != sha_file(SOURCE)
            or receipt.get('base_source_sha256') != sha_file(BASE_SOURCE)
            or receipt.get('cuda_initialized') is not False or artifact.parent != directory
            or receipt.get('extension_sha256') != sha_file(artifact)):
        raise ValueError('Compiled first-complete identity differs')
    spec = importlib.util.spec_from_file_location(NAME, artifact)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class FirstCompleteHistory:
    """A shared-reference factory; no extra history, weights or keys."""
    def __init__(self, base, module):
        from .cpu_klook_core import _ConfiguredModule
        if tuple(base.layers) != tuple(range(2, 27)) or base.capacity != 64:
            raise ValueError('Complete-first requires the fixed 25-target, 64-Token protocol')
        self.base = base
        self.native_module = _ConfiguredModule(module, 6)
        self.prefetch_k = 6
        ids = tuple(sorted(base.records))
        lengths = []
        cursor = 0
        for rid in ids:
            row = base.records[rid]
            length = int(row['a'].shape[0])
            if (str(row['id']) != rid or not 0 <= length <= 64
                    or int(row['ffn'].shape[0]) != length):
                raise ValueError('History uses inconsistent actual decode lengths')
            for u in range(1, length):
                if cursor >= len(base.coordinates) or tuple(base.coordinates[cursor]) != (rid, u):
                    raise ValueError('History coordinate order differs from native value spans')
                cursor += 1
            lengths.append(length)
        if cursor != len(base.coordinates):
            raise ValueError('History contains noncanonical coordinates')
        self.record_ids, self.record_lengths = ids, tuple(lengths)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def for_request(self, record, *, audit=False):
        return FirstCompleteRequest(self, record, audit=audit)

    def inventory(self):
        return dict(history_shared=True, original_records=len(self.record_ids),
                    original_candidate_rows=len(self.coordinates), layers=len(self.layers),
                    online_capacity=self.capacity, online_handle_capacity=64*52,
                    added_tensor_payload_bytes=0, added_gpu_storage_bytes=0,
                    metadata_note='ID/spans and borrowed Tensor handles; actual native capacity in request.metadata_summary()',
                    no_current_future_value_registration=True)


class FirstCompleteRequest(BorrowedNativeCpuRequest):
    def __init__(self, history, record, *, audit=False):
        super().__init__(history, record, audit=audit)
        self.poisoned = False
        allowed, attention, ffn = [], [], []
        for rid in history.record_ids:
            source = history.records[rid]
            keep = rid != self.ref['id'] and source['document_group'] != self.ref['document_group']
            allowed.append(keep)
            # Never expose the current request or its same-source future values.
            attention.append(source['a'] if keep else None)
            ffn.append(source['ffn'] if keep else None)
        self.native.bind_history(self.ref['id'], history.record_ids, history.record_lengths,
                                 allowed, attention, ffn, self.allowed_count, history.capacity)
        for target in history.layers:
            part = self.online[target]
            self.native.bind_online(target, (part['a'][0], part['old'][0], part['a'][1],
                                            part['old'][1], part['a'][2], part['old'][2]))

    def begin_token(self, step):
        if self.poisoned:
            raise RuntimeError('Complete-first request publication failed; abandon worker')
        return super().begin_token(step)

    def first(self, layer, z):
        required = (('a', layer-1), ('ffn', layer-2))
        if (self.poisoned or self.closed or self.step is None or layer not in self.bank.layers
                or layer in self.predicted or any(key not in self.current for key in required)):
            raise ValueError('Expected one causal E0 prediction')
        self._cpu_vector(z)
        z = self._borrow(z, 'residual')
        result = self.native.first_complete(layer, self.current[required[0]],
                    self.current[required[1]], z, self.step, self.return_audit)
        self.predicted.add(layer)
        if self.return_audit:
            import numpy as np
            result['query_keys'] = result['query_keys'].numpy().copy()
            result['query_valid'] = np.asarray(result['query_valid'], dtype=bool)
            result['query_zero'] = np.asarray(result['query_zero'], dtype=bool)
        return result

    predict = first

    def commit_token(self):
        from .cpu_prefetch_core import CpuRequest
        if self.poisoned:
            raise RuntimeError('Complete-first request publication failed; abandon worker')
        step, values = self.step, self.current
        # Resolve at call time so the existing optional finite-batch install
        # remains authoritative. Its causal checks/masks/publication are intact.
        CpuRequest.commit_token(self)
        try:
            self.native.publish_completed(step, [values['a', i] for i in range(1, 27)],
                                          [values['ffn', i] for i in range(26)])
        except BaseException:
            self.poisoned = True
            raise

    finish_token = commit_token

    def metadata_summary(self):
        return self.native.metadata_summary()

    def end_request(self):
        super().end_request()
        self.native.close_values()


def make_history(base, *, module=None):
    return FirstCompleteHistory(base, module if module is not None else load())


if __name__ == '__main__':
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args()
    print(json.dumps(build(args.build_dir) if args.command == 'build' else verify_source()))
