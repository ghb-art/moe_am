"""CPU Direct predictor with an additional strict full-population p75 policy.

The original six ranked IDs remain the accuracy output. Only the additional
p75 candidates drive the new prefetch policy. Importing this module never
loads Torch, builds an extension, runs a predictor or allocates a history.
"""
from pathlib import Path
import importlib.util
import os

NAME='moe_cpu_direct_p75_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('cpu_direct_compose_finite.cpp')
BASE_HELPER=Path(__file__).with_name('cpu_direct_compose_finite.py')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_prefetch_p75_24g_v1/native')
REFERENCES={BASE_SOURCE:'06a537939200b1c3fe7d736f9055bcff05052ff14bd056b7579323317003ef20',
            BASE_HELPER:'f54c0c409d1301fa3369b9739c78a6d5376a547bbb58ab664cdc5f4517d403f9'}
CFLAGS=('-O2','-g0','-ffp-contract=off')
OLD_NAMESPACE='direct_compose_finite_native'
NEW_NAMESPACE='direct_p75_native'
POLICY='full64_FP32_softmax_linear_p75_strict_gt'

POLICY_SOURCE=r'''
// The same final router softmax supplies both original Top6 and this policy.
// This is a percentile of all64 probabilities, not a fixed Top16 selection.
namespace direct_p75_policy {
struct Result {
    std::vector<int64_t> ids;
    std::vector<float> scores;
    float threshold=0;
};
Result select(const Tensor& probabilities) {
    c10::InferenceMode inference;
    if(probabilities.device().type()!=at::kCPU || probabilities.scalar_type()!=at::kFloat ||
            probabilities.layout()!=at::kStrided || probabilities.numel()!=64 ||
            !probabilities.is_contiguous() || probabilities.is_neg() || probabilities.is_conj())
        throw std::invalid_argument("p75 requires the full contiguous CPU FP32[64] softmax scores");
    if(!route_finite_native::all_finite(probabilities))
        throw std::invalid_argument("p75 scores must be finite");
    Tensor flat=probabilities.reshape({64});
    // Same FP32 linear quantile as torch.quantile(flat,.75,interpolation='linear').
    // The ordinary final router was already evaluated once; no Gate is repeated.
    Tensor quantile=at::quantile(flat,0.75,std::nullopt,false,"linear");
    Result result;result.threshold=quantile.item<float>();
    const auto* scores=flat.const_data_ptr<float>();
    std::array<int64_t,64> order;
    for(int64_t i=0;i<64;++i) order[i]=i;
    std::sort(order.begin(),order.end(),[&](int64_t a,int64_t b) {
        return scores[a]>scores[b] || (scores[a]==scores[b] && a<b);
    });
    result.ids.reserve(64);result.scores.reserve(64);
    for(const int64_t id:order) if(scores[id]>result.threshold) {
        result.ids.push_back(id);result.scores.push_back(scores[id]);
    }
    return result;
}
void append(py::dict& out,const Result& result) {
    py::list ids,scores;
    for(size_t i=0;i<result.ids.size();++i) {ids.append(result.ids[i]);scores.append(result.scores[i]);}
    out["p75_ids"]=std::move(ids);out["p75_scores"]=std::move(scores);
    out["p75_threshold"]=result.threshold;out["p75_population"]=64;
    out["p75_percentile"]=75;out["p75_interpolation"]="linear";
    out["p75_threshold_dtype"]="float32";out["p75_strict"]=true;
    out["p75_ranking"]="score_descending_then_expert_id_ascending";
}
} // namespace direct_p75_policy

'''
OLD_RESULT='struct DirectResult {CompleteResult complete;std::vector<Tensor> path;};'
NEW_RESULT='struct DirectResult {CompleteResult complete;std::vector<Tensor> path;Tensor router_probabilities;direct_p75_policy::Result p75;};'
OLD_ROUTE_CALL='        std::tie(result.state,result.ids,std::ignore)=Matcher::route(id,state,state,state,false);'
NEW_ROUTE_CALL='''        std::tie(result.state,result.ids,std::ignore,output.router_probabilities)=Matcher::route_full(id,state,state,state,false);
        output.p75=direct_p75_policy::select(output.router_probabilities);'''
OLD_DICT='    out["mode"]="direct_local_cpu_gamma";out["trigger"]="real_source_attention_E0";'
NEW_DICT=OLD_DICT+'''
    direct_p75_policy::append(out,output.p75);
    if(audit) out["router_probabilities"]=output.router_probabilities.reshape({64});'''
BINDING='''
    m.def("strict_p75",[](const Tensor& probabilities) {
        direct_p75_policy::Result result;
        {py::gil_scoped_release release;result=direct_p75_policy::select(probabilities);}
        py::dict out;direct_p75_policy::append(out,result);return out;
    },py::arg("probabilities"));
'''


def require(ok,message):
    if not ok:raise RuntimeError(message)


def _route_source(original):
    begin=original.index('    std::tuple<Tensor,Tensor,bool> route(')
    end=original.index('\n    }\n};',begin)+len('\n    }')
    return original[begin:end]


def _changes(original):
    route=_route_source(original)
    full=route.replace('std::tuple<Tensor,Tensor,bool> route(',
        'std::tuple<Tensor,Tensor,bool,Tensor> route_full(',1)
    before='return {state,std::get<1>(selected).reshape({top_k_}),finite};'
    after='return {state,std::get<1>(selected).reshape({top_k_}),finite,probability};'
    require(full.count(before)==1,'Original router must return its actual Top6')
    full=full.replace(before,after,1)
    anchor='// Only borrowed path handles and counters are added; all raw arrays/weights'
    binding_anchor='    // Explicit CPU contracts only; production route calls the same predicate.'
    return ((route,route+'\n'+full),(anchor,POLICY_SOURCE+anchor),(OLD_RESULT,NEW_RESULT),
        (OLD_ROUTE_CALL,NEW_ROUTE_CALL),(OLD_DICT,NEW_DICT),(binding_anchor,BINDING+'\n'+binding_anchor))


def expected_source():
    from .common import sha_file
    from . import cpu_direct_compose_finite as baseline
    baseline.verify_source()
    require(all(sha_file(path)==wanted for path,wanted in REFERENCES.items()),'Frozen compose-finite source changed')
    original=BASE_SOURCE.read_text();require(original.count(OLD_NAMESPACE)==3 and NEW_NAMESPACE not in original,
        'Expected three original namespace spellings')
    changed=original;changes=_changes(original)
    for before,after in changes:
        require(changed.count(before)==1,'Expected one exact p75 integration anchor')
        changed=changed.replace(before,after,1)
    changed=changed.replace(OLD_NAMESPACE,NEW_NAMESPACE)
    restored=changed.replace(NEW_NAMESPACE,OLD_NAMESPACE)
    for before,after in reversed(changes):
        require(restored.count(after)==1,'Expected one reversible p75 integration')
        restored=restored.replace(after,before,1)
    require(restored==original,'p75 changed original matching/BF16/history/Top6 mathematics')
    return changed


def verify_source():
    require(SOURCE.read_text()==expected_source(),'Direct p75 source differs from exact derivative')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,sha_file,now
    verify_source();require(not torch.cuda.is_initialized(),'p75 compilation is CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);before=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=list(CFLAGS),extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(before)
    files=list(directory.glob(NAME+'*.so'));require(len(files)==1 and not torch.cuda.is_initialized(),'Expected one CPU p75 extension')
    value=dict(passed=True,torch=torch.__version__,cflags=list(CFLAGS),cuda_initialized=False,
        sources={str(path):sha_file(path) for path in (*REFERENCES,SOURCE,Path(__file__))},
        base_source_sha256=REFERENCES[BASE_SOURCE],base_helper_sha256=REFERENCES[BASE_HELPER],
        source_sha256=sha_file(SOURCE),extension=str(files[0]),extension_sha256=sha_file(files[0]),
        policy=POLICY,original_ranked_Top6_preserved=True,additional_Gate_evaluations=0,
        threshold_definition='torch.quantile(full64_FP32_softmax,.75,interpolation=linear); strictly greater',
        storage_scope='One shared original history/Gate/key bank; additional CPU quantile scratch and result metadata, not zero CPU overhead',at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();value=read_json(directory/'build.json');artifact=Path(value['extension']).resolve()
    require(value['passed'] and value['cuda_initialized'] is False and value['torch']==torch.__version__
        and value['cflags']==list(CFLAGS) and value['policy']==POLICY and value['original_ranked_Top6_preserved']
        and value['additional_Gate_evaluations']==0 and artifact.parent==directory and artifact.name.startswith(NAME)
        and artifact.suffix=='.so' and value['source_sha256']==sha_file(SOURCE)
        and value['base_source_sha256']==REFERENCES[BASE_SOURCE] and value['base_helper_sha256']==REFERENCES[BASE_HELPER]
        and set(value['sources'])=={str(path) for path in (*REFERENCES,SOURCE,Path(__file__))}
        and all(sha_file(path)==wanted for path,wanted in value['sources'].items())
        and sha_file(artifact)==value['extension_sha256'],'Actual p75 binary/source/policy identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def make_history(base,lead,*,module=None,finite=None):
    from .cpu_direct_complete import make_history as original
    return original(base,lead,module=load() if module is None else module,finite=finite)
