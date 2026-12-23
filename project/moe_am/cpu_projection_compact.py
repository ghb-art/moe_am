"""Optional exact CPU query preparation with fewer temporary tensors.

Matching, reduction, ATen linear shape, final Gate, weights and history remain
the sealed score-ranked matcher. Only FP32 query*gamma preparation changes.
No build, Torch import, allocation or installation happens on import.
"""
from pathlib import Path
import importlib.util
import os

NAME='moe_cpu_projection_compact_v1'
BASE_SOURCE=Path(__file__).with_name('oneahead_top3_kernel.cpp')
BASE_SHA256='bb192cb30f1dc55849a467997a658f4387dbc8fbf1c583cf09897659460ca3a6'
SOURCE=Path(__file__).with_suffix('.cpp')
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_prefetch_fused_grid_v1/cpu_projection_compact')

OLD_PROJECTION='''        Tensor rows=at::stack({a.reshape({2048}),m.reshape({2048})});
        Tensor projected=at::linear(rows.to(at::kFloat)*layer.gamma.to(at::kFloat),layer.weight);'''
NEW_PROJECTION='''        Tensor projected=compact_project_impl(a,m,layer.gamma,layer.weight);'''

HELPERS='''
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
'''
EXPORTS='''    m.def("project_reference",&reference_project,py::call_guard<py::gil_scoped_release>());
    m.def("project_compact",&compact_project,py::call_guard<py::gil_scoped_release>());
'''


def expected_source():
    from .common import sha_file
    if sha_file(BASE_SOURCE)!=BASE_SHA256:
        raise ValueError('Sealed ranked matcher source changed')
    original=BASE_SOURCE.read_text()
    if original.count(OLD_PROJECTION)!=1 or original.count('struct Area {')!=1:
        raise ValueError('Exact projection rewrite boundary differs')
    result=original.replace('top3_native','compact_projection_native')
    result=result.replace('struct Area {',HELPERS+'\nstruct Area {',1)
    result=result.replace(OLD_PROJECTION,NEW_PROJECTION,1)
    result=result.replace('PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {',
                          'PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {\n'+EXPORTS,1)
    return result


def verify_source():
    if SOURCE.read_text()!=expected_source():
        raise ValueError('Compact projection changes exceed the declared temporary preparation')


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    verify_source()
    if torch.cuda.is_initialized():raise RuntimeError('CPU-only compilation required')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('CPU extension output differs')
    value=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),
               sealed_base_sha256=BASE_SHA256,extension=str(files[0]),extension_sha256=sha_file(files[0]),
               cuda_initialized=False,cflags=['-O2','-g0','-ffp-contract=off'],at=now())
    atomic_json(directory/'build.json',value);return value


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();directory=Path(directory).resolve();receipt=read_json(directory/'build.json')
    artifact=Path(receipt['extension']).resolve()
    if (not receipt.get('passed') or receipt['torch']!=torch.__version__
            or receipt['source_sha256']!=sha_file(SOURCE)
            or receipt['sealed_base_sha256']!=BASE_SHA256 or receipt['cuda_initialized'] is not False
            or artifact.parent!=directory or receipt['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Compiled compact projection identity differs')
    spec=importlib.util.spec_from_file_location(NAME,artifact)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def install(history,module):
    """Set only the next requests' native implementation; no history copies."""
    from .cpu_klook_core import _ConfiguredModule
    history.native_module=_ConfiguredModule(module,6)


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('build','verify'))
    parser.add_argument('--build-dir',type=Path,default=DEFAULT_BUILD);args=parser.parse_args()
    value=build(args.build_dir) if args.command=='build' else verify_source()
    print(json.dumps(value))
