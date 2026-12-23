"""Optional CUDA13 batch submission for the existing Event D2H Copier.

Source-only until explicitly built and tested by a later admitted stage. No
CUDA call, build, driver load, worker or allocation occurs on import. The
batch has no internal ordering guarantee; only independent copies are allowed.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util
import os

NAME='moe_cpu_input_batch_v1'
SOURCE=Path(__file__).with_suffix('.cpp')
BASE_SOURCE=Path(__file__).with_name('prefetch_input_event.cpp')
BASE_SHA256='e0b460fc3ad7bb3aaf12760e1e89470c4c4fa7cfb5f44abafafb687f7a8a72df'
DEFAULT_BUILD=Path('/opt/moe/data/execution/deepseek_input_batch_cpu_v1/native')
CUDA_INCLUDE=Path('/usr/local/lib/python3.12/site-packages/nvidia/cu13/include')
HEADER_SHA256={'cuda_runtime_api.h':'3f91d3f84f1aafb17cccc475803f9c489b6474f2a3bf0fbc75a5380821c966e0',
              'driver_types.h':'0bde4513292bbd80d4fa1d2ee0b605052246d5f128bb08ab69a442b942024517'}

CPP_DESCRIPTOR=r'''
// Host scalar metadata only. No Tensor payload, packing or staging storage.
static_assert(CUDART_VERSION==13000,"This optional ABI is pinned to CUDA13.0");
struct BatchDescriptor {
    std::array<void*,3> dsts{};
    std::array<const void*,3> srcs{};
    std::array<size_t,3> sizes{};
    size_t count=0;
    cudaMemcpyAttributes attrs{};
    size_t attrs_index=0;
};
static bool overlap(uintptr_t a,uintptr_t b) {
    if(a>UINTPTR_MAX-VectorBytes || b>UINTPTR_MAX-VectorBytes)
        throw std::invalid_argument("Batch input pointer extent overflow");
    return a<b+VectorBytes && b<a+VectorBytes;
}
static void independent(const BatchDescriptor& batch) {
    if(batch.count!=2 && batch.count!=3) throw std::invalid_argument("Expected two or three batch inputs");
    for(size_t i=0;i<batch.count;++i) {
        if(!batch.dsts[i] || !batch.srcs[i] || batch.sizes[i]!=VectorBytes)
            throw std::invalid_argument("Invalid batch pointer/4096-byte extent");
        for(size_t j=0;j<batch.count;++j) {
            if(overlap(reinterpret_cast<uintptr_t>(batch.dsts[i]),reinterpret_cast<uintptr_t>(batch.srcs[j])))
                throw std::invalid_argument("Batch destinations must not overlap sources");
            if(i!=j && (overlap(reinterpret_cast<uintptr_t>(batch.dsts[i]),reinterpret_cast<uintptr_t>(batch.dsts[j])) ||
                        overlap(reinterpret_cast<uintptr_t>(batch.srcs[i]),reinterpret_cast<uintptr_t>(batch.srcs[j]))))
                throw std::invalid_argument("Batch sources and destinations must be independent");
        }
    }
}
static BatchDescriptor describe(at::BFloat16* destination,const std::vector<Tensor>& sources) {
    BatchDescriptor batch;batch.count=sources.size();
    for(size_t i=0;i<batch.count && i<3;++i) {
        batch.dsts[i]=destination+i*Hidden;batch.srcs[i]=sources[i].const_data_ptr();batch.sizes[i]=VectorBytes;
    }
    batch.attrs.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
    batch.attrs.flags=0;independent(batch);return batch;
}
'''
CPP_COUNTER=r'''
    py::dict counters() {
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        if(!lock.owns_lock()) throw std::runtime_error("Read batch counters only after the CPU copier has drained");
        py::dict value;
        value["batch_api_calls"]=batch_api_calls_;
        value["logical_vectors_submitted"]=logical_vectors_;
        value["bytes_submitted"]=bytes_submitted_;
        value["completed_packets"]=completed_packets_;
        value["added_counter_metadata_bytes"]=sizeof(batch_api_calls_)*4;
        return value;
    }
'''
CPP_EXPORT=r'''
    module.def("cpu_abi",[]() {
        py::dict value;value["CUDART_VERSION"]=CUDART_VERSION;
        value["attrs_size"]=sizeof(cudaMemcpyAttributes);value["attrs_align"]=alignof(cudaMemcpyAttributes);
        value["srcAccessOrder_offset"]=offsetof(cudaMemcpyAttributes,srcAccessOrder);
        value["srcLocHint_offset"]=offsetof(cudaMemcpyAttributes,srcLocHint);
        value["dstLocHint_offset"]=offsetof(cudaMemcpyAttributes,dstLocHint);
        value["flags_offset"]=offsetof(cudaMemcpyAttributes,flags);
        value["stream_order"]=int(cudaMemcpySrcAccessOrderStream);
        value["descriptor_stack_bytes"]=sizeof(BatchDescriptor);value["new_Tensor_GPU_pinned_bytes"]=0;
        return value;
    });
    module.def("validate_cpu_ranges",[](const std::vector<uintptr_t>& dsts,const std::vector<uintptr_t>& srcs,
                                        const std::vector<size_t>& sizes) {
        if(dsts.size()!=srcs.size() || dsts.size()!=sizes.size() || (dsts.size()!=2 && dsts.size()!=3))
            throw std::invalid_argument("Expected equal two or three range metadata entries");
        BatchDescriptor batch;batch.count=dsts.size();
        for(size_t i=0;i<batch.count;++i) {
            batch.dsts[i]=reinterpret_cast<void*>(dsts[i]);batch.srcs[i]=reinterpret_cast<const void*>(srcs[i]);
            batch.sizes[i]=sizes[i];
        }
        independent(batch);return true; // Metadata only: never dereference pointers or call CUDA.
    });
    module.def("describe_cpu_batch",[](Tensor storage,int64_t step,int target,const std::vector<Tensor>& sources) {
        if(storage.device().type()!=at::kCPU || storage.scalar_type()!=at::kBFloat16 || !storage.is_contiguous() ||
           storage.dim()!=3 || storage.size(0)!=64 || storage.size(1)!=77 || storage.size(2)!=Hidden ||
           storage.storage_offset()!=0 || step<0 || step>=64 || target<2 || target>27 ||
           sources.size()!=(target==2?3:2)) throw std::invalid_argument("Invalid original batch geometry");
        checked_sources(sources,false,0);
        int offset=target==27?75:3*(target-2);
        auto batch=describe(storage.mutable_data_ptr<at::BFloat16>()+(step*77+offset)*Hidden,sources);
        py::list dst,src,sizes;
        for(size_t i=0;i<batch.count;++i) {
            dst.append(reinterpret_cast<uintptr_t>(batch.dsts[i]));src.append(reinterpret_cast<uintptr_t>(batch.srcs[i]));
            sizes.append(batch.sizes[i]);
        }
        py::dict out;out["dsts"]=dst;out["srcs"]=src;out["sizes"]=sizes;
        out["count"]=batch.count;out["srcAccessOrder"]=int(batch.attrs.srcAccessOrder);
        out["flags"]=batch.attrs.flags;out["attrs_index"]=batch.attrs_index;return out;
    });
'''


def expected_source():
    from .common import sha_file
    original=BASE_SOURCE.read_text()
    if sha_file(BASE_SOURCE)!=BASE_SHA256:raise ValueError('Frozen Event Copier changed')
    old_loop='''            for (size_t i=0; i<sources.size(); ++i)
                checked("cudaMemcpyAsync(DtoH source)", copy_async_(destination+i*Hidden,
                    sources[i].const_data_ptr(), VectorBytes, 2, stream_));'''
    new_loop='''            batch=describe(destination,sources);
            ++batch_api_calls_;
            checked("cudaMemcpyBatchAsync(DtoH inputs)", copy_batch_(batch.dsts.data(),batch.srcs.data(),
                batch.sizes.data(),batch.count,&batch.attrs,&batch.attrs_index,1,reinterpret_cast<cudaStream_t>(stream_)));
            logical_vectors_+=batch.count;bytes_submitted_+=batch.count*VectorBytes;'''
    replacements=(('// No CUDA compiler/headers, new kernels, streams, or buffers. One replacement blocking Event.',
                   '// Fixed CUDA13 host headers; no CUDA compiler, kernels, streams or data buffers. Original blocking Event.'),
        ('#include <ATen/ATen.h>','#include <cuda_runtime_api.h>\n#include <array>\n#include <cstddef>\n#include <ATen/ATen.h>'),
        ('using CopyAsync = int (*)(void*, const void*, size_t, int, void*);','using BatchCopy=decltype(&::cudaMemcpyBatchAsync);'),
        ('class Copier {',CPP_DESCRIPTOR+'\nclass Copier {'),
        ('    CopyAsync copy_async_ = nullptr;','    BatchCopy copy_batch_ = nullptr;\n    int64_t batch_api_calls_=0,logical_vectors_=0,bytes_submitted_=0,completed_packets_=0;'),
        ('            copy_async_ = resolve<CopyAsync>("cudaMemcpyAsync");','            copy_batch_ = resolve<BatchCopy>("cudaMemcpyBatchAsync");'),
        ('        try {\n            checked("cudaStreamWaitEvent", wait_event_(stream_,',
         '        BatchDescriptor batch; // Keep descriptor metadata alive through completion/error drain.\n        try {\n            checked("cudaStreamWaitEvent", wait_event_(stream_,'),
        (old_loop,new_loop),
        ('        const auto finished = Clock::now();','        ++completed_packets_;\n        const auto finished = Clock::now();'),
        ('    ~Copier() { if (library_) dlclose(library_); }','    ~Copier() { if (library_) dlclose(library_); }\n'+CPP_COUNTER),
        ('        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>());','        .def("copy", &Copier::copy, py::call_guard<py::gil_scoped_release>())\n        .def("counters",&Copier::counters);'))
    changed=original
    for before,after in replacements:
        if changed.count(before)!=1:raise ValueError('Event Batch derivation boundary changed')
        changed=changed.replace(before,after,1)
    index=changed.rfind('}');changed=changed[:index]+CPP_EXPORT+changed[index:]
    changed=changed.replace('event_input','batch_input')
    restored=changed.replace('batch_input','event_input').replace(CPP_EXPORT,'',1)
    for before,after in reversed(replacements):
        if after:
            if restored.count(after)!=1:raise ValueError('Batch derivation restoration is ambiguous')
            restored=restored.replace(after,before,1)
        else:
            marker='using StreamSync = int (*)(void*);'
            restored=restored.replace(marker,before+'\n'+marker,1)
    if restored!=original:raise ValueError('Batch changed Event copy/validation/stream/error semantics beyond declaration')
    return changed


def verify_source():
    if SOURCE.read_text()!=expected_source():raise ValueError('Batch source differs from declared exact Event derivative')


def headers():
    from .common import sha_file
    for name,wanted in HEADER_SHA256.items():
        if sha_file(CUDA_INCLUDE/name)!=wanted:raise ValueError('Installed fixed CUDA13 header identity changed')
    return {str(CUDA_INCLUDE/name):wanted for name,wanted in HEADER_SHA256.items()}


def build(directory=DEFAULT_BUILD):
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import CppExtension,BuildExtension
    from .common import atomic_json,now,sha_file
    verify_source();identities=headers()
    if torch.cuda.is_initialized():raise RuntimeError('Batch build is CPU-only')
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True);previous=Path.cwd()
    try:
        os.chdir(directory)
        setup(name=NAME,packages=[],py_modules=[],ext_modules=[CppExtension(NAME,[str(SOURCE)],include_dirs=[str(CUDA_INCLUDE)],
            extra_compile_args=['-O2','-g0','-ffp-contract=off'],extra_link_args=['-ldl'])],
            cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)},
            script_args=['build_ext','--build-lib',str(directory),'--build-temp',str(directory/'objects')])
    finally:os.chdir(previous)
    files=list(directory.glob(NAME+'*.so'))
    if len(files)!=1 or torch.cuda.is_initialized():raise RuntimeError('Expected one CPU-only Batch extension')
    result=dict(passed=True,torch=torch.__version__,source_sha256=sha_file(SOURCE),base_sha256=BASE_SHA256,
        headers=identities,compiled_cuda_headers=True,extension=str(files[0]),extension_sha256=sha_file(files[0]),
        cuda_initialized=False,at=now())
    atomic_json(directory/'build.json',result);return result


def load(directory=DEFAULT_BUILD):
    import torch
    from .common import read_json,sha_file
    verify_source();identities=headers();directory=Path(directory).resolve();value=read_json(directory/'build.json')
    artifact=Path(value['extension']).resolve()
    if (not value['passed'] or value['torch']!=torch.__version__ or value['cuda_initialized'] is not False
        or value['source_sha256']!=sha_file(SOURCE) or value['base_sha256']!=BASE_SHA256 or value['headers']!=identities
        or artifact.parent!=directory or value['extension_sha256']!=sha_file(artifact)):
        raise ValueError('Batch compiled/header identity changed')
    spec=importlib.util.spec_from_file_location(NAME,artifact);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@contextmanager
def installed(ctx,*,module=None,enabled=True):
    """Optional replacement for Event installation inside direct inputs.

    CPU-ready waiting remains unchanged. Old validators that equate
    d2h_copy_calls with logical53 must explicitly handle this new backend;
    this scope will not fabricate the old count to pass them. Install one
    drained request per scope; native counters are cumulative per Copier.
    """
    if type(enabled) is not bool:raise ValueError('Explicit batch enable flag required')
    if not enabled:yield None;return
    from . import prefetch_input_event as event
    from .cpu_background_actor import InputSlots
    native=load() if module is None else module
    proof=dict(enabled=True,backend='cuda13_memcpy_batch',source_access_order='stream',
        batch_internal_order_guaranteed=False,independent_nonoverlapping_copies_required=True,
        new_GPU_or_pinned_or_Tensor_storage_bytes=0,new_queues=0,new_threads=0,
        actual_native_counts=None,drained=False)
    with event.installed(ctx,module=native):
        original=InputSlots.stats
        def stats(pool):
            value=original(pool);copier=getattr(pool,'_direct_input_copier',None)
            if copier is None and all(value.get(key)==0 for key in ('d2h_packets','d2h_logical_vectors','d2h_input_bytes')):
                value.update(d2h_backend='cuda13_memcpy_batch',d2h_copy_calls=0,d2h_copy_api_calls=0,
                    d2h_logical_vector_copies=0,d2h_batch_native_counts=None,native_copier_initialized=False,
                    d2h_copy_calls_meaning='No input packets/Copier; no executed native counters are asserted')
                return value
            if type(copier) is not native.Copier:raise RuntimeError('Actual Batch Copier binding missing')
            counts=copier.counters()
            if (counts['completed_packets']!=value['d2h_packets'] or counts['logical_vectors_submitted']!=value['d2h_logical_vectors']
                or counts['batch_api_calls']!=counts['completed_packets'] or counts['bytes_submitted']!=value['d2h_input_bytes']):
                raise RuntimeError('Actual Batch API calls, logical vectors, bytes or completion coverage differ')
            value.update(d2h_backend='cuda13_memcpy_batch',native_copier_initialized=True,d2h_copy_calls=counts['batch_api_calls'],
                d2h_copy_api_calls=counts['batch_api_calls'],d2h_logical_vector_copies=counts['logical_vectors_submitted'],
                d2h_batch_native_counts=counts,d2h_copy_calls_meaning='Actual batch CUDA API calls, not logical vectors or physical DMA count')
            return value
        InputSlots.stats=stats
        try:
            yield proof
            if not event._drained(ctx,ctx.background_pool):raise RuntimeError('Batch input stream or CPU consumer did not drain')
            observed=stats(ctx.background_pool)
            proof['actual_native_counts']=observed['d2h_batch_native_counts']
            proof['native_copier_initialized']=observed['native_copier_initialized']
            if not proof['native_copier_initialized']:
                proof['native_operation_note']='Zero input packets; native execution/payload not measured in this request'
        finally:InputSlots.stats=original
    proof['drained']=True
