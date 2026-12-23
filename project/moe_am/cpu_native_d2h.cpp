// CUDA runtime ABI is resolved from the runtime already loaded by Torch.
// No CUDA headers, compiler, new streams, events, kernels, or storage here.
// ABI reference: CUDA runtime13 cudaStreamWaitEvent/cudaMemcpyAsync/
// cudaStreamSynchronize; cudaMemcpyDeviceToHost is enum value2.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace py=pybind11;
using Tensor=at::Tensor;
using Clock=std::chrono::steady_clock;
using SetDevice=int (*)(int);
using StreamDevice=int (*)(void*,int*);
using WaitEvent=int (*)(void*,void*,unsigned int);
using CopyAsync=int (*)(void*,const void*,size_t,int,void*);
using StreamSync=int (*)(void*);
using ErrorString=const char* (*)(int);

class Copier {
    Tensor storage_;
    void* library_=nullptr;
    void* stream_=nullptr;
    int device_=0;
    int64_t generation_=-1;
    std::thread::id owner_;
    std::mutex mutex_;
    SetDevice set_device_=nullptr;
    StreamDevice stream_device_=nullptr;
    WaitEvent wait_event_=nullptr;
    CopyAsync copy_async_=nullptr;
    StreamSync synchronize_=nullptr;
    ErrorString error_string_=nullptr;

    template<typename F> F resolve(const char* name) {
        auto result=reinterpret_cast<F>(dlsym(library_,name));
        if(!result)throw std::invalid_argument(std::string("Missing loaded CUDA runtime symbol: ")+name);
        return result;
    }
    std::string error(const char* operation,int code) const {
        const char* description=error_string_?error_string_(code):nullptr;
        return std::string(operation)+" failed ("+std::to_string(code)+"): "+
            (description?description:"unknown CUDA runtime error");
    }
    void checked(const char* operation,int code) const {
        if(code)throw std::runtime_error(error(operation,code));
    }
public:
    Copier(Tensor storage,const std::string& path,uint64_t stream,int device):storage_(std::move(storage)),
            stream_(reinterpret_cast<void*>(static_cast<uintptr_t>(stream))),device_(device) {
        static_assert(sizeof(void*)==sizeof(uint64_t),"The audited CUDA handle ABI is64bit");
        if(storage_.device().type()!=at::kCPU || storage_.scalar_type()!=at::kBFloat16 ||
                !storage_.is_contiguous() || storage_.dim()!=3 || storage_.size(0)<1 || storage_.size(0)>64 ||
                storage_.size(1)!=77 || storage_.size(2)!=2048 || storage_.storage_offset()!=0)
            throw std::invalid_argument("Expected existing contiguous CPU BF16[max_steps,77,2048] input storage");
        if(!storage_.is_pinned())throw std::invalid_argument("Existing input storage must already be pinned");
        if(!stream_ || device_!=0)throw std::invalid_argument("Expected explicit copy stream on visible CUDA device0");
        library_=dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD);
        if(!library_)throw std::invalid_argument("The CUDA runtime must already be loaded");
        try {
            set_device_=resolve<SetDevice>("cudaSetDevice");
            stream_device_=resolve<StreamDevice>("cudaStreamGetDevice");
            wait_event_=resolve<WaitEvent>("cudaStreamWaitEvent");
            copy_async_=resolve<CopyAsync>("cudaMemcpyAsync");
            synchronize_=resolve<StreamSync>("cudaStreamSynchronize");
            error_string_=resolve<ErrorString>("cudaGetErrorString");
        } catch(...) {dlclose(library_);library_=nullptr;throw;}
    }
    ~Copier(){if(library_)dlclose(library_);}

    std::tuple<int64_t,int64_t> copy(int64_t generation,int64_t step,int target,
                                    const std::vector<Tensor>& sources,uint64_t ready) {
        // Calls are synchronous on the single existing CPU prediction worker.
        // Reject concurrent access rather than hiding a wait in a second queue.
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        if(!lock.owns_lock())throw std::runtime_error("Concurrent use of a request-owned D2H copier");
        const auto start=Clock::now();
        int count=target==27?2:3;
        int offset=target==27?75:3*(target-2);
        if(generation<1 || generation<generation_ || step<0 || step>=storage_.size(0) ||
                target<2 || target>27 || static_cast<int>(sources.size())!=count ||
                offset<0 || offset+count>77 || !ready)
            throw std::invalid_argument("Invalid generation, decode slot, target or producer event");
        for(const auto& source:sources)
            if(source.device().type()!=at::kCUDA || source.get_device()!=device_ ||
                    source.scalar_type()!=at::kBFloat16 || source.numel()!=2048 || !source.is_contiguous())
                throw std::invalid_argument("Expected contiguous CUDA0 BF16 source vectors of2048 elements");
        if(generation==generation_ && owner_!=std::this_thread::get_id())
            throw std::runtime_error("D2H worker changed within one request generation");
        if(generation!=generation_) {
            checked("cudaSetDevice",set_device_(device_));
            int actual=-1;checked("cudaStreamGetDevice",stream_device_(stream_,&actual));
            if(actual!=device_)throw std::runtime_error("Copy stream belongs to another CUDA device");
            generation_=generation;owner_=std::this_thread::get_id();
        }
        auto* output=storage_.mutable_data_ptr<at::BFloat16>()+(step*77+offset)*2048;
        try {
            checked("cudaStreamWaitEvent",wait_event_(stream_,reinterpret_cast<void*>(static_cast<uintptr_t>(ready)),0));
            for(int i=0;i<count;++i)
                checked("cudaMemcpyAsync(DtoH)",copy_async_(output+i*2048,sources[i].const_data_ptr(),
                                                           2048*sizeof(at::BFloat16),2,stream_));
        } catch(const std::exception& original) {
            // Source/destination ATen owners remain alive until this attempt to
            // drain completes. The campaign discards a failed worker.
            std::string message=original.what();int code=synchronize_(stream_);
            if(code)message+="; "+error("D2H error drain",code);
            throw std::runtime_error(message);
        }
        const auto submitted=Clock::now();
        checked("cudaStreamSynchronize(DtoH)",synchronize_(stream_));
        const auto finished=Clock::now();
        return {std::chrono::duration_cast<std::chrono::nanoseconds>(submitted-start).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished-submitted).count()};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    py::class_<Copier>(m,"Copier")
        .def(py::init<Tensor,const std::string&,uint64_t,int>())
        .def("copy",&Copier::copy,py::call_guard<py::gil_scoped_release>());
}
