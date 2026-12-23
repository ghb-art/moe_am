// Queue one native six-expert batch on the existing PyTorch model stream.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace {
constexpr unsigned Width = 6;
constexpr size_t HiddenBytes = 2048 * 2;
constexpr int DeviceToDevice = 3;
constexpr int NotReady = 600;

struct Expert {
    uintptr_t graph;
    uintptr_t dependency;
    uintptr_t completion;
    uintptr_t timing_start;
    unsigned gate_position;
};

class Dispatch {
    void* library_;
    void* stream_;
    void* input_;
    void* weight_;
    void* output_;
    int (*copy_)(void*, const void*, size_t, int, void*);
    int (*zero_)(void*, int, size_t, void*);
    int (*launch_)(void*, void*);
    int (*query_)(void*);
    int (*wait_)(void*, void*, unsigned);
    int (*record_)(void*, void*);
    int (*sync_)(void*);
    int (*clear_error_)();
    const char* (*describe_)(int);

    template<class F> F symbol(const char* name) {
        F f = reinterpret_cast<F>(dlsym(library_, name));
        if (!f) throw std::runtime_error(std::string("Missing CUDA symbol ") + name);
        return f;
    }

    void checked(const char* op, int code) const {
        if (code) throw std::runtime_error(std::string(op) + ": " + describe_(code));
    }

public:
    Dispatch(const char* path, uintptr_t stream, uintptr_t input, uintptr_t weight, uintptr_t output)
        : library_(dlopen(path, RTLD_NOW | RTLD_NOLOAD)), stream_(reinterpret_cast<void*>(stream)),
          input_(reinterpret_cast<void*>(input)), weight_(reinterpret_cast<void*>(weight)),
          output_(reinterpret_cast<void*>(output)) {
        if (!library_) throw std::runtime_error("Expected the CUDA runtime already loaded by PyTorch");
        try {
            if (!input_ || !weight_ || !output_)
                throw std::invalid_argument("Expected the graph workspace");
            describe_ = symbol<decltype(describe_)>("cudaGetErrorString");
            int actual = -1;
            if (stream_) {
                auto device = symbol<int (*)(void*, int*)>("cudaStreamGetDevice");
                checked("cudaStreamGetDevice", device(stream_, &actual));
            } else {
                auto device = symbol<int (*)(int*)>("cudaGetDevice");
                checked("cudaGetDevice(default stream)", device(&actual));
            }
            if (actual != 0) throw std::runtime_error("Expected visible CUDA0 model stream");
            copy_ = symbol<decltype(copy_)>("cudaMemcpyAsync");
            zero_ = symbol<decltype(zero_)>("cudaMemsetAsync");
            launch_ = symbol<decltype(launch_)>("cudaGraphLaunch");
            query_ = symbol<decltype(query_)>("cudaEventQuery");
            wait_ = symbol<decltype(wait_)>("cudaStreamWaitEvent");
            record_ = symbol<decltype(record_)>("cudaEventRecord");
            sync_ = symbol<decltype(sync_)>("cudaStreamSynchronize");
            clear_error_ = symbol<decltype(clear_error_)>("cudaGetLastError");
        } catch (...) {
            dlclose(library_);
            throw;
        }
    }

    ~Dispatch() { dlclose(library_); }

    int queue(uintptr_t hidden, uintptr_t weights, const Expert* experts) const {
        if (!hidden || !weights || !experts) throw std::invalid_argument("Missing native batch inputs");
        std::array<bool, Width> positions{};
        for (unsigned i = 0; i < Width; ++i) {
            const auto& e = experts[i];
            if (!e.graph || !e.completion || e.gate_position >= Width || positions[e.gate_position])
                throw std::invalid_argument("Expected six distinct Gate positions and valid graph/fence handles");
            positions[e.gate_position] = true;
        }

        unsigned waits = 0;
        try {
            checked("cudaMemcpyAsync(hidden)", copy_(input_, reinterpret_cast<const void*>(hidden),
                                                     HiddenBytes, DeviceToDevice, stream_));
            checked("cudaMemsetAsync(routed)", zero_(output_, 0, HiddenBytes, stream_));
            for (unsigned i = 0; i < Width; ++i) {
                const auto& e = experts[i];
                if (e.dependency) {
                    auto* event = reinterpret_cast<void*>(e.dependency);
                    const int status = query_(event);
                    if (status == NotReady) {
                        clear_error_();
                        if (e.timing_start)
                            checked("cudaEventRecord(weight wait)", record_(reinterpret_cast<void*>(e.timing_start), stream_));
                        checked("cudaStreamWaitEvent(weight)", wait_(stream_, event, 0));
                        waits |= (1u << i);
                    } else {
                        checked("cudaEventQuery(weight)", status);
                    }
                }
                auto* coefficient = reinterpret_cast<const float*>(weights) + e.gate_position;
                checked("cudaMemcpyAsync(FP32 weight)", copy_(weight_, coefficient, sizeof(float),
                                                              DeviceToDevice, stream_));
                checked("cudaGraphLaunch(expert)", launch_(reinterpret_cast<void*>(e.graph), stream_));
                checked("cudaEventRecord(expert completion)", record_(reinterpret_cast<void*>(e.completion), stream_));
            }
        } catch (...) {
            // The Python cache poisons the request and keeps its leases until
            // teardown. Drain partial graph submissions when CUDA still permits it.
            sync_(stream_);
            throw;
        }
        return static_cast<int>(waits);
    }
};

void error_message(char* error, size_t capacity, const char* message) {
    if (!capacity) return;
    std::strncpy(error, message, capacity - 1);
    error[capacity - 1] = '\0';
}
}  // namespace

extern "C" void* open_expert_dispatch(const char* path, uintptr_t stream, uintptr_t input,
                                       uintptr_t weight, uintptr_t output, char* error, size_t capacity) {
    try {
        return new Dispatch(path, stream, input, weight, output);
    } catch (const std::exception& e) {
        error_message(error, capacity, e.what());
        return nullptr;
    }
}

extern "C" int queue_expert_batch(void* dispatch, uintptr_t hidden, uintptr_t weights,
                                  const Expert* experts, char* error, size_t capacity) {
    try {
        return static_cast<Dispatch*>(dispatch)->queue(hidden, weights, experts);
    } catch (const std::exception& e) {
        error_message(error, capacity, e.what());
        return -1;
    }
}

extern "C" void close_expert_dispatch(void* dispatch) {
    delete static_cast<Dispatch*>(dispatch);
}
