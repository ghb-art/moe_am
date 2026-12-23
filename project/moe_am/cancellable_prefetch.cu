#include <cuda_runtime.h>

// One launch per expert. Each block checks the device flag before issuing its
// next group of mapped host reads. The existing cache owns the destination.
extern "C" __global__ void prefetch_expert(
    const uint4* first, const uint4* second, uint4* first_slot, uint4* second_slot,
    unsigned first_count, unsigned second_count, unsigned* control) {
    constexpr unsigned vectors_per_thread = 4;
    const unsigned width = blockDim.x * vectors_per_thread;
    const unsigned total = first_count + second_count;
    __shared__ unsigned stop;
    unsigned copied = 0;
    for (unsigned begin = blockIdx.x * width; begin < total; begin += gridDim.x * width) {
        if (threadIdx.x == 0) stop = atomicAdd(control, 0);
        __syncthreads();
        if (stop) break;
#pragma unroll
        for (unsigned v = 0; v < vectors_per_thread; ++v) {
            const unsigned index = begin + threadIdx.x + v * blockDim.x;
            if (index < first_count) first_slot[index] = first[index];
            else if (index < total) second_slot[index - first_count] = second[index - first_count];
        }
        if (threadIdx.x == 0) copied += min(width, total - begin);
        // No thread can read the next value of stop before this tile finishes.
        __syncthreads();
    }
    if (threadIdx.x == 0) control[1 + blockIdx.x] = copied * sizeof(uint4);
}

extern "C" __global__ void stop_prefetch(unsigned* control) {
    atomicExch(control, 1);
}
