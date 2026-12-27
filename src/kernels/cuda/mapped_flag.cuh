// src/kernels/cuda/mapped_flag.cuh - a number in mapped memory that a running kernel raises, or waits for: the last
// one whose data is in, for the host or another card.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace lamina::kernels {

/// `flag` shows `n`: one thread's call, after the block's barrier.  Its fence orders everything the block's threads
/// have written before the flag (one in each writing thread would order that thread's writes alone).
__device__ __forceinline__ void raise_flag(uint32_t* flag, uint32_t n) {
    __threadfence_system();
    *(volatile uint32_t*) flag = n;
}
/// The same with the next number of the card's own `count`
__device__ __forceinline__ void raise_next(uint32_t* flag, uint32_t* count) { raise_flag(flag, ++*count); }

/// One thread's wait until `flag` shows `n` or a later number, what was written before it in sight then (the block's
/// other threads: after a barrier)
__device__ __forceinline__ void await_flag(const uint32_t* flag, uint32_t n) {
    while ((int32_t) (*(const volatile uint32_t*) flag - n) < 0) __nanosleep(100);
    __threadfence_system();
}

}   // namespace lamina::kernels
