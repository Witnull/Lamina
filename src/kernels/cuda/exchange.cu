// src/kernels/cuda/exchange.cu - regions of device memory exchanged in place, or copied out and back (exchange.hpp).
#include "lamina/kernels/exchange.hpp"

#include "lamina/kernels/launch.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace lamina::kernels {
namespace {

constexpr int THREADS = 256, ROUNDS = 16;   // 64 KiB a block
constexpr uint64_t ROW = sizeof(float4);

__global__ void exchange_kernel(float4* __restrict__ a, float4* __restrict__ b, uint64_t rows) {
    uint64_t i = (uint64_t) blockIdx.x * THREADS * ROUNDS + threadIdx.x;
    for (int r = 0; r < ROUNDS && i < rows; ++r, i += THREADS) {
        const float4 x = a[i];
        a[i] = b[i];
        b[i] = x;
    }
}

// a block a piece
static_assert(THREADS * ROW == kKeptPiece, "a thread a row");
__global__ void kept_copy_kernel(const KeptPiece* __restrict__ pieces, uint64_t stride,
                                 const int32_t* __restrict__ place, uint8_t* __restrict__ copy, bool back) {
    const KeptPiece p = pieces[blockIdx.x];
    if (threadIdx.x * ROW >= p.bytes) return;
    uint8_t* const state = *place == 0 ? (uint8_t*) p.selected : (uint8_t*) p.kept + (uint64_t) (*place - 1) * stride;
    float4* const a = (float4*) state + threadIdx.x;
    float4* const b = (float4*) (copy + p.at) + threadIdx.x;
    if (back) *a = *b;
    else *b = *a;
}

}   // namespace

void kept_copy(const KeptPiece* pieces, int n, uint64_t stride, const int32_t* place, void* copy, bool back,
               void* stream) {
    if (n < 1) return;
    kept_copy_kernel<<<(unsigned) n, THREADS, 0, (cudaStream_t) stream>>>(pieces, stride, place, (uint8_t*) copy, back);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) cuda_failed("kept_copy: %s", cudaGetErrorString(e));
}

void exchange(void* a, void* b, uint64_t bytes, void* stream) {
    if (bytes == 0) return;
    const Span x{a, bytes, ROW}, y{b, bytes, ROW};
    const uint64_t rows = bytes / ROW, blocks = (rows + THREADS * ROUNDS - 1) / (THREADS * ROUNDS);
    if (!span_ok(x) || !span_ok(y) || spans_overlap(x, y) || bytes % ROW != 0 || blocks > INT_MAX)
        refuse("exchange: %llu bytes, which must be whole 16-byte rows of two aligned regions apart",
               (unsigned long long) bytes);
    exchange_kernel<<<(unsigned) blocks, THREADS, 0, (cudaStream_t) stream>>>((float4*) a, (float4*) b, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) cuda_failed("exchange: %s", cudaGetErrorString(e));
}

}   // namespace lamina::kernels
