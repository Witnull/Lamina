// q36_kernels.cuh - decode kernels of the Qwen3.6 engine (q36_engine.cu), written to give the SAME BITS as the shared
// kernels they replace (k_moe_out, a 256-thread block a row, the serial grouping, native_quantize_q8_1) with
// a layout that keeps more bytes in flight and fewer launches.  tests/kernels/q36k_parity.cu checks every kernel here
// bit for bit against the old one.
#pragma once

#include "q36_types.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fast_math.cuh"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/kernels/warp_topk.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace q36k {
using lamina::kernels::BlockQ8_1;

using lamina::kQ8_1Bytes;

constexpr int kMoeOutMaxK = 15;             // the picks a row at most (pk): the host's guard
constexpr int kMoeOutSmallN = 2048;         // k_moe_out_small's row at most (vv)
constexpr int kMoeOutSmallThreads = 1024;   // its block
constexpr int kMoeOutTree = 256;            // its squares' tree: k_moe_out's block, for the same bits

using lamina::kernels::fdiv_fm;
using lamina::kernels::fexp_fm;
using lamina::kernels::fmul_fm;
using lamina::kernels::frcp_fm;
using lamina::kernels::q8_1_warp_block;
using lamina::kernels::sigmoid_expf;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

// The shared CUDA kernels these ones replace (native_mmvq.cu, native_router.cu) are compiled with --use_fast_math
// (CMakeLists.txt); this file is not, so the arithmetic they share is spelled out as the instructions that flag
// selects (fast_math.cuh's: __expf here would be the ex2.approx that keeps subnormal results).

/// q8_1_warp_block's division as the fast-math files have it (native_quantize_q8_1's): div.approx.ftz
struct DivFm {
    __device__ __forceinline__ float operator()(float a, float b) const { return fdiv_fm(a, b); }
};

/// The sum of f(i) over a row of n in the order of a block of kMoeOutTree threads (the same bits), on
/// every thread of a wider block
template <class F> __device__ __forceinline__ float row_sum(float* sh, int n, const F& f) {
    __syncthreads();
    if (threadIdx.x < kMoeOutTree) {
        float s = 0.f;
        for (int i = threadIdx.x; i < n; i += kMoeOutTree) s += f(i);
        sh[threadIdx.x] = s;
    }
    __syncthreads();
    for (int s = kMoeOutTree / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

/// A control vector `cv` = [a, u] (core/control_vector.hpp) on a row's values: v + a - (v . u) u, stored in xr too
__device__ __forceinline__ void steer_row(float* vv, float* sh, float* xr, const float* cv, int n) {
    const float *a = cv, *u = cv + n;
    const float dot = row_sum(sh, n, [&](int i) { return vv[i] * u[i]; });
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = fmaf(-dot, u[i], vv[i] + a[i]);
        vv[i] = v;
        xr[i] = v;
    }
}

constexpr int kRowEndThreads = 1024;   // k_row_end's block
/// A mixer's or a dense FFN's write y into the residual and the next norm, one block per row: x += y, with kSteer the
/// control vector `cv` (y null: x holds the layer's output already), then with `w` h = rms(x) * w and with `hq` its
/// q8_1 image, the next product's input.  The row's values in shared memory, a wide block's loads in parallel.
template <bool kSteer>
__global__ void __launch_bounds__(kRowEndThreads) k_row_end(float* x, const float* y, const float* cv, const float* w,
                                                            float* h, BlockQ8_1* hq, int n, float eps) {
    __shared__ float vv[lamina::qwen35::kRowMaxN];
    __shared__ float sh[kMoeOutTree];
    const size_t row = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += kRowEndThreads) {
        const float v = kSteer && y == nullptr ? x[row + i] : x[row + i] + y[row + i];
        if constexpr (!kSteer) x[row + i] = v;
        vv[i] = v;
    }
    if constexpr (kSteer) steer_row(vv, sh, x + row, cv, n);
    if (w == nullptr) return;
    const float r = rsqrtf(row_sum(sh, n, [&](int i) { return vv[i] * vv[i]; }) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kRowEndThreads) {
        // no FMA with the quantizer's sums: its input is the stored value
        const float hv = __fmul_rn(__fmul_rn(vv[i], r), w[i]);
        h[row + i] = hv;
        if (hq)
            q8_1_warp_block(((volatile float*) h)[row + i], [&] { return &hq[(row + i) >> 5]; }, threadIdx.x & 31,
                            (threadIdx.x & 31) == 0, DivFm{});
    }
}

/// k_moe_out for T <= 8 rows (decode, verify windows) with n <= 2048 and n % 256 == 0: 1024 threads per row instead of
/// 256 (the elements' loads in parallel), the squares summed per old thread (element t, t + 256, ... in order) and the
/// 256-wide tree as before: the same bits.  x += sum_k w_k part_k (+ gate * shared), kSteer: the control vector `cv`;
/// h = rms(x) * wn; with hq the q8_1 image of h as well (the next layer's input).
template <bool kSteer>
__global__ void __launch_bounds__(kMoeOutSmallThreads)
k_moe_out_small(float* x, const float* parts, const int32_t* prow, const float* wts, int K_, const float* shared,
                const float* sgate, int sg_stride, const float* wn, float* h, int n, float eps, BlockQ8_1* hq,
                const float* cv) {
    __shared__ float vv[kMoeOutSmallN];
    __shared__ float sh[kMoeOutTree];
    __shared__ const float* pk[kMoeOutMaxK + 1];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigmoid_expf(sgate[(size_t) t * sg_stride]);
    for (int i = threadIdx.x; i < n; i += kMoeOutSmallThreads) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        if constexpr (!kSteer) xr[i] = v;
        vv[i] = v;
    }
    if constexpr (kSteer) steer_row(vv, sh, xr, cv, n);
    if (wn == nullptr) return;
    const float r = rsqrtf(row_sum(sh, n, [&](int i) { return vv[i] * vv[i]; }) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += kMoeOutSmallThreads) {
        const float hv = __fmul_rn(__fmul_rn(vv[i], r), wn[i]);
        h[(size_t) t * n + i] = hv;
        if (hq)
            q8_1_warp_block(((volatile float*) h)[(size_t) t * n + i],
                            [&] { return &hq[(size_t) t * (n >> 5) + (i >> 5)]; }, threadIdx.x & 31,
                            (threadIdx.x & 31) == 0, DivFm{});
    }
}

/// native_router.cu's route_token<256, 8> (its softmax copied, the same expressions; warp_topk's picks) for n_tok <=
/// kRouteGroupTokens tokens (one warp each) and, in the same launch, group_rank (lamina/kernels/expert_groups.cuh)'s
/// grouping of the picks.  block (32, kRouteGroupTokens).  HY as group_rank.
constexpr int kRouteGroupTokens = 8;
template <bool HY>
__global__ void __launch_bounds__(32 * kRouteGroupTokens)
k_route_group(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
              int ld, const int32_t* slot_of, const uint8_t* blobs, unsigned long long blob,
              unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    constexpr int NE = lamina::kernels::kRouteA3BExperts, K = lamina::kernels::kRouteA3BPicks, V = NE / 32;
    __shared__ int sids[kRouteGroupTokens * K], sid[kRouteGroupTokens * K];
    const int tk = threadIdx.y;
    const int lane = threadIdx.x;
    if (tk < n_tok) {
        const float* lg = logits + (size_t) tk * ld;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = lg[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = fexp_fm(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = frcp_fm(warp_sum(sum));
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = fmul_fm(values[i], reciprocal);
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        lamina::kernels::warp_topk<V, K>(values, lane, [&](int rank, int expert, float best) {
            if ((expert & 31) == lane) {
                ids[(size_t) tk * K + rank] = expert;
                sids[tk * K + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        });
        selected_sum = max(warp_sum(selected_sum), lamina::kernels::kF16MinNormal);
        const float inverse_selected_sum = frcp_fm(selected_sum);
        if (lane < K) weights[(size_t) tk * K + lane] = selected * inverse_selected_sum;
    }
    __syncthreads();
    const int n_ent = n_tok * K;
    const int e = tk * 32 + lane;   // the entries are the first n_ent threads
    const int id = e < n_ent ? sids[e] : 0;
    const bool valid = e < n_ent && (!HY || slot_of[id] >= 0);
    int rank = 0;
    if (valid) {
        for (int e2 = 0; e2 < n_ent; ++e2) {
            const int id2 = sids[e2];
            if (HY && slot_of[id2] < 0) continue;
            if (id2 < id || (id2 == id && e2 < e)) ++rank;
        }
        ent_dst[rank] = e;
        ent_tok[rank] = e / K;
        sid[rank] = id;
    }
    __syncthreads();
    int nv = 0;
    for (int e2 = 0; e2 < n_ent; ++e2) nv += (!HY || slot_of[sids[e2]] >= 0) ? 1 : 0;
    if (valid && (rank == 0 || sid[rank - 1] != sid[rank])) {
        int g = 0;
        for (int q = 1; q < rank; ++q) g += sid[q - 1] != sid[q] ? 1 : 0;
        g += rank > 0 ? 1 : 0;
        grp_ptr[g] = (unsigned long long) (blobs + (size_t) (HY ? slot_of[id] : id) * blob);
        grp_start[g] = rank;
    }
    if (e == 0) {
        int G = nv > 0 ? 1 : 0;
        for (int q = 1; q < nv; ++q) G += sid[q - 1] != sid[q] ? 1 : 0;
        grp_start[G] = nv;
        *n_groups = G;
    }
}

}   // namespace q36k
