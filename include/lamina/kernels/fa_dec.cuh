// include/lamina/kernels/fa_dec.cuh - decode attention on the tensor cores (flash-decoding): the few rows of a window
// over a long context, split over chunks of cells whose partial sums the caller merges.  FlashAttention-2's layout as
// the prompt attentions have it (fa_frag.cuh: the queries' fragments, the online softmax), K and V read once a block
// through cp.async for all of its rows.  FP16 cells, or q8_0 rows (fa_q8.cuh).  Gemma 4's full layers
// (src/gemma4/gemma4_fa.cuh) and the qwen35 path (src/qwen35/q36_engine.cu).
#pragma once

#include "lamina/kernels/fa_frag.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/fa_tile64.cuh"
#include "lamina/kernels/fast_math.cuh"
#include "lamina/kernels/warp.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace lamina::kernels::fa_dec {

constexpr int kDims = 128;       // a warp's dims of its rows
constexpr int kBc = 16;          // cells a tile
constexpr int kMTileRows = 16;   // an m-tile's rows (the tensor cores' m16n8k16)

/// a block's warps an m-tile, its threads with MT m-tiles, and its query rows
template <int HD> __host__ __device__ constexpr int parts() { return HD / kDims; }
template <int HD, int MT> __host__ __device__ constexpr int threads() { return 32 * MT * parts<HD>(); }
template <int MT> __host__ __device__ constexpr int rows() { return kMTileRows * MT; }
template <int HD, int MT> struct Smem {
    __half k[kBc * HD];
    __half v[kBc * HD];
    float s[parts<HD>() * MT * kMTileRows * kBc];   // each part's scores [part][row][cell]
};
/// The dynamic shared memory: q8_0's raw stage (a K or V tile's values) after Smem
template <int HD, int MT, bool Q8> constexpr size_t smem_bytes() { return sizeof(Smem<HD, MT>) + (Q8 ? kBc * HD : 0); }

/// Whether query row r (`ok`: not a padding row) at position `pos` sees a cell of a masked tile: up to its own, and
/// within `window` of it (0: no window)
struct Seen {
    bool ok;
    int pos, window;
    __device__ __forceinline__ bool operator()(int cell) const {
        return ok && cell <= pos && (window == 0 || cell > pos - window);
    }
};

/// T tokens' query rows q [T][H][HD] (row r: token r / G, query head r % G of the KV head's G = H / HKV), each seeing
/// the cells [its position - window + 1, its position] (no window: from 0).  A block takes one chunk of `chunk` cells
/// (whole tiles) of one KV head for `block_rows` of the rows (at most rows<MT>()): a warp kDims of its m-tile's dims,
/// the parts' scores summed through shared memory, times `scale`.  Writes each row's partial accumulator, maximum
/// (natural units) and sum for the chunk at [(token * H + head) * n_chunk + chunk]; a chunk past a row's cells writes
/// nothing for it.  `cells` (device):
///   k(t), v(t)      the K and V its block's first token t reads
///   at(kvh, p)      position p's row of KV head kvh there, in rows
///   pos(t)          token t's position, a block's rising; window()
/// grid (n_chunk, HKV, ceil(T G / block_rows)), block threads<HD, MT>(), dynamic shared smem_bytes<HD, MT, Q8>().
template <int HD, int MT, bool Q8, class Cells>
__global__ void __launch_bounds__(threads<HD, MT>())
k_fa_dec(const float* __restrict__ q, Cells cells, int T, int H, int block_rows, float scale, int chunk, int n_chunk,
         float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl) {
    constexpr int NP = parts<HD>(), KS = kDims / 16, OT = kDims / 8, R = rows<MT>(), TH = threads<HD, MT>();
    extern __shared__ __align__(16) unsigned char fa_dec_raw[];
    Smem<HD, MT>& sm = *reinterpret_cast<Smem<HD, MT>*>(fa_dec_raw);
    uint8_t* const raw = fa_dec_raw + sizeof(Smem<HD, MT>);   // (Q8)
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int li = lane >> 3, lr = lane & 7;
    const int mt = w % MT, part = w / MT;
    const int HKV = (int) gridDim.y, G = H / HKV, n_rows = T * G;
    const int kvh = (int) blockIdx.y, row0 = (int) blockIdx.z * block_rows, row_end = min(n_rows, row0 + block_rows);
    const int rA = row0 + mt * 16 + (lane >> 2), rB = rA + 8;
    const bool okA = rA < row_end, okB = rB < row_end;
    const int tA = rA / G, tB = rB / G;
    const int t_first = row0 / G, t_last = (row_end - 1) / G;   // the block's tokens
    const int p_first = cells.pos(t_first), p_last = cells.pos(t_last), window = cells.window();
    const int posA = okA ? cells.pos(tA) : -1, posB = okB ? cells.pos(tB) : -1;
    const int lo = window > 0 ? max(0, cells.pos(0) - window + 1) : 0;
    const int c0 = lo + (int) blockIdx.x * chunk;
    const int end = min(c0 + chunk, p_last + 1);
    if (c0 >= end) return;
    // every row of the block sees the cells [open_lo, open_hi): a tile within them needs no mask
    const int open_hi = p_first + 1, open_lo = window > 0 ? p_last - window + 1 : 0;
    const Seen seenA{okA, posA, window}, seenB{okB, posB, window};
    const __half *const kc = cells.k(t_first), *const vc = cells.v(t_first);
    // a tile's cells from base, zeros past `end`: FP16 into its stage, each cell's place its own; q8_0 into the raw
    // stage, which land() turns into the stage
    __half2 d[Q8 ? fa_q8::pieces<HD, kBc, TH>() : 1];   // (q8_0: the raw pieces' scales)
    constexpr size_t RB = fa_q8::row_bytes<HD>();
    const auto load = [&](__half* dst, const __half* from, int base) {
        const int n = min(kBc, end - base);
        if constexpr (Q8) {
            fa_q8::load<HD, kBc, TH>(raw, reinterpret_cast<const uint8_t*>(from) + cells.at(kvh, base) * RB, n, d);
        } else {
            constexpr int J = HD / 8;   // a cell's 16-byte pieces
            for (int i = (int) threadIdx.x; i < kBc * J; i += TH) {
                const int c = i / J, j = i % J;
                __half* to = dst + fa64::kv_at<HD>(c, j);
                if (c < n) cp_async16(to, from + cells.at(kvh, base + c) * HD + j * 8);
                else *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    const auto land = [&](__half* dst) {
        if constexpr (Q8) fa_q8::store<HD, kBc, TH>(dst, raw, d);
    };
    const size_t qA = okA ? ((size_t) tA * H + kvh * G + rA % G) * HD + part * kDims : 0;
    const size_t qB = okB ? ((size_t) tB * H + kvh * G + rB % G) * HD + part * kDims : 0;
    unsigned qa[KS][4];
    fa_frag::load_queries(qa, q + qA, q + qB, okA, okB, tig);
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[OT][4];   // n-tile n: dims 8 n .. + 7 of the warp's part, rows rA (0, 1) and rB (2, 3)
#pragma unroll
    for (int n = 0; n < OT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    load(sm.k, kc, c0);
    cp_commit();
    if constexpr (Q8) {   // (one raw stage: K's turned into its stage before V's come)
        cp_wait<0>();
        land(sm.k);
    }
    load(sm.v, vc, c0);
    cp_commit();
    if constexpr (!Q8) cp_wait<1>();
    __syncthreads();
    for (int base = c0; base < end; base += kBc) {
        float s[2][4] = {};   // n-tile n: cells base + 8 n .. + 7
#pragma unroll
        for (int k = 0; k < KS; ++k) {
            unsigned b[4];
            ldsm4(b, sm.k + fa64::kv_at<HD>(((li >> 1) << 3) + lr, part * (kDims / 8) + 2 * k + (li & 1)));
            mma16816(s[0], qa[k], b[0], b[1]);
            mma16816(s[1], qa[k], b[2], b[3]);
        }
        float* mine = sm.s + (part * R + mt * 16) * kBc;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int cell = 8 * n + 2 * tig;
            *reinterpret_cast<float2*>(mine + (lane >> 2) * kBc + cell) = make_float2(s[n][0], s[n][1]);
            *reinterpret_cast<float2*>(mine + ((lane >> 2) + 8) * kBc + cell) = make_float2(s[n][2], s[n][3]);
        }
        cp_wait<0>();   // this tile's V
        land(sm.v);
        __syncthreads();   // K read, V in place, the parts' scores written: the next tile's K into its stage
        if (base + kBc < end) load(sm.k, kc, base + kBc);
        cp_commit();
#pragma unroll
        for (int other = 0; other < NP; ++other) {   // the other parts' scores added (the same sums on each part)
            if (other == part) continue;
            const float* their = sm.s + (other * R + mt * 16) * kBc;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int cell = 8 * n + 2 * tig;
                const float2 a = *reinterpret_cast<const float2*>(their + (lane >> 2) * kBc + cell);
                const float2 b = *reinterpret_cast<const float2*>(their + ((lane >> 2) + 8) * kBc + cell);
                s[n][0] += a.x;
                s[n][1] += a.y;
                s[n][2] += b.x;
                s[n][3] += b.y;
            }
        }
        const bool masked = base + kBc > open_hi || base < open_lo;
        unsigned pa[1][4];   // the probabilities: the tile's one 16-cell step
        fa_frag::online_softmax(s, base, tig, masked, scale * kLog2e, seenA, seenB, mA, mB, lA, lB, pa, o);
#pragma unroll
        for (int n2 = 0; n2 < OT / 2; ++n2) {
            unsigned b[4];
            ldsm4t(b, sm.v + fa64::kv_at<HD>(((li & 1) << 3) + lr, part * (kDims / 8) + 2 * n2 + (li >> 1)));
            mma16816(o[2 * n2], pa[0], b[0], b[1]);
            mma16816(o[2 * n2 + 1], pa[0], b[2], b[3]);
        }
        cp_wait<0>();   // the next tile's K
        if (base + kBc < end) land(sm.k);
        __syncthreads();   // V and the scores read, the next K in place: the next tile's V into its stage
        if (base + kBc < end) load(sm.v, vc, base + kBc);
        cp_commit();
    }
    lA = fa_frag::quad_sum(lA);
    lB = fa_frag::quad_sum(lB);
    // the partials, as k_attn_dec writes them: the maximum in natural units (the scores were in base 2)
    const size_t oA = ((size_t) tA * H + kvh * G + rA % G) * n_chunk + blockIdx.x;
    const size_t oB = ((size_t) tB * H + kvh * G + rB % G) * n_chunk + blockIdx.x;
    const bool liveA = okA && c0 <= posA, liveB = okB && c0 <= posB;   // (a chunk past a row's cells: nothing)
#pragma unroll
    for (int n = 0; n < OT; ++n) {
        const int d = part * kDims + n * 8 + 2 * tig;
        if (liveA) *reinterpret_cast<float2*>(pacc + oA * HD + d) = make_float2(o[n][0], o[n][1]);
        if (liveB) *reinterpret_cast<float2*>(pacc + oB * HD + d) = make_float2(o[n][2], o[n][3]);
    }
    if (part == 0 && tig == 0) {
        if (liveA) {
            pm[oA] = lA > 0.f ? mA / kLog2e : -INFINITY;
            pl[oA] = lA;
        }
        if (liveB) {
            pm[oB] = lB > 0.f ? mB / kLog2e : -INFINITY;
            pl[oB] = lB;
        }
    }
}

}   // namespace lamina::kernels::fa_dec
