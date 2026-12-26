// include/lamina/kernels/cpu/expert.hpp - the CPU's Q2_0 arithmetic: Flash-Next's expert geometry and the Q2_0 blob
// layout (the draft layer's experts), the planar quantized activation (`ActQ`), and the Q2_0 rows in the GGUF block
// layout (src/kernels/cpu/q2_avx2.cpp).
//
// THE CONTRACT THAT MATTERS, because collapsing it is invisible and cannot match ggml's logits: one Q2_0
// WEIGHT block is QK=64 weights with one fp16 scale, while one ACTIVATION chunk is QKA=32 elements with
// its OWN scale.  So a weight block spans TWO activation chunks with two different scales.  Using one scale
// per weight block is the natural-looking mistake.
#pragma once

#include "lamina/core/geometry.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace lamina::kernels::cpu {

// ---- Flash-Next's expert geometry (core/geometry.hpp's compiled one) and the Q2_0 block ----
inline constexpr int H = 2560;   // n_embd
inline constexpr int FF = 640;   // expert intermediate width
inline constexpr int NE = 512;   // routed experts per layer
static_assert(H == lamina::core::kCompiledGeometry.n_embd && FF == lamina::core::kCompiledGeometry.n_ff,
              "the CPU expert path is compiled for core/geometry.hpp");
inline constexpr int QK = 64;                               // QK2_0: weights per fp16 scale
inline constexpr int QKA = 32;                              // QK8_1/QK8_0: ACTIVATION elements per scale
inline constexpr int BB = 18;                               // bytes per 64-weight Q2_0 block: 2 fp16-scale + 16 codes
inline constexpr int MAXC = H / QKA;                        // 80 activation chunks across the widest reduction
inline constexpr int ROW_GU = H * 2 / 8;                    // 640 B of codes per gate/up row
inline constexpr int ROW_D = FF * 2 / 8;                    // 160 B of codes per down row
inline constexpr int SC_GU = H / QK;                        // 40 weight blocks per gate/up row
inline constexpr int SC_D = FF / QK;                        // 10 weight blocks per down row
inline constexpr size_t BLOB = 3ull * (H * FF * BB / QK);   // 1,382,400

// ---- one Q2_0 expert's blob (the draft layer's: core/mtp.cpp's q2_blob, s2_expert_grouped.cu) ----
inline constexpr size_t O_GU_CODES = 0;
inline constexpr size_t O_D_CODES = 2ull * FF * ROW_GU;
inline constexpr size_t O_GU_SCALES = O_D_CODES + 1ull * H * ROW_D;
inline constexpr size_t O_D_SCALES = O_GU_SCALES + 2ull * FF * SC_GU * 2;

/// One activation in Lamina's planar storage: `QKA` elements a chunk, each chunk with its FP32 scale (a ggml Q8_0
/// block stores fp16), rounded half away from zero.  A 64-weight block spans two chunks.
struct ActQ {
    alignas(64) int8_t q[H];
    float scale[MAXC];
    /// `q` in the rows' order (q2_avx2.cpp explains it).  Per pair p of 64-value blocks:
    /// `qp[128p + 32k + 16h + i] = q[128p + 64h + 4i + k]`, `psum[8p + 4h + m]` = the sum of q[128p + 64h + 16m .. +
    /// 16), `pscale[8p + 2c + e] = scale[4p + c]`; zeros for the block an odd count leaves out of its last pair.
    alignas(32) int8_t qp[H];
    alignas(32) int32_t psum[H / 16];
    alignas(32) float pscale[H / 16];
    int blocks = 0;   ///< the 64-value blocks there
};
static_assert(SC_GU % 2 == 0, "ActQ: the widest activation in whole pairs of blocks");

/// `x` -> `a`, per chunk: s = max|x| / 127, q = x * (1 / s) + copysign(0.5) in float, truncated (half away from zero,
/// and +-(0.5 - 2^-25) away too; not _mm*_round_ps's half to even), clamped to +-127.  `n` must be a multiple of
/// QKA (of QK for the rows) and at most H; nothing is allocated.
void act_quant(const float* x, int n, ActQ& a);

/// The most tokens a multi-token row kernel and a pool job take.
inline constexpr int MAXT = kMmvqMaxCols;
/// The tokens of a group for the rows' entries (native_gu_rows, native_down_rows, q2_rows) and the pool's jobs:
/// 1 .. MAXT, which their pointer arrays and the kernels' token switches hold.  Another count is a caller's bug,
/// refused with a message naming `who`, then abort() (a pool worker cannot throw), instead of rows read or written
/// past their arrays or left unwritten.
[[noreturn]] void refuse_group(int nt, const char* who);
inline void check_group(int nt, const char* who) {
    if (nt < 1 || nt > MAXT) refuse_group(nt, who);
}

/// Rows [r0, r1) of a Q2_0 matrix in the GGUF block layout (18 bytes per 64 weights, `row_bytes` per row, `nblocks`
/// blocks each) against `nt` activations (1 .. MAXT, act_quant's of that width): out[t][r].  It and act_quant are for a
/// CPU with AVX2 (q2_native_kernels), the same bits on each.
void q2_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0,
             int r1);
/// q2_rows with or without AVX-VNNI, for its tests; q2_rows_vnni: whether q2_rows takes it
void q2_rows_v(bool with_vnni, const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
               float* const* out, int r0, int r1);
bool q2_rows_vnni() noexcept;

}   // namespace lamina::kernels::cpu
