// src/kernels/cpu/q2_avx2.cpp - the Q2_0 expert rows and their activation quantizer on x86-64 (ggml-cpu has a scalar
// loop alone).  Compiled for AVX2, with a copy of the rows that takes AVX-VNNI where the CPU has it (q2_rows.inl).
//
// The arithmetic: codes 0..3 against the int8 activation per 32-value chunk, times the weight scale and the chunk
// scale, the -1 code offset taken in the integers.
//
//   * NO INTERLEAVE.  Byte i of a block's 16 code bytes holds the codes of values 4i..4i+3, code k at bits 2k.
//     `(bytes >> 2k) & 3` is therefore "plane k": the codes of values 4i+k, i = 0..15, in byte order.  The
//     activation is permuted ONCE per token (act_quant -> ActQ::qp) into the same plane order, so
//     plane k meets its activations with no shuffle.  Two blocks share one ymm (one per 128-bit lane).
//   * Of a pair's integer sums, lanes 0-1 of each 128-bit half are values 0..31 of the block (one activation chunk)
//     and lanes 2-3 values 32..63 (the next): the per-chunk scale is a precomputed per-token lane pattern
//     (ActQ::pscale), not a broadcast.
//   * The -1 code offset is subtracted in the integers: each lane minus the exact sum of the activations it
//     paired with (ActQ::psum), so sum((c-1)q) is exact.
//   * ONE FMA per two blocks per token: acc += (d0 x4 | d1 x4) * (float(isum) * pscale).
//
// The integer part is exact.  Every token's operations are the same whatever the group's width and the CPU, so its
// rows are bitwise the same alone or in a verify window, and on every x86-64 CPU.
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"

#include <immintrin.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// (LAMINA_AVXVNNI: see iq_avx2.cpp)
#if !defined(LAMINA_AVXVNNI)
#define LAMINA_AVXVNNI 0
#endif

namespace lamina::kernels::cpu {
namespace {

// Every row is reduced with ONE tree, ((x0+x1)+(x2+x3)) + ((x4+x5)+(x6+x7)), whether alone or four at a time (the
// hadd form below computes exactly that per row), so a row's bits do not depend on how the rows were cut into tasks.
inline float reduce1(__m256 v) {
    __m256 h = _mm256_hadd_ps(v, v);
    h = _mm256_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
}
inline __m128 reduce4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
}

namespace plain {
#define LAMINA_ROWS_VNNI 0
#define LAMINA_ROWS_FN
#include "q2_rows.inl"
#undef LAMINA_ROWS_FN
#undef LAMINA_ROWS_VNNI
}   // namespace plain
#if LAMINA_AVXVNNI
namespace vnni {
#define LAMINA_ROWS_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define LAMINA_ROWS_FN __attribute__((target("avxvnni")))
#else
#define LAMINA_ROWS_FN
#endif
#include "q2_rows.inl"
#undef LAMINA_ROWS_FN
#undef LAMINA_ROWS_VNNI
}   // namespace vnni
#endif

}   // namespace

bool q2_rows_vnni() noexcept { return LAMINA_AVXVNNI && cpu_avxvnni_ok(); }

void q2_rows_v([[maybe_unused]] bool with_vnni, const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a,
               int nt, float* const* out, int r0, int r1) {
    check_group(nt, "q2_rows");
    for (int t = 0; t < nt; ++t)
        if (a[t]->blocks != nblocks) {
            std::fprintf(stderr, "lamina: Q2_0 rows of %d blocks against an activation of %d\n", nblocks, a[t]->blocks);
            std::abort();
        }
#if LAMINA_AVXVNNI
    if (with_vnni) return vnni::rows(w, row_bytes, nblocks, a, nt, out, r0, r1);
#endif
    plain::rows(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void q2_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0,
             int r1) {
    q2_rows_v(q2_rows_vnni(), w, row_bytes, nblocks, a, nt, out, r0, r1);
}

namespace {
// ActQ::qp / psum / pscale from q and scale (see expert.hpp).  One 64-value block: four 16-byte groups, each
// shuffled to plane-major (4 bytes per plane), then a 4x4 dword transpose gives the four 16-byte planes.
void plane_image(ActQ& a, int nchunks) {
    const int nblk = nchunks / 2;
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i bias = _mm_set1_epi8(-128);
    for (int b = 0; b < nblk; ++b) {
        const int8_t* q = a.q + b * 64;
        __m128i s[4];
        for (int g = 0; g < 4; ++g) {
            const __m128i v = _mm_loadu_si128((const __m128i*) (q + 16 * g));
            s[g] = _mm_shuffle_epi8(v, shuf);
            // sum of 16 signed bytes: sad of (q ^ 0x80) = sum(q + 128), two 8-byte halves
            const __m128i sad = _mm_sad_epu8(_mm_xor_si128(v, bias), _mm_setzero_si128());
            a.psum[(b >> 1) * 8 + (b & 1) * 4 + g] = _mm_cvtsi128_si32(sad) + _mm_extract_epi16(sad, 4) - 16 * 128;
        }
        const __m128i t0 = _mm_unpacklo_epi32(s[0], s[1]), t1 = _mm_unpacklo_epi32(s[2], s[3]);
        const __m128i t2 = _mm_unpackhi_epi32(s[0], s[1]), t3 = _mm_unpackhi_epi32(s[2], s[3]);
        int8_t* dst = a.qp + (b >> 1) * 128 + (b & 1) * 16;
        _mm_store_si128((__m128i*) (dst), _mm_unpacklo_epi64(t0, t1));
        _mm_store_si128((__m128i*) (dst + 32), _mm_unpackhi_epi64(t0, t1));
        _mm_store_si128((__m128i*) (dst + 64), _mm_unpacklo_epi64(t2, t3));
        _mm_store_si128((__m128i*) (dst + 96), _mm_unpackhi_epi64(t2, t3));
    }
    if (nblk % 2 != 0) {   // the last pair's other block: zeros
        for (int k = 0; k < 4; ++k)
            _mm_store_si128((__m128i*) (a.qp + (nblk >> 1) * 128 + 32 * k + 16), _mm_setzero_si128());
        std::memset(a.psum + (nblk >> 1) * 8 + 4, 0, 4 * sizeof(int32_t));
        std::memset(a.pscale + (nblk >> 1) * 8 + 4, 0, 4 * sizeof(float));
    }
    for (int c = 0; c < 2 * nblk; ++c) {
        a.pscale[2 * c] = a.scale[c];
        a.pscale[2 * c + 1] = a.scale[c];
    }
    a.blocks = nblk;
}
}   // namespace

void act_quant(const float* x, int n, ActQ& a) {
    const int nchunks = n / QKA;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 half = _mm256_set1_ps(0.5f), mhalf = _mm256_set1_ps(-0.5f), zero = _mm256_setzero_ps();
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int k = 0; k < nchunks; ++k) {
        const float* xb = x + k * QKA;
        __m256 v[4];
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(xb + 8 * i);
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], absmask));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i q[4];
        for (int i = 0; i < 4; ++i) {
            const __m256 t = _mm256_mul_ps(v[i], vinv);
            const __m256 r = _mm256_add_ps(t, _mm256_blendv_ps(mhalf, half, _mm256_cmp_ps(t, zero, _CMP_GE_OQ)));
            q[i] = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(r), lo), hi);
        }
        // to int8 in registers (the values in +-127: the packs saturate none), the permute undoing their lane order
        const __m256i p16a = _mm256_packs_epi32(q[0], q[1]), p16b = _mm256_packs_epi32(q[2], q[3]);
        _mm256_storeu_si256((__m256i*) (a.q + k * QKA),
                            _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm));
        a.scale[k] = s;
    }
    plane_image(a, nchunks);
}

}   // namespace lamina::kernels::cpu
