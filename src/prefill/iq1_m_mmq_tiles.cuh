// src/prefill/iq1_m_mmq_tiles.cuh - the MMQ tile loader of IQ1_M, a format ggml-cuda's MMQ leaves out.  Included at the
// end of ggml-cuda's mmq-load-tiles.cuh by cmake/lamina_ggml_tq_overlay.cmake, which routes the type as IQ2_XS: int8
// weights with a scale every 16 values, against activations without sums.
//
// A weight is d * (g - 1 +- IQ1M_DELTA), g a grid value of 0 to 2, the sign a bit for every 8 weights.  With a delta of
// 1/8 it is (d / 8) * (8 g - 8 +- 1): an int8 value and the scale of its 16 weights, both exact.
#pragma once

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void
ggml_cuda_mmq_load_tiles_iq1_m(const char* __restrict__ x, const char* __restrict__ x_gate, int* __restrict__ x_tile,
                               const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);   // no fused gate/up path

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int* x_qs = (int*) x_tile;
    float* x_df = (float*) (x_qs + MMQ_TILE_NE_K * 2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ1_M, I);
    int* x_qs = (int*) x_tile;
    float* x_df = (float*) (x_qs + txs.qs);
#endif   // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int steps = 8;                                    // a weight's integer steps in one of the grid
    constexpr uint32_t minus = 0x09090909, plus = 0x07070707;   // 8 + 1 and 8 - 1, a byte each
    constexpr uint32_t nibbles = 0x0F0F0F0F;
    static_assert(IQ1M_DELTA * steps == 1.0f, "IQ1_M's delta is not an eighth");

    constexpr int values = 16;   // a thread's: those of one scale
    constexpr int threads_per_row = MMQ_ITER_K / values;
    constexpr int nrows = warp_size / threads_per_row;
    static_assert(MMQ_ITER_K == QK_K && warp_size % threads_per_row == 0, "bad MMQ_ITER_K");
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_m* bxi = (const block_iq1_m*) x + kbx0 + i * stride;
        const int high = bxi->qh[kqsx];

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        int* qs = x_qs + i * sram_stride + 4 * kqsx;
        float* df = x_df + i * sram_stride + kqsx;
#else
        int* qs = x_qs + i * (2 * MMQ_TILE_NE_K + 1) + 4 * kqsx;
        float* df = x_df + i * (2 * MMQ_TILE_NE_K * 2 / QI8_0) + i / (QI8_0 / 4) + kqsx;
#endif   // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

#pragma unroll
        for (int l = 0; l < 2; ++l) {   // 8 weights each: the grid index's high bits and the delta's sign in a nibble
            const int bits = high >> (4 * l);
            const uint32_t grid = iq1s_grid_gpu[bxi->qs[2 * kqsx + l] | ((bits & 0x07) << 8)];
            const uint32_t shift = (bits & 0x08) ? minus : plus;
            qs[2 * l + 0] = __vsub4((grid & nibbles) << 3, shift);
            qs[2 * l + 1] = __vsub4((grid & ~nibbles) >> 1, shift);
        }

        const uint16_t* sc = (const uint16_t*) bxi->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        *df = __half2float(scale.f16) * (2 * ((sc[kqsx / 4] >> (3 * (kqsx % 4))) & 0x07) + 1) / steps;
    }
}
