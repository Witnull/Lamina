// src/kernels/cpu/q2_rows.inl - the Q2_0 row kernels of q2_avx2.cpp.  Not a header: q2_avx2.cpp includes it twice, as
// iq_avx2.cpp does iq_avx2_rows.inl, whose head explains LAMINA_ROWS_VNNI and LAMINA_ROWS_FN.  The same bits either
// way.

/// The four planes of c's codes against their activations q, summed in int32
LAMINA_ROWS_FN inline __m256i dot_planes(const __m256i (&c)[4], const int8_t* q) {
    const auto plane = [q](int k) { return _mm256_load_si256((const __m256i*) (q + 32 * k)); };
    const __m256i q0 = plane(0), q1 = plane(1), q2 = plane(2), q3 = plane(3);
#if LAMINA_ROWS_VNNI
    const __m256i zero = _mm256_setzero_si256();
    return _mm256_add_epi32(_mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(zero, c[0], q0), c[1], q1),
                            _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(zero, c[2], q2), c[3], q3));
#else   // |pair| <= 2*3*127 = 762, four planes <= 3048: int16 holds them
    const __m256i s =
        _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(c[0], q0), _mm256_maddubs_epi16(c[1], q1)),
                         _mm256_add_epi16(_mm256_maddubs_epi16(c[2], q2), _mm256_maddubs_epi16(c[3], q3)));
    return _mm256_madd_epi16(s, _mm256_set1_epi16(1));
#endif
}

/// Pair `p` of a row's blocks, their code bytes `codes` and fp16 scales `d`, onto each token's sums
template <int NT>
LAMINA_ROWS_FN inline void add_pair(__m256i codes, uint32_t d, const ActQ* const* a, int p, __m256* acc) {
    const __m256i m3 = _mm256_set1_epi8(3), didx = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    const __m256 dp = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_cvtph_ps(_mm_cvtsi32_si128((int) d))), didx);
    const __m256i c[4] = {_mm256_and_si256(codes, m3), _mm256_and_si256(_mm256_srli_epi16(codes, 2), m3),
                          _mm256_and_si256(_mm256_srli_epi16(codes, 4), m3),
                          _mm256_and_si256(_mm256_srli_epi16(codes, 6), m3)};
    for (int t = 0; t < NT; ++t) {
        const __m256i sum = _mm256_sub_epi32(dot_planes(c, a[t]->qp + (size_t) p * 128),
                                             _mm256_load_si256((const __m256i*) (a[t]->psum + p * 8)));
        const __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_load_ps(a[t]->pscale + p * 8));
        acc[t] = _mm256_fmadd_ps(dp, v, acc[t]);
    }
}

template <int NT>
LAMINA_ROWS_FN inline void row_acc(const uint8_t* row, const ActQ* const* a, int nblocks, __m256* acc) {
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const int npairs = nblocks / 2;
    for (int p = 0; p < npairs; ++p) {
        const uint8_t* blk = row + (size_t) p * 2 * BB;
        uint16_t d0, d1;
        std::memcpy(&d0, blk, 2);
        std::memcpy(&d1, blk + BB, 2);
        const __m256i codes =
            _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 2))),
                                    _mm_loadu_si128((const __m128i*) (blk + BB + 2)), 1);
        add_pair<NT>(codes, (uint32_t) d0 | ((uint32_t) d1 << 16), a, p, acc);
    }
    if (nblocks % 2 != 0) {   // the last block alone, its pair's other half zeros
        const uint8_t* blk = row + (size_t) npairs * 2 * BB;
        uint16_t d0;
        std::memcpy(&d0, blk, 2);
        const __m256i codes =
            _mm256_inserti128_si256(_mm256_setzero_si256(), _mm_loadu_si128((const __m128i*) (blk + 2)), 0);
        add_pair<NT>(codes, d0, a, npairs, acc);
    }
}

template <int NT>
LAMINA_ROWS_FN void rows_nt(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out,
                            int r0, int r1) {
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        __m256 acc[4][NT];
        for (int k = 0; k < 4; ++k) row_acc<NT>(w + (size_t) (r + k) * row_bytes, a, nblocks, acc[k]);
        for (int t = 0; t < NT; ++t) _mm_storeu_ps(out[t] + r, reduce4(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
    }
    for (; r < r1; ++r) {
        __m256 acc[NT];
        row_acc<NT>(w + (size_t) r * row_bytes, a, nblocks, acc);
        for (int t = 0; t < NT; ++t) out[t][r] = reduce1(acc[t]);
    }
}

LAMINA_ROWS_FN void rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
                         float* const* out, int r0, int r1) {
    constexpr int kMost = 4;   // tokens a pass
    for (int t = 0; t < nt; t += kMost) switch (nt - t) {
            case 1: rows_nt<1>(w, row_bytes, nblocks, a + t, out + t, r0, r1); break;
            case 2: rows_nt<2>(w, row_bytes, nblocks, a + t, out + t, r0, r1); break;
            case 3: rows_nt<3>(w, row_bytes, nblocks, a + t, out + t, r0, r1); break;
            default: rows_nt<kMost>(w, row_bytes, nblocks, a + t, out + t, r0, r1); break;
        }
}
