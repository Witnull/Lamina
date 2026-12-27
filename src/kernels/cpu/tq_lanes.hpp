// src/kernels/cpu/tq_lanes.hpp - a trellis lane's weights in a YMM, for tq_avx2.cpp and tq_avx512.cpp (each built for
// its instruction set, hence the internal linkage: tq_states.hpp).
#pragma once

#include "tq_states.hpp"

#include <immintrin.h>

namespace lamina::kernels::cpu::tq_detail {
namespace {

/// Lane l's 16 weights
template <int T> inline __m256i lane_weights(const TqEntry<T>* tab, uint64_t lane) {
    const auto at = [&](int j) { return tab[TqWords<T>::state(lane, j)]; };
    if constexpr (TqWords<T>::kLaneSteps == 8)
        return _mm256_set_epi32((int) at(7), (int) at(6), (int) at(5), (int) at(4), (int) at(3), (int) at(2),
                                (int) at(1), (int) at(0));
    else return _mm256_set_epi64x((long long) at(3), (long long) at(2), (long long) at(1), (long long) at(0));
}

}   // namespace
}   // namespace lamina::kernels::cpu::tq_detail
