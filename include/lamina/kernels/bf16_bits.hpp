// include/lamina/kernels/bf16_bits.hpp - the bf16 conversions, written out, as bits.
//
// bf16 is the TOP HALF of an f32, so `f32_from_bf16` is a shift and needs no rounding at all.  The forward
// direction does: ggml's `ggml_compute_fp32_to_bf16` adds `((i >> 16) & 1) + 0x7FFF` and truncates 16 bits.
//
// The `& 1` is on bit 16, the lowest kept bit, so that an exact tie rounds to even.
#pragma once

#include "lamina/kernels/hd.hpp"

#include <cstdint>
#include <cstring>

namespace lamina::kernels {

/// Round-to-nearest-even f32 -> bf16, returned as raw bits in the LOW half of the uint16.
///
/// A NaN is passed through, quieted, as `ggml_compute_fp32_to_bf16` does.  The rounding add alone
/// carries out of the mantissa for a NaN (0x7FFFFFFF would give 0x8000, -0, and 0x7F800001 0x7F80, +inf),
/// masking it.  The test is on the magnitude bits, the result keeps the sign and the top mantissa bits and sets
/// the quiet bit (64 = bit 6 of the bf16).  Every non-NaN input, infinities included, takes the rounding add.
LAMINA_HD inline uint16_t bf16_from_f32(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

/// bf16 bits -> f32.  Exact, and no rounding: the low 16 bits of an f32 are simply zero.
LAMINA_HD inline float f32_from_bf16(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

}   // namespace lamina::kernels
