// tests/kernels/random_blocks.hpp - random GGUF blocks for the product tests: any codes, their scales (and mins)
// finite, halves in [2^-8, 2^-6), so every product is.
#pragma once

#include "lamina/artifact/ggml_type.hpp"

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

inline std::vector<uint8_t> random_blocks(int type, size_t bytes, std::mt19937& rng) {
    using lamina::GgmlType;
    constexpr size_t kIq1mScales = 48, kQ2kScales = 80;   // where these two keep theirs (ggml-common.h's blocks)
    int values = 0, block = 0;
    if (!lamina::block_geometry((uint32_t) type, values, block)) throw std::runtime_error("a type of no block size");
    std::vector<uint8_t> h(bytes);
    for (uint8_t& b : h) b = (uint8_t) rng();
    const auto random_half = [&] { return (uint16_t) (0x1c00 + rng() % 0x800); };
    for (size_t o = 0; o < bytes; o += (size_t) block) {
        const auto half = [&](size_t at) {
            const uint16_t v = random_half();
            std::memcpy(&h[o + at], &v, sizeof v);
        };
        switch (type) {
            case GgmlType::IQ1_M: {   // the scale in the high nibbles of its four 16-bit scale words
                const uint16_t v = random_half();
                for (int i = 0; i < 4; ++i) {
                    uint8_t& b = h[o + kIq1mScales + 2 * i + 1];
                    b = (uint8_t) ((b & 0x0F) | (((v >> (4 * i)) & 0xF) << 4));
                }
                break;
            }
            case GgmlType::MXFP4: h[o] = (uint8_t) (118 + rng() % 8); break;
            case GgmlType::NVFP4:
                for (int i = 0; i < 4; ++i) h[o + i] = (uint8_t) (0x30 + rng() % 0x20);
                break;
            case GgmlType::Q2_K:
                half(kQ2kScales);
                half(kQ2kScales + 2);
                break;
            case GgmlType::Q4_1:
            case GgmlType::Q5_1:
            case GgmlType::Q4_K:
            case GgmlType::Q5_K:
                half(0);
                half(2);
                break;
            default: half(0);
        }
    }
    return h;
}
