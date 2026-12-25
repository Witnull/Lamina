// The MMQ's product (a prompt chunk's) against the MMVQ's (a window's) of the same blocks and activations, for each
// format both take: the same integer sums, added up in another order.  The activations are whole multiples of a scale
// that the window's FP16 and the chunk's FP32 hold alike.  Rows in whole tiles of the MMQ and
// not, chunks of its narrow and its widest tile.
#include "../kernels/parity.hpp"
#include "../kernels/random_blocks.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

namespace K = lamina::kernels;
namespace mmq = lamina::prefill::mmq;
using lamina::GgmlType;

namespace {

constexpr int kIn = 768, kMostRows = 200, kSkipped = 77;   // (ctest's skip: no device)
constexpr int kBlock = 32, kMostCode = 127;                // q8_1's values a scale, its largest code
constexpr float kScale = 0.03125f;
// The relative difference allowed: float rounding alone, or also a scale or its product with a min that llama.cpp's
// kernels round
constexpr double kExact = 1e-6, kRounded = 1e-3;

/// The relative difference of the two products of [n_out, kIn] random blocks of `type` and T rows
double difference(mmq::Context& ctx, int type, int n_out, int T, const DevBuf<float>& x, std::mt19937& rng,
                  cudaStream_t s) {
    const DevBuf<uint8_t> w(random_blocks(type, K::native_mmvq_weight_bytes(type, kIn, n_out), rng));
    DevBuf<uint8_t> window(K::native_q8_1_bytes(kIn, K::kMmvqMaxCols)), chunk(mmq::q8_bytes(T, kIn));
    DevBuf<float> want((size_t) T * n_out), got(want.n);
    for (int r = 0; r < T; r += K::kMmvqMaxCols) {
        const int n = std::min(K::kMmvqMaxCols, T - r);
        K::native_quantize_q8_1(x.p + (size_t) r * kIn, window.p, kIn, n, s);
        K::native_mmvq(type, w.p, window.p, want.p + (size_t) r * n_out, kIn, n_out, n, s);
    }
    mmq::quantize(x.p, nullptr, chunk.p, type, kIn, kIn, T, s);
    ctx.run_dense(w.p, type, n_out, kIn, chunk.p, T, got.p, n_out, s);
    check(cudaStreamSynchronize(s), "products");
    return rel_l1(want.get(), got.get());
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return kSkipped;
    cudaStream_t s;
    check(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> code(-kMostCode, kMostCode);
    std::vector<float> h((size_t) kMostRows * kIn);
    for (size_t i = 0; i < h.size(); ++i) h[i] = kScale * (float) (i % kBlock == 0 ? kMostCode : code(rng));
    const DevBuf<float> x(h);
    mmq::Context ctx;
    bool ok = true;
    const std::pair<int, double> formats[] = {
        {GgmlType::Q4_0, kExact},    {GgmlType::Q4_1, kExact},      {GgmlType::Q5_0, kExact},
        {GgmlType::Q5_1, kExact},    {GgmlType::Q8_0, kExact},      {GgmlType::Q2_K, kRounded},
        {GgmlType::Q4_K, kRounded},  {GgmlType::Q5_K, kRounded},    {GgmlType::IQ1_S, kRounded},
        {GgmlType::IQ1_M, kExact},   {GgmlType::IQ2_XXS, kRounded}, {GgmlType::IQ2_XS, kRounded},
        {GgmlType::IQ2_S, kRounded}, {GgmlType::IQ3_XXS, kRounded}, {GgmlType::IQ3_S, kExact},
        {GgmlType::IQ4_NL, kExact},  {GgmlType::IQ4_XS, kExact}};
    for (const auto& [type, allowed] : formats) {
        if (!mmq::supported(type)) {   // (a build without the overlay's formats)
            std::printf("%-8s not on the MMQ here\n", lamina::ggml_type_name((uint32_t) type));
            continue;
        }
        double worst = 0;
        for (const int n_out : {640, 1003})
            for (const int T : {9, kMostRows}) worst = std::max(worst, difference(ctx, type, n_out, T, x, rng, s));
        const bool same = worst < allowed;
        std::printf("%-8s %s, relative difference up to %.1e\n", lamina::ggml_type_name((uint32_t) type),
                    same ? "ok" : "FAILED", worst);
        ok = ok && same;
    }
    std::printf("mmq_format_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
