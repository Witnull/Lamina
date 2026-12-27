// Gemma 4's router (k_route_rows): the picks and weights of rows of ordinary logits against the softmax in FP64, and
// rows that hold a NaN or an infinite logit (a hidden state that overflowed): distinct experts of the model and weights
// that carry the NaN on, the rows beside them as without them.
#include "lamina/gemma4/kernel_sizes.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fa_dec.cuh"
#include "lamina/kernels/fa_frag.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/fa_tile64.cuh"
#include "lamina/kernels/session_ref.cuh"
#include "lamina/kernels/warp.cuh"
#include "parity.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>

namespace {
using lamina::gemma4::sizes::kMaxT;
// (the engine's kernels, in its order: gemma4_engine.cu)
#include "../../src/gemma4/gemma4_fa.cuh"
#include "../../src/gemma4/gemma4_kernels.cuh"

constexpr int E = 128, K = 8, T = 6;
constexpr double kTolerance = 1e-5;

struct Routing {
    std::vector<int32_t> ids;
    std::vector<float> weights;
};

Routing route(const std::vector<float>& logits, const std::vector<float>& scale) {
    const DevBuf<float> lg(logits), ds(scale);
    const DevBuf<int32_t> ids((size_t) T * K);
    const DevBuf<float> wts((size_t) T * K);
    g4k::k_route_rows<<<T, 32>>>(lg.p, ds.p, E, K, ids.p, wts.p);
    check(cudaDeviceSynchronize(), "k_route_rows");
    return {ids.get(), wts.get()};
}

/// row t of `got` is the softmax's top K, normalized over the picks and scaled
bool ordinary(const std::vector<float>& logits, const std::vector<float>& scale, const Routing& got, int t) {
    const float* lg = logits.data() + (size_t) t * E;
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    double sum = 0;
    for (int k = 0; k < K; ++k) sum += std::exp((double) lg[order[(size_t) k]] - lg[order[0]]);
    for (int k = 0; k < K; ++k) {
        const int e = order[(size_t) k];
        const size_t at = (size_t) t * K + k;
        const double want = std::exp((double) lg[e] - lg[order[0]]) / sum * scale[(size_t) e];
        if (got.ids[at] == e && std::fabs(got.weights[at] - want) <= kTolerance * want) continue;
        std::printf("  row %d, pick %d: expert %d, weight %g, expected %d, %g\n", t, k, got.ids[at], got.weights[at], e,
                    want);
        return false;
    }
    return true;
}

/// row t of `got` names K experts of the model, each once, its weights NaN
bool carries_nan(const Routing& got, int t) {
    std::vector<int32_t> ids(got.ids.begin() + (size_t) t * K, got.ids.begin() + (size_t) (t + 1) * K);
    std::sort(ids.begin(), ids.end());
    const bool experts = ids.front() >= 0 && ids.back() < E && std::adjacent_find(ids.begin(), ids.end()) == ids.end();
    const bool nan = std::all_of(got.weights.begin() + (size_t) t * K, got.weights.begin() + (size_t) (t + 1) * K,
                                 [](float w) { return std::isnan(w); });
    if (!experts || !nan) std::printf("  row %d: picks %d .. %d, NaN weights: %d\n", t, ids.front(), ids.back(), nan);
    return experts && nan;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("gemma4_route_test: no CUDA device: skipped\n");
        return 77;
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<float> logits((size_t) T * E), scale(E);
    for (float& v : logits) v = nd(rng);
    for (float& v : scale) v = 1.f + 0.1f * nd(rng);
    const auto row = [&](int t) { return logits.begin() + (size_t) t * E; };
    row(1)[37] = std::numeric_limits<float>::quiet_NaN();
    std::fill(row(3), row(4), std::numeric_limits<float>::quiet_NaN());
    row(4)[90] = std::numeric_limits<float>::infinity();
    const Routing got = route(logits, scale);
    int failed = 0;
    for (const int t : {0, 2, 5}) failed += !ordinary(logits, scale, got, t);
    for (const int t : {1, 3, 4}) failed += !carries_nan(got, t);
    std::printf("gemma4_route_test: %s\n", failed == 0 ? "ok" : "FAILED");
    return failed == 0 ? 0 : 1;
}
