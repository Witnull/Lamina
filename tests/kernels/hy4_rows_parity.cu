// Hy4-flash's row kernels of a window (src/hy4/hy4_kernels.cuh) against FP64: the norm into floats and q8_1 rows, iHC's
// pre-mix in two passes with the next norm, and its post with the write's norm.
#include "../../src/hy4/hy4_kernels.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "parity.hpp"

#include <algorithm>
#include <cstring>
#include <random>

namespace {

constexpr double kTolerance = 2e-6;
constexpr float kEps = 1e-6f, kHcEps = 1e-4f, kMag = 2.f;
constexpr int S = 4, kMixes = 2 * S;   // the streams, a layer's mixes
constexpr int kSkipped = 77;           // ctest's SKIP_RETURN_CODE
using Q8 = hy4k::BlockQ8_1;

std::mt19937 rng(17);

std::vector<float> normal(size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    std::generate(v.begin(), v.end(), [&] { return d(rng); });
    return v;
}

/// 1 / rms of n values
double inv_rms(const double* x, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    return 1 / std::sqrt(ss / n + (double) kEps);
}

bool close(const std::vector<double>& want, const std::vector<float>& got, const char* what, int n, int T) {
    const double e = rel_l1(want, got);
    if (e <= kTolerance) return true;
    std::fprintf(stderr, "%d wide, %d rows: %s differ from FP64 by %.2e\n", n, T, what, e);
    return false;
}

/// The q8_1 rows `got` against the quantizer's of the float rows `x`, bit for bit
bool image(const DevBuf<float>& x, const DevBuf<Q8>& got, const char* what, int n, int T) {
    DevBuf<Q8> want(got.n);
    lamina::kernels::quantize_q8_1_rows(x.p, T, n, want.p, nullptr);
    if (std::memcmp(want.get().data(), got.get().data(), got.n * sizeof(Q8)) == 0) return true;
    std::fprintf(stderr, "%d wide, %d rows: %s's q8_1 rows are not the quantizer's\n", n, T, what);
    return false;
}

bool norm(int n, int T) {
    const size_t total = (size_t) T * n;
    const std::vector<float> x = normal(total, 0.f, 3.f), w = normal((size_t) n, 1.f, 0.1f);
    const DevBuf<float> dx(x), dw(w), y(total);
    const DevBuf<Q8> both(total / 32), alone(total / 32);
    hy4k::k_rms_wide<<<T, hy4k::kRowThreads>>>(dx.p, n, dw.p, y.p, n, both.p, n, kEps);
    hy4k::k_rms_wide<<<T, hy4k::kRowThreads>>>(dx.p, n, dw.p, nullptr, 0, alone.p, n, kEps);
    check(cudaGetLastError(), "k_rms_wide");
    std::vector<double> want(x.begin(), x.end());
    for (int t = 0; t < T; ++t) {
        double* row = want.data() + (size_t) t * n;
        const double r = inv_rms(row, n);
        for (int c = 0; c < n; ++c) row[c] *= r * w[(size_t) c];
    }
    return close(want, y.get(), "the norms", n, T) && image(y, both, "the norm", n, T) &&
           image(y, alone, "the norm alone", n, T);
}

/// A layer's read of its streams, then a write of rows y (+ add) by the weights the read made
bool mix(int n, int T, bool shared) {
    const size_t total = (size_t) T * n, flat = (size_t) S * n;
    const std::vector<float> X = normal(total * S, 0.f, 1.f), fn = normal(kMixes * flat, 0.f, 0.01f),
                             scale = {0.7f, 0.4f}, base = normal(kMixes, 0.f, 1.f), w = normal((size_t) n, 1.f, 0.1f),
                             y = normal(total, 0.f, 1.f), add = normal(total, 0.f, 1.f);
    const DevBuf<float> dX(X), dfn(fn), dscale(scale), dbase(base), dw(w), dy(y), dadd(add);
    const DevBuf<float> part((size_t) T * hy4k::kHcSlices * (kMixes + 1)), post((size_t) T * S), xh(total), xn(total);
    const DevBuf<Q8> xq(total / 32);
    hy4k::k_hc_pre1<<<dim3(hy4k::kHcSlices, T), hy4k::kThreads>>>(dX.p, dfn.p, (int) flat, kMixes, part.p);
    hy4k::k_hc_pre2<<<T, hy4k::kRowThreads>>>(dX.p, part.p, dscale.p, dbase.p, S, n, kMixes, kEps, kHcEps, kMag, post.p,
                                              xh.p, dw.p, xn.p, kEps, xq.p);
    hy4k::k_rms_post<<<dim3((n + hy4k::kRowThreads - 1) / hy4k::kRowThreads, T), hy4k::kRowThreads>>>(
        dy.p, shared ? dadd.p : nullptr, dw.p, dX.p, post.p, S, n, kEps);
    check(cudaGetLastError(), "the pre-mix and the post");
    std::vector<double> read(total), normed(total), weights((size_t) T * S), streams(X.begin(), X.end());
    for (int t = 0; t < T; ++t) {
        double* row = streams.data() + t * flat;
        const double r = inv_rms(row, (int) flat);
        double pre[S];
        for (int j = 0; j < kMixes; ++j) {
            double dot = 0;
            for (size_t i = 0; i < flat; ++i) dot += (double) fn[(size_t) j * flat + i] * row[i];
            const double s = 1 / (1 + std::exp(-(dot * r * scale[(size_t) (j / S)] + base[(size_t) j])));
            if (j < S) pre[j] = s + (double) kHcEps;
            else weights[(size_t) (t * S + j - S)] = s * kMag + (double) kHcEps;
        }
        std::vector<double> write((size_t) n);
        double *h = read.data() + (size_t) t * n, *hn = normed.data() + (size_t) t * n;
        for (int c = 0; c < n; ++c) {
            h[c] = 0;
            for (int j = 0; j < S; ++j) h[c] += pre[j] * row[(size_t) j * n + c];
            write[(size_t) c] = (double) y[(size_t) t * n + c] + (shared ? (double) add[(size_t) t * n + c] : 0);
        }
        const double rh = inv_rms(h, n), rw = inv_rms(write.data(), n);
        for (int c = 0; c < n; ++c) {
            hn[c] = h[c] * rh * w[(size_t) c];
            for (int j = 0; j < S; ++j)
                row[(size_t) j * n + c] += write[(size_t) c] * rw * w[(size_t) c] * weights[(size_t) (t * S + j)];
        }
    }
    return close(weights, post.get(), "the post weights", n, T) && close(read, xh.get(), "the pre-mix", n, T) &&
           close(normed, xn.get(), "its norm", n, T) && image(xn, xq, "the pre-mix's norm", n, T) &&
           close(streams, dX.get(), "the streams", n, T);
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return kSkipped;
    for (int n : {32, 1024, 1056, 3072, hy4k::kRowMaxN})   // below, at and between multiples of a block
        for (int T : {1, 3, 8})
            if (!norm(n, T) || !mix(n, T, false) || !mix(n, T, true)) return 1;
    std::printf("hy4_rows_parity: PASS\n");
    return 0;
}
