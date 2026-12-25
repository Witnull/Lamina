// fa_dec_parity: the decode attention on the tensor cores (lamina/kernels/fa_dec.cuh) against FP64 on synthetic
// queries, keys and values: FP16 cells and q8_0 rows, the 256- and 512-wide heads, one to four m-tiles a block, a
// window's rows at and across a chunk's edge, a sliding window, and rows of separate sessions (a block a row, each at
// a position of its session).  The chunks' partials are merged here as the engines' merge kernels do.
#include "lamina/kernels/fa_dec.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace fa_dec = lamina::kernels::fa_dec;
namespace q8_rows = lamina::kernels::q8_rows;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "%s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);                   \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

constexpr int kChunk = 256;
constexpr double kTol = 3e-3;   // the largest error against FP64, relative to the row's largest output: FP16 Q and P
int g_fail = 0, g_checks = 0;

/// Token t at its own position of its session's cells [HKV][ctx][HD]
struct Cells {
    const __half* const* kc;
    const __half* const* vc;
    const int32_t* at_pos;
    int ctx, win;
    __device__ const __half* k(int t) const { return kc[t]; }
    __device__ const __half* v(int t) const { return vc[t]; }
    __device__ size_t at(int kvh, int p) const { return (size_t) kvh * ctx + p; }
    __device__ int pos(int t) const { return at_pos[t]; }
    __device__ int window() const { return win; }
};

/// `pos`: the tokens' positions; `apart`: each token a session's (else one session's, the positions in a row)
struct Shape {
    int G, HKV;
    std::vector<int32_t> pos;
    int window;
    bool apart;
};

template <class T> T* to_device(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

/// Random cells: `bytes` as the kernel reads them (FP16, or q8_0 rows), `ref` the values those hold
template <int HD, bool Q8>
void make_cells(size_t cells, std::mt19937& rng, std::vector<uint8_t>& bytes, std::vector<float>& ref) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t row = Q8 ? q8_rows::row_bytes(HD) : (size_t) HD * 2;
    bytes.assign(cells * row, 0);
    ref.resize(cells * HD);
    for (size_t c = 0; c < cells; ++c) {
        uint8_t* r = bytes.data() + c * row;
        float* o = ref.data() + c * HD;
        for (int i = 0; i < HD; ++i) o[i] = nd(rng);
        if constexpr (!Q8) {
            for (int i = 0; i < HD; ++i) {
                const __half h = __float2half(o[i]);
                std::memcpy(r + 2 * i, &h, 2);
                o[i] = __half2float(h);
            }
        } else {
            for (int b = 0; b < HD / 32; ++b) {   // 32 values in int8, their FP16 scale after the row's values
                float amax = 0.f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(o[b * 32 + i]));
                const __half d = __float2half(amax / 127.f);
                std::memcpy(r + HD + 2 * b, &d, 2);
                for (int i = 0; i < 32; ++i) {
                    const int8_t v = (int8_t) std::clamp(std::lround(o[b * 32 + i] / __half2float(d)), -127l, 127l);
                    r[b * 32 + i] = (uint8_t) v;
                    o[b * 32 + i] = v * __half2float(d);
                }
            }
        }
    }
}

template <int HD, int MT, bool Q8> void check(const Shape& s) {
    const int T = (int) s.pos.size(), H = s.G * s.HKV;
    const int last = *std::max_element(s.pos.begin(), s.pos.end()), ctx = last + 9;
    const int lo = s.window > 0 ? std::max(0, s.pos[0] - s.window + 1) : 0;
    const int n_chunk = (last + 1 - lo + kChunk - 1) / kChunk + 1;   // (one past the rows' cells: writes nothing)
    const float scale = 1.f / std::sqrt((float) HD);
    std::mt19937 rng((uint32_t) (HD + MT * 7 + T * 31 + last + Q8));
    std::normal_distribution<float> nd(0.f, 1.5f);   // scores of a few units: softmaxes neither flat nor one-hot
    std::vector<float> q((size_t) T * H * HD);
    for (float& v : q) v = nd(rng);

    const int sessions = s.apart ? T : 1;
    std::vector<std::vector<float>> kref((size_t) sessions), vref((size_t) sessions);
    std::vector<uint8_t*> owned;
    std::vector<const __half*> kc, vc;
    for (int i = 0; i < sessions; ++i)
        for (const bool value : {false, true}) {
            std::vector<uint8_t> bytes;
            make_cells<HD, Q8>((size_t) s.HKV * ctx, rng, bytes, (value ? vref : kref)[(size_t) i]);
            owned.push_back(to_device(bytes));
            (value ? vc : kc).push_back(reinterpret_cast<const __half*>(owned.back()));
        }
    kc.resize((size_t) T, kc[0]);
    vc.resize((size_t) T, vc[0]);

    const size_t parts = (size_t) T * H * n_chunk;
    float* dq = to_device(q);
    const __half **dk = to_device(kc), **dv = to_device(vc);
    int32_t* dpos = to_device(s.pos);
    std::vector<float> acc(parts * HD, NAN), m(parts, NAN), l(parts, NAN);   // (a row the kernel misses shows)
    float *dacc = to_device(acc), *dm = to_device(m), *dl = to_device(l);
    const int rows = s.apart ? s.G : fa_dec::rows<MT>();
    const Cells cells{dk, dv, dpos, ctx, s.window};
    constexpr size_t smem = fa_dec::smem_bytes<HD, MT, Q8>();
    CK(cudaFuncSetAttribute(fa_dec::k_fa_dec<HD, MT, Q8, Cells>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) smem));
    fa_dec::k_fa_dec<HD, MT, Q8, Cells>
        <<<dim3(n_chunk, s.HKV, (T * s.G + rows - 1) / rows), fa_dec::threads<HD, MT>(), smem>>>(
            dq, cells, T, H, rows, scale, kChunk, n_chunk, dacc, dm, dl);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(acc.data(), dacc, acc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(m.data(), dm, m.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(l.data(), dl, l.size() * 4, cudaMemcpyDeviceToHost));
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dpos, (void*) dacc, (void*) dm, (void*) dl})
        cudaFree(p);
    for (uint8_t* p : owned) cudaFree(p);

    double worst = 0;
    bool past = false;   // a partial written for a chunk past its row's cells
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const int p = s.pos[(size_t) t], first = s.window > 0 ? std::max(0, p - s.window + 1) : 0;
            const size_t row = (size_t) t * H + h, base = (size_t) (h / s.G) * ctx;
            const float* k = kref[(size_t) (s.apart ? t : 0)].data() + base * HD;
            const float* v = vref[(size_t) (s.apart ? t : 0)].data() + base * HD;
            std::vector<double> w((size_t) p + 1, 0.), want(HD, 0.), got(HD, 0.);
            double top = -INFINITY, sum = 0;
            for (int c = first; c <= p; ++c) {
                double a = 0;
                for (int i = 0; i < HD; ++i) a += (double) q[row * HD + i] * k[(size_t) c * HD + i];
                top = std::max(top, w[(size_t) c] = a * scale);
            }
            for (int c = first; c <= p; ++c) sum += w[(size_t) c] = std::exp(w[(size_t) c] - top);
            for (int c = first; c <= p; ++c)
                for (int i = 0; i < HD; ++i) want[(size_t) i] += w[(size_t) c] / sum * v[(size_t) c * HD + i];

            const int seen = (p + 1 - lo + kChunk - 1) / kChunk;
            for (int c = seen; c < n_chunk; ++c) past |= !std::isnan(l[row * n_chunk + c]);
            double M = -INFINITY, den = 0;
            for (int c = 0; c < seen; ++c) M = std::max(M, (double) m[row * n_chunk + c]);
            for (int c = 0; c < seen; ++c) {
                const size_t o = row * n_chunk + c;
                const double f = std::exp(m[o] - M);
                den += f * l[o];
                for (int i = 0; i < HD; ++i) got[(size_t) i] += f * acc[o * HD + i];
            }
            double mag = 1e-30;
            for (double x : want) mag = std::max(mag, std::fabs(x));
            for (int i = 0; i < HD; ++i) {
                const double e = std::fabs(got[(size_t) i] / den - want[(size_t) i]) / mag;
                worst = std::isfinite(e) ? std::max(worst, e) : 1e30;
            }
        }
    ++g_checks;
    const bool ok = worst < kTol && !past;
    if (!ok) ++g_fail;
    std::printf("  HD %d MT %d %s G %d x %d, T %d at %d%s, window %d: worst %.2e of the row's largest%s%s\n", HD, MT,
                Q8 ? "q8_0" : "fp16", s.G, s.HKV, T, s.pos[0], s.apart ? " (sessions)" : "", s.window, worst,
                past ? ", a chunk past the cells written" : "", ok ? "" : "  FAILED");
}

/// T positions in a row from p0
std::vector<int32_t> from(int p0, int T) {
    std::vector<int32_t> p((size_t) T);
    for (int t = 0; t < T; ++t) p[(size_t) t] = p0 + t;
    return p;
}

template <bool Q8> void all() {
    // Qwen3.6's heads (8 query heads a KV head) and Qwen3.8-27B's (6)
    check<256, 1, Q8>({8, 2, from(0, 1), 0, false});           // the first cell alone
    check<256, 1, Q8>({8, 2, from(3000, 2), 0, false});        // deep, the last tile not whole
    check<256, 2, Q8>({8, 2, from(253, 4), 0, false});         // across a chunk's edge
    check<256, 4, Q8>({8, 2, from(1020, 8), 0, false});        // a full verify window
    check<256, 2, Q8>({6, 4, from(700, 5), 0, false});         // tokens split over m-tiles, rows left over
    check<256, 1, Q8>({8, 2, {900, 17, 255, 256}, 0, true});   // batch slots, no order in their positions
    // Gemma 4's 512-wide heads
    check<512, 1, Q8>({8, 1, from(1500, 1), 0, false});
    check<512, 2, Q8>({8, 2, from(510, 4), 0, false});
    check<512, 4, Q8>({16, 1, from(2047, 4), 0, false});
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("fa_dec_parity: no CUDA device\n");
        return 77;
    }
    std::printf("fa_dec_parity\n");
    all<false>();
    all<true>();
    check<256, 2, false>({8, 2, from(1200, 4), 512, false});   // a sliding window
    if (g_fail) {
        std::printf("FAILED: %d of %d checks\n", g_fail, g_checks);
        return 1;
    }
    std::printf("all %d checks within %.0e of FP64\n", g_checks, kTol);
    return 0;
}
