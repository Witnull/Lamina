// Products::mm_group against mm() a matrix: bitwise, for a window's rows and a chunk's (the MMVQ's pieces), Q8_0
// matrices beside one of floats, one of Q4_0 and an absent one, and more of them than a launch takes; the same in a
// graph, its products on branches beside another input's.
#include "../kernels/parity.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/prefill/products.hpp"

#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <vector>

using lamina::GgmlType;
using lamina::core::Mat;
using lamina::prefill::Products;

namespace {

constexpr int kIn = 1024, kWindow = lamina::kernels::kMmvqMaxCols, kChunk = 2 * kWindow + 3;
constexpr size_t kQ80Block = 34, kQ40Block = 18;

/// rows of kIn values in blocks of `block` bytes, the scale first
std::vector<uint8_t> block_rows(int rows, size_t block, std::mt19937& rng) {
    std::vector<uint8_t> h((size_t) kIn / 32 * block * rows);
    for (uint8_t& b : h) b = (uint8_t) rng();
    for (size_t at = 0; at < h.size(); at += block) {   // (each block's scale a small finite half)
        const uint16_t scale = (uint16_t) (0x1400 + (rng() & 0x3ff));
        std::memcpy(&h[at], &scale, sizeof scale);
    }
    return h;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd;
    const auto floats = [&](size_t n) {
        std::vector<float> v(n);
        for (float& f : v) f = nd(rng);
        return v;
    };
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    const DevBuf<float> x(floats((size_t) kChunk * kIn)), wf(floats((size_t) kIn * 48));
    const DevBuf<float> x2(floats((size_t) kChunk * kIn));
    const DevBuf<uint8_t> xq(lamina::kernels::native_q8_1_bytes(kIn, 1) * kChunk),
        xil(lamina::kernels::native_q8_1_il_bytes(kIn, kWindow)), xq2(lamina::kernels::native_q8_1_bytes(kIn, kWindow)),
        xil2(lamina::kernels::native_q8_1_il_bytes(kIn, kWindow));
    Products pr;
    pr.window = kWindow;
    pr.xq = xq.p;
    pr.xil = xil.p;

    const int n_outs[] = {3072, 24, 512, 7, 2048, 72, 128};   // (one more than a launch takes)
    static_assert(std::size(n_outs) == lamina::kernels::kMmvqJobs + 1);
    std::vector<std::unique_ptr<DevBuf<uint8_t>>> weights;
    std::vector<Mat> q8;
    for (int n : n_outs) {
        weights.push_back(std::make_unique<DevBuf<uint8_t>>(block_rows(n, kQ80Block, rng)));
        q8.push_back({weights.back()->p, (int) GgmlType::Q8_0, kIn, n});
    }
    const Mat f32{reinterpret_cast<const uint8_t*>(wf.p), (int) GgmlType::F32, kIn, 48};
    const DevBuf<uint8_t> wq4(block_rows(640, kQ40Block, rng));
    const Mat q4{wq4.p, (int) GgmlType::Q4_0, kIn, 640}, absent;

    size_t total = 0;
    for (const Mat& w : q8) total += (size_t) w.n_out * kChunk;
    total += (size_t) (f32.n_out + q4.n_out) * kChunk;
    const std::vector<float> none(total, -1.f);
    DevBuf<float> apart(none), grouped(none);
    bool same = true;
    for (int T : {1, 2, 3, kWindow, kChunk}) {
        apart.put(none);
        grouped.put(none);
        std::vector<size_t> at{0};
        for (const Mat& w : q8) at.push_back(at.back() + (size_t) w.n_out * kChunk);
        const size_t at_q4 = at.back() + (size_t) f32.n_out * kChunk;
        const bool window = T <= kWindow;   // (a chunk's float products take the tensor cores' scratch: windows alone)
        pr.quant(x.p, kIn, T, st);
        for (size_t i = 0; i < q8.size(); ++i) pr.mm(q8[i], apart.p + at[i], T, st);
        if (window) pr.mm(f32, apart.p + at.back(), T, st);
        pr.mm(q4, apart.p + at_q4, T, st);
        pr.quant(x.p, kIn, T, st);
        float* g = grouped.p;
        pr.mm_group({{q8[0], g + at[0]},
                     {q8[1], g + at[1]},
                     {q8[2], g + at[2]},
                     {q8[3], g + at[3]},
                     {q8[4], g + at[4]},
                     {q8[5], g + at[5]},
                     {q8[6], g + at[6]}},
                    T, st);
        if (window) pr.mm_group({{f32, g + at.back()}, {q8[1], g + at[1]}}, T, st);
        pr.mm_group({{q8[2], g + at[2]}, {absent, nullptr}, {q4, g + at_q4}, {q8[3], g + at[3]}}, T, st);
        check(cudaStreamSynchronize(st), "products");
        const std::vector<float> a = apart.get(), b = grouped.get();
        const bool eq = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        std::printf("%d rows: %s\n", T, eq ? "bitwise" : "DIFFERENT");
        same = same && eq;
    }
    // a captured window: a group's products and, with the second pair of images, another input's at once
    pr.xq2 = xq2.p;
    pr.xil2 = xil2.p;
    pr.branches.start();
    for (int T : {1, 2, 3, kWindow}) {
        apart.put(none);
        grouped.put(none);
        const Mat* const mats[] = {&q8[0], &q8[2], &q4, &f32};
        std::vector<size_t> at{0};
        for (const Mat* w : mats) at.push_back(at.back() + (size_t) w->n_out * kWindow);
        const auto group = [&](float* y) {
            pr.quant(x.p, kIn, T, st);
            pr.mm_group({{*mats[0], y}, {*mats[1], y + at[1]}, {*mats[2], y + at[2]}, {*mats[3], y + at[3]}}, T, st);
        };
        const auto other = [&](float* y, cudaStream_t on) {
            const Products::SecondImage image(pr, T);
            pr.quant(x2.p, kIn, T, on);
            pr.mm(q4, y + at[4], T, on);
            pr.mm(q8[4], y + at[4] + (size_t) q4.n_out * kWindow, T, on);
        };
        group(apart.p);
        other(apart.p, st);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        pr.branches.each(st, 2, [&](int i, cudaStream_t on) {
            if (i == 0) other(grouped.p, on);
            else group(grouped.p);
        });
        check(cudaStreamEndCapture(st, &graph), "end of the capture");
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        check(cudaGraphLaunch(exec, st), "launch");
        check(cudaStreamSynchronize(st), "a graph");
        const std::vector<float> pa = apart.get(), pb = grouped.get();
        const bool eq = std::memcmp(pa.data(), pb.data(), pa.size() * sizeof(float)) == 0;
        std::printf("%d rows, on a graph's branches: %s\n", T, eq ? "bitwise" : "DIFFERENT");
        same = same && eq;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    std::printf("products_group_parity: %s\n", same ? "PASS" : "FAIL");
    return same ? 0 : 1;
}
