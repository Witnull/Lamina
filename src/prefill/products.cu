// src/prefill/products.cu - lamina/prefill/products.hpp: a card's products of a forward's rows on the native MMVQ,
// llama.cpp's MMQ, MMVF and the tensor cores.
#include "lamina/prefill/products.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/gemv_f32.cuh"
#include "lamina/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace lamina::prefill {

namespace K = lamina::kernels;
using lamina::core::Mat;

namespace {

constexpr int kRoundThreads = 256;

__global__ void k_round16(const float* x, uint16_t* y, int64_t n, bool bf16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16 ? K::bf16_from_f32(x[i]) : __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void k_gather_bf16(const float* x, const int32_t* rows, uint16_t* y, int64_t n_rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_rows * n) y[i] = K::bf16_from_f32(x[(size_t) rows[i / n] * n + i % n]);
}

}   // namespace

bool float_matrix(const Mat& w) {
    return w.type == lamina::GgmlType::F16 || w.type == lamina::GgmlType::BF16 || w.type == lamina::GgmlType::F32;
}

void round16(const float* x, uint16_t* y, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    k_round16<<<(unsigned) ((n + kRoundThreads - 1) / kRoundThreads), kRoundThreads, 0, st>>>(x, y, n, bf16);
    LAMINA_CK(cudaGetLastError());
}

void gather_bf16(const float* x, const int32_t* rows, uint16_t* y, int64_t n_rows, int n, cudaStream_t st) {
    if (n_rows <= 0) return;
    k_gather_bf16<<<(unsigned) ((n_rows * n + kRoundThreads - 1) / kRoundThreads), kRoundThreads, 0, st>>>(x, rows, y,
                                                                                                           n_rows, n);
    LAMINA_CK(cudaGetLastError());
}

void bf16_experts(const Bf16Experts& e, size_t off, const uint16_t* x, int n_in, float* y, int n_out,
                  const K::GemmScratch& scratch, cudaStream_t st) {
    for (int i = 0; i < e.n; ++i) {
        const size_t row = (size_t) (e.bounds[i] - e.bounds[0]);
        K::Gemm16 p;
        p.T = e.bounds[i + 1] - e.bounds[i];
        if (p.T == 0) continue;
        p.x = x + row * n_in;
        p.w = reinterpret_cast<const uint16_t*>(e.w + (size_t) i * e.stride + off);
        p.y = y + row * n_out;
        p.N = n_out;
        p.K = n_in;
        p.bf16 = true;
        K::gemm16(p, scratch, st);
    }
}

void float_window(const Mat& w, const float* x, float* out, int T, cudaStream_t st) {
    if (w.type == lamina::GgmlType::F32) {
        constexpr int kRows = K::kGemvF32Block / 32;
        K::k_gemv_f32<<<dim3((unsigned) ((w.n_out + kRows - 1) / kRows), (unsigned) T), K::kGemvF32Block, 0, st>>>(
            reinterpret_cast<const float*>(w.d), x, out, (int) w.n_in, (int) w.n_out, 1.f);
        LAMINA_CK(cudaGetLastError());
        return;
    }
    const auto* wd = reinterpret_cast<const uint16_t*>(w.d);
    if (w.type == lamina::GgmlType::F16) K::f16_gemv_fp32_mmvf_multi(x, wd, out, w.n_in, w.n_out, T, st);
    else K::bf16_gemv_fp32_mmvf_multi(x, wd, out, w.n_in, w.n_out, T, st);
}

void float_chunk(const Mat& w, const float* x, const uint16_t* x16, float* out, int T, const K::GemmScratch& scratch,
                 cudaStream_t st) {
    if (w.type == lamina::GgmlType::F32) {
        K::Gemm32 p;
        p.x = x;
        p.w = reinterpret_cast<const float*>(w.d);
        p.y = out;
        p.T = T;
        p.N = w.n_out;
        p.K = w.n_in;
        K::gemm32(p, scratch, st);
        return;
    }
    K::Gemm16 p;   // (the rows rounded as llama.cpp's cuBLAS path rounds them)
    p.x = x16;
    p.w = reinterpret_cast<const uint16_t*>(w.d);
    p.y = out;
    p.T = T;
    p.N = w.n_out;
    p.K = w.n_in;
    p.bf16 = w.type == lamina::GgmlType::BF16;
    K::gemm16(p, scratch, st);
}

namespace {
/// A window's q8_1 image, from two rows interleaved too
void window_image(const float* in, void* xq, void* xil, int n, int T, cudaStream_t st) {
    if (T == 1) K::native_quantize_q8_1(in, xq, n, 1, st);
    else K::native_quantize_q8_1_il(in, xq, xil, n, T, st);
}
/// A window's products of one format in one launch; false, nothing launched, where the kernels do not take them
bool launch_jobs(int type, const K::MmvqJob* jobs, int n, int n_in, int T, cudaStream_t st) {
    const auto launch = T == 1 ? K::native_mmvq_jobs : K::native_mmvq_il_jobs;
    return launch(type, jobs, n, n_in, T, st);
}
}   // namespace

void Products::quant(const float* in, int n, int T, cudaStream_t st) {
    px = in;   // (the float matrices read the floats)
    pn = n;
    p16 = kNoImage;
    pimg = kNoImage;
    if (T > window) return;   // a prompt chunk: mm() makes its image for each format
    window_image(in, xq, xil, n, T, st);
    pimg = kQ81Image;
}

void Products::mm(const Mat& w, float* out, int T, cudaStream_t st) {
    if (float_matrix(w)) {
        mm_float(w, out, T, st);
        return;
    }
    if (T == 1 && steady) {
        K::native_mmvq_steady(w.type, w.d, xq, out, w.n_in, w.n_out, st);
        return;
    }
    if (T <= window) {
        K::native_mmvq_il(w.type, w.d, xq, xil, out, w.n_in, w.n_out, T, st);
        return;
    }
    // (a matrix MMQ does not take: the MMVQ's pieces)
    const bool on_mmq = use_mmq && mmq::supported(w.type) && mmq::dense_fits(w.type, w.n_out);
    const int image = on_mmq ? mmq::ds_layout(w.type) : kQ81Image;
    const bool fresh = pimg != image;   // the input's image for this format (the formats of one image share it)
    pimg = image;
    if (on_mmq) {
        if (fresh) mmq::quantize(px, nullptr, mq_x, w.type, pn, pn, T, st);
        mctx->run_dense(w.d, w.type, w.n_out, w.n_in, mq_x, T, out, w.n_out, st);
        return;
    }
    const size_t qb = K::native_q8_1_bytes(w.n_in, 1);   // (the MMVQ's `window` rows at a time)
    for (int r0 = 0; r0 < T; r0 += window) {
        const int nc = std::min(window, T - r0);
        char* q = static_cast<char*>(xq) + (size_t) r0 * qb;
        if (fresh) K::native_quantize_q8_1(px + (size_t) r0 * pn, q, pn, nc, st);
        K::native_mmvq(w.type, w.d, q, out + (size_t) r0 * w.n_out, w.n_in, w.n_out, nc, st);
    }
}

void Products::mm_group(std::initializer_list<Out> outs, int T, cudaStream_t st) {
    K::MmvqJob jobs[K::kMmvqJobs];
    std::vector<const Out*> grouped, alone;
    for (const Out& o : outs) {
        if (o.w.d == nullptr) continue;
        const bool joins = grouped.empty() ? K::native_mmvq_jobs_format(o.w.type) : o.w.type == grouped[0]->w.type;
        if (T <= window && joins && grouped.size() < K::kMmvqJobs) {
            jobs[grouped.size()] = {o.w.d, xq, o.out, (int) o.w.n_out, xil};
            grouped.push_back(&o);
        } else {
            alone.push_back(&o);
        }
    }
    // (the joined launch last, on `st`)
    const int n = (int) alone.size(), joined = grouped.empty() ? 0 : 1;
    branches.each(st, n + joined, [&](int i, cudaStream_t on) {
        if (i < n) {
            mm(alone[(size_t) i]->w, alone[(size_t) i]->out, T, on);
            return;
        }
        if (grouped.size() > 1 && launch_jobs(grouped[0]->w.type, jobs, (int) grouped.size(), pn, T, on)) return;
        for (const Out* o : grouped) mm(o->w, o->out, T, on);
    });
}

void Products::mm_float(const Mat& w, float* out, int T, cudaStream_t st) {
    if (T <= window) {
        float_window(w, px, out, T, st);
        return;
    }
    const int image = w.type == lamina::GgmlType::F16 ? kF16Image : kBF16Image;
    if (w.type != lamina::GgmlType::F32 && p16 != image) {   // the rows' image once an input
        round16(px, x16, (int64_t) T * pn, image == kBF16Image, st);
        p16 = image;
    }
    float_chunk(w, px, x16, out, T, gscr, st);
}

}   // namespace lamina::prefill
