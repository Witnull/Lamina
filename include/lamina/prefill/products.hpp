// include/lamina/prefill/products.hpp - a forward's products on one card for the engine paths that hold every weight
// in VRAM in its GGUF blocks: out [T][n_out] = W in, the input's image made once for the products after it (a decode
// or verify window's q8_1 for the native MMVQ, interleaved from two rows; a prompt chunk's for llama.cpp's MMQ, one an
// image layout; F16 and BF16 matrices' rows rounded to their form for the tensor cores, a window's floats on MMVF;
// F32 matrices' sums in floats throughout).
#pragma once

#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/graph_branches.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace lamina::prefill {

/// A matrix of floats (F16, BF16, F32): float activations, not the MMVQ's q8_1
bool float_matrix(const lamina::core::Mat& w);

/// x's n floats rounded to nearest-even F16, or (bf16) BF16, as ggml rounds them (llama.cpp's cuBLAS path's input)
void round16(const float* x, uint16_t* y, int64_t n, bool bf16, cudaStream_t st);

/// out [T][w.n_out] = w . x for a float matrix, sums in floats: a window's rows (8 at most), each weight read once ...
void float_window(const lamina::core::Mat& w, const float* x, float* out, int T, cudaStream_t st);
/// ... a prompt chunk's on the tensor cores, `x16` the rows in the matrix's 16-bit form (round16; unread for F32)
void float_chunk(const lamina::core::Mat& w, const float* x, const uint16_t* x16, float* out, int T,
                 const lamina::kernels::GemmScratch& scratch, cudaStream_t st);

/// y[i] = row rows[i] of x [][n] rounded to BF16: a prompt chunk's entries, sorted by expert, for bf16_experts
void gather_bf16(const float* x, const int32_t* rows, uint16_t* y, int64_t n_rows, int n, cudaStream_t st);
/// A chunk's BF16 experts on the tensor cores, a product each over its rows, the sums FP32: expert e of `n` has the
/// rows [bounds[e], bounds[e + 1]) (on the host), its matrix [n_out][n_in] at w + e * stride + off; `x` [][n_in] and
/// `y` [][n_out] begin at row bounds[0]
struct Bf16Experts {
    const uint8_t* w = nullptr;
    size_t stride = 0;
    const int32_t* bounds = nullptr;
    int n = 0;
};
void bf16_experts(const Bf16Experts& e, size_t off, const uint16_t* x, int n_in, float* y, int n_out,
                  const lamina::kernels::GemmScratch& scratch, cudaStream_t st);

struct Products {
    static constexpr int kNoImage = -1;     ///< pimg, p16: no image of the input yet
    static constexpr int kQ81Image = -2;    ///< the MMVQ's q8_1 image in xq (MMQ's: its format's mmq::ds_layout)
    static constexpr int kF16Image = -3;    ///< x16 holds the input in F16
    static constexpr int kBF16Image = -4;   ///< ... in BF16

    int window = 0;         ///< the most rows a window takes (the MMVQ's columns, 8 at most); more: a prompt chunk
    bool steady = false;    ///< the model keeps this card busy from token to token (native_mmvq_steady)
    bool use_mmq = false;   ///< a prompt chunk's products on MMQ (a matrix whose format or width it does not take:
                            ///< the MMVQ's pieces of `window` rows)
    void* xq = nullptr;     ///< q8_1 activations [rows][widest input]
    void* xil = nullptr;    ///< a window's q8_1 columns interleaved (native_quantize_q8_1_il)
    void *xq2 = nullptr, *xil2 = nullptr;   ///< a second pair, as xq and xil hold a window's (SecondImage)
    void* mq_x = nullptr;                   ///< MMQ's image of a prompt chunk's input
    uint16_t* x16 = nullptr;   ///< [rows][widest input] a prompt chunk's input in a float matrix's 16-bit form
    std::unique_ptr<mmq::Context> mctx;
    lamina::kernels::GemmScratch gscr;      ///< the tensor cores' split sums
    lamina::core::GraphBranches branches;   ///< a captured window's (not started: its products run in turn)
    // the input quant() named last and the images held of it
    const float* px = nullptr;
    int pn = 0, pimg = kNoImage, p16 = kNoImage;

    /// The input of the products after it: T rows of n floats (a window's q8_1 image at once, 2+ rows interleaved too;
    /// a prompt chunk's made by mm() for its matrix's format, once for the formats of one image)
    void quant(const float* in, int n, int T, cudaStream_t st);
    /// out [T][w.n_out] = w . quant's input
    void mm(const lamina::core::Mat& w, float* out, int T, cudaStream_t st);
    /// A product of quant's input: out [T][w.n_out] = w . it
    struct Out {
        const lamina::core::Mat& w;
        float* out;
    };
    /// mm() for each of `outs` with a matrix (its d not null), bitwise: a window's of one format in one launch, where
    /// the format has it (native_mmvq_jobs_format), the others beside it on the graph's branches
    void mm_group(std::initializer_list<Out> outs, int T, cudaStream_t st);

    /// A window's inputs in the second pair of buffers while it lives: the products of a branch beside another's
    class SecondImage {
    public:
        SecondImage(Products& p, int T) : p_(p), on_(T <= p.window && p.xq2 != nullptr) { swap(); }
        ~SecondImage() { swap(); }
        SecondImage(const SecondImage&) = delete;
        SecondImage& operator=(const SecondImage&) = delete;

    private:
        void swap() {
            if (!on_) return;
            std::swap(p_.xq, p_.xq2);
            std::swap(p_.xil, p_.xil2);
            p_.pimg = kNoImage;
        }
        Products& p_;
        bool on_;
    };

private:
    void mm_float(const lamina::core::Mat& w, float* out, int T, cudaStream_t st);
};

}   // namespace lamina::prefill
