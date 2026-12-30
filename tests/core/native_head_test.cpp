// tests/core/native_head_test.cpp - NativeHead (native_head.hpp) over a synthetic Flash-Next GGUF: output.weight's
// blocks on the device as the file holds them, its rows and their bytes; keep_rows keeping the first rows' bytes,
// the named rows past them behind (place() finds both) and refusing a count or a row it cannot keep; a second load, a
// head of another shape, a width not of whole 256-value rows, a file cut short and a head of no rows refused, by load()
// and by problem() (lamina check's); a BF16 head taken whole, its logits the FP32 inputs' products and each row's the
// same bits alone and among others.  A GPU, well under a second; no device: skipped (77).
#include "../check.hpp"
#include "gguf_fixture.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using lamina::GgmlType;

constexpr uint64_t kVocab = 16, kKept = 10;
constexpr uint8_t kSeed = 9;

/// The head's bytes on the device, `n` of them
std::vector<uint8_t> device_bytes(const void* d, uint64_t n) {
    std::vector<uint8_t> h((size_t) n);
    if (cudaMemcpy(h.data(), d, (size_t) n, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

/// A BF16 head's logits over `kRows` inputs, against the sums in doubles; every row alone gives the same bits
void bf16_logits() {
    constexpr int kRows = 5, kIn = 512;
    std::vector<uint16_t> w((size_t) kVocab * kIn);
    std::vector<float> x((size_t) kRows * kIn), got((size_t) kRows * kVocab), alone(got.size());
    uint32_t state = 1;
    auto next = [&] {   // values in [-1, 1)
        state = state * 1664525u + 1013904223u;
        return (float) (int32_t) state / 2147483648.0f;
    };
    for (uint16_t& v : w) v = lamina::kernels::bf16_from_f32(next());
    for (float& v : x) v = next();
    lamina::core::DeviceBuffer dw, dx, dy;
    check(dw.alloc(w.size() * 2) && dx.alloc(x.size() * 4) && dy.alloc(got.size() * 4), "the product's buffers");
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    lamina::core::Stream stream;
    check(stream.create(cudaStreamNonBlocking), "a stream");
    const auto product = [&](int first, int rows, float* out) {   // (a BF16 head writes no q8_1 rows)
        lamina::core::head_product(GgmlType::BF16, dw.get(), kVocab, dx.as<float>() + first * kIn, nullptr, nullptr,
                                   kIn, rows, dy.as<float>(), stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(out, dy, (size_t) rows * kVocab * 4, cudaMemcpyDeviceToHost);
    };
    product(0, kRows, got.data());
    double worst = 0;
    for (int r = 0; r < kRows; ++r) {
        product(r, 1, alone.data() + (size_t) r * kVocab);
        for (size_t o = 0; o < kVocab; ++o) {
            double sum = 0;
            for (int i = 0; i < kIn; ++i)
                sum += (double) lamina::kernels::f32_from_bf16(w[o * kIn + (size_t) i]) * x[(size_t) (r * kIn + i)];
            worst = std::fmax(worst, std::fabs(sum - got[(size_t) r * kVocab + o]));
        }
    }
    check(worst < 1e-4, "a BF16 head's logits: " + std::to_string(worst) + " off the sums in doubles at most");
    check(alone == got, "each row's logits alone: the same bits");
}

}   // namespace

int main() {
    std::printf("native_head_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "lamina-native-head-test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const uint64_t n_in = fixture::kFlashNext.embd;
    const uint64_t row = n_in / 32 * lamina::kQ8_0Bytes;   // a Q8_0 row's bytes
    const auto meta = fixture::metadata("qwen4exp", fixture::kFlashNext, kVocab);
    const std::vector<fixture::Tensor> head = {{"output.weight", {n_in, kVocab}, GgmlType::Q8_0, kSeed}};
    const fs::path path = dir / "model.gguf", cut = dir / "cut.gguf", none = dir / "none.gguf";
    fixture::write(path, meta, head);
    fixture::write(cut, meta, head, row);
    fixture::write(none, meta, {{"output.weight", {n_in, 0}, GgmlType::Q8_0, kSeed}});
    std::vector<uint8_t> file((size_t) (row * kVocab));
    for (size_t i = 0; i < file.size(); ++i) file[i] = fixture::pattern(kSeed, i);
    {
        lamina::core::NativeHead h;
        std::string err;
        const bool loaded = h.load({path.string()}, (int64_t) n_in, kVocab, err);
        check(loaded && h.loaded() && h.type() == GgmlType::Q8_0 && h.rows() == (int64_t) kVocab &&
                  h.row_bytes() == row && h.weight_bytes() == row * kVocab,
              "loaded: its type, rows and bytes" + (err.empty() ? "" : " (" + err + ")"));
        check(loaded && device_bytes(h.weights(), row * kVocab) == file, "its blocks as the file holds them");
        err.clear();
        check(!h.load({path.string()}, (int64_t) n_in, kVocab, err) && !err.empty(), "a second load: " + err);
        err.clear();
        check(!h.keep_rows((int64_t) kVocab, {}, err) && !h.keep_rows(0, {}, err) &&
                  !h.keep_rows((int64_t) kKept, {(int32_t) kVocab}, err) && h.rows() == (int64_t) kVocab,
              "keep_rows of every row, none, or a token past the vocabulary: refused");
        err.clear();
        const bool kept = h.keep_rows((int64_t) kKept, {14, 2, 11, 14}, err);   // (2 is among the first)
        std::vector<uint8_t> want(file.begin(), file.begin() + (long) (row * kKept));
        for (const long id : {11, 14})
            want.insert(want.end(), file.begin() + id * (long) row, file.begin() + (id + 1) * (long) row);
        check(kept && h.rows() == (int64_t) kKept && h.row_bytes() == row && h.weight_bytes() == want.size() &&
                  device_bytes(h.weights(), want.size()) == want,
              "keep_rows: the first rows' bytes, then two tokens' past them" + (err.empty() ? "" : " (" + err + ")"));
        check(h.place(0) == 0 && h.place(9) == 9 && h.place(11) == 10 && h.place(14) == 11 && h.place(12) == -1 &&
                  h.place(15) == -1 && h.place(-1) == -1,
              "place: a token's row where it is held, -1 where it is not");
    }
    struct Refusal {
        const char* name;
        fs::path file;
        uint64_t in, out;
    };
    const Refusal refused[] = {{"a head of another shape", path, n_in, kVocab + 1},
                               {"a width not of whole 256-value rows", path, n_in + 32, kVocab},
                               {"a file cut short", cut, n_in, kVocab},
                               {"a head of no rows", none, n_in, 0}};
    for (const Refusal& r : refused) {
        lamina::core::NativeHead h;
        std::string err;
        const bool loaded = h.load({r.file.string()}, (int64_t) r.in, (int64_t) r.out, err);
        check(!loaded && !h.loaded() && !err.empty(), std::string(r.name) + ": " + err);
    }
    for (const fs::path& f : {cut, none}) {   // lamina check's (the file's reader may refuse it first)
        std::string e;
        try {
            e = lamina::core::NativeHead::problem(lamina::GgufModel::open(f.string()), (int64_t) n_in);
        } catch (const std::exception& x) {
            e = std::string("the reader: ") + x.what();
        }
        check(!e.empty(), "problem(), " + f.filename().string() + ": " + e);
    }
    check(lamina::core::NativeHead::problem(lamina::GgufModel::open(path.string()), (int64_t) n_in).empty(),
          "problem(), the whole file: none");
    // a head left in F16 (llama-quantize's --leave-output-tensor): its type named
    const fs::path f16 = dir / "f16.gguf";
    fixture::write(f16, meta, {{"output.weight", {n_in, kVocab}, GgmlType::F16, kSeed}});
    const std::string f16_why =
        lamina::core::NativeHead::problem(lamina::GgufModel::open(f16.string()), (int64_t) n_in);
    check(f16_why.find("F16") != std::string::npos, "problem(), an F16 head: " + f16_why);
    const fs::path bf16 = dir / "bf16.gguf";
    fixture::write(bf16, meta, {{"output.weight", {n_in, kVocab}, GgmlType::BF16, kSeed}});
    {
        lamina::core::NativeHead h;
        std::string err = lamina::core::NativeHead::problem(lamina::GgufModel::open(bf16.string()), (int64_t) n_in);
        const bool loaded = err.empty() && h.load({bf16.string()}, (int64_t) n_in, kVocab, err);
        check(loaded && h.type() == GgmlType::BF16 && h.row_bytes() == n_in * 2 &&
                  h.weight_bytes() == n_in * 2 * kVocab,
              "a BF16 head: loaded" + (err.empty() ? "" : " (" + err + ")"));
    }
    bf16_logits();
    fs::remove_all(dir, ec);
    return finish();
}
