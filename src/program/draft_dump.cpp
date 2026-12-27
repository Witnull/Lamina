// src/program/draft_dump.cpp - --dump-draft-data's three files a request (draft_dump.hpp).
#include "draft_dump.hpp"

#include "lamina/kernels/f16_bits.hpp"
#include "lamina/program/serve_io.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace lamina::program {

bool DraftDump::open(std::string& err) {
    close();
    broken.clear();
    const std::string base = dir + "/req" + std::to_string(k++);
    r16 = std::fopen((base + ".r16").c_str(), "wb");
    meta = std::fopen((base + ".meta").c_str(), "wb");
    rounds = std::fopen((base + ".rounds").c_str(), "wb");
    if (!r16 || !meta || !rounds) {
        err = "--dump-draft-data: cannot write " + base + ".*";
        close();
        return false;
    }
    return true;
}

void DraftDump::close() {
    for (std::FILE** f : {&r16, &meta, &rounds})
        if (*f) {
            if (std::fclose(*f) != 0 && broken.empty()) broken = "a file could not be written to its end";
            *f = nullptr;
        }
}

bool DraftDump::whole(std::string& err) const {
    if (!broken.empty()) err = "--dump-draft-data: " + broken + " (" + dir + ")";
    return broken.empty();
}

void DraftDump::write(std::FILE* f, const void* data, size_t bytes) {
    if (std::fwrite(data, 1, bytes, f) != bytes && broken.empty()) broken = "a record could not be written";
}

void DraftDump::put_rows(const float* dev, int64_t n, int64_t D) {
    rows.resize((size_t) (n * D));
    h16.resize(rows.size());
    if (const cudaError_t e = cudaMemcpy(rows.data(), dev, rows.size() * sizeof(float), cudaMemcpyDeviceToHost);
        e != cudaSuccess) {
        broken = std::string("the rows' copy from the GPU: ") + cudaGetErrorString(e);
        return;
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        if (std::fabs(rows[i]) > 65000.0f) ++overflow;
        h16[i] = lamina::kernels::f16_from_f32(rows[i]);
    }
    write(r16, h16.data(), h16.size() * sizeof(uint16_t));
}

void DraftDump::put_meta(int32_t pos, int32_t tok, int32_t next, const float* row, int64_t n_vocab) {
    int32_t head[4] = {pos, tok, next, row ? TOP : 0};
    int32_t ids[TOP] = {};
    float lp[TOP] = {};
    if (row != nullptr) {
        const auto top = top_logprobs(row, n_vocab, TOP);
        for (size_t j = 0; j < top.size(); ++j) {
            ids[j] = top[j].first;
            lp[j] = (float) top[j].second;
        }
    }
    write(meta, head, sizeof head);
    write(meta, ids, sizeof ids);
    write(meta, lp, sizeof lp);
}

void DraftDump::put_round(int32_t p, int32_t T, int32_t a, const int32_t* d, const float* dp, const float* chance,
                          int32_t kept) {
    const int32_t h[3] = {p, T, a};
    write(rounds, h, sizeof h);
    write(rounds, d, 3 * sizeof *d);
    write(rounds, dp, 3 * sizeof *dp);
    write(rounds, chance, 3 * sizeof *chance);
    write(rounds, &kept, sizeof kept);
}

}   // namespace lamina::program
