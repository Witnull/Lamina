// include/lamina/program/picture_rows.hpp - the pictures of a prompt's chunk on their way to a card (Qwen3.6, Gemma 4,
// Mistral 5 Nano): the encoder's rows go from the request straight over their cells' embedding rows, a chunk's with the
// chunk, so that no card holds a request's pictures and a chunk without one waits for nothing.
#pragma once

#include "lamina/core/run_owned.hpp"
#include "lamina/program/serve_io.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::program {

/// `n` rows of a chunk from its row `to` on: the request's picture rows (ImageCells::rows) from `from` on
struct PictureRun {
    int64_t to = 0, from = 0, n = 0;
};

/// The runs of picture rows in the T cells from cell `at` on
inline std::vector<PictureRun> picture_runs(const ImageCells& ir, int64_t at, int64_t T) {
    std::vector<PictureRun> runs;
    for (const ImageCells::Picture& pc : ir.pictures) {
        const int64_t first = std::max(pc.cell, at), end = std::min(pc.cell + pc.n, at + T);
        if (first < end) runs.push_back({first - at, ir.row(first), end - first});
    }
    return runs;
}

/// The pictures' rows of the T cells from cell `at` on over x's, [T][n_embd], behind `st`'s work.  They lie in pageable
/// memory: the host waits until `st` has come to them.
inline void lay_picture_rows(const ImageCells& ir, int64_t at, int64_t T, float* x, int64_t n_embd, cudaStream_t st) {
    for (const PictureRun& r : picture_runs(ir, at, T))
        LAMINA_CK(cudaMemcpyAsync(x + r.to * n_embd, ir.rows.data() + r.from * n_embd,
                                  (size_t) (r.n * n_embd) * sizeof(float), cudaMemcpyHostToDevice, st));
}

}   // namespace lamina::program
