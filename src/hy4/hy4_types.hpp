// src/hy4/hy4_types.hpp - the constants and plain structs of Hy4-flash's kernels that the path's host code reads too
// (hy4_kernels.cuh and hy4_prompt.cuh include it): the row kernels' threads, a cached latent
// row's widths, iHC's slices, the MTP block's empty state, M-RoPE's table, the attention's tiles and splits.  No CUDA
// in it.
#pragma once

#include "lamina/hy4/kernel_sizes.hpp"

#include <cstdint>

namespace hy4k {
namespace sizes = lamina::hy4::sizes;

constexpr int kThreads = 256;
constexpr int kRowWarps = kThreads / 32;    // the warp-a-row kernels' warps a block
constexpr int kRowThreads = 1024;           // the wide row kernels' block: a window's row in few loads a thread
constexpr int kRowMaxN = sizes::kEmbdMax;   // the widest row they hold in shared memory
constexpr int kLatent = sizes::kLatent;
constexpr int kRot = sizes::kRot;        // a head's rotated values (n_rot)
constexpr int kKvRow = kLatent + kRot;   // halves of a cached latent row: the kernels' fixed width
constexpr int kHead = sizes::kHead;      // a query head's values before absorption (k_head: its nope, then kRot)
/// A cached latent row in q8_0 (--kv q8_0): its 576 values in int8, then its eighteen 32-value blocks' scales in FP16
/// (llama.cpp's q8_0 rounding: d = amax / 127, q = round(x / d)), padded to whole 16-byte pieces: 624 bytes against
/// FP16's 1,152.  The attention widens a row into the halves it reads (d * q rounded to FP16).
constexpr int kKvQ8Row = 624;
static_assert(kKvRow + kKvRow / 32 * 2 <= kKvQ8Row && kKvQ8Row % 16 == 0, "the q8_0 row's bytes");
constexpr int kHcSlices = 16;   // iHC's pre-mix in two passes (k_hc_pre1, k_hc_pre2): the first's blocks a row
/// The MTP block's input state of the first position (k_gather_states: zeros), as a ring slot's index
constexpr int kNoState = -1000000;
/// M-RoPE's positions (rope_pos): a cell's three (time, row, column) in `tab`, the sections' pairs s1 and s2; `tab`
/// null: the cell's index
struct MRope {
    const int32_t* tab = nullptr;
    int s1 = 0, s2 = 0;
};

}   // namespace hy4k

namespace hy4p {
/// Query rows of an attention block: one row's head group (a layer's heads in whole groups)
constexpr int kQRows = lamina::hy4::sizes::kHeadGroup;
constexpr int kTileCells = 32;   // cells a tile
/// The decode's attention over lists of up to `ld` cells (k_attn_dec): `n` splits of `per` cells, whole tiles
struct AttnSplits {
    int per, n;
};
constexpr AttnSplits attn_splits(int ld) {
    constexpr int kMost = 16, kLeast = 2 * kTileCells;   // splits a list; cells a split
    const int even = (ld / kMost + kTileCells - 1) / kTileCells * kTileCells, per = even > kLeast ? even : kLeast;
    return {per, (ld + per - 1) / per};
}
}   // namespace hy4p
