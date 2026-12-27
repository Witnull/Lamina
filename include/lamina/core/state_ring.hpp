// include/lamina/core/state_ring.hpp - the length of a ring that holds a state's last cells by position (a window
// layer's K and V, an indexer's tail): one rule for every path.  Header-only and GPU-free.
#pragma once

#include <cstdint>

namespace lamina::core {

/// The cells a path with such rings goes back without a checkpoint: a short answer and its turn's tags (a tool call
/// the next prompt renders otherwise), a few words at a text's end
inline constexpr int64_t kRingRewind = 64;

/// The cells of a ring (a position's slot: position % cells) whose rows each read the last `reach` cells, their own
/// among them.  A forward writes `rows` rows, one of them kept at least: the rejected ones stay written past the
/// state's end, in the slots of its oldest cells.  From there the state goes back `rewind` cells at most, counted from
/// the most it held (SequenceCache::free_rewind; 0: by checkpoints alone), and still finds every cell its next row
/// reads.  Rounded up to whole `grain`s (a kernel's tile, a group read in one run).
constexpr int64_t ring_cells(int64_t reach, int64_t rows, int64_t rewind, int64_t grain = 1) {
    return (reach + rows + rewind + grain - 1) / grain * grain;
}

}   // namespace lamina::core
