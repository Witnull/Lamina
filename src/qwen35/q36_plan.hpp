// src/qwen35/q36_plan.hpp - what the Qwen3.6 engine plans from plain numbers: one GPU's prompt chunk and the first
// chunks over a layer split.  CPU only (tests/core/qwen35_plan_test.cpp).
#pragma once

#include "lamina/platform/units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lamina::qwen35 {

/// What one GPU's prompt chunk is chosen from, in bytes
struct ChunkRoom {
    double free = 0;                // its free VRAM with the weights in, the experts yet to come
    double experts = 0;             // the main layers' experts
    double kv_cell = 0;             // a session's K / V a cell
    int ctx = 0, sessions = 1;      // each session's cells
    double reserve = 0;             // what it keeps free past kVramReserve (negative: less)
    double loan = 0;                // what a loan asked of the card takes
    double expert_vram = -1;        // --expert-vram (negative: not given)
    bool placed_by_slots = false;   // --expert-slots: some of the experts stay in RAM
};

/// The prompt chunk of one GPU that holds the model alone: the largest that fits beside every expert, else, with
/// experts in RAM, 2048 rows (a chunk brings a layer's experts over the bus once, for all its rows), fewer on a small
/// card, whose room the experts need.
inline int prompt_chunk(const ChunkRoom& r) {
    constexpr int kLeast = 512;
    constexpr int kMostBesideSlots = 1024;         // several sessions: a chunk holds the others' windows up
    constexpr double kAtLeast = 1.1 * kGiB;        // the engine's buffers at kLeast rows
    constexpr double kRoomAtLeast = 2.75 * kGiB;   // ... with what the experts' placement keeps free beside them
    constexpr double kPerRow = 0.5 * kMiB;         // a row more
    constexpr double kCellsIn = 8192;              // one session's cells within those
    constexpr double kPartialsCell = 512;          // the decode attention's partials a cell
    constexpr double kFor2048 = 7.5 * kGiB, kFor1024 = 5.5 * kGiB;   // the free VRAM a chunk takes, experts in RAM
    const double cells = std::max(0.0, (double) r.ctx * (r.kv_cell * r.sessions + kPartialsCell) -
                                           kCellsIn * (r.kv_cell + kPartialsCell));
    const bool every_expert =
        !r.placed_by_slots &&
        (r.expert_vram >= 0 ? r.experts <= r.expert_vram : r.experts + kAtLeast + cells + r.reserve <= r.free);
    if (!every_expert) return r.free >= kFor2048 ? 2048 : r.free >= kFor1024 ? 1024 : kLeast;
    if (r.expert_vram >= 0) return kLeast;
    for (const int c : {4096, 2048, 1024})
        if ((r.sessions == 1 || c <= kMostBesideSlots) &&
            r.experts + kRoomAtLeast + (double) (c - kLeast) * kPerRow + cells + r.loan + r.reserve <= r.free)
            return c;
    return kLeast;
}

constexpr int kRampTile = 128;   // the prompt GEMMs' widest tile
constexpr int kRampFirst = 2 * kRampTile;

/// A prompt's first chunks over a layer split, then chunks of `most` rows (empty: from the first one on).  The first
/// one runs on the stages before the slowest alone; where that one comes later, small first chunks that grow start it
/// sooner, and it never waits: each chunk at most g times the one before (g: the slowest stage's time over the
/// slowest's before it, in steps of 1 / kSteps, so that starts whose times differ a little read a prompt in the same
/// chunks and write the same text), in whole tiles, from the smallest chunk that grows by a tile.  `ms`: each stage's
/// time of one chunk.
inline std::vector<int> ramp_rows(const std::vector<float>& ms, int most) {
    constexpr double kSteps = 4;
    std::vector<int> rows;
    const auto slow = std::max_element(ms.begin(), ms.end());
    const double g =
        slow == ms.begin() ? 1.0 : std::round(*slow / *std::max_element(ms.begin(), slow) * kSteps) / kSteps;
    const double least = kRampTile / (g - 1);   // a chunk under it grows by less than a tile (g 1: none grows)
    if (least < most)
        for (int r = std::max(kRampFirst, (int) std::ceil(least / kRampTile) * kRampTile); r < most;
             r = (int) (r * g) / kRampTile * kRampTile)
            rows.push_back(r);
    return rows;
}

}   // namespace lamina::qwen35
