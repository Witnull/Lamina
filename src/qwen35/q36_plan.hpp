// src/qwen35/q36_plan.hpp - what the Qwen3.6 engine plans from plain numbers: a layer split's stages, one GPU's prompt
// chunk, the experts a GPU holds and the first chunks over a layer split.  CPU only (tests/core/qwen35_plan_test.cpp).
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/expert_store.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace lamina::qwen35 {

/// What a layer split divides, in bytes
struct StageBytes {
    std::vector<uint64_t> layer, kv;   ///< each layer's tensors and states, its K / V a cell
    uint64_t embd = 0;                 ///< the first stage's embedding
    uint64_t last = 0, last_kv = 0;    ///< the last stage's head and MTP block, the block's K / V a cell
    uint64_t embd_copy = 0;            ///< the MTP block's embedding, on the last of several GPUs

    std::vector<uint64_t> layers_at(int64_t cells) const {
        std::vector<uint64_t> b = layer;
        for (size_t l = 0; l < b.size(); ++l) b[l] += kv[l] * (uint64_t) cells;
        return b;
    }
    uint64_t last_at(int64_t cells) const { return last + last_kv * (uint64_t) cells; }
    /// ... on `gpus` of them
    uint64_t total(int64_t cells, size_t gpus) const {
        const std::vector<uint64_t> b = layers_at(cells);
        return std::accumulate(b.begin(), b.end(), embd + last_at(cells) + (gpus > 1 ? embd_copy : 0));
    }
};

/// The stages' ends (the layer after each GPU's last) at `cells`: the fewest of the GPUs, in order, whose `room` holds
/// the model, which share its layers by their speeds as far as each holds them.  Empty: they do not hold it
inline std::vector<int> stages_at(const StageBytes& b, std::vector<uint64_t> room, std::vector<double> speed,
                                  int64_t cells) {
    const int nl = (int) b.layer.size();
    if (b.total(cells, 1) <= room[0]) return {nl};
    const std::vector<uint64_t> layers = b.layers_at(cells);
    const uint64_t last = b.last_at(cells) + b.embd_copy;
    room[0] = room[0] > b.embd ? room[0] - b.embd : 0;
    const std::vector<int> filled = core::fill_stages(layers, room, last, nl - 1);
    room.resize(filled.size());
    speed.resize(filled.size());
    if (!core::speeds_known(speed)) return filled;
    const std::vector<int> timed = core::timed_stages(layers, room, speed, last, nl - 1);
    return timed.empty() ? filled : timed;
}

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

/// What a GPU's routed experts are placed from, in bytes
struct ExpertRoom {
    std::vector<size_t> main;                // one expert of each main layer
    size_t mtp = 0;                          // ... of the MTP block (0: not on this GPU)
    int n = 0;                               // a layer's experts
    size_t free = 0;                         // the GPU's free VRAM
    size_t reserve = 0, least_reserve = 0;   // what is kept free, and the least of it
    size_t loan = 0;                         // what a loan asked of the card keeps free
    double expert_vram = -1;                 // --expert-vram (GiB; negative: not given)
    int expert_slots = 0;                    // --expert-slots (0: not given)
    bool main_first = false;                 // the main layers' experts may go before the MTP block's
};

struct ExpertPlan {
    int main = 0, mtp = 0;       // each main layer's experts in VRAM, and the MTP block's
    size_t vram = 0, ram = 0;    // what they take
    bool less_reserve = false;   // with the least reserve
};

/// Every expert in VRAM where they fit.  Where the main layers' alone do (UD-Q6_K_XL on 32 GB), if need be with the
/// least reserve, only the MTP block's are divided: the text is the all-in-VRAM text, the drafts pay.  Else the same
/// number of every layer's is in VRAM.
inline ExpertPlan plan_experts(const ExpertRoom& r) {
    constexpr size_t kLeftFree = (size_t) 256 << 20;    // the least of the card's VRAM the experts leave
    constexpr size_t kTightFree = (size_t) 512 << 20;   // ... and where their budget would take more
    constexpr size_t kMtpRoom = (size_t) 64 << 20;      // the stage of the MTP block's experts beside the main layers
    const auto past = [&](size_t keep) { return r.free > keep ? r.free - keep : 0; };
    const auto whole = [&](size_t expert) { return expert * (size_t) r.n + kWeightPad; };
    size_t main = 0;
    for (const size_t x : r.main) main += whole(x);
    const size_t total = main + (r.mtp > 0 ? whole(r.mtp) : 0);
    size_t budget = r.expert_vram >= 0 ? (size_t) (r.expert_vram * kGiB) : past(r.reserve);
    ExpertPlan p{r.n, r.n, total};
    bool main_whole = false;
    if (r.main_first && r.expert_slots <= 0 && r.expert_vram < 0 && total > budget) {
        p.less_reserve = main + kMtpRoom > budget && main + kMtpRoom <= past(r.least_reserve);
        if (p.less_reserve) budget = past(r.least_reserve);
        main_whole = main + kMtpRoom <= budget;
    }
    if (main_whole ? r.mtp == 0 : r.expert_slots <= 0 && total <= budget && total + kLeftFree <= r.free) return p;

    std::vector<size_t> divided;   // an expert of each layer that is
    if (!main_whole) divided = r.main;
    if (r.mtp > 0) divided.push_back(r.mtp);
    const size_t each = std::accumulate(divided.begin(), divided.end(), (size_t) 0);
    const size_t widest = divided.empty() ? 0 : *std::max_element(divided.begin(), divided.end());
    const size_t pads = divided.size() * kWeightPad;
    const auto bytes = [&](int held) {
        return (main_whole ? main : 0) + pads + (size_t) held * each +
               (size_t) core::stage_bytes(held < r.n ? widest : 0);
    };
    // (what a loan asked of this card keeps free never changes that every expert fits)
    const size_t loan = r.expert_vram >= 0 || main_whole ? 0 : r.loan;
    size_t room = budget > loan ? budget - loan : 0;
    if (room + kLeftFree > r.free) room = past(kTightFree);
    int held = r.expert_slots > 0 ? std::min(r.n, r.expert_slots) : r.n;
    while (r.expert_slots <= 0 && held > 0 && bytes(held) > room) --held;
    if (!main_whole) p.main = held;
    p.mtp = held;
    p.vram = bytes(held);
    p.ram = held < r.n ? (size_t) (r.n - held) * each + pads : 0;
    return p;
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
