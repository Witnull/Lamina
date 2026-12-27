// src/hy4/slot_moves.hpp - which experts move into the GPUs' slots (Engine::plan_moves; host only): in each layer the
// GPUs together should hold the most used experts, as many as they have slots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace lamina::hy4 {

/// A slot's expert: none, or one whose copy is in flight
constexpr int32_t kEmptySlot = -1, kPendingSlot = -2;

/// A planned move: expert e into slot k of GPU gi's slots of layer li (its resident `out` leaving it, or none)
struct Planned {
    float gain;
    int li, gi, k;
    int32_t e, out;
};

/// Layer li's experts and its GPUs' slots as they are
struct LayerSlots {
    std::span<const int32_t> order;                // the experts, the most used first
    std::span<const float> use;                    // [expert]: its routing counts
    std::span<const char> moving;                  // [expert]: its copy into a slot is in flight
    std::vector<std::span<const int32_t>> slots;   // [GPU][slot]: its expert, kEmptySlot or kPendingSlot
};

/// The moves of layer li, added to `moves`: each expert that should be on a GPU and is on none, the most used first,
/// takes an empty slot, else the slot of the least used resident outside those experts while that one is used less by
/// a margin (a copy costs the link, and counts this near change places from one plan to the next).
inline void plan_layer_moves(int li, const LayerSlots& l, std::vector<Planned>& moves) {
    constexpr float kRatio = 1.25f, kCounts = 0.5f;   // the margin
    size_t total = 0;
    std::vector<char> on_gpu(l.order.size(), 0), top(l.order.size(), 0);
    for (const auto& s : l.slots) {
        total += s.size();
        for (const int32_t e : s)
            if (e >= 0) on_gpu[(size_t) e] = 1;
    }
    const auto wanted = l.order.first(std::min(total, l.order.size()));
    std::vector<int32_t> in;
    for (const int32_t e : wanted) {
        top[(size_t) e] = 1;
        if (!on_gpu[(size_t) e] && !l.moving[(size_t) e]) in.push_back(e);
    }
    if (in.empty()) return;
    std::vector<Planned> empty, leaving;   // the slots that may take one
    for (size_t gi = 0; gi < l.slots.size(); ++gi)
        for (size_t k = 0; k < l.slots[gi].size(); ++k) {
            const int32_t e = l.slots[gi][k];
            if (e == kEmptySlot) empty.push_back({0.f, li, (int) gi, (int) k, -1, -1});
            else if (e >= 0 && !top[(size_t) e] && !l.moving[(size_t) e])
                leaving.push_back({l.use[(size_t) e], li, (int) gi, (int) k, -1, e});
        }
    std::stable_sort(leaving.begin(), leaving.end(),
                     [](const Planned& a, const Planned& b) { return a.gain < b.gain; });
    size_t at_empty = 0, at_leaving = 0;
    for (const int32_t e : in) {
        const float use = l.use[(size_t) e];
        Planned mv;
        if (at_empty < empty.size()) {
            mv = empty[at_empty++];
        } else {
            if (at_leaving >= leaving.size() || use <= kRatio * leaving[at_leaving].gain + kCounts) return;
            mv = leaving[at_leaving++];
        }
        mv.gain = use - mv.gain;
        mv.e = e;
        moves.push_back(mv);
    }
}

/// The `most` moves with the largest gain, that one first
inline void keep_best_moves(std::vector<Planned>& moves, size_t most) {
    std::stable_sort(moves.begin(), moves.end(), [](const Planned& a, const Planned& b) { return a.gain > b.gain; });
    if (moves.size() > most) moves.resize(most);
}

}   // namespace lamina::hy4
