// include/lamina/core/split_start.hpp - a layer split's start, the same for the engines over SplitCards
// (split_cards.hpp): the GPUs' room its plan divides, its cards, its experts in RAM, its context, and what it says of
// the cards.
#pragma once

#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/ram_experts.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

/// Each GPU's free VRAM past its `reserve`, the first current after
inline std::vector<uint64_t> free_rooms(const std::vector<int>& devs, const std::vector<uint64_t>& reserve) {
    std::vector<uint64_t> rooms;
    for (size_t i = 0; i < devs.size(); ++i) {
        LAMINA_CK(cudaSetDevice(devs[i]));
        size_t fr = 0, tot = 0;
        LAMINA_CK(device_mem_info(&fr, &tot));
        rooms.push_back(fr > reserve[i] ? fr - reserve[i] : 0);
    }
    LAMINA_CK(cudaSetDevice(devs[0]));
    return rooms;
}

/// A split's stages said, `bytes` of weights each, the last's `tail` with them (one stage: nothing)
inline void print_stages(const Stages& stages, const std::vector<uint64_t>& bytes, const char* tail) {
    const int S = stages.count();
    for (int s = 0; S > 1 && s < S; ++s)
        std::fprintf(stderr, "lamina: layers %d-%d on GPU %d, %.2f GiB%s\n", stages.begin(s),
                     stages.end[(size_t) s] - 1, stages.dev[(size_t) s], (double) bytes[(size_t) s] / lamina::kGiB,
                     s + 1 == S ? tail : "");
}

/// Engine e's cards, a stage each on `devs`, the first current
template <class E> void start_cards(E& e, const std::vector<int>& devs) {
    e.dev = devs[0];
    LAMINA_CK(cudaSetDevice(e.dev));   // (use_card sets none for the card already current)
    if (devs.size() < 2) return;
    e.cards.resize(devs.size());   // (the current card's slot stays empty: use_card)
    for (size_t s = 1; s < devs.size(); ++s) e.cards[s].dev = devs[s];
}

/// The experts of e's layers that lie in RAM, where some do: `o` their options, a row of them `width` floats
template <class E> void start_ram(E& e, const RamOptions& o, int64_t width) {
    const auto& layers = e.m->layers;
    const Stages& stages = e.m->stages;
    for (size_t li = 0; li < layers.size(); ++li)
        if (layers[li].ex.split()) e.ram.add((int) li, stages.of((int64_t) li), layers[li].ex, layers[li].gl);
    if (!e.ram.on()) return;
    std::vector<cudaStream_t> streams;
    e.each_card([&](int) { streams.push_back(e.st); });
    e.ram.start(o, stages.dev, streams, (int) width, (int) e.m->g.top_k, E::kWindow);
}

/// start_context's cells; one a card does not hold ends the run, said
inline int64_t context_or_end(int64_t asked, int64_t trained, const ContextRoom& room) {
    std::string err;
    const int64_t cells = start_context(asked, trained, room, err);
    if (cells > 0) return cells;
    std::fprintf(stderr, "lamina: %s\n", err.c_str());
    throw Fatal{1};
}

/// Several GPUs' free VRAM said
inline void print_free(const std::vector<int>& devs, const std::vector<uint64_t>& free) {
    for (size_t s = 0; devs.size() > 1 && s < devs.size(); ++s)
        std::fprintf(stderr, "lamina: GPU %d: %.2f GiB free\n", devs[s], (double) free[s] / lamina::kGiB);
}

/// The hand-offs' peer copies from each of the stages' GPUs to the next, with `round` from the last to the first too:
/// the pairs' access by --p2p
inline void link_stages(const std::vector<int>& devs, bool round = false) {
    std::vector<std::pair<int, int>> crossings;
    if (devs.size() > 1 && round) crossings.emplace_back(devs.back(), devs.front());
    for (size_t s = 0; s + 1 < devs.size(); ++s) crossings.emplace_back(devs[s], devs[s + 1]);
    if (!crossings.empty()) PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
}

}   // namespace lamina::core
