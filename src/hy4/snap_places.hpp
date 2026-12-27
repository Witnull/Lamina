// src/hy4/snap_places.hpp - where a prompt's read takes its checkpoints (host only): at the multiples of an interval,
// `every`, and at the places it wants besides, `wanted` (ascending: a fork, the last message's start and end).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace lamina::hy4 {

/// The first place past p
inline int64_t next_snap(int64_t p, int64_t every, const std::vector<int64_t>& wanted) {
    const int64_t multiple = (p / every + 1) * every;
    const auto w = std::upper_bound(wanted.begin(), wanted.end(), p);
    return w == wanted.end() ? multiple : std::min(multiple, *w);
}

/// How many multiples `cells` cells in a row hold at most
inline int64_t multiples_in(int64_t cells, int64_t every) { return (cells + every - 1) / every; }

/// The places past p0 and before `end`, ascending: the last `most` of the multiples, every wanted one
inline std::vector<int64_t> snaps_between(int64_t p0, int64_t end, int64_t every, int64_t most,
                                          const std::vector<int64_t>& wanted) {
    std::vector<int64_t> at;
    const int64_t first = p0 / every + 1, last = (end - 1) / every;
    for (int64_t k = std::max(first, last - most + 1); k <= last; ++k) at.push_back(k * every);
    for (const int64_t w : wanted)
        if (w > p0 && w < end && w % every != 0) at.push_back(w);
    std::sort(at.begin(), at.end());
    return at;
}

}   // namespace lamina::hy4
