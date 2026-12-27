// include/lamina/inkling2/load_fit.hpp - whether a card holds its share of Inkling 2's weights beside its cells, one
// card with all of them or two with some of the layers on the second (inkling2_load.cpp): byte counts alone, no GPU.
#pragma once

#include <cstdint>

namespace lamina::inkling2 {

struct LoadFit {
    uint64_t dense = 0, experts = 0;         ///< the model's weights
    uint64_t sat = 0, twin = 0;              ///< a split's layers on its card; those of them the first card has too
    uint64_t per_pos = 0, per_sat = 0;       ///< a position's cells, every full visit's; those the split's card runs
    uint64_t beside = 0;                     ///< what each card holds beside its weights and its cells
    uint64_t reserve = 0, sat_reserve = 0;   ///< the VRAM the first card and the split's leave free

    /// The first card's VRAM, and the split's card's, without cells
    uint64_t first() const { return dense + experts - sat + twin + beside + reserve; }
    uint64_t second() const { return sat + beside + sat_reserve; }
    bool first_holds(uint64_t free, int64_t cells) const {
        return first() + (uint64_t) cells * (per_pos - per_sat) <= free;
    }
    bool second_holds(uint64_t free, int64_t cells) const { return second() + (uint64_t) cells * per_sat <= free; }
    /// What the two cards have free past their weights together: a context's cells go on either
    uint64_t joint(uint64_t free_first, uint64_t free_second) const {
        return left(free_first, first()) + left(free_second, second());
    }
    /// The share of the experts the first card has room for beside `cells` cells of every full visit, without a split
    double experts_share(uint64_t free, int64_t cells) const {
        return (double) left(free, dense + (uint64_t) cells * per_pos + beside + reserve) / (double) experts;
    }

private:
    static uint64_t left(uint64_t free, uint64_t taken) { return free > taken ? free - taken : 0; }
};

}   // namespace lamina::inkling2
