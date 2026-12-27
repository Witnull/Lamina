// lamina/inkling2/stretches_test.cpp - the stretches a decode forward scores a full visit's cells in: where each one
// begins, how many cover a range's first cells, which one holds a cell (CPU only).
#include "inkling2_types.hpp"

#include <cstdio>

using ik::stretch_lo;
using ik::stretch_of;
using ik::stretches;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

int main() {
    std::printf("stretches_test\n");
    constexpr long long kCells = 1 << 20;   // the trained context
    const int all = stretches(kCells);
    check(stretches(0) == 0 && stretch_lo(0) == 0, "no cells: none; the first begins at cell 0");

    bool cover = true, first = true, last = true, tiles = true;
    for (int i = 0; i < all; ++i) {
        const long long lo = stretch_lo(i), hi = stretch_lo(i + 1);   // [lo, hi)
        cover = cover && stretches(lo) == i && stretches(lo + 1) == i + 1 && stretches(hi) == i + 1;
        first = first && stretch_of(lo) == i;
        last = last && stretch_of(hi - 1) == i;
        tiles = tiles && hi > lo && (hi - lo) % ik::kTcCells == 0;
    }
    check(cover, "a range that ends in stretch i takes i + 1 of them, and none more at its end");
    check(first, "a stretch holds its first cell");
    check(last, "and its last");
    check(tiles, "each is a whole number of tiles");
    check(stretch_lo(all) >= kCells, "they cover the trained context");

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
