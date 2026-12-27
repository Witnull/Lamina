// tests/core/state_ring_test.cpp - the length of a state's ring (lamina/core/state_ring.hpp): on random runs of
// forwards that keep some of their rows and of ways back within the limit, every row finds the cells it reads; a ring
// three cells shorter loses one; whole grains.  CPU only.
#include "lamina/core/state_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using lamina::core::ring_cells;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// Whether every row of a random run finds its cells in a ring of `cells`
bool finds_all(int64_t cells, int64_t reach, int64_t rows, int64_t rewind) {
    std::mt19937_64 rng(7);
    const auto pick = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    std::vector<int64_t> slot((size_t) cells, -1);   // the position each one holds
    int64_t length = 0, most = 0;                    // the state's cells now, the most it held
    for (int step = 0; step < 20000; ++step) {
        const int64_t n = pick(1, 4) == 1 ? 1 : rows;
        for (int64_t p = length; p < length + n; ++p) slot[(size_t) (p % cells)] = p;
        for (int64_t p = length; p < length + n; ++p)
            for (int64_t q = std::max<int64_t>(0, p - reach + 1); q <= p; ++q)
                if (slot[(size_t) (q % cells)] != q) return false;
        length += pick(1, n);
        most = std::max(most, length);
        if (pick(1, 3) == 1) length = std::max<int64_t>(0, pick(most - rewind, length));
    }
    return true;
}
}   // namespace

int main() {
    std::printf("state_ring_test\n");
    struct Shape {
        int64_t reach, rows, rewind;
    };
    bool enough = true, needed = true;
    for (const Shape& s : {Shape{64, 8, 8}, Shape{4, 8, 8}, Shape{2, 8, 8}, Shape{100, 8, 3}, Shape{33, 5, 20}}) {
        const int64_t cells = ring_cells(s.reach, s.rows, s.rewind);
        enough = enough && finds_all(cells, s.reach, s.rows, s.rewind);
        needed = needed && !finds_all(cells - 3, s.reach, s.rows, s.rewind);
    }
    check(enough, "forwards, rejected rows and ways back in a row: every row finds its cells");
    check(needed, "three cells fewer: one is lost");
    check(finds_all(ring_cells(64, 8, 0), 64, 8, 0), "no way back without a checkpoint: the forwards' rows alone");
    check(ring_cells(4, 8, 8, 4) == 20 && ring_cells(512, 8, 0, 64) == 576 && ring_cells(504, 8, 0, 64) == 512,
          "whole grains");
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
