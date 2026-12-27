// lamina/inkling2/load_fit_test.cpp - where Inkling 2's weights go, one card or two with some layers on the second
// (CPU only: byte counts, round numbers).
#include "lamina/inkling2/load_fit.hpp"

#include <cstdint>
#include <cstdio>

using lamina::inkling2::LoadFit;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

int main() {
    std::printf("load_fit_test\n");
    LoadFit f;   // 10 of dense weights, 100 of experts, 4 beside, 6 left free; a cell 2
    f.dense = 10;
    f.experts = 100;
    f.beside = 4;
    f.reserve = 6;
    f.per_pos = 2;

    check(f.first() == 120, "one card: every weight, what stands beside them and the VRAM left free");
    check(f.first_holds(140, 10), "one card holds the model with 10 cells in just their bytes");
    check(!f.first_holds(139, 10), "and not in a byte less");
    check(f.experts_share(90, 10) == 0.5, "half the experts fit beside the dense weights and the cells");
    check(f.experts_share(40, 10) == 0.0, "none where the rest takes the card, not a wrapped share");

    f.sat = 60;   // 60 of the weights and half the cells to the second card, 5 of the weights on both
    f.twin = 5;
    f.per_sat = 1;
    f.sat_reserve = 3;
    check(f.first() == 65, "a split: the first card less the second's weights, the shared ones twice");
    check(f.first_holds(75, 10) && !f.first_holds(74, 10), "it holds its own visits' cells alone");
    check(f.second() == 67, "the second card: its weights, what stands beside them, its own VRAM left free");
    check(f.second_holds(77, 10) && !f.second_holds(76, 10), "and the cells of its visits");
    check(f.joint(80, 100) == 15 + 33, "the two's room is what each has free past its weights");
    check(f.joint(50, 100) == 33, "a card past its VRAM adds nothing to it");

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
