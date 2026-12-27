// tests/core/hy4_snap_places_test.cpp - where a read of Hy4-flash's prompts takes its checkpoints
// (src/hy4/snap_places.hpp): a read a few rows at a time stops at every multiple of the interval and at every wanted
// place, a chunk holds the same places inside it, of a short interval's multiples the last ones alone.
#include "hy4/snap_places.hpp"

#include <cstdio>

using namespace lamina::hy4;
using Places = std::vector<int64_t>;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

/// The places a read from p to `end` stops at before its end
Places stops(int64_t p, int64_t end, int64_t every, const Places& wanted) {
    Places at;
    while ((p = next_snap(p, every, wanted)) < end) at.push_back(p);
    return at;
}
}   // namespace

int main() {
    constexpr int64_t kEvery = 8192, kMost = 16;
    const Places wanted{300, 8000, 8196, 20000};
    check(stops(0, 21000, kEvery, wanted) == Places{300, 8000, 8192, 8196, 16384, 20000},
          "a read stops at the multiples and at the wanted places");
    check(stops(300, 8001, kEvery, wanted) == Places{8000}, "a read goes on past the place it starts from");
    check(stops(20000, 24576, kEvery, wanted).empty(), "no stop at the read's end");
    check(stops(0, 21000, kEvery, {}) == Places{8192, 16384}, "a read that wants none stops at the multiples");

    for (const int64_t p0 : {0, 299, 300, 8191, 8192, 8196})
        for (const int64_t end : {301, 8192, 8193, 16384, 16385, 20001})
            if (end > p0)
                check(snaps_between(p0, end, kEvery, kMost, wanted) == stops(p0, end, kEvery, wanted),
                      "a chunk holds the places a read by rows stops at");
    check(snaps_between(0, 8193, kEvery, kMost, {8192}) == Places{8192}, "a wanted multiple is taken once");
    check(snaps_between(0, 1000, 100, 3, {150, 850}) == Places{150, 700, 800, 850, 900},
          "of many multiples the last ones, with every wanted place");
    check(snaps_between(0, 20000, kEvery, 0, {}).empty(), "no multiples where none are kept");

    // a chunk's buffers are made for as many multiples as it can hold, wherever it starts (its end one of them too)
    bool held = true;
    for (int64_t p0 = 0; p0 < 2 * 512; ++p0)
        for (const int64_t rows : {1, 511, 512, 513, 1500})
            held &= (int64_t) snaps_between(p0, p0 + rows + 1, 512, 99, {}).size() <= multiples_in(rows, 512);
    check(held, "a chunk never holds more multiples than are counted for it");
    if (failures == 0) std::printf("hy4_snap_places_test: PASS\n");
    return failures == 0 ? 0 : 1;
}
