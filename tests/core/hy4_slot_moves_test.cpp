// tests/core/hy4_slot_moves_test.cpp - which experts move into Hy4-flash's GPU slots (src/hy4/slot_moves.hpp): the
// most used ones that are on no GPU, into the empty slots first, then for the least used residents by a margin.
#include "hy4/slot_moves.hpp"

#include <cstdio>
#include <numeric>

using namespace lamina::hy4;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

struct Case {
    std::vector<float> use;
    std::vector<std::vector<int32_t>> slots;
    std::vector<int32_t> moving = {};   // the experts whose copies are in flight
    std::vector<Planned> plan() const {
        std::vector<int32_t> order(use.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int32_t a, int32_t b) { return use[(size_t) a] > use[(size_t) b]; });
        std::vector<char> in_flight(use.size(), 0);
        for (const int32_t e : moving) in_flight[(size_t) e] = 1;
        std::vector<Planned> moves;
        plan_layer_moves(3, {order, use, in_flight, {slots.begin(), slots.end()}}, moves);
        return moves;
    }
};

bool is(const Planned& p, int gi, int k, int32_t e, int32_t out, float gain) {
    return p.li == 3 && p.gi == gi && p.k == k && p.e == e && p.out == out && p.gain == gain;
}
}   // namespace

int main() {
    // four slots on two GPUs: experts 0-3 are the most used
    const std::vector<float> use{40, 30, 20, 10, 4, 1};
    check(Case{use, {{0, 1}, {2, 3}}}.plan().empty(), "the most used experts on the GPUs: nothing moves");
    check(Case{use, {{3, 2}, {1, 0}}}.plan().empty(), "which GPU holds an expert is left as it is");

    auto p = Case{use, {{5, 1}, {4, 3}}}.plan();
    check(p.size() == 2 && is(p[0], 0, 0, 0, 5, 39) && is(p[1], 1, 0, 2, 4, 16),
          "the most used expert takes the least used resident's slot");

    p = Case{use, {{5, kEmptySlot}, {4, 3}}}.plan();
    check(p.size() == 3 && is(p[0], 0, 1, 0, -1, 40) && is(p[1], 0, 0, 1, 5, 29) && is(p[2], 1, 0, 2, 4, 16),
          "an empty slot is taken before a resident leaves");

    p = Case{use, {{5, 1}, {kPendingSlot, 3}}, {0}}.plan();
    check(p.size() == 1 && is(p[0], 0, 0, 2, 5, 19), "an expert in flight, and the slot it goes to, are left alone");
    check(Case{use, {{5, 1}, {2, 3}}, {5}}.plan().empty(), "a resident in flight does not leave");

    check(Case{{10, 8}, {{1}}}.plan().empty() && Case{{10.5f, 8}, {{1}}}.plan().empty(),
          "an expert used little more than the resident stays out");
    check(Case{{10.75f, 8}, {{1}}}.plan().size() == 1, "past the margin it goes in");
    check(Case{{0.5f, 0}, {{1}}}.plan().empty(), "half a count is no reason to move");
    check(Case{use, {{}, {}}}.plan().empty(), "no slots, no moves");

    std::vector<Planned> moves{{2, 0, 0, 0, 1, -1}, {5, 0, 0, 1, 2, -1}, {2, 0, 0, 2, 3, -1}, {1, 0, 0, 3, 4, -1}};
    keep_best_moves(moves, 3);
    check(moves.size() == 3 && moves[0].e == 2 && moves[1].e == 1 && moves[2].e == 3,
          "the largest gains are kept, equal ones in the plan's order");
    if (failures == 0) std::printf("hy4_slot_moves_test: PASS\n");
    return failures == 0 ? 0 : 1;
}
