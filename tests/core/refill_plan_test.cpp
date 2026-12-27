// program/refill_plan.hpp: a prompt's counts in the tiers' usage and the experts the lent slots take back.  CPU only.
#include "refill_plan.hpp"

#include <cmath>
#include <cstdio>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}
using Moves = std::vector<std::array<int32_t, 3>>;
constexpr int64_t kExperts = 4;   // of a layer, in 2 layers
}   // namespace

int main() {
    using lamina::program::add_prompt_usage;
    using lamina::program::refill_plan;
    {   // each layer's counts scaled to the same sum, a layer without any left alone
        std::vector<float> usage(8, 1.0f);
        add_prompt_usage(usage, {3, 1, 0, 0, 0, 0, 0, 0}, kExperts);
        check(std::fabs(usage[0] - 91.0f) < 1e-3f && std::fabs(usage[1] - 31.0f) < 1e-3f && usage[2] == 1.0f &&
                  usage[4] == 1.0f,
              "a layer's counts scaled, a layer without any unchanged");
        std::vector<float> none;
        add_prompt_usage(none, {1, 1, 1, 1}, kExperts);
        check(none.empty(), "no usage kept: nothing counted");
    }
    const std::vector<int32_t> res = {-1, -1, -1, 0, -1, -1, 1, -1};   // experts 3 and 6 stayed resident
    const auto all = [](int64_t, int64_t) { return true; };
    {   // without counts the lent experts come back to their slots, by layer
        std::vector<uint8_t> taken(8, 0);
        check(refill_plan({{4, 9}, {0, 8}}, res, nullptr, taken, kExperts, all) == Moves{{0, 0, 8}, {1, 0, 9}},
              "the lent slots' own experts, by layer");
        check(taken[0] == 1 && taken[4] == 1 && taken[1] == 0, "they are taken for the next loan");
    }
    {   // expert 1 routed twice as often and twice more than expert 0 takes its slot; a resident one never does
        std::vector<uint8_t> taken(8, 0);
        const std::vector<uint32_t> routed = {4, 10, 9, 90, 0, 0, 0, 0};
        check(refill_plan({{0, 8}}, res, &routed, taken, kExperts, all) == Moves{{0, 1, 8}}, "the hotter one instead");
        std::fill(taken.begin(), taken.end(), (uint8_t) 0);
        taken[1] = 1;
        check(refill_plan({{0, 8}}, res, &routed, taken, kExperts, all) == Moves{{0, 0, 8}},
              "not one another GPU takes, nor one routed less than twice as often and two more");
        std::fill(taken.begin(), taken.end(), (uint8_t) 0);
        check(refill_plan({{0, 8}}, res, &routed, taken, kExperts, [](int64_t, int64_t e) { return e != 1; }) ==
                  Moves{{0, 0, 8}},
              "nor one that is not in RAM");
    }
    {   // two slots of a layer: the least-routed expert gives way first
        std::vector<uint8_t> taken(8, 0);
        const std::vector<uint32_t> routed = {7, 1, 30, 0, 0, 0, 0, 0};
        check(refill_plan({{0, 8}, {1, 9}}, res, &routed, taken, kExperts, all) == Moves{{0, 2, 8}, {0, 0, 9}},
              "the least routed of the lent gives way");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
