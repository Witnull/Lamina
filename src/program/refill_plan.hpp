// src/program/refill_plan.hpp - what a prompt's routing leaves the expert caches: its counts among the tiers' usage,
// and the experts the lent slots take back after it.  CPU only (tests/core/refill_plan_test.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace lamina::program {

/// The prompt's counts into the tiers' usage, each layer's scaled to kPromptUsage: about a conversation's settled
/// counts a layer (~30 routed entries a round kept at 0.7 an update), so the answer's own rounds soon outweigh
/// them, while the prompt's most-routed experts pass the tiers' threshold (2) for their first updates.  (400 a
/// layer: the first answer on new content as fast on average, IQ3_S's slower.)
constexpr double kPromptUsage = 120.0;
template <class T> void add_prompt_usage(std::vector<T>& usage, const std::vector<uint32_t>& routed, int64_t n_expert) {
    if (usage.size() != routed.size()) return;
    for (size_t l0 = 0; l0 < routed.size(); l0 += (size_t) n_expert) {
        double sum = 0;
        for (size_t e = 0; e < (size_t) n_expert; ++e) sum += routed[l0 + e];
        if (sum > 0)
            for (size_t e = 0; e < (size_t) n_expert; ++e) usage[l0 + e] += (T) (kPromptUsage * routed[l0 + e] / sum);
    }
}

/// What a loan's slots take back after a prompt, (layer, expert, slot) each, from the experts `lent` (residency index,
/// slot): per layer those, except that with `routed` (the prompt's counts) a missing expert routed clearly more often
/// (twice as often and twice more) takes the place of the least-routed of them.  `res`: the loan's cache's residency
/// (below 0: missing); `taken` (n_layers x n_expert): the experts another GPU holds or takes back, this loan's added;
/// in_ram(layer, expert): whether an expert can be copied.
template <class InRam>
std::vector<std::array<int32_t, 3>> refill_plan(std::vector<std::pair<int32_t, int32_t>> lent,
                                                const std::vector<int32_t>& res, const std::vector<uint32_t>* routed,
                                                std::vector<uint8_t>& taken, int64_t n_expert, InRam in_ram) {
    std::vector<std::array<int32_t, 3>> out;
    std::sort(lent.begin(), lent.end());   // by layer
    std::vector<std::pair<uint32_t, int32_t>> victims, missing;
    for (size_t a = 0; a < lent.size();) {
        const int64_t layer = lent[a].first / n_expert;
        size_t b = a;
        while (b < lent.size() && lent[b].first / n_expert == layer) ++b;
        const uint32_t* const count = routed ? routed->data() + layer * n_expert : nullptr;
        victims.clear();
        for (size_t i = a; i < b; ++i) {
            const auto e = (int32_t) (lent[i].first % n_expert);
            victims.emplace_back(count ? count[e] : 0u, e);
        }
        if (count != nullptr) {
            missing.clear();
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const auto i = (int32_t) (layer * n_expert + e);
                const auto at = std::lower_bound(lent.begin() + (std::ptrdiff_t) a, lent.begin() + (std::ptrdiff_t) b,
                                                 std::pair<int32_t, int32_t>(i, INT32_MIN));
                const bool own = at != lent.begin() + (std::ptrdiff_t) b && at->first == i;
                if (!own && !taken[(size_t) i] && res[(size_t) i] < 0 && count[e] > 0 && in_ram(layer, e))
                    missing.emplace_back(count[e], e);
            }
            std::sort(victims.begin(), victims.end());
            std::sort(missing.begin(), missing.end(), std::greater<>());   // the most routed first
            for (size_t k = 0; k < victims.size() && k < missing.size() && missing[k].first >= 2 * victims[k].first + 2;
                 ++k)
                victims[k] = missing[k];
        }
        for (size_t k = 0; k < victims.size(); ++k) {
            out.push_back({(int32_t) layer, victims[k].second, lent[a + k].second});
            taken[(size_t) (layer * n_expert + victims[k].second)] = 1;
        }
        a = b;
    }
    return out;
}

}   // namespace lamina::program
