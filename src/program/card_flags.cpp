// src/program/card_flags.cpp - the --gpu cards as the model paths' flags (card_flags.hpp).
#include "lamina/program/card_flags.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>

namespace lamina::program {
namespace {

/// The settings left of the cards once take(card, first) has reset those a path takes
template <class Take> std::string unused(std::vector<GpuCard> cards, Take take) {
    std::string out;
    for (size_t i = 0; i < cards.size(); ++i) {
        take(cards[i], i == 0);
        const std::string left = gpu_card_text(cards[i]);
        if (left != cards[i].name) out += (out.empty() ? "" : "; ") + left;
    }
    return out;
}

/// An item a GPU, comma-separated
template <class Item> std::string list_of(const std::vector<CardGpu>& gpus, Item item) {
    std::string out;
    for (const CardGpu& g : gpus) out += (out.empty() ? "" : ",") + item(g);
    return out;
}

std::string mib_text(uint64_t bytes) { return std::to_string(bytes >> 20); }

bool locks(const CardGpu& g) { return g.card.clocks.value_or("0") != "0"; }

/// The GPUs' reserve= in MiB ("-": none) and clocks= ("0": none) as the flags of those names, where one gives them
void add_reserves(const char* flag, const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags) {
    if (std::any_of(gpus.begin(), gpus.end(), [](const CardGpu& g) { return g.card.reserve.has_value(); }))
        flags.push_back({flag, list_of(gpus, [](const CardGpu& g) {
                             return g.card.reserve ? mib_text(*g.card.reserve) : std::string("-");
                         })});
}
void add_clocks(const char* flag, const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags) {
    if (std::any_of(gpus.begin(), gpus.end(), locks))
        flags.push_back({flag, list_of(gpus, [](const CardGpu& g) { return g.card.clocks.value_or("0"); })});
}

/// The one of `gpus` whose card is `such`, taken out of them (none: null).  False (`err`: `what`) for a second one.
template <class Such>
bool take_one(std::vector<CardGpu>& gpus, Such such, const char* what, std::optional<CardGpu>& one, std::string& err) {
    const auto rest = std::stable_partition(gpus.begin(), gpus.end(), [&](const CardGpu& g) { return !such(g.card); });
    if (std::distance(rest, gpus.end()) > 1) {
        err = std::string("one card takes ") + what;
        return false;
    }
    if (rest != gpus.end()) one = *rest;
    gpus.erase(rest, gpus.end());
    return true;
}

}   // namespace

std::string ordinals(const std::vector<CardGpu>& gpus, size_t from) {
    return list_of({gpus.begin() + (std::ptrdiff_t) std::min(from, gpus.size()), gpus.end()},
                   [](const CardGpu& g) { return std::to_string(g.device); });
}

std::string stage_unused_no_clocks(const std::vector<GpuCard>& cards) {
    return unused(cards, [](GpuCard& c, bool) { c.reserve.reset(); });
}
bool stage_flags_no_clocks(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string&) {
    if (gpus.size() > 1) flags.push_back({"--stage-gpus", ordinals(gpus)});
    add_reserves("--stage-reserve-mib", gpus, flags);
    return true;
}

std::string stage_unused(const std::vector<GpuCard>& cards) {
    return unused(cards, [](GpuCard& c, bool) {
        c.reserve.reset();
        c.clocks.reset();
    });
}
bool stage_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err) {
    if (!stage_flags_no_clocks(gpus, flags, err)) return false;
    add_clocks("--stage-clocks", gpus, flags);
    return true;
}

std::string tier_unused(const std::vector<GpuCard>& cards) {
    return unused(cards, [](GpuCard&, bool) {});
}
bool tier_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string&) {
    if (gpus.size() > 1) flags.push_back({"--tier-gpus", ordinals(gpus, 1)});
    return true;
}

std::string inkling2_unused(const std::vector<GpuCard>& cards) {
    return unused(cards, [](GpuCard& c, bool first) {
        const bool experts = !first && !c.layers && c.has_cache();
        if (first || experts) {   // (a size: the path has no slots to count)
            c.cache_auto = false;
            c.cache_bytes.reset();
        }
        if (experts) return;   // (its copies' size alone)
        c.reserve.reset();
        c.clocks.reset();
        if (!first) c.layers.reset();
    });
}
bool inkling2_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err) {
    std::vector<CardGpu> cells(gpus.begin() + 1, gpus.end());
    std::optional<CardGpu> layers, experts;
    if (!take_one(
            cells, [](const GpuCard& c) { return c.layers.has_value(); },
            "layers= (this model's path splits its layers over two cards)", layers, err) ||
        !take_one(
            cells, [](const GpuCard& c) { return c.has_cache(); }, "cache= (the RAM experts' copies)", experts, err))
        return false;
    const CardGpu& main = gpus.front();
    if (main.card.cache_bytes) flags.push_back({"--expert-cache", size_text(*main.card.cache_bytes)});
    if (main.card.reserve) flags.push_back({"--vram-reserve-mib", mib_text(*main.card.reserve)});
    if (locks(main)) flags.push_back({"--main-gpu-clocks", *main.card.clocks});
    if (layers) {
        const auto [first, last] = *layers->card.layers;
        flags.push_back({"--layer-split",
                         std::to_string(layers->device) + ":" + std::to_string(first) + "-" + std::to_string(last)});
        if (locks(*layers)) flags.push_back({"--layer-split-clocks", *layers->card.clocks});
        if (layers->card.reserve) flags.push_back({"--layer-split-reserve-mib", mib_text(*layers->card.reserve)});
    }
    if (experts) flags.push_back({"--expert-gpu", std::to_string(experts->device)});
    if (cells.empty()) return true;
    flags.push_back({"--cell-gpus", ordinals(cells)});
    add_clocks("--cell-gpu-clocks", cells, flags);
    add_reserves("--cell-gpu-reserve-mib", cells, flags);
    return true;
}

}   // namespace lamina::program
