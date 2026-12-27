// include/lamina/program/card_flags.hpp - the --gpu cards of a command line as the flags of the model paths that take
// their GPUs by flags (src/program/family_switch.cpp): which card gives which flag, and the settings a path has no use
// for.  CPU only.
#pragma once

#include "lamina/program/gpu_cards.hpp"

#include <string>
#include <vector>

namespace lamina::program {

/// A GPU a path runs on (its CUDA ordinal) and its card's settings (`auto`'s: every one of its GPUs')
struct CardGpu {
    int device = -1;
    GpuCard card;
};
struct PathFlag {
    std::string flag, value;
};
/// The GPUs' ordinals, comma-separated
std::string ordinals(const std::vector<CardGpu>& gpus, size_t from = 0);

// Each path's cards, the first the main GPU's: *_unused the settings it has no use for, as --gpu writes them ("" none);
// *_flags the GPUs and their settings as its flags, false (`err` says why) for cards it cannot place.

/// The paths that split their layers over GPUs: --stage-gpus where there are more than one, their reserve= as
/// --stage-reserve-mib and their clocks= as --stage-clocks
std::string stage_unused(const std::vector<GpuCard>& cards);
bool stage_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err);
/// The same without clocks=, which Qwen3.6's path does not take
std::string stage_unused_no_clocks(const std::vector<GpuCard>& cards);
bool stage_flags_no_clocks(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err);

/// Hy4-flash: the later cards hold expert tiers (--tier-gpus), in their order alone
std::string tier_unused(const std::vector<GpuCard>& cards);
bool tier_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err);

/// Inkling 2: the first card's cache=SIZE is the VRAM its experts take at most (--expert-cache), its reserve= what it
/// leaves free (--vram-reserve-mib), its clocks= hold while a request runs (--main-gpu-clocks).  A later card with
/// layers=A-B runs those layers (--layer-split), one with cache= holds the RAM experts' copies and computes a decode
/// forward's entries of them (--expert-gpu), the others hold the cells the main one has no room for (--cell-gpus).
std::string inkling2_unused(const std::vector<GpuCard>& cards);
bool inkling2_flags(const std::vector<CardGpu>& gpus, std::vector<PathFlag>& flags, std::string& err);

}   // namespace lamina::program
