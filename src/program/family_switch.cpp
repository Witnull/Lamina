// src/program/family_switch.cpp - lamina-engine's family switch: the command line read for its model file's family
// (the GGUF header read once), and a file of Qwen3.6-35B-A3B or Qwen3.8-27B (src/qwen35), Hy4-flash (src/hy4),
// Inkling 2 (src/inkling2), Gemma 4 (src/gemma4) or NemoChonk (src/nemochonk) handed to that path, the --gpu cards
// written as the path's flags; Qwen3.8-Flash-Next's file, or one not readable here (its own parse says why), stays
// with generate.cpp's engine.
#include "family_switch.hpp"

#if defined(LAMINA_HAVE_QWEN35)
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/artifact/model_family.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/platform/text.hpp"
#include "lamina/program/card_flags.hpp"
#include "lamina/qwen35/engine.hpp"
#if defined(LAMINA_HAVE_HY4)
#include "lamina/hy4/engine.hpp"
#endif
#if defined(LAMINA_HAVE_INKLING2)
#include "lamina/inkling2/engine.hpp"
#endif
#if defined(LAMINA_HAVE_GEMMA4)
#include "lamina/gemma4/engine.hpp"
#endif
#if defined(LAMINA_HAVE_NEMOCHONK)
#include "lamina/nemochonk/engine.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using lamina::program::CardGpu;
using lamina::program::GpuCard;
using lamina::program::PathFlag;

/// The family switch's reading of a command line: the family of --native's file (Unknown when it is not readable here:
/// the engine below says why), its GPUs, and the line without them.
struct SwitchLine {
    lamina::ModelFamily family = lamina::ModelFamily::Unknown;
    std::string arch;   ///< the file's own architecture string (a family may have more than one)
    /// The main GPU's (its name "" or auto: main_gpu picks), then the later ones, in order (`auto`: every other usable
    /// GPU)
    std::vector<GpuCard> cards = std::vector<GpuCard>(1);
    std::string bad;   ///< a --gpu it cannot read
    std::vector<char*> rest;
    std::deque<std::string> added;   ///< the words the switch adds to `rest`, which points into them
    bool given(const std::string& flag) const {
        return std::any_of(rest.begin(), rest.end(), [&](const char* a) { return flag == a; });
    }
    /// `f` after the line's words, unless they give it
    void add(const PathFlag& f) {
        if (given(f.flag)) return;
        rest.push_back(added.emplace_back(f.flag).data());
        rest.push_back(added.emplace_back(f.value).data());
    }
};

/// --second-gpu's names as cards without settings (a negative number: none)
std::vector<GpuCard> cards_named(std::string_view names) {
    std::vector<GpuCard> out;
    for (size_t at = 0; at <= names.size();) {
        const size_t comma = std::min(names.find(',', at), names.size());
        const std::string_view name = lamina::platform::trim(names.substr(at, comma - at));
        if (!name.empty() && name.front() != '-') out.emplace_back().name = name;
        at = comma + 1;
    }
    return out;
}

/// The --gpu cards `given` (none: the older flags' stay) in the line's place for them: the first the main GPU's (auto:
/// the engine's pick, every other GPU after it)
void place_cards(SwitchLine& q, std::vector<GpuCard> given) {
    if (given.empty()) return;
    const auto is_auto = [](const GpuCard& c) { return c.name == "auto"; };
    const bool first = is_auto(given.front());
    if (q.bad.empty() && given.size() > (first ? 1u : 2u) && std::any_of(given.begin(), given.end(), is_auto))
        q.bad = "auto stands for every other GPU: name the cards after the first, or give auto alone after it";
    q.cards = std::move(given);
    if (first) q.cards.emplace_back().name = "auto";
}

SwitchLine switch_line(int argc, char** argv) {
    SwitchLine q;
    std::string model;
    std::vector<GpuCard> given;
    q.rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const char* const value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (value != nullptr && a == "--main-gpu") {
            place_cards(q, std::exchange(given, {}));
            q.cards.front().name = value;
            ++i;
        } else if (value != nullptr && (a == "--second-gpu" || a == "--tier-gpus")) {
            place_cards(q, std::exchange(given, {}));
            q.cards.resize(1);
            for (GpuCard& c : cards_named(value)) q.cards.push_back(std::move(c));
            ++i;
        } else if (value != nullptr && a == "--gpu") {
            std::string why;
            if (!lamina::program::parse_gpu_card(value, given.emplace_back(), why)) q.bad = why;
            ++i;
        } else {
            if (value != nullptr && (a == "--native" || a == "--model")) model = value;
            q.rest.push_back(argv[i]);
        }
    }
    place_cards(q, std::move(given));
    if (model.empty()) return q;
    try {
        const lamina::GgufFile meta(lamina::gguf_split_paths(model, true).front());
        q.family = lamina::model_family(meta);
        q.arch = lamina::architecture(meta);
    } catch (const std::exception&) {}
    return q;
}

/// The main GPU made current: its CUDA ordinal, or -1 (said)
int main_gpu(const std::string& name, const std::vector<lamina::core::GpuInfo>& gpus) {
    // none named: lamina -m's pick, a card without a display and with the most VRAM
    const std::string spec =
        !name.empty() && name != "auto" ? name : std::to_string(std::max(0, lamina::core::pick_main_gpu(gpus)));
    std::string why;
    const int dev = lamina::core::find_gpu(gpus, spec, why);
    if (dev < 0 || cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "lamina: --main-gpu %s: %s\n", spec.c_str(), dev < 0 ? why.c_str() : "cannot use it");
        return -1;
    }
    if (const std::string no = lamina::core::gpu_unusable(dev); !no.empty()) {
        std::fprintf(stderr, "lamina: --main-gpu %s: GPU %d, %s: %s\n", spec.c_str(), dev,
                     gpus[(size_t) dev].name.c_str(), no.c_str());
        return -1;
    }
    return dev;
}

/// The cards' GPUs, the main one first and current; one after it that is not found, is the main GPU, is named twice or
/// cannot run the engine is left out with a line.  None (said): no main GPU.
std::vector<CardGpu> gpus_of(const std::vector<GpuCard>& cards, const std::vector<lamina::core::GpuInfo>& gpus) {
    const int dev = main_gpu(cards.front().name, gpus);
    if (dev < 0) return {};
    std::vector<CardGpu> out{{dev, cards.front()}};
    for (size_t i = 1; i < cards.size(); ++i) {
        const GpuCard& c = cards[i];
        if (c.name == "auto") {
            for (const lamina::core::GpuInfo& g : gpus)
                if (g.ordinal != dev && lamina::core::gpu_unusable(g.ordinal).empty()) out.push_back({g.ordinal, c});
            continue;
        }
        std::string why;
        const int d = lamina::core::find_gpu(gpus, c.name, why);
        if (d == dev) why = "it is the main GPU";
        else if (d >= 0 && std::any_of(out.begin(), out.end(), [d](const CardGpu& g) { return g.device == d; }))
            why = "it is named twice";
        else if (d >= 0) why = lamina::core::gpu_unusable(d);
        if (why.empty()) out.push_back({d, c});
        else std::fprintf(stderr, "lamina: GPU %s left out: %s\n", c.name.c_str(), why.c_str());
    }
    cudaSetDevice(dev);   // current again for the path's first CUDA call
    return out;
}

/// A family's path of the engine: its run and its check of the arguments, the settings of the cards it has no use for
/// and the cards as its flags (card_flags.hpp), and the later ones' part, for the line at the start
struct Path {
    int (*run)(int, char**);
    int (*check)(int, char**);
    std::string (*unused)(const std::vector<GpuCard>&);
    bool (*flags)(const std::vector<CardGpu>&, std::vector<PathFlag>&, std::string&);
    const char* later;
};
std::optional<Path> path_of(lamina::ModelFamily family) {
    using lamina::ModelFamily;
    namespace P = lamina::program;
    static constexpr const char* kSplit = "a layer split may add";
    switch (family) {
        case ModelFamily::Qwen35Moe:
        case ModelFamily::Qwen35:
            return Path{lamina::qwen35::run, lamina::qwen35::check_args, P::stage_unused_no_clocks,
                        P::stage_flags_no_clocks, kSplit};
#if defined(LAMINA_HAVE_HY4)
        case ModelFamily::HyV4Flash:
            return Path{lamina::hy4::run, lamina::hy4::check_args, P::tier_unused, P::tier_flags, "expert tiers on"};
#endif
#if defined(LAMINA_HAVE_INKLING2)
        case ModelFamily::Inkling2:
            return Path{lamina::inkling2::run, lamina::inkling2::check_args, P::inkling2_unused, P::inkling2_flags,
                        "beside it"};
#endif
#if defined(LAMINA_HAVE_GEMMA4)
        case ModelFamily::Gemma4:
            return Path{lamina::gemma4::run, lamina::gemma4::check_args, P::stage_unused, P::stage_flags, kSplit};
#endif
#if defined(LAMINA_HAVE_NEMOCHONK)
        case ModelFamily::NemoChonk:
            return Path{lamina::nemochonk::run, lamina::nemochonk::check_args, P::stage_unused, P::stage_flags, kSplit};
#endif
        default: return std::nullopt;
    }
}

/// The path's run on the line's cards: its exit code
int run_path(const Path& path, SwitchLine& q) {
    if (const std::string no = path.unused(q.cards); !no.empty())
        std::fprintf(stderr, "lamina: --gpu %s: settings this model's path does not take, left out\n", no.c_str());
    const std::vector<lamina::core::GpuInfo> gpus = lamina::core::list_gpus();
    const std::vector<CardGpu> on = gpus_of(q.cards, gpus);
    if (on.empty()) return 2;
    std::vector<PathFlag> flags;
    if (std::string err; !path.flags(on, flags, err)) {
        std::fprintf(stderr, "lamina: --gpu: %s\n", err.c_str());
        return 2;
    }
    for (const PathFlag& f : flags) q.add(f);
    const auto named = [&](const CardGpu& g) {
        return "GPU " + std::to_string(g.device) + ", " + gpus[(size_t) g.device].name;
    };
    std::string more;
    for (size_t i = 1; i < on.size(); ++i)
        more += (i == 1 ? std::string("; ") + path.later + " " : "; ") + named(on[i]);
    std::fprintf(stderr, "lamina: %s (%s) on %s%s\n", lamina::model_family_title(q.family), q.arch.c_str(),
                 named(on.front()).c_str(), more.c_str());
    return path.run((int) q.rest.size(), q.rest.data());
}

int switch_family(int argc, char** argv, bool run) {
    SwitchLine q = switch_line(argc, argv);
    const std::optional<Path> path = path_of(q.family);
    if (!path) return lamina::program::kOwnFile;
    if (!q.bad.empty()) {
        std::fprintf(stderr, "lamina: --gpu: %s\n", q.bad.c_str());
        return 2;
    }
    return run ? run_path(*path, q) : path->check((int) q.rest.size(), q.rest.data());
}

}   // namespace

int lamina::program::family_switch(int argc, char** argv) { return switch_family(argc, argv, true); }
int lamina::program::family_check(int argc, char** argv) { return switch_family(argc, argv, false); }
#else
int lamina::program::family_switch(int, char**) { return kOwnFile; }
int lamina::program::family_check(int, char**) { return kOwnFile; }
#endif
