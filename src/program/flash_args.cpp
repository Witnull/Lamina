// src/program/flash_args.cpp - Flash-Next's command line (flash_args.hpp): the switches and the flags of one value in
// tables with the option each sets, the others (the cards, the token lists, the drafter, times and sizes) by hand.
#include "flash_args.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/sessions.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "lamina/program/serve_io.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace {

using lamina::kGiB;
using lamina::kMiB;
using lamina::core::kTrainedContext;
using lamina::program::Options;

static_assert(lamina::kernels::RopeScaling{}.orig_ctx == (double) kTrainedContext, "RoPE scaling's default");
/// --gpu's cards into the options the engine reads: the first card names the main GPU and gives its settings, the
/// others name the tiers (tier_names, tier_cards).  A --main-gpu after the last --gpu names the main GPU in the first
/// card's place (its settings stay), a --second-gpu after it the tiers in the later cards' place (-1: none), as a later
/// flag takes an earlier one's place.  False (said) for a card's setting its place does not take.
bool apply_cards(Options& o, bool main_after, bool tiers_after) {
    using lamina::program::GpuCard;
    if (o.cards.empty()) return true;
    const GpuCard& m = o.cards[0];
    auto refuse = [&](const GpuCard& c, const char* why) {
        std::fprintf(stderr, "lamina: --gpu %s: %s\n", lamina::program::gpu_card_text(c).c_str(), why);
        return false;
    };
    if (m.name == "auto") {   // the main GPU as by default, every other one a tier
        if (o.cards.size() > 1) return refuse(m, "auto stands for every GPU: name the main GPU first, then auto");
        if (lamina::program::gpu_card_text(m) != m.name)
            return refuse(m, "auto as the first card takes no settings (name the main GPU to give it some)");
        if (!main_after) o.main_gpu_name.clear();
        if (!tiers_after) {
            o.tier_names = {"auto"};
            o.tier_cards.assign(1, GpuCard{});
            o.tier_cards[0].name = "auto";
        }
        return true;
    }
    if (m.prefetch || m.clocks || m.sleep || m.layers)
        return refuse(
            m, "the main GPU takes cache, reserve and vram-only (prefetch, clocks and sleep are a tier's, layers "
               "Inkling 2 Mini's)");
    if (!main_after) o.main_gpu_name = m.name;
    if (m.cache_auto) o.expert_cache = -1;
    else if (m.cache_slots) o.expert_cache = (int) *m.cache_slots;
    else if (m.cache_bytes) o.expert_cache_bytes = *m.cache_bytes;
    if (m.reserve) o.vram_reserve_mib = (int) (*m.reserve >> 20);
    if (m.vram_only_auto) o.vram_pin_auto = true;
    else if (m.vram_only) o.vram_pin_gib = (double) *m.vram_only / kGiB;
    if (tiers_after) return true;   // --second-gpu's names, their settings the per-tier lists'
    o.tier_names.clear();
    o.tier_cards.clear();
    for (size_t i = 1; i < o.cards.size(); ++i) {
        const GpuCard& c = o.cards[i];
        if (c.cache_slots) return refuse(c, "a tier's cache is a size (22G) or auto, not a number of slots");
        if (c.layers) return refuse(c, "layers=A-B is Inkling 2 Mini's layer split: this model's tiers hold experts");
        if (c.name == "auto" && o.cards.size() > 2)
            return refuse(c, "auto stands for every other GPU: name the tiers, or give auto alone after the main GPU");
        if (c.name == "auto" && c.has_vram_only())
            return refuse(c, "vram-only needs a named card (an auto tier's place is known once its link is probed)");
        o.tier_names.push_back(c.name);
        o.tier_cards.push_back(c);
    }
    return true;
}

/// --help: the options most runs set; --help-all: every one, then the deprecated spellings the engine still takes.
void usage(bool all) {
    std::fputs("lamina-engine --native MODEL.gguf [options]   (lamina runs it; generate mode also takes --tokens)\n"
               "\n"
               "A switch also takes --no-<name>.\n",
               stderr);
    std::fputs(lamina::program::options_help(all ? 0u : (unsigned) lamina::program::kListCommon, all, 118, 36).c_str(),
               stderr);
}

/// A line the engine does not take: why, printed after "lamina: "
struct Refused {
    std::string why;
    bool usage = false;   // ... and the options after it
};

/// A switch, also as --no-<name>; a negative one (--no-warmup) as --<name> too (--warmup): the later wins
struct Switch {
    std::string_view name;
    bool Options::* field;
    bool negative = false;   // the field is the --no- form's
};
constexpr Switch kSwitches[] = {{"hc-q8", &Options::hc_q8},
                                {"arena-place", &Options::arena_place},
                                {"file-cache", &Options::no_file_cache, true},
                                {"prefill-borrow", &Options::no_prefill_borrow, true},
                                {"warmup", &Options::no_warmup, true},
                                {"tier-adapt", &Options::no_second_gpu_adapt, true},
                                {"second-gpu-adapt", &Options::no_second_gpu_adapt, true},
                                {"disable-hit", &Options::disable_hit},
                                {"deterministic-adapt", &Options::deterministic_adapt},
                                {"stop-eos", &Options::stop_eos},
                                {"spec-split", &Options::spec_split},
                                {"window-profile", &Options::window_profile},
                                {"prefill-profile", &Options::prefill_profile},
                                {"serve", &Options::serve},
                                {"vision", &Options::vision},
                                {"stats", &Options::stats}};

/// A flag of one text
struct Text {
    std::string_view flag;
    std::string Options::* field;
};
constexpr Text kTexts[] = {{"--dump-draft-data", &Options::dump_draft_data},
                           {"--dump-routing", &Options::dump_routing},
                           {"--expert-math", &Options::expert_math},
                           {"--expert-profile", &Options::expert_profile},
                           {"--expert-profile-save", &Options::expert_profile_save},
                           {"--kv", &Options::kv},
                           {"--native", &Options::native_preset},
                           {"--pcie-mode", &Options::pcie_mode},
                           {"--ple-gguf", &Options::ple_gguf},
                           {"--ple-io", &Options::ple_io},
                           {"--rope-scaling", &Options::rope_scaling},
                           {"--spec-follow", &Options::spec_follow},
                           {"--window-hashes", &Options::window_hashes},
                           {"--window-logits", &Options::window_logits}};

/// A flag of one number: what "auto" stands for, where it may be given, and the bounds the value is brought within
struct Number {
    std::string_view flag;
    std::variant<int Options::*, int64_t Options::*, float Options::*, double Options::*> field;
    std::optional<double> automatic = {};
    double least = -HUGE_VAL, most = HUGE_VAL;
};
constexpr double kAutoChunk = 16384;   // --prefill auto: halved until its buffers fit the lendable slots
const Number kNumbers[] = {{"--adapt-decay", &Options::adapt_decay},
                           {"--adapt-every", &Options::adapt_every},
                           {"--adapt-swaps", &Options::adapt_swaps},
                           {"--expert-cache", &Options::expert_cache, -1},
                           {"--expert-profile-save-every", &Options::expert_profile_save_min},
                           {"--feed-max", &Options::feed_max, -1, 0},       // auto: by the setup
                           {"--head-split", &Options::head_split, -1, 0},   // auto: by the cards' memory bandwidth
                           {"--max-context", &Options::max_context, 0},
                           {"--max-new", &Options::max_new},
                           {"--min-p", &Options::min_p},
                           {"--mtp-window", &Options::mtp_window},
                           {"--pcie-frac", &Options::pcie_frac, -1, 0, 1},   // auto: by the main GPU's link
                           {"--pool-workers", &Options::pool_workers},
                           {"--prefill", &Options::prefill_chunk, kAutoChunk},
                           {"--prompt-shift", &Options::prompt_shift},
                           {"--prompt-split-from", &Options::prompt_split_from},
                           {"--prompt-tiers", &Options::prompt_tiers},
                           {"--rope-freq-base", &Options::rope_freq_base},
                           {"--rope-freq-scale", &Options::rope_freq_scale},
                           {"--rope-scale", &Options::rope_scale},
                           {"--second-gpu-clocks-hold", &Options::clocks_hold},
                           {"--second-gpu-clocks-lead", &Options::clocks_lead},
                           {"--second-gpu-min-mb", &Options::second_gpu_min_mb},
                           {"--second-gpu-pin-gib", &Options::second_gpu_pin_gib},
                           {"--spec-lookup", &Options::spec_lookup, {}, 0},
                           {"--spec-min-p", &Options::spec_min_p},
                           {"--temperature", &Options::temperature},
                           {"--top-k", &Options::top_k},
                           {"--top-p", &Options::top_p},
                           {"--vram-pin-gib", &Options::vram_pin_gib},
                           {"--vram-reserve-mib", &Options::vram_reserve_mib, -1, -1},   // auto: the main card's
                           {"--yarn-attn-factor", &Options::yarn_attn_factor},
                           {"--yarn-beta-fast", &Options::yarn_beta_fast},
                           {"--yarn-beta-slow", &Options::yarn_beta_slow},
                           {"--yarn-ext-factor", &Options::yarn_ext_factor},
                           {"--yarn-orig-ctx", &Options::yarn_orig_ctx}};

/// A flag of numbers, one a tier
struct Numbers {
    std::string_view flag;
    std::vector<double> Options::* field;
};
constexpr Numbers kTierNumbers[] = {{"--second-gpu-gib", &Options::second_gpu_gib},
                                    {"--second-gpu-prefetch-mb", &Options::second_gpu_prefetch_mb},
                                    {"--second-gpu-reserve-mib", &Options::second_gpu_reserve_mib},
                                    {"--second-gpu-sleep-us", &Options::second_gpu_sleep_us}};

std::optional<double> number(std::string_view text) {
    const std::string s(text);
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    return s.empty() || *end != '\0' || std::isnan(v) ? std::nullopt : std::optional(v);
}

/// `v` as a field of type T holds it; none for a part of a whole number, or past its range
template <class T> std::optional<T> as(double v) {
    if constexpr (std::is_integral_v<T>) {
        constexpr double kEnd = -(double) std::numeric_limits<T>::min();   // 2^31, 2^63
        if (v != std::floor(v) || v < -kEnd || v >= kEnd) return std::nullopt;
    }
    return (T) v;
}

template <class Table> const auto* find_flag(const Table& table, std::string_view flag) {
    const auto at = std::find_if(std::begin(table), std::end(table), [&](const auto& f) { return f.flag == flag; });
    return at == std::end(table) ? nullptr : &*at;
}

/// The line into the options, a flag at a time: each take_ reads the flags it knows (false for another), with their
/// values.  Throws Refused.
class CommandLine {
public:
    CommandLine(int argc, char** argv, Options& o) : argc_(argc), argv_(argv), o_(o) {}

    void read(bool& help) {
        for (at_ = 1; at_ < argc_; ++at_) {
            const std::string flag = argv_[at_];
            if (flag == "--help" || flag == "-h" || flag == "--help-all") {
                usage(flag == "--help-all");
                help = true;
                return;
            }
            if (take_switch(flag) || take_value(flag) || take_gpus(flag) || take_time_or_size(flag) ||
                take_tokens(flag) || take_drafts(flag) || take_shared(flag))
                continue;
            if (flag.starts_with("--lora"))
                throw Refused{flag + ": LoRA adapters run on the engine path of Qwen3.6-35B-A3B and Qwen3.8-27B only"};
            // an error and not a warning: a typo'd --max-neww that silently generated 16 tokens would look like a
            // working run
            throw Refused{"unknown argument: " + flag, true};
        }
        finish();
    }

private:
    std::string value(std::string_view flag) {
        if (at_ + 1 >= argc_) throw Refused{std::string(flag) + " needs a value"};
        return argv_[++at_];
    }
    [[noreturn]] static void refuse(std::string_view flag, const std::string& why) {
        throw Refused{std::string(flag) + " " + why};
    }

    bool take_switch(std::string_view flag) {
        if (!flag.starts_with("--")) return false;
        const bool no = flag.starts_with("--no-");
        const std::string_view name = flag.substr(no ? 5 : 2);
        if (name == "prompt-offload") {   // (neither: by the links)
            o_.prompt_offload = no ? Options::PromptOffload::Main : Options::PromptOffload::Tier;
            return true;
        }
        if (name == "kv-grow") {
            o_.kv_grow = !no;
            o_.no_kv_grow = no;
            return true;
        }
        if (no && name == "mtp") {   // (--mtp names a file)
            o_.no_mtp = true;
            return true;
        }
        for (const Switch& s : kSwitches)
            if (name == s.name) {
                o_.*s.field = no == s.negative;
                return true;
            }
        return false;
    }

    bool take_value(std::string_view flag) {
        if (const Text* const f = find_flag(kTexts, flag)) {
            o_.*f->field = value(flag);
            return true;
        }
        if (const Number* const f = find_flag(kNumbers, flag)) {
            take_number(*f);
            return true;
        }
        if (const Numbers* const f = find_flag(kTierNumbers, flag)) {
            const std::string text = value(flag);
            (o_.*f->field).clear();
            for (const std::string_view item : lamina::program::list_items(text)) {
                const std::optional<double> v = number(item);
                if (!v) refuse(flag, "takes a number or a comma-separated list, not '" + text + "'");
                (o_.*f->field).push_back(*v);
            }
            if ((o_.*f->field).empty()) refuse(flag, "takes a number or a comma-separated list");
            return true;
        }
        if (flag == "--seed") {
            const std::string text = value(flag);
            char* end = nullptr;
            o_.seed = std::strtoull(text.c_str(), &end, 10);
            if (text.empty() || *end != '\0') refuse(flag, "takes a whole number, not '" + text + "'");
            return true;
        }
        return false;
    }

    void take_number(const Number& f) {
        const std::string text = value(f.flag);
        const std::optional<double> v = f.automatic && text == "auto" ? f.automatic : number(text);
        std::visit(
            [&](const auto field) {
                using T = std::remove_reference_t<decltype(o_.*field)>;
                const bool is_auto = f.automatic && text == "auto";
                const std::optional<T> fits = v ? as<T>(is_auto ? *v : std::clamp(*v, f.least, f.most)) : std::nullopt;
                if (!fits)
                    refuse(f.flag, std::string("takes a ") + (std::is_integral_v<T> ? "whole number" : "number") +
                                       (f.automatic ? " or auto" : "") + ", not '" + text + "'");
                o_.*field = *fits;
            },
            f.field);
    }

    bool take_gpus(std::string_view flag) {
        if (flag == "--gpu") {   // a card: the first runs the model, the others are the tiers
            lamina::program::GpuCard card;
            if (std::string e; !lamina::program::parse_gpu_card(value(flag), card, e)) refuse(flag, e);
            if (last_gpu_ < last_main_ || last_gpu_ < last_tiers_) o_.cards.clear();   // after the older flags: anew
            o_.cards.push_back(std::move(card));
            last_gpu_ = at_;
        } else if (flag == "--main-gpu") {
            o_.main_gpu_name = value(flag);
            last_main_ = at_;
        } else if (flag == "--second-gpu" || flag == "--tier-gpus") {   // names (a negative number: none)
            const std::string text = value(flag);
            o_.tier_names.clear();
            for (const std::string_view name : lamina::program::list_items(text))
                if (!name.empty() && name[0] != '-') o_.tier_names.emplace_back(name);
            last_tiers_ = at_;
        } else if (flag == "--second-gpu-clocks") {
            const std::string text = value(flag);
            o_.second_gpu_clocks.clear();
            for (const std::string_view lock : lamina::program::list_items(text))
                o_.second_gpu_clocks.emplace_back(lock);
        } else return false;
        return true;
    }

    bool take_time_or_size(std::string_view flag) {   // with a unit
        std::string e;
        if (flag == "--clocks-hold" || flag == "--clocks-lead") {
            const bool lead = flag == "--clocks-lead";
            const std::string text = value(flag);
            double s = -1.0;
            if (!(lead && text == "off") && !lamina::program::parse_seconds(text, s, e)) refuse(flag, e);
            (lead ? o_.clocks_lead : o_.clocks_hold) = s;
            return true;
        }
        if (flag == "--tier-min") {
            uint64_t bytes = 0;
            if (!lamina::program::parse_size(value(flag), bytes, e)) refuse(flag, e);
            o_.second_gpu_min_mb = (double) bytes / kMiB;
            return true;
        }
        return false;
    }

    bool take_tokens(std::string_view flag) {
        std::string e;
        if (flag == "--eos-ids") {
            if (!lamina::program::parse_i64_list(value(flag).c_str(), o_.eos_ids, e)) refuse(flag, e);
            o_.stop_eos = true;
            return true;
        }
        if (flag != "--tokens" && flag != "--tokens-file") return false;
        if (have_tokens_) throw Refused{"supply one token input only"};
        std::string text = value(flag);
        if (flag == "--tokens-file") {
            std::string read;
            if (e = lamina::program::read_tokens_file(text, read); !e.empty()) throw Refused{e};
            text = std::move(read);
        }
        if (!lamina::program::parse_i64_list(text.c_str(), o_.tokens, e)) refuse(flag, e);
        have_tokens_ = true;
        return true;
    }

    bool take_drafts(std::string_view flag) {
        if (flag == "--spec") {
            take_number({flag, &Options::spec});
            spec_given_ = true;
        } else if (flag == "--drafter" || flag == "--mtp" || flag == "--dspark" || flag == "--dfly") {
            o_.mtp_flag = flag;
            o_.mtp = value(flag);
            if (!lamina::is_drafter_flag(o_.mtp_flag, o_.mtp))   // --mtp N: the other paths' earlier draft count
                refuse(flag, o_.mtp + " is no file: Flash-Next's drafts a window are --spec T (T-1 drafts)");
        } else return false;
        return true;
    }

    bool take_shared(const std::string& flag) {   // the flags every path reads by the same functions
        const auto next = [&] { return value(flag); };
        if (flag == "--batch" || flag == "--slots") {
            o_.sessions = lamina::core::session_count(value(flag));
            return true;
        }
        if (flag == "--prompt-split") {   // a layer, or two
            const std::string text = value(flag);
            const std::vector<std::string_view> layers = lamina::program::list_items(text);
            int64_t at[2] = {0, 0};
            bool ok = !layers.empty() && layers.size() <= 2;
            for (size_t i = 0; ok && i < layers.size(); ++i) {
                const std::optional<double> v = number(layers[i]);
                const std::optional<int64_t> layer = v ? as<int64_t>(*v) : std::nullopt;
                ok = layer.has_value();
                at[i] = layer.value_or(0);
            }
            if (!ok) refuse(flag, "takes a layer or two (L or L,M), not '" + text + "'");
            o_.prompt_split = at[0];
            o_.prompt_split2 = at[1];
            return true;
        }
        if (std::string e; lamina::core::parse_control_vector_flag(flag, next, o_.cvec, e)) {
            if (!e.empty()) throw Refused{e};
            return true;
        }
        return o_.cache.parse(flag, next);
    }

    static void one_of(std::string_view flag, std::string_view text, std::initializer_list<std::string_view> words) {
        if (std::find(words.begin(), words.end(), text) != words.end()) return;
        std::string all;
        size_t left = words.size();
        for (const std::string_view w : words) all += std::string(w) + (--left > 1 ? ", " : left == 1 ? " or " : "");
        refuse(flag, "must be " + all);
    }

    /// What depends on the whole line
    void finish() {
        if (!apply_cards(o_, last_main_ > last_gpu_, last_tiers_ > last_gpu_)) throw Refused{};   // (it has said why)
        if (!spec_given_ && !o_.mtp.empty() && lamina::drafter_kind(o_.mtp) == lamina::DrafterKind::DFlash2)
            o_.spec = lamina::program::kDFlashSpec;
        if (o_.max_context == 0) {   // (auto reads as 0)
            o_.max_context = o_.serve ? kTrainedContext : 4096;
            o_.max_context_fit = o_.serve;
        }
        if (!have_tokens_ && o_.serve) {   // requests bring their own tokens (the run's prompt: a placeholder)
            o_.tokens = {0};
            o_.max_new = 1;
            o_.stop_eos = true;
        } else if (!have_tokens_) {
            throw Refused{"--tokens is required (this build has no tokenizer; see the header of "
                          "src/program/generate_mode.hpp)",
                          true};
        }
        // at 1 or more the usage counts grow without end and the swap gains turn NaN
        if (!(o_.adapt_decay > 0.0f && o_.adapt_decay < 1.0f))
            refuse("--adapt-decay", "must be between 0 and 1 (exclusive)");
        one_of("--ple-io", o_.ple_io, {"direct", "mmap", "ram"});
        one_of("--kv", o_.kv, {"fp16", "int8", "k8v4", "q4_0"});
        one_of("--expert-math", o_.expert_math, {"fast", "exact"});
        if (!o_.pcie_mode.empty()) one_of("--pcie-mode", o_.pcie_mode, {"kernel", "dma", "direct"});
        // the profile serve mode fills the VRAM tiers from when none is named: Qwen3.8-Flash-Next's, built in
        if (o_.serve && o_.expert_profile.empty()) o_.expert_profile = lamina::core::kBuiltinExpertProfile;
    }

    int argc_;
    char** argv_;
    Options& o_;
    int at_ = 0;
    // the places of the last --gpu, --main-gpu and --second-gpu: a later one takes the earlier one's place
    int last_gpu_ = 0, last_main_ = 0, last_tiers_ = 0;
    bool have_tokens_ = false, spec_given_ = false;
};

}   // namespace

int lamina::program::parse_options(int argc, char** argv, Options& o, bool& help, bool usage_on_error) {
    try {
        CommandLine(argc, argv, o).read(help);
        return 0;
    } catch (const Refused& r) {
        if (!r.why.empty()) std::fprintf(stderr, "lamina: %s\n", r.why.c_str());
        if (r.usage && usage_on_error) usage(false);
        return 2;
    }
}

const char* lamina::program::option_default(const char* flag) {
    static const std::vector<std::pair<std::string, std::string>> table = [] {
        const Options o;   // the defaults (--max-context: --serve's)
        auto num = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%g", v);
            return std::string(b);
        };
        auto on = [](bool b) { return std::string(b ? "on" : "off"); };
        return std::vector<std::pair<std::string, std::string>>{
            {"--expert-cache", o.expert_cache < 0 ? "auto" : std::to_string(o.expert_cache)},
            {"--prefill", std::to_string(o.prefill_chunk)},
            {"--spec", std::to_string(o.spec)},
            {"--spec-min-p", num(o.spec_min_p)},
            {"--spec-lookup", std::to_string(o.spec_lookup)},
            {"--adapt-every", std::to_string(o.adapt_every)},
            {"--adapt-swaps", std::to_string(o.adapt_swaps)},
            {"--adapt-decay", num(o.adapt_decay)},
            {"--feed-max", o.feed_max < 0 ? "auto" : std::to_string(o.feed_max)},
            {"--pcie-frac", o.pcie_frac < 0 ? "auto" : num(o.pcie_frac)},
            {"--pcie-mode", o.pcie_mode.empty() ? std::string("kernel") : o.pcie_mode},
            {"--max-context", std::to_string(kTrainedContext)},
            {"--kv", o.kv},
            {"--head-split", o.head_split < 0 ? "auto" : num(o.head_split)},
            {"--prompt-shift", num(o.prompt_shift)},
            {"--prompt-tiers", std::to_string(o.prompt_tiers)},
            {"--prompt-cache", std::to_string(o.cache.chain)},
            {"--mtp-window", std::to_string(o.mtp_window)},
            {"--vram-reserve-mib", o.vram_reserve_mib < 0 ? "auto" : std::to_string(o.vram_reserve_mib)},
            {"--kv-grow", on(o.kv_grow)},
            {"--hc-q8", on(o.hc_q8)},
            {"--arena-place", on(o.arena_place)},
            {"--no-file-cache", on(o.no_file_cache)},
            {"--deterministic-adapt", on(o.deterministic_adapt)},
            {"--tier-adapt", on(!o.no_second_gpu_adapt)},
        };
    }();
    for (const auto& [f, v] : table)
        if (f == flag) return v.c_str();
    return "";
}
