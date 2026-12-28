// src/gemma4/gemma4_serve.cpp - the Gemma 4 engine's command line (run_engine: the parse, the setup, generate mode;
// --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::gemma4::run and check_args
// (lamina/gemma4/engine.hpp).
#include "gemma4_engine.hpp"

#include "lamina/artifact/drafter.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace lamina::gemma4 {
using lamina::program::failed;
using lamina::program::refused;

// ------------------------------------------------------------------------------------------------ the command line
// --prefill auto (the default): a prompt chunk's rows, doubled up to the most while the VRAM holds the whole context
// beside them (on long prompts each doubling up to 4,096 rows is faster; 8,192 is slower for the 12B)
constexpr int kPrefillRows = 1024, kPrefillMaxRows = 4096;
// ... with experts in RAM (4,096 read long prompts a little faster, but leave fewer experts on the cards: slower
// answers)
constexpr int kPrefillRamRows = 2048;

struct Args {
    std::string model, drafter, drafter_flag = lamina::kDrafterFlag;
    std::string kv = "fp16";   // the full layers' K and V: fp16 or q8_0 (the window layers' rings: FP16)
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    lamina::program::DraftArgs draft;
    int drafts = kDraftsPerStep, prefill = kPrefillRows, prefill_max = kPrefillMaxRows;
    int prefill_ram = kPrefillRamRows;
    bool serve = false, graphs = true, vision = false;
    lamina::core::CacheOptions copt;
};

constexpr lamina::program::SwitchFlag<Args> kSwitches[] = {
    {"serve", &Args::serve}, {"graph", &Args::graphs}, {"vision", &Args::vision}};
constexpr lamina::program::TextFlag<Args> kTexts[] = {
    {"--native", &Args::model}, {"--model", &Args::model}, {"--kv", &Args::kv}};
const lamina::program::NumberFlag<Args> kNumbers[] = {{"--drafts-per-step", &Args::drafts, {}, 0, kMaxT - 1}};
const lamina::program::FlagTables<Args> kFlags{kSwitches, kTexts, kNumbers};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (a checkpoint at each multiple of 8,192 cells of a read)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { return std::string(lamina::program::flag_value(argc, argv, i)); };
        if (kFlags.take(a, next, o) || o.split.parse(a, next) || o.gen.parse(a, next) || o.draft.parse(a, next) ||
            o.copt.parse(a, next, false))
            continue;
        if (a == "--prefill") {   // (auto: the default; N: chunks of N rows alone)
            const std::string v = next();
            const bool fixed = v != "auto";
            const int rows = fixed ? lamina::core::flag_number<int>(a, v, 0, HUGE_VAL, /*or_auto=*/true) : 0;
            o.prefill = fixed ? rows : kPrefillRows;
            o.prefill_max = fixed ? rows : kPrefillMaxRows;
            o.prefill_ram = fixed ? rows : kPrefillRamRows;
        } else if (lamina::is_drafter_flag(a, i + 1 < argc ? argv[i + 1] : "")) {
            o.drafter_flag = a;
            o.drafter = next();
        } else {
            return refused("Gemma 4's path does not take " + a);
        }
    }
    if (const std::string e = lamina::program::options_problem("--native MODEL", o.model, o.kv); !e.empty())
        return refused(e);
    if (!o.serve && o.gen.tokens.empty()) return refused("--serve or --tokens is required");
    if (!o.drafter.empty()) {
        if (const std::string e =
                lamina::drafter_mismatch(o.drafter_flag, o.drafter, lamina::DrafterKind::Gemma4Assistant, "Gemma 4",
                                         "its gemma4-assistant file (unsloth's mtp-*.gguf beside the model)");
            !e.empty())
            return refused(e);
    }
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    const Placement where = o.split.placement(o.prefill, o.prefill_ram);
    CK(cudaSetDevice(where.devs[0]));
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1) lamina::core::PeerLinks::get().check(where.devs);
    std::string err;
    Model m;
    m.kv_q8 = o.kv == "q8_0";
    m.vision = o.vision || !o.gen.emb.empty();
    if (!load(o.model, m, where, o.drafts > 0 ? o.drafter : std::string(), err)) return failed(err);
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (int s = 0; s < m.stages.count(); ++s) reserve.push_back(where.reserve[(size_t) s]);
    Engine E;
    E.use_graphs = o.graphs;
    E.ram_opt = o.split.ram;
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), m.chunk, o.prefill_max, reserve, o.split.sessions);
    E.drafts = m.drafter.on ? o.drafts : 0;
    return lamina::program::run_split(E, o, m.stages.dev, reserve);
}

}   // namespace lamina::gemma4

int lamina::gemma4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::gemma4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
