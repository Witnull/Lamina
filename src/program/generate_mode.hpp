// src/program/generate_mode.hpp - Flash-Next's generate mode (GenerateMode): on the engine the start left
// (FlashEngine), the pretokenized prompt (--tokens) through the batched prompt path, its last token and --max-new
// tokens after it through verify windows, then the run's report (generate_mode.cpp).
#pragma once

#include "flash_engine.hpp"
#include "prompt_buffers.hpp"
#include "prompt_path.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace lamina::program {

/// The generate mode on a started engine: run() reads the prompt, decodes and reports.  Benchmarks and A/B runs use
/// it: its windows, hashes and report lines are their measurements.
class GenerateMode {
public:
    explicit GenerateMode(FlashEngine& engine) : eng(engine) {}
    GenerateMode(const GenerateMode&) = delete;
    GenerateMode& operator=(const GenerateMode&) = delete;
    /// 0, or the run's exit code (its words said)
    int run();

private:
    using Clock = std::chrono::steady_clock;

    /// The prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The verify windows then start at
    /// the last prompt position (0: a one-token prompt), whose prediction is the first generated token.
    int prompt();
    bool take_buffers(int64_t n_batched);
    bool read_batched(int64_t n_batched);
    bool give_back();
    void print_prompt();
    /// Speculative decoding: each round verifies [the last emitted token, drafts...] in one window; the window's
    /// argmax after token t is exactly what greedy decode would emit there, so the first draft that differs ends the
    /// round and the round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were
    /// emitted.
    int decode();
    struct WindowLogs;
    struct DecodeCounts;
    bool start_windows(lamina::core::Verifier& ver, lamina::core::Drafter* drafter);
    void print_decode(const DecodeCounts& c, lamina::core::Verifier& ver, const lamina::core::Drafter* drafter);
    void print_tier(int t, int64_t rounds, const lamina::core::Verifier& ver);
    void print_concentration();
    void report();   ///< --dump-routing's close, the prompt and output, their rates, --stats

    FlashEngine& eng;
    // what the mode reads of the start
    const Options& o = eng.o;
    Resolved& rv = eng.rv;
    std::string& err = eng.err;
    lamina::core::NativeEmbed& native_embed = eng.native_embed;
    lamina::core::WeightTable& wt = eng.wt;
    const lamina::core::ModelGeometry& g = eng.g;
    lamina::core::SessionState& ss = eng.ss;
    lamina::kernels::PleTable& ple_table = eng.ple_table;
    lamina::core::ExpertSource*& srcp = eng.srcp;
    lamina::core::MtpDrafter& mtp = eng.mtp;
    lamina::core::DFlashDrafter& dflash = eng.dflash;
    lamina::kernels::cpu::CorePlacement& placement = *eng.placement;
    lamina::kernels::cpu::ExpertPool& pool = *eng.pool;
    int64_t& n_vocab = eng.n_vocab;
    lamina::core::NativeHead& native_head = eng.native_head;
    Drive& drive = eng.drive;
    OwnedFile& routing = eng.routing;
    Clock::time_point& t_start = eng.t_start;
    int64_t& n_prompt = eng.n_prompt;
    int64_t& tok = eng.tok;
    std::vector<int32_t>& host_res = eng.host_res;
    lamina::core::TokenHits& thits = eng.thits;
    lamina::core::AdaptiveTier& tier = eng.tier;
    std::array<FlashEngine::TierSlot, lamina::core::kMaxGpuTiers>& tiers = eng.tiers;
    lamina::core::GpuClocks& clocks = eng.clocks;
    int& n_tiers = eng.n_tiers;
    std::string& adapt_err = eng.drive.adapt_err;

    // the mode's own
    int64_t pos_start = 0;   // the first verify window's position: the prompt's last
    std::vector<int64_t> produced;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    double ttft_ms = 0, total_ms = 0;
    PromptPath pp;
    lamina::prefill::Prefill& prefill = pp.prefill;
    lamina::prefill::ExpertRunner& offload = pp.offload;
    lamina::prefill::PromptSplit& psplit = pp.split;
    PromptBuffers& pbuf = pp.buf;
};

}   // namespace lamina::program
