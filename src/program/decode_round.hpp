// src/program/decode_round.hpp - Flash-Next's decode a verify window at a time (DecodeRound): the window of the last
// token and its drafts through the drive and the verifier, the drafts it confirms committed and emitted, the next
// window's drafts made.  The serve loop and the generate mode give it their own rules and see each window through
// their own hooks (decode_round.cpp).
#pragma once

#include "drive.hpp"
#include "flash_options.hpp"

#include "lamina/core/drafter.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina::program {

/// What a mode decides of its windows: the serve loop's keep the committed cells to the tokens the client saw, the
/// generate mode's are the benchmark harness's windows
struct DecodeRules {
    int first_T = 1;                  ///< the first window's width
    const int64_t* first = nullptr;   ///< its tokens (the serve loop's: the prompt's last ones; null: the last alone)
    int bare_T = 1;                   ///< a window's width without a drafter (its drafts zeros)
    bool cut = false;                 ///< never past the output limit nor past a drafted end-of-turn token
    bool clamp = false;               ///< at the context's end the rows that fit (else the decode ends there)
    bool nonfinite = false;           ///< a window's non-finite logits end the decode
    bool eos = true;                  ///< an end-of-turn token ends it
    float* dprob = nullptr;           ///< the drafts' probabilities, written beside them (the draft dump's)
    float min_p = 0.0f;               ///< the drafts' floor
};

/// One decode's windows: their state and the round.  The window's buffers serve the feed's windows too (the serve
/// loop's prompt tokens through the verifier, before the decode).
class DecodeRound {
public:
    enum class Step { Go, Context, Nonfinite, Eos, Failed };
    /// What failed: the verifier, the CPU pool, a hook, the commit, the adaptive tiers' update, the drafts or their
    /// commit's wait
    enum class Fail { None, Run, Pool, Hook, Commit, Adapt, Draft };

    /// `drafter`: the draft layer or block drafter (null: none); `rounds`: the mode's count of decode windows (the
    /// adaptation's schedule; the serve loop's across requests); `eos_ids`: the tokens an answer ends with,
    /// `max_context` the requests' context (Resolved's)
    DecodeRound(lamina::core::Verifier& ver, lamina::core::Drafter* drafter, Drive& drive,
                lamina::spec::SuffixDrafter& lookup, int64_t& rounds, const Options& o,
                const std::vector<int64_t>& eos_ids, int64_t max_context, int adapt_every);
    /// Joins the tiers' update a window's tail started (Drive::start_adapt), on every way out of a step: an exception
    /// after the tail too, which unwinds the engine whose tiers the update reads
    ~DecodeRound();
    DecodeRound(const DecodeRound&) = delete;
    DecodeRound& operator=(const DecodeRound&) = delete;

    /// The decode from position `p0`, its first window's token `x0`, up to `max_out` tokens
    void begin(int64_t p0, int32_t x0, int64_t max_out, const DecodeRules& r);
    /// One window: Go, or why the decode ends (Failed: `fail`, `err` said)
    Step step(std::string& err);

    /// step()'s parts, for a window that shares its pass with other answers' (their rounds on one verifier and drive).
    /// The next window into `window`, of `most` rows at most, `chain` of the drafter's drafts at most: its rows, 0 at
    /// the context's end
    int propose(int most, int chain);
    /// The answers' windows, `of` and `tokens` theirs in turn, in one pass (Verifier::run_shared)
    Fail run_shared(const std::vector<lamina::core::WindowShare>& of, const int32_t* tokens, int32_t* picks,
                    std::string& err);
    /// Where a window's rows lie in its pass: a share of it (-1: the pass is this window alone), the first one's row
    struct Rows {
        int n = 1, first = 0, share = -1;
    };
    /// The window's picks in `outv`: its confirmed rows kept and emitted, the next window's drafts made, `drafts` of
    /// the drafter's at most.  The commit may still run: close(), once every answer of the pass has settled
    Step settle(const Rows& at, int drafts, std::string& err);
    Step close(Step settled, std::string& err);

    /// `window[0..T)` at `pos` through the drive and the verifier (`prompt`: a feed window, no adaptation at its tail)
    Fail run_window(int T, int64_t pos, bool prompt, std::string& err);

    // a mode's work at each window, between the round's steps (unset: none)
    std::function<bool(int T, std::string& err)> before_run;   ///< the window filled, before the drive
    std::function<bool(int T, std::string& err)> after_run;    ///< its picks in `outv`
    std::function<void(int T, int a)> on_accept;               ///< `a` of its drafts confirmed, before the commit
    std::function<void(int T, int a)> on_commit;               ///< its first a + 1 tokens kept
    std::function<void(int i, int32_t token)> on_token;        ///< its token i emitted
    std::function<bool(int T, int a, bool eos, std::string& err)> after_drafts;   ///< the next window's drafts made

    std::vector<int32_t> window, outv, drafts, ldrafts;   // the window, its picks, the drafter's and the lookup's
    int kept = 0;                                         // the drafter's drafts the last round kept: the next window's
    int lk = 0;                                           // the next window's drafts from the lookup (0: the drafter's)
    bool first_window = true;                             // (until its commit)
    int64_t p = 0;                                        // the window's first position
    int32_t x = 0;                                        // ... and token
    int64_t produced = 0;                                 // the tokens emitted
    int64_t max_new = 0;
    int64_t nonfinite_at = -1;   // Nonfinite: the first such position
    Fail fail = Fail::None;

private:
    bool is_eos(int64_t id) const;
    Step failed(Fail f) {
        fail = f;
        return Step::Failed;
    }
    /// A pass of T rows, the first at `pos`, through the drive; `run` the verifier's
    template <class Run> Fail drive_pass(int T, int64_t pos, bool prompt, Run run);

    lamina::core::Verifier& ver_;
    lamina::core::Drafter* const drafter_;
    Drive& drive_;
    lamina::spec::SuffixDrafter& lookup_;
    int64_t& rounds_;
    const std::vector<int64_t>& eos_ids_;
    DecodeRules r_;
    const int W_, S_, spec_lookup_, adapt_every_;
    const int64_t max_context_;
    int T_ = 0, a_ = 0;   // the last window's rows, its confirmed drafts
};

}   // namespace lamina::program
