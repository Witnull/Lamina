// src/program/decode_round.cpp - Flash-Next's decode a verify window at a time (decode_round.hpp).

#include "decode_round.hpp"

#include <algorithm>

namespace lamina::program {

DecodeRound::DecodeRound(lamina::core::Verifier& ver, lamina::core::Drafter* drafter, Drive& drive,
                         lamina::spec::SuffixDrafter& lookup, int64_t& rounds, const Options& o,
                         const std::vector<int64_t>& eos_ids, int64_t max_context, int adapt_every)
    : window((size_t) o.max_window()), outv((size_t) o.max_window()), drafts((size_t) o.max_window(), 0),
      ldrafts((size_t) o.max_window(), 0), ver_(ver), drafter_(drafter), drive_(drive), lookup_(lookup),
      rounds_(rounds), eos_ids_(eos_ids), W_(o.max_window()), S_(o.spec), spec_lookup_(o.spec_lookup),
      adapt_every_(adapt_every), max_context_(max_context) {}

DecodeRound::~DecodeRound() {
    drive_.join_adapt();
    if (drafter_ != nullptr) drafter_->on_draft = nullptr;
}

void DecodeRound::begin(int64_t p0, int32_t x0, int64_t max_out, const DecodeRules& r) {
    p = p0;
    x = x0;
    max_new = max_out;
    r_ = r;
    first_window = true;
    produced = 0;
    lk = 0;
}

bool DecodeRound::is_eos(int64_t id) const { return std::find(eos_ids_.begin(), eos_ids_.end(), id) != eos_ids_.end(); }

template <class Run> DecodeRound::Fail DecodeRound::drive_pass(int T, int64_t pos, bool prompt, Run run) {
    drive_.d.failed = false;
    if (!prompt) drive_.pos = pos;
    drive_window(&drive_, T, prompt);
    // an update of the adaptive tiers ranked at this window's tail; the next window's tail ranks one: this gap the rest
    const bool adapts = !prompt && !drive_.lent && !drive_.d.usage.empty();
    drive_.adapt_next = adapts && ((rounds_ + 1) % adapt_every_) == 0;
    drive_.flush_next = adapts && ((rounds_ + 2) % adapt_every_) == 0;
    if (!run()) return Fail::Run;
    return drive_.d.failed ? Fail::Pool : Fail::None;
}

DecodeRound::Fail DecodeRound::run_window(int T, int64_t pos, bool prompt, std::string& err) {
    return drive_pass(T, pos, prompt,
                      [&] { return ver_.run(T, window.data(), pos, &drive_pool_multi, &drive_, outv.data(), err); });
}

DecodeRound::Fail DecodeRound::run_shared(const std::vector<lamina::core::WindowShare>& of, const int32_t* tokens,
                                          int32_t* picks, std::string& err) {
    return drive_pass(of.back().first + of.back().rows, of.front().pos0, false,
                      [&] { return ver_.run_shared(of, tokens, &drive_pool_multi, &drive_, picks, err); });
}

int DecodeRound::propose(int most, int chain) {
    int T = drafter_ != nullptr ? 1 + std::min(kept, chain) : r_.bare_T;
    if (lk > 0) T = 1 + lk;
    if (first_window) T = r_.first_T;
    T = std::min(T, most);
    const std::vector<int32_t>& dr = lk > 0 ? ldrafts : drafts;
    // never verify past what the request emits: the committed cells then hold exactly the tokens the client saw, so
    // its next turn continues from them.  So the window stops at the output limit and at a drafted end-of-turn token.
    if (r_.cut && !first_window) {
        T = (int) std::min<int64_t>(T, max_new - produced);
        for (int i = 1; i < T; ++i)
            if (is_eos(dr[(size_t) i - 1])) {
                T = i + 1;
                break;
            }
    }
    if (r_.clamp) T = (int) std::min<int64_t>(T, max_context_ - p);   // near the context's end, the rows that fit
    else if (p + T > max_context_) return 0;
    window[0] = x;
    for (int i = 1; i < T; ++i) window[(size_t) i] = first_window ? (int32_t) r_.first[i] : dr[(size_t) i - 1];
    return T;
}

DecodeRound::Step DecodeRound::step(std::string& err) {
    const int T = propose(W_, W_ - 1);
    if (T == 0) return Step::Context;
    if (before_run && !before_run(T, err)) return close(failed(Fail::Hook), err);
    if (const Fail f = run_window(T, p, false, err); f != Fail::None) return close(failed(f), err);
    return close(settle({.n = T}, S_ - 1, err), err);
}

DecodeRound::Step DecodeRound::settle(const Rows& at, int drafts_wanted, std::string& err) {
    const int T = T_ = at.n;
    const bool alone = at.share < 0;
    if (drafter_ != nullptr)   // (this decode's: another one's windows may have run since)
        drafter_->on_draft = [this, alone](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
            if (alone && lk == 0 && keeps) ver_.ple_ahead(j + 1, tok);
        };
    if (r_.nonfinite)
        if (const int k = ver_.nonfinite(T, at.first); k >= 0) {
            nonfinite_at = p + k;
            return Step::Nonfinite;
        }
    if (after_run && !after_run(T, err)) return failed(Fail::Hook);
    const bool fw = first_window;
    int a = fw ? T - 1 : 0;   // the first window's prompt tokens are all committed
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    a_ = a;
    if (on_accept) on_accept(T, a);
    if (!(alone ? ver_.commit(a + 1, err, false) : ver_.commit_shared(at.share, a + 1, err)))   // beside the draft
        return failed(Fail::Commit);
    if (on_commit) on_commit(T, a);
    if (alone) ver_.ple_ahead(0, outv[(size_t) a]);
    first_window = false;
    bool eos = false;
    for (int i = fw ? a : 0; i <= a && produced < max_new && !eos; ++i) {
        if (on_token) on_token(i, outv[(size_t) i]);
        if (spec_lookup_ > 0) lookup_.append(outv[(size_t) i]);
        ++produced;
        eos = r_.eos && is_eos(outv[(size_t) i]);
    }
    if (at.share <= 0) ++rounds_;   // (a pass counts once)
    const Step s = eos ? Step::Eos : Step::Go;
    // the next window's drafts: the lookup's when they are more than the drafter's chain allows (the drafter keeps
    // up with the accepted rows then: Drafter::Round::lookup); none after an end of turn
    lk = 0;
    if (eos || produced >= max_new) return s;
    if (spec_lookup_ > 0) {
        lk = lookup_.propose(W_ - 1, ldrafts.data());
        if (lk < S_) lk = 0;
        for (int j = 0; alone && j < lk; ++j) ver_.ple_ahead(j + 1, ldrafts[(size_t) j]);
    }
    if (drafter_ == nullptr) return s;   // (kept stays 0)
    if (fw)   // the drafter catches up on the prompt tokens: each position's next token is the prompt's
        for (int i = 0; i < T - 1; ++i) outv[(size_t) i] = (int32_t) r_.first[i + 1];
    if (!ver_.rows_to_front(at.first, a + 1, err)) return failed(Fail::Draft);
    const int k = drafter_->draft({outv.data(), p, a, drafts_wanted, r_.min_p, lk > 0}, drafts.data(), r_.dprob, err);
    if (k < 0) return failed(Fail::Draft);
    kept = k;
    return s;
}

DecodeRound::Step DecodeRound::close(Step s, std::string& err) {
    if (s != Step::Failed && s != Step::Nonfinite && !ver_.wait_commit(err)) s = failed(Fail::Draft);
    const bool joined = drive_.join_adapt();
    if (s == Step::Failed || s == Step::Nonfinite) return s;
    if (!joined) return failed(Fail::Adapt);
    if (after_drafts && !after_drafts(T_, a_, s == Step::Eos, err)) return failed(Fail::Hook);
    if (s == Step::Eos) return s;
    x = outv[(size_t) a_];
    p += a_ + 1;
    return s;
}

}   // namespace lamina::program
