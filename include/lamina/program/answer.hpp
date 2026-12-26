// include/lamina/program/answer.hpp - an answer's windows after its prompt (Answer) and the prompt lookup's drafts
// (Lookup), for the engine paths whose windows verify drafts.  Header-only: templates over what a window runs on (an
// engine, or a view of one of its sessions), which provides kWindow (a window's rows), kDrafts, m->g.n_vocab, pos, seq
// (the state's tokens), st, logits, sampler; window(rows), keep_rows(rows, n, first), draft(x, n) and step(token).
#pragma once

#include "lamina/program/head_sampler.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// The drafts' flags beside the drafter's own: prompt lookup's shortest match (--spec-lookup, 0: none) and the
/// drafter's floor (--spec-min-p: its chain ends where the drafts' joint probability under its head falls below it)
struct DraftArgs {
    static constexpr int kLookupMin = 16;   // (matches of 8 tokens drafted wrongly on thinking text, of 16 never)
    int lookup = kLookupMin;
    template <class Next> bool parse(const std::string& a, Next next) {
        if (a == "--spec-lookup") lookup = std::max(0, std::atoi(std::string(next()).c_str()));
        else return false;
        return true;
    }
};

/// Prompt lookup (lamina/spec/suffix_drafter.hpp): where the text's last N tokens or more occurred before, the tokens
/// that followed them there are a window's drafts
struct Lookup {
    std::optional<lamina::spec::SuffixDrafter> sfx;   // (none: off)
    size_t ok = 0;                                    // its history is the state's tokens, the first `ok` of them right
    Lookup(int min_match, int64_t ctx) {
        if (min_match > 0) sfx.emplace(lamina::spec::SuffixDrafter::for_context(min_match, ctx));
    }
    /// Up to n drafts after x, which follows `seq` (the state's tokens)
    std::vector<int32_t> propose(const std::vector<int32_t>& seq, int32_t x, int n) {
        std::vector<int32_t> out((size_t) n);
        out.resize((size_t) std::max(0, sfx->propose_after(seq.data(), seq.size(), ok, x, n, out.data())));
        return out;
    }
    /// The state's tokens are another text from `from` on (a request's start)
    void rewound(size_t from) { ok = std::min(ok, from); }
    /// This, or null where it is off
    Lookup* used() { return sfx ? this : nullptr; }
};

struct Answered {
    long long windows = 0, offered = 0, kept = 0;
    long long looked = 0;   // windows of the prompt lookup's drafts
    bool nonfinite = false;
};
/// The request line's note of the windows the prompt lookup drafted ("" for none)
inline std::string looked_tail(long long looked) {
    return looked > 0 ? " (" + std::to_string(looked) + " windows from the prompt lookup)" : std::string();
}
/// A window's drafts after x, `room` at most: the lookup's where it has at least as many as the drafter's chain may
/// give, `chain` (the drafter reads x alone then: draft(x, 0)), else the chain's
template <class E>
std::vector<int32_t> window_drafts(E& e, int32_t x, int room, int chain, int n_drafts, Lookup* lookup, Answered& a) {
    if (lookup != nullptr && room > 0) {
        std::vector<int32_t> d = lookup->propose(e.seq, x, room);
        if (!d.empty() && (int) d.size() >= chain) {
            if (n_drafts > 0) (void) e.draft(x, 0);
            ++a.looked;
            return d;
        }
    }
    return n_drafts > 0 ? e.draft(x, chain) : std::vector<int32_t>();
}
/// An answer's tokens after a prompt, a window at a time, up to `max_new`: each appended to the penalties' history (the
/// drafts' tail too) and passed to emit(t, row), its logits' row (false: the answer ends after it).  A turn is a window
/// of drafts (window_drafts) by the chain `sp` where the engine drafts (n_drafts > 0) or the lookup (null: none) has
/// drafts, else a forward of a token (forced[i] through the model in the i-th token's place where given), the next
/// token pick(history); a non-finite pick ends it.  A window whose rows share a forward with other answers': propose(),
/// queue() after the forward, then settle().
template <class E> class Answer {
public:
    Answer(E& e, long long max_new, int n_drafts, Lookup* lookup, const lamina::kernels::SamplerParams& sp,
           std::vector<int32_t> hist, std::vector<int32_t> forced = {})
        : e_(e), max_new_(max_new), n_drafts_(n_drafts), lookup_(lookup), sp_(sp), hist_(std::move(hist)),
          forced_(std::move(forced)) {}

    const Answered& tally() const { return a_; }
    /// The proposed window's rows
    const std::vector<int32_t>& rows() const { return rows_; }
    const lamina::kernels::SamplerParams& chain() const { return sp_; }
    const std::vector<int32_t>& history() const { return hist_; }
    /// The rows its last windows had use for, on average: those kept, and one more where the lookup's were cut short
    double wants() const { return wants_; }

    /// The token after the prompt (decided, not processed): false, the answer over
    template <class Emit> bool start(int32_t x, Emit emit) { return take(x, 0, emit); }
    /// The next window: false, the answer over
    template <class Emit, class Pick> bool turn(Emit emit, Pick pick) {
        propose();
        return run(emit, pick);
    }
    /// The next window's rows, `most` at most: x and its drafts, the drafter's `chain` at most
    const std::vector<int32_t>& propose(int most = E::kWindow, int chain = E::kWindow) {
        rows_.assign(1, x_);
        cut_ = false;
        if constexpr (E::kDrafts) {
            const int room = (int) std::min<long long>(most - 1, max_new_ - emitted_);
            if (n_drafts_ > 0 || lookup_ != nullptr) {
                const long long looked = a_.looked;
                const std::vector<int32_t> drafts = window_drafts(
                    e_, x_, room, std::clamp(chain, 0, std::min(n_drafts_, room)), n_drafts_, lookup_, a_);
                rows_.insert(rows_.end(), drafts.begin(), drafts.end());
                cut_ = a_.looked > looked && most < E::kWindow && (int) rows_.size() == most;
            }
        }
        return rows_;
    }
    /// The proposed window's drafts, for which draft() only kept the rows: the chains of several answers run together
    void drafted(const std::vector<int32_t>& drafts) {
        rows_.resize(1);
        rows_.insert(rows_.end(), drafts.begin(), drafts.end());
    }
    /// The proposed window in a forward of its own: false, the answer over
    template <class Emit, class Pick> bool run(Emit emit, Pick pick) {
        if constexpr (E::kDrafts) {
            if (n_drafts_ > 0 || rows_.size() > 1) {
                e_.window(rows_);
                queue(0);
                int32_t picks[E::kWindow];
                e_.sampler.take((int) rows_.size(), picks, e_.st);
                return settle(picks, 0, emit);
            }
        }
        const size_t i = (size_t) emitted_ - 1;
        e_.step(i < forced_.size() ? forced_[i] : x_);
        return take(pick(hist_), 0, emit);
    }
    /// The picks of the window's rows, from logits row `first` on, by the answer's chain: the sampler's at `first`. The
    /// answer's session is selected.
    void queue(int first) {
        const auto V = (int) e_.m->g.n_vocab;
        e_.sampler.queue(sp_, e_.logits + (size_t) first * V, (int) rows_.size(), V, e_.pos + 1, hist_.data(),
                         (int64_t) hist_.size() - 1, rows_.data(), e_.st, first);
    }
    /// The window's `picks`: its drafts kept as far as they match and emitted, the state after them, then the next
    /// token (false: the answer over).  Its rows began at the forward's row `first`.
    template <class Emit> bool settle(const int32_t* picks, int first, Emit emit) {
        bool going = true;
        const std::vector<int32_t> drafts(rows_.begin() + 1, rows_.end());
        const lamina::spec::Accepted w = lamina::spec::accept_drafts(picks, drafts, [&](int32_t t, int k) {
            hist_.push_back(t);
            ++emitted_;
            return going = emit(t, first + k);
        });
        e_.keep_rows(rows_, w.kept + 1, first);
        wants_ += (w.kept + (cut_ ? 2 : 1) - wants_) / (double) std::min(++a_.windows, kWantsSpan);
        a_.offered += (long long) drafts.size();
        a_.kept += w.kept;
        return going && take(w.next, first + w.kept, emit);
    }

private:
    template <class Emit> bool take(int32_t x, int row, Emit emit) {
        if (x < 0) {
            a_.nonfinite = true;
            return false;
        }
        x_ = x;
        hist_.push_back(x);
        ++emitted_;
        return emit(x, row);
    }

    E& e_;
    long long max_new_, emitted_ = 0;
    int n_drafts_;
    Lookup* lookup_;
    lamina::kernels::SamplerParams sp_;
    std::vector<int32_t> hist_, forced_;
    int32_t x_ = -1;              // the last token emitted, not processed
    std::vector<int32_t> rows_;   // the window's: x_ and its drafts
    bool cut_ = false;            // they are the lookup's, of which the pass had room for no more
    double wants_ = 1;            // wants(), over about kWantsSpan windows
    static constexpr long long kWantsSpan = 16;
    Answered a_;
};

}   // namespace lamina::program
