// include/lamina/program/batch_slots.hpp - the answers in an engine's batch slots that decode in turns, a window each:
// the window the request alone would run, in its own session, or several slots' in one pass (every serve loop's with
// slots).  CPU only.
#pragma once

#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// `Request`, a serve loop's: `slot` and `session` (its place), `stop` (set by a BSTOP)
template <class Request> class TurnSlots {
public:
    /// `n` slots, a session each (1: GEN alone, no slot named)
    explicit TurnSlots(int n) : at_((size_t) std::max(1, n)) {}
    int count() const { return (int) at_.size(); }
    /// The engine takes BGEN
    bool on() const { return at_.size() > 1; }
    bool free(int slot) const { return slot >= 0 && slot < count() && at_[(size_t) slot] == nullptr; }
    /// An answer decodes in a slot
    bool decoding() const {
        return std::any_of(at_.begin(), at_.end(), [](const auto& r) { return r != nullptr; });
    }
    /// The answers that decode and are `such`, in the slots' order
    template <class Such> std::vector<Request*> those(Such such) const {
        std::vector<Request*> out;
        for (const auto& r : at_)
            if (r != nullptr && such(*r)) out.push_back(r.get());
        return out;
    }
    /// The sessions the slots decode in (bit s: session s)
    uint64_t sessions() const {
        uint64_t busy = 0;
        for (const auto& r : at_)
            if (r) busy |= (uint64_t) 1 << r->session;
        return busy;
    }
    /// The sessions a request runs in: the slots', and that of the one under way in none (yet)
    uint64_t in_use() const { return sessions() | (under_way >= 0 ? (uint64_t) 1 << under_way : 0); }
    /// The session of the request whose prompt is read, or which decodes beside the slots (-1: none)
    int under_way = -1;
    /// That request ends with the scope
    struct UnderWay {
        TurnSlots& slots;
        ~UnderWay() { slots.under_way = -1; }
    };
    /// `r` into its slot, which is free
    Request& put(std::unique_ptr<Request> r) {
        std::unique_ptr<Request>& slot = at_[(size_t) r->slot];
        slot = std::move(r);
        return *slot;
    }
    /// The slot's answer out of it: the slot is free
    std::unique_ptr<Request> take(int slot) { return std::move(at_[(size_t) slot]); }
    /// The answers that decode and are `such`
    template <class Such> int count(Such such) const {
        return (int) std::count_if(at_.begin(), at_.end(), [&](const auto& r) { return r != nullptr && such(*r); });
    }
    int busy() const {
        return count([](const Request&) { return true; });
    }
    /// The answer whose turn it is, the slots one after another, of those that are `ready` (null: none decodes)
    template <class Ready> Request* next(Ready ready) {
        for (size_t k = 1; k <= at_.size(); ++k) {
            const size_t b = (last_ + k) % at_.size();
            if (!at_[b] || !ready(*at_[b])) continue;
            last_ = b;
            return at_[b].get();
        }
        return nullptr;
    }
    Request* next() {
        return next([](const Request&) { return true; });
    }
    /// The answers whose windows run next, of those that are `ready`: the one whose turn it is and those after it,
    /// `answers` at most, as many as a pass's `rows` hold.  propose(answer, most, chain) makes its window: its rows,
    /// `most` at most, the drafter's chain at most `chain` of the drafts - the chains share the rows evenly (a chain's
    /// first drafts are kept the most often), a lookup's drafts, which a text repeats, take what is left.  None: no
    /// slot decodes.
    template <class Propose, class Ready>
    std::vector<Request*> next_pass(int rows, int answers, Propose propose, Ready ready) {
        std::vector<Request*> pass;
        for (int waiting = std::min({count(ready), answers, rows}); waiting > 0 && rows > 0; --waiting) {
            pass.push_back(next(ready));
            rows -= propose(*pass.back(), rows, (rows + waiting - 1) / waiting - 1);
        }
        return pass;
    }
    template <class Propose> std::vector<Request*> next_pass(int rows, int answers, Propose propose) {
        return next_pass(rows, answers, propose, [](const Request&) { return true; });
    }
    /// BSTOP: the slot's answer ends at its next window (kEverySlot: each one's)
    void stop(int slot) {
        for (int b = 0; b < count(); ++b)
            if ((b == slot || slot == kEverySlot) && at_[(size_t) b]) at_[(size_t) b]->stop = true;
    }

private:
    std::vector<std::unique_ptr<Request>> at_;
    size_t last_ = 0;   // the one that decoded last
};

/// LAMINA_SHARED_PASSES=0: the slots in turns alone
inline bool shared_passes_on() {
    const char* v = std::getenv("LAMINA_SHARED_PASSES");
    return v == nullptr || std::atoi(v) != 0;
}

/// Without a conversation cache, the session of engine `e` (lamina/core/sessions.hpp; `seq`: the tokens one holds) a
/// request of `ids` takes: of those no slot decodes in (`busy`), the one whose tokens it goes on from, else the one
/// that holds the fewest; -1: none
template <class Engine> int idle_session(const Engine& e, const std::vector<int32_t>& ids, uint64_t busy) {
    int best = -1;
    const auto rank = [&](int s) {
        const std::vector<int32_t>& held = e.session_of(s).seq;
        return std::pair<size_t, size_t>(held_extends(held, ids), SIZE_MAX - held.size());
    };
    for (int s = 0; s < e.n_sessions(); ++s)
        if ((busy >> s & 1) == 0 && (best < 0 || rank(s) > rank(best))) best = s;
    return best;
}

/// The slots' INFO line, before READY: their number
inline void print_slots(int slots) {
    serve_print("%.*s %s=%d\n", (int) proto::kInfo.size(), proto::kInfo.data(), proto::kInfoSlots, slots);
}
/// READY's words of an engine with slots: the tokens an answer ends with, a turn's first (-1: none)
inline std::string slot_words(const std::vector<int32_t>& ends, int32_t turn) {
    std::string words;
    for (const int32_t id : ends) words += (words.empty() ? " eos=" : ",") + std::to_string(id);
    if (turn >= 0) words += " turn=" + std::to_string(turn);
    return words;
}
/// An answer's token: a slot's (`slot` >= 0) or the control lines'
inline void print_token(int slot, int32_t t) {
    if (slot >= 0) serve_print("BT %d %d\n", slot, t);
    else serve_print("T %d\n", t);
}
/// Whether a BGEN's answer goes on in its slot (false: it ended before)
inline void print_admitted(int slot, bool going) { serve_print("BADM %d %d\n", slot, going ? 1 : 0); }
/// The end of a slot's answer
inline void print_slot_done(int slot, long long produced, const char* finish, double ms, long long kept,
                            long long offered) {
    serve_print("BDONE %d %lld %s %.1f %lld %lld\n", slot, produced, finish, ms, kept, offered);
}
/// The refusal of a request that finds every session decoding
inline void print_sessions_busy() { serve_print("ERR every session is busy (batch slots decoding)\n"); }

}   // namespace lamina::program
