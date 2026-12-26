// include/lamina/program/passes.hpp - several answers' windows as one pass, and on a layer split several such passes
// under way at once, each on the card behind the one before it.  CPU only.
#pragma once

#include "lamina/core/session_rows.hpp"
#include "lamina/program/batch_slots.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace lamina::program {

/// A pass: its answers and each one's rows in it
template <class Request> struct Pass {
    std::vector<Request*> answers;
    std::vector<lamina::core::SessionRows> of;
    std::vector<int32_t> rows;
};
/// The proposed windows (Request::answer->rows()) of `answers` as one pass, pos_of(session) where each one's begins
template <class Request, class PosOf> Pass<Request> joined_pass(std::vector<Request*> answers, PosOf pos_of) {
    // (the longest first: fewer shapes to capture)
    std::stable_sort(answers.begin(), answers.end(), [](const Request* a, const Request* b) {
        return a->answer->rows().size() > b->answer->rows().size();
    });
    Pass<Request> p;
    for (const Request* r : answers) {
        const std::vector<int32_t>& w = r->answer->rows();
        p.of.push_back({r->session, (int) p.rows.size(), (int) w.size(), pos_of(r->session)});
        p.rows.insert(p.rows.end(), w.begin(), w.end());
    }
    p.answers = std::move(answers);
    return p;
}

/// LAMINA_OVERLAPPED_PASSES=0: one pass at a time on a layer split
inline bool overlapped_passes_on() {
    const char* v = std::getenv("LAMINA_OVERLAPPED_PASSES");
    return v == nullptr || std::atoi(v) != 0;
}

/// The answers in `slots` in as many passes as the split has cards.  An answer's next window needs its last one's
/// picks, so each is in one pass at a time.
template <class Request> class OverlappedPasses {
public:
    /// What the serve loop does with a pass.  The card that ends the passes makes the drafts too: a turn has the first
    /// pass's picks, its answers' next windows proposed, those begun, then the pass behind it ended.
    struct Steps {
        std::function<int(Request&, int most, int chain)> propose;   // TurnSlots::next_pass's
        std::function<void(const std::vector<Request*>&)> draft;     // the drafts of a pass's answers, whose rows
                                                                     // propose kept (none: it made them)
        // the rows an answer's windows have use for (Answer::wants).  Where one pass holds every answer's, the answers
        // wait for it and share it: more rows cost a dense model little beside the weights every pass reads (none:
        // they never wait)
        std::function<double(const Request&)> wants;
        std::function<int64_t(int session)> pos;
        std::function<void(const Pass<Request>&)> begin;   // queued up to its last card, behind the passes before it
        std::function<void(const Pass<Request>&)> end;     // its last card's part and its picks queued
        std::function<void(const Pass<Request>&)> land;    // its picks waited for, its answers settled (Request::going)
    };
    /// Passes of `rows` rows on `cards` cards
    OverlappedPasses(TurnSlots<Request>& slots, int rows, int cards, Steps steps)
        : slots_(slots), rows_(rows), cards_(cards), steps_(std::move(steps)) {}

    bool under_way() const { return !passes_.empty(); }
    /// The next pass landed, its answers' next windows begun: its answers (some may be over).  An answer decodes.
    std::vector<Request*> turn() {
        if (passes_.empty()) {
            begin(proposed());
            steps_.end(passes_.front());
        }
        std::vector<Request*> landed = land();
        begin(proposed());
        if (!passes_.empty()) steps_.end(passes_.front());
        return landed;
    }
    /// ... none begun after it: for whoever needs the cards or the sessions at rest
    std::vector<Request*> wind_down() {
        std::vector<Request*> landed = land();
        if (!passes_.empty()) steps_.end(passes_.front());
        return landed;
    }

private:
    using Passes = std::vector<Pass<Request>>;
    bool in_pass(const Request* r) const {
        return std::any_of(passes_.begin(), passes_.end(), [&](const Pass<Request>& p) {
            return std::find(p.answers.begin(), p.answers.end(), r) != p.answers.end();
        });
    }
    /// The most passes under way for now
    int most() const {
        double rows = 0;
        const int live = slots_.count([&](const Request& r) {
            if (r.going && steps_.wants) rows += steps_.wants(r);
            return r.going;
        });
        return std::min(live, steps_.wants && rows <= rows_ ? 1 : cards_);
    }
    /// The windows of the answers in no pass, divided over the passes that are missing
    Passes proposed() {
        std::vector<const Request*> taken;
        const auto waits = [&](const Request& r) {
            return r.going && !in_pass(&r) && std::find(taken.begin(), taken.end(), &r) == taken.end();
        };
        Passes made;
        for (int missing = most() - (int) passes_.size(); missing > 0; --missing) {
            const int share = (slots_.count(waits) + missing - 1) / missing;
            std::vector<Request*> next = slots_.next_pass(rows_, share, steps_.propose, waits);
            if (next.empty()) break;
            taken.insert(taken.end(), next.begin(), next.end());
            if (steps_.draft) steps_.draft(next);
            made.push_back(joined_pass(std::move(next), steps_.pos));
        }
        return made;
    }
    void begin(Passes made) {
        for (Pass<Request>& p : made) {
            steps_.begin(p);
            passes_.push_back(std::move(p));
        }
    }
    std::vector<Request*> land() {
        const Pass<Request> p = std::move(passes_.front());
        passes_.pop_front();
        steps_.land(p);
        return p.answers;
    }

    TurnSlots<Request>& slots_;
    int rows_, cards_;
    Steps steps_;
    std::deque<Pass<Request>> passes_;   // the first at its last card, the others on their way there
};

}   // namespace lamina::program
