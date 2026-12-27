// tests/core/answer_test.cpp - an answer's windows (Answer and window_drafts, program/answer.hpp) over an engine
// stand-in whose next token is a function of the last one: drafted text is the plain steps' text whatever the drafts,
// a window never passes the answer's end, a run of forced ids feeds them, several answers' windows share a forward, the
// prompt lookup drafts where it has more than the drafter's chain, and a non-finite row ends the answer.  CPU only.
#include "lamina/program/answer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using lamina::program::Answer;
using lamina::program::Lookup;
using Tokens = std::vector<int32_t>;

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int32_t kCycle = 40;   // the text repeats after so many tokens
int32_t next(int32_t t) { return t % kCycle + 1; }

/// HeadSampler's calls: a row's pick is next() of the token it holds, -1 for `broken`
struct Sampler {
    int32_t broken = 0;
    Tokens picks = Tokens(64);
    int64_t last_at = 0, last_tail = 0;
    void queue(const lamina::kernels::SamplerParams&, const float*, int rows, int, int64_t at, const int32_t*,
               int64_t n_tail, const int32_t* win, cudaStream_t, int first) {
        for (int t = 0; t < rows; ++t) picks[(size_t) (first + t)] = win[t] == broken ? -1 : next(win[t]);
        last_at = at;
        last_tail = n_tail;
    }
    void take(int rows, int32_t* out, cudaStream_t) const { std::copy_n(picks.begin(), rows, out); }
};

struct Engine {
    static constexpr int kWindow = 8;
    static constexpr bool kDrafts = true;
    struct {
        struct {
            int64_t n_vocab = 1;
        } g;
    } model, *m = &model;
    std::vector<float> rows = std::vector<float>(64);
    float* logits = rows.data();
    cudaStream_t st = nullptr;
    Sampler sampler;
    Tokens seq;
    int64_t pos = 0;
    int wrong_from = kWindow;   // a chain's drafts are wrong from this one on
    int most_rows = 0, seeded = 0;
    Tokens stepped;

    explicit Engine(const Tokens& prompt) : seq(prompt), pos((int64_t) prompt.size()) {}
    void window(const Tokens& w) { most_rows = std::max(most_rows, (int) w.size()); }
    void keep_rows(const Tokens& w, int n, int) {
        seq.insert(seq.end(), w.begin(), w.begin() + n);
        pos += n;
    }
    Tokens draft(int32_t x, int n) {
        if (n == 0) ++seeded;   // (the row alone, for the next chain)
        Tokens d;
        for (int i = 0; i < n; ++i) d.push_back(x = i < wrong_from ? next(x) : 0);
        return d;
    }
    void step(int32_t t) {
        stepped.push_back(t);
        seq.push_back(t);
        ++pos;
    }
};

/// `n` tokens of the text after t
Tokens text_after(int32_t t, int n) {
    Tokens out;
    for (int i = 0; i < n; ++i) out.push_back(t = next(t));
    return out;
}

/// An answer of up to `n` tokens after the engine's prompt
struct Run {
    Tokens out, rows;   // its tokens and the logits rows they were emitted with
    lamina::program::Answered tally;
};
Run run(Engine& e, int n, int drafts, Lookup* lookup = nullptr, const Tokens& forced = {}) {
    Run r;
    const auto emit = [&](int32_t t, int row) {
        r.out.push_back(t);
        r.rows.push_back(row);
        return (int) r.out.size() < n;
    };
    const auto pick = [&](const Tokens& hist) {
        return hist.back() == e.sampler.broken ? -1 : next(forced.empty() ? hist.back() : e.seq.back());
    };
    Answer<Engine> a(e, n, drafts, lookup, {}, e.seq, forced);
    for (bool going = a.start(next(e.seq.back()), emit); going;) going = a.turn(emit, pick);
    r.tally = a.tally();
    return r;
}

void drafts() {
    std::printf("an answer's windows\n");
    const Tokens prompt{3, 4, 5};
    const Tokens want = text_after(5, 30);
    Engine plain(prompt);
    check(run(plain, 30, 0).out == want && plain.pos == 3 + 29 && plain.seq.back() == want[28],
          "steps of a token: the last one is emitted, not processed");
    bool same = true, within = true;
    for (int wrong = 0; wrong <= 7; ++wrong)
        for (int n = 1; n <= 30; ++n) {
            Engine e(prompt);
            e.wrong_from = wrong;
            const Run r = run(e, n, 7);
            same = same && r.out == Tokens(want.begin(), want.begin() + n);
            within = within && e.pos <= 3 + n && (int64_t) e.seq.size() == e.pos;
        }
    check(same, "drafts, right or wrong from any of them on: the same text at any length");
    check(within, "no window passes the answer's end");
    Engine e(prompt);
    e.wrong_from = 2;
    const Run r = run(e, 10, 7);
    check(r.tally.windows == 3 && r.tally.kept == 6 && r.tally.offered == 7 + 6 + 3,
          "each window keeps its two right drafts and the token after them");
    check(r.rows == Tokens({0, 0, 1, 2, 0, 1, 2, 0, 1, 2}), "a token comes with its logits' row");
    check(e.sampler.last_at == e.pos - 3 + 1, "the picks are drawn at the positions their tokens take");
}

void forced_ids() {
    std::printf("forced ids\n");
    Engine e({3, 4, 5});
    const Tokens forced{11, 21, 31};
    const Run r = run(e, 4, 0, nullptr, forced);
    check(e.stepped == forced, "go through the model in the answer's place");
    check(r.out == Tokens({6, 12, 22, 32}), "each pick is the one after the forced token");
}

void lookups() {
    std::printf("the prompt lookup's drafts\n");
    const Tokens prompt = text_after(1, 100);
    const Tokens want = text_after(prompt.back(), 40);
    Engine e(prompt);
    Lookup lookup(16, 4096);
    const Run r = run(e, 40, 3, lookup.used());
    check(r.out == want, "the same text");
    check(r.tally.looked == r.tally.windows && e.most_rows == Engine::kWindow && e.seeded == r.tally.looked,
          "whole windows of it, the drafter reading the row alone");
    Engine other({3, 4, 5});
    Lookup none(16, 4096);
    check(run(other, 10, 3, none.used()).tally.looked == 0, "text that never occurred before: the drafter's");
    check(Lookup(0, 4096).used() == nullptr, "off: none");
}

void shared() {
    std::printf("answers whose windows share a forward\n");
    Engine a({3, 4, 5}), b({20, 21});
    a.wrong_from = 1;
    Tokens out_a, out_b, rows_b;
    const auto to_a = [&](int32_t t, int) { return out_a.push_back(t), true; };
    const auto to_b = [&](int32_t t, int row) { return out_b.push_back(t), rows_b.push_back(row), true; };
    Answer<Engine> x(a, 100, 7, nullptr, {}, a.seq), y(b, 100, 7, nullptr, {}, b.seq);
    x.start(6, to_a);
    y.start(22, to_b);
    const int first = (int) x.propose(5).size();
    y.propose(3, 2);
    check(first == 5 && y.rows() == Tokens({22, 23, 24}), "each has its share of the rows, its chain at most");
    x.queue(0);
    y.queue(first);
    b.sampler.picks[4] = 0;   // (y's picks begin at its first row)
    check(x.settle(a.sampler.picks.data(), 0, to_a) && y.settle(b.sampler.picks.data() + first, first, to_b),
          "both go on");
    check(out_a == Tokens({6, 7, 8}) && out_b == Tokens({22, 23, 24, 25}), "each keeps its right drafts");
    check(rows_b == Tokens({0, 5, 6, 7}), "with their rows in the forward");
    check(x.wants() == 2 && y.wants() == 3, "an answer wants the rows its windows kept");
}

void broken() {
    std::printf("a non-finite row\n");
    for (const int n_drafts : {0, 7}) {
        Engine e({3, 4, 5});
        e.sampler.broken = 9;
        const Run r = run(e, 30, n_drafts);
        check(r.out == Tokens({6, 7, 8, 9}) && r.tally.nonfinite,
              n_drafts == 0 ? "ends the answer after a step" : "ends it inside a window, the tokens before it kept");
    }
}

}   // namespace

int main() {
    drafts();
    forced_ids();
    lookups();
    shared();
    broken();
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
