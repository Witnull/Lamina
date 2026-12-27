// tests/core/serve_input_test.cpp - the serve loop's input (program/serve_io.hpp, ServeInput): a STOP read while a
// request's line waits in the queue is that request's at its start; one read before the line, between requests, is
// stale; a line taken out of turn changes neither. The batch slots' lines: a request line's start, BSTOPs out of
// turn, the slots' windows between the lines and after the input's end, a loop without idle steps; the slots' answers
// in turn (program/batch_slots.hpp). A logits row's likeliest tokens (top_logprobs). CPU only.
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/passes.hpp"
#include "lamina/program/serve_io.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using lamina::program::ServeInput;
using lamina::program::ServeIo;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

/// In-process input, a line at a time: feed() returns once the reader asks for the line after it, so the line fed is
/// queued (or taken as a STOP) by then
struct Script {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool ended = false;
    int asked = 0, fed = 0;

    bool read(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        ++asked;
        cv.notify_all();
        cv.wait(lk, [&] { return ended || !lines.empty(); });
        if (lines.empty()) return false;
        l = std::move(lines.front());
        lines.pop_front();
        return true;
    }
    void feed(const std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        lines.push_back(l);
        ++fed;
        cv.notify_all();
        cv.wait(lk, [&] { return asked > fed; });
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        ended = true;
        cv.notify_all();
    }
};

/// The serve loop's input from `s`, which a ServeInput ends as it goes
void read_from(Script& s) {
    ServeIo io;
    io.read_line = [&s](std::string& l) { return s.read(l); };
    io.write = [](std::string_view) {};
    io.in_process = true;
    io.end_input = [&s] { s.end(); };
    lamina::program::set_serve_io(io);
}

void likeliest_tokens() {
    constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> row = {1.0f, 3.0f, kNan, 3.0f, -kInf, 2.0f};
    const double lse = std::log(std::exp(1.0) + 2 * std::exp(3.0) + std::exp(2.0));
    check(std::fabs(lamina::program::log_sum_exp(row.data(), (int64_t) row.size()) - lse) < 1e-6,
          "a row's log-sum-exp over its finite logits");
    const auto top = lamina::program::top_logprobs(row.data(), (int64_t) row.size(), 3);
    check(top.size() == 3 && top[0].first == 1 && top[1].first == 3 && top[2].first == 5 &&
              std::fabs(top[0].second - (3.0 - lse)) < 1e-6,
          "the likeliest tokens, the lower id first of equals");
    const auto all = lamina::program::top_logprobs(row.data(), (int64_t) row.size(), 64);
    check(all.size() == row.size() && all[4].first == 2 && all[4].second == -kInf && all[5].first == 4,
          "no more than the vocabulary, the logits that are not finite last");
}

}   // namespace

int main() {
    likeliest_tokens();
    Script s;
    read_from(s);
    {
        ServeInput in(false);
        std::string l;
        s.feed("GEN 1");
        s.feed("STOP");
        in.next(l);
        in.start_request();
        check(l == "GEN 1" && in.stop.load(), "a STOP read while its request's line waited: the request's");
        s.feed("GEN 2");
        in.next(l);
        in.start_request();
        check(l == "GEN 2" && !in.stop.load(), "the request after it: that STOP is stale");
        s.feed("STOP");
        s.feed("GEN 3");
        in.next(l);
        in.start_request();
        check(l == "GEN 3" && !in.stop.load(), "a STOP between requests: stale");
        s.feed("GEN 4");
        s.feed("BSTOP 0");
        s.feed("STOP");
        in.locked([](auto& q) { q.lines.pop_back(); });   // BSTOP 0, out of turn
        in.next(l);
        in.start_request();
        check(l == "GEN 4" && in.stop.load(), "a line taken out of turn: the STOP after GEN 4 is still its");
        s.feed("GEN 5");
        in.poll(l);
        in.start_request();
        check(l == "GEN 5" && !in.stop.load(), "poll()'s line as next()'s");
        s.feed("BSTOP 1");
        s.feed("GEN 6");
        s.feed("BSTOP 0");
        std::vector<int> stopped;
        in.take_slot_stops([&](int slot) { stopped.push_back(slot); });
        in.next(l);
        check(stopped == std::vector<int>({1, 0}) && l == "GEN 6", "BSTOPs taken past the line between them");
    }
    {
        using lamina::program::gen_head;
        const std::string solo = "GEN 4 1,2", slot = "BGENI 3 5 f 1,2", none = "BGEN x 1";   // (a GenHead reads its
                                                                                             // line)
        const auto gen = gen_head(solo), bgeni = gen_head(slot), bad = gen_head(none);
        check(gen && !gen->batch && !gen->geni && gen->slot == -1 && std::string_view(gen->rest) == "4 1,2",
              "GEN's start");
        check(bgeni && bgeni->batch && bgeni->geni && bgeni->slot == 3 && std::string_view(bgeni->rest) == " 5 f 1,2",
              "BGENI's start: its slot");
        check(bad && bad->batch && bad->slot == -1, "BGEN without a slot's number");
        check(!gen_head("LEND 0 1") && !gen_head("GEN"), "no request line");
    }
    {   // the serve loop with slots: a window before each line and while none comes; the input's end waits for them
        Script script;
        read_from(script);
        ServeInput in(false);
        for (const char* l : {"BGEN 0 3 1", "BGEN 1 9 1", "BSTOP 1"}) script.feed(l);
        script.end();
        std::vector<int> left(2, 0), ran(2, 0);
        lamina::program::ServeLines lines;
        lines.request = [&](const std::string& line, bool) {
            left[(size_t) lamina::program::gen_head(line)->slot] = 5;
        };
        lines.stop = [&](int slot) { left[(size_t) slot] = 0; };
        lines.turn = [&] {
            for (size_t b = 0; b < left.size(); ++b)
                if (left[b] > 0) --left[b], ++ran[b];
            return left[0] + left[1] > 0;
        };
        check(lamina::program::serve_lines(in, lines) == 0 && ran[0] == 5 && ran[1] == 1,
              "slot 0 decodes to its end past the input's, slot 1 until its BSTOP");
    }
    {   // the slots' answers in turn, their sessions, a slot freed and taken again
        struct Answer {
            int slot = 0, session = 0;
            bool stop = false;
        };
        lamina::program::TurnSlots<Answer> slots(3);
        check(slots.on() && !lamina::program::TurnSlots<Answer>(1).on(), "one slot alone takes no BGEN");
        check(!slots.decoding() && slots.next() == nullptr && slots.sessions() == 0, "no answer: no turn");
        const auto put = [&](int slot, int session) {
            return slots.put(std::make_unique<Answer>(Answer{slot, session})).slot;
        };
        put(0, 2);
        put(2, 0);
        check(slots.sessions() == 0b101 && slots.free(1) && !slots.free(0) && !slots.free(3) && !slots.free(-1),
              "the sessions that decode; a slot past the last is not free");
        const int first = slots.next()->slot, second = slots.next()->slot, third = slots.next()->slot;
        check(first == 2 && second == 0 && third == 2, "the turns pass over the empty slot");
        put(1, 1);
        const int fourth = slots.next()->slot, fifth = slots.next()->slot;
        check(fourth == 0 && fifth == 1, "an answer that joins has its turn in the slots' order");
        const auto pass = [&](int rows, int answers, bool all) {
            std::string windows;
            for (const Answer* a : slots.next_pass(
                     rows, answers,
                     [&](Answer& r, int most, int chain) {
                         windows +=
                             std::to_string(r.slot) + ":" + std::to_string(most) + "/" + std::to_string(chain) + " ";
                         return 1 + chain;
                     },
                     [&](const Answer& r) { return all || r.slot != 2; }))
                windows += std::to_string(a->slot);
            return windows;
        };
        check(pass(8, 3, true) == "2:8/2 0:5/2 1:2/1 201", "a pass's rows divide evenly among its answers' chains");
        check(pass(8, 1, true) == "2:8/7 2", "one answer: every row its own");
        check(pass(8, 3, false) == "0:8/3 1:4/3 01", "the answers that wait alone");
        slots.stop(1);
        slots.stop(7);
        const std::unique_ptr<Answer> done = slots.take(1);
        check(done->stop && slots.free(1) && slots.sessions() == 0b101, "a BSTOP reaches its slot; taken, it is free");
    }
    {   // passes under way at once on a layer split
        struct Window {
            std::vector<int32_t> w;
            const std::vector<int32_t>& rows() const { return w; }
        };
        struct Answer {
            int slot = 0, session = 0, left = 0;   // (windows)
            double wants = 1;
            bool stop = false, going = true;
            std::unique_ptr<Window> answer = std::make_unique<Window>();
        };
        using lamina::program::OverlappedPasses;
        using lamina::program::Pass;
        lamina::program::TurnSlots<Answer> slots(4);
        std::string said;
        const auto say = [&](const char* what, const Pass<Answer>& p) {
            said += what;
            for (const Answer* a : p.answers) said += std::to_string(a->slot);
            said += ' ';
        };
        const auto passes = [&](int cards, bool dense = false) {
            OverlappedPasses<Answer>::Steps steps;
            if (dense) steps.wants = [](const Answer& a) { return a.wants; };
            steps.propose = [](Answer& a, int, int chain) {
                a.answer->w.assign((size_t) std::min(chain, 1 + a.slot) + 1, a.slot);
                return (int) a.answer->w.size();
            };
            steps.pos = [](int session) { return (int64_t) session * 100; };
            steps.begin = [&](const Pass<Answer>& p) { say("+", p); };
            steps.end = [&](const Pass<Answer>& p) { say(">", p); };
            steps.land = [&](const Pass<Answer>& p) {
                say("=", p);
                for (Answer* a : p.answers) a->going = --a->left > 0;
            };
            return OverlappedPasses<Answer>(slots, 8, cards, steps);
        };
        const auto put = [&](int slot, int left) {
            return &slots.put(std::make_unique<Answer>(Answer{slot, slot, left}));
        };
        const auto turns = [&](OverlappedPasses<Answer>& on, int n) {
            said.clear();
            for (int i = 0; i < n; ++i)
                for (const Answer* a : on.turn())
                    if (!a->going) slots.take(a->slot);
            return said;
        };
        const auto down = [&](OverlappedPasses<Answer>& on) {
            said.clear();
            while (on.under_way()) (void) on.wind_down();
            return said;
        };
        put(1, 9);
        put(2, 2);
        OverlappedPasses<Answer> two = passes(2);
        // (+ begun, > at its last card, = landed)
        check(turns(two, 2) == "+1 +2 >1 =1 +1 >2 =2 +2 >1 ",
              "two answers on two cards: a pass each, one behind the other");
        check(turns(two, 3) == "=1 +1 >2 =2 >1 =1 +1 >1 ", "one ends: the other's passes go on alone");
        put(0, 9);
        put(3, 9);
        check(turns(two, 3) == "=1 +30 +1 >30 =30 +30 >1 =1 +1 >30 ",
              "two more join: the answers divide over the passes, the longest window first");
        check(down(two) == "=30 >1 =1 ", "wound down: none begun after those under way");
        for (int slot = 0; slot < 4; ++slot) slots.take(slot);
        Answer* const both[] = {put(1, 9), put(2, 9)};
        OverlappedPasses<Answer> joined = passes(2, true);
        check(turns(joined, 2) == "+21 >21 =21 +21 >21 =21 +21 >21 ", "windows that fit one pass share it");
        for (Answer* a : both) a->wants = 5;
        check(turns(joined, 3) == "=21 +2 +1 >2 =2 +2 >1 =1 +1 >2 ", "longer ones part into a pass a card");
        for (Answer* a : both) a->wants = 2;
        check(turns(joined, 3) == "=2 >1 =1 +21 >21 =21 +21 >21 ", "... and join again: the first waits for the other");
        (void) down(joined);
        const Pass<Answer> one = lamina::program::joined_pass(std::vector<Answer*>{slots.next()},
                                                              [](int session) { return (int64_t) session; });
        check(one.of.size() == 1 && one.of[0].first == 0 && one.of[0].pos == one.answers[0]->session, "a pass of one");
    }
    {   // a loop without idle steps, at an input that ends while it waits
        Script script;
        read_from(script);
        ServeInput in(false);
        std::thread late([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            script.end();
        });
        check(lamina::program::serve_lines(in, {}) == 0, "no idle steps: the loop waits for the input's end");
        late.join();
    }
    std::printf("serve_input_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
