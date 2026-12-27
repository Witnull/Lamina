// tests/server/engine_peer.hpp - a scripted engine for the server's tests (LaminaEngine's runner, on its thread; CPU
// only): it says it is ready, notes every line it reads and hands it to the test's script; the test may write its
// lines itself, each once the step it answers has come. At its end it ends its input, as the serve loop does, then
// takes the time asked for to free its memory.
#pragma once

#include "engine.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/serve_io.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace peer {

using lamina::json;
namespace P = lamina::program;

/// what a line has the engine do; a number: it ends with that code
using Script = std::function<std::optional<int>(const std::string& line)>;

struct State {
    std::mutex mu;
    std::vector<std::string> heard;   ///< every line the engine read
    Script script;
    int slots = 2;                         ///< its batch slots (0: one request at a time)
    std::chrono::milliseconds free_s{0};   ///< how long it frees its memory
    std::atomic<int> starts{0};            ///< the engine's starts
    std::atomic<int> ended{0};             ///< those whose input has ended
};
inline State& state() {
    static State s;
    return s;
}

/// the next engine's setup; nothing heard yet
inline void setup(int slots, Script script = nullptr, std::chrono::milliseconds free_s = {}) {
    State& s = state();
    const std::lock_guard<std::mutex> g(s.mu);
    s.heard.clear();
    s.script = std::move(script);
    s.slots = slots;
    s.free_s = free_s;
}

inline int run(int, char**) {
    State& s = state();
    ++s.starts;
    P::serve_print("INFO engine=peer\n");
    if (s.slots > 0) P::print_slots(s.slots);
    P::serve_print("CACHE live=0 cells=0\nREADY 32768 stop eos=99 turn=98\n");
    int code = 0;
    for (std::string line; P::serve_io().read_line(line);) {
        Script script;
        {
            const std::lock_guard<std::mutex> g(s.mu);
            s.heard.push_back(line);
            script = s.script;
        }
        if (line == "QUIT") break;
        if (const std::optional<int> end = script ? script(line) : std::nullopt) {
            code = *end;
            break;
        }
    }
    P::serve_io().end_input();
    ++s.ended;
    std::this_thread::sleep_for(s.free_s);
    return code;
}

/// polls `done` for up to ten seconds (by the clock: a short sleep lasts a timer tick on Windows, ~15 ms)
inline bool wait_for(const std::function<bool()>& done) {
    for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
         std::chrono::steady_clock::now() < end;) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done();
}

/// the first line heard so far that starts with `head` ("": none)
inline std::string heard(const std::string& head) {
    State& s = state();
    const std::lock_guard<std::mutex> g(s.mu);
    for (const std::string& l : s.heard)
        if (l.rfind(head, 0) == 0) return l;
    return "";
}
/// the same, waited for
inline std::string wait_heard(const std::string& head) {
    wait_for([&] { return !heard(head).empty(); });
    return heard(head);
}
inline void forget() {
    State& s = state();
    const std::lock_guard<std::mutex> g(s.mu);
    s.heard.clear();
}

/// lines of the engine's, written by the test
inline void say(const std::string& lines) { P::serve_io().write(lines); }

/// a request on a thread of its own: its tokens, its figures (the thread's), its error
struct Run {
    std::vector<int32_t> tokens;
    lamina::DoneFigures fig;
    std::string error;   ///< its exception's type and words
    std::thread th;
    int leave_at = -1;                ///< the consumer stops after this many tokens (-1: never)
    std::atomic<int> read_to{1000};   ///< the client reads this many tokens, then holds the stream up
    std::atomic<bool> gone{false};    ///< the client is found gone at the next beat
    std::atomic<bool> done{false};
    lamina::Cancel cancel;
    std::mutex mu;

    void start(lamina::LaminaEngine& eng, std::vector<int32_t> ids, int64_t max_new) {
        th = std::thread([this, &eng, ids, max_new] {
            try {
                eng.generate(
                    ids, max_new, json::object(), cancel, "", [this](int32_t t) { return take(t); },
                    [this] { return !gone; });
                fig = eng.last_figures();
            } catch (const std::exception& e) {
                error = std::string(typeid(e).name()) + ": " + e.what();
            }
            done = true;
        });
    }
    bool take(int32_t t) {
        size_t n;
        {
            const std::lock_guard<std::mutex> g(mu);
            tokens.push_back(t);
            n = tokens.size();
        }
        while ((int) n > read_to) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        return leave_at < 0 || (int) n < leave_at;
    }
    size_t got() {
        const std::lock_guard<std::mutex> g(mu);
        return tokens.size();
    }
    /// it ended with an error of the type `name`
    bool failed(const char* name) const { return error.find(name) != std::string::npos; }
};

/// a slot's state as GET /slots shows it, and what it holds
inline std::pair<std::string, int64_t> slot_of(lamina::LaminaEngine& eng, int b) {
    const json v = eng.slots_view();
    return {v[(size_t) b]["state"].get<std::string>(), v[(size_t) b].value("held_tokens", (int64_t) -1)};
}

}   // namespace peer
