// tests/server/engine_end_test.cpp - the server's engine adapter where the engine ends, hangs or starts again under its
// requests (LaminaEngine, src/server/engine.cpp and engine_batch.cpp; a scripted engine, CPU only): an engine that ends
// after an error takes no further request while it frees its memory; a CUDA fault and a lost verifier are the engine's
// end, not the request's fault; an engine that says nothing for too long is given up, one that waits for a loan is
// not; a request that outlives its engine run reads nothing of the next one's; what a start and an unload leave behind.
#include "check.hpp"
#include "engine_peer.hpp"
#include "lamina/core/cuda_fault.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;
using namespace peer;
using namespace std::chrono_literals;

namespace {

/// `r`'s end, waited for; one that never comes fails the test at once: nothing after it could run
void ends(Run& r, int line) {
    if (wait_for([&] { return r.done.load(); })) {
        r.th.join();
        return;
    }
    std::fprintf(stderr, "FAIL %s:%d: the request never ends\n", __FILE__, line);
    std::_Exit(1);
}
#define ENDS(r) ends(r, __LINE__)

/// a request's admission into slot `b` with its first token
void admit(int b, int token) {
    const std::string slot = std::to_string(b);
    CHECK(!wait_heard("BGEN " + slot + " ").empty());
    say("T " + std::to_string(token) + "\n");
    P::print_done({1, 3, 1.0, 0.25, "length", 0, 0, 0, 0, 0, 3});
    say("BADM " + slot + " 1\n");
}

/// an error that ends the engine: the next request starts it again, though the first still frees its memory
void fatal_error() {
    bool first = true;
    setup(
        0,
        [&](const std::string& line) -> std::optional<int> {
            if (line.rfind("GEN ", 0) != 0) return std::nullopt;
            if (first) {
                first = false;
                P::serve_print("ERR the weights could not be read\n");
                return 1;
            }
            say("T 5\nDONE 1 1 1.0 1.0 length 0 0 0 0 0\n");
            return std::nullopt;
        },
        700ms);
    const int ended = state().ended;
    LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
    Run r1, r2;
    r1.start(eng, {1}, 1);
    ENDS(r1);
    CHECK(r1.failed("EngineError"));
    CHECK(wait_for([&] { return state().ended > ended; }));
    CHECK(!eng.alive());
    eng.load();
    r2.start(eng, {1}, 1);
    ENDS(r2);
    CHECK(r2.error.empty() && r2.tokens == std::vector<int32_t>{5});
    eng.close();
}

/// lines that end the engine while a prompt is read into its slot
void lost_engine() {
    for (const auto& [lines, error] :
         {std::pair<std::string, const char*>{"FAULT out of memory\nERR a kernel failed\n", "EngineGivenUp"},
          {std::string("ERR ") + core::kVerifyTimedOut + "3\n", "EngineDied"}}) {
        setup(2);
        LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
        Run beside, r;
        beside.start(eng, {1, 2, 3}, 8);   // one in a slot ends with it
        admit(0, 12);
        CHECK(wait_for([&] { return beside.got() == 1; }));
        r.start(eng, {4, 5}, 8);
        CHECK(!wait_heard("BGEN 1 ").empty());
        say(lines);
        ENDS(r);
        CHECK(r.failed(error));
        ENDS(beside);
        CHECK(beside.failed("EngineDied"));
        CHECK(!eng.alive());
        eng.close();
    }
}

/// an engine that hangs is given up (engine_silence_s), in a prompt's read and in a slot; its other requests' lines,
/// and a loan it waits for, are no silence
void silent_engine() {
    constexpr double kSilence = 0.4;
    {
        setup(2);
        LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
        eng.silence_s = kSilence;
        Run r;
        r.start(eng, {1, 2, 3}, 8);
        ENDS(r);
        CHECK(r.failed("EngineSilent") && !eng.alive());
        // it ends after all: the next start is a new engine, whose end has its own words
        eng.load();
        CHECK(eng.alive());
        P::serve_io().end_input();
        CHECK(wait_for([&] { return !eng.alive(); }));
        CHECK(eng.death_note().find("said nothing") == std::string::npos);
        eng.close();
    }
    {
        setup(2);
        LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
        eng.silence_s = kSilence;
        Run r1, r2;
        r1.start(eng, {1, 2, 3}, 8);
        admit(0, 12);
        CHECK(wait_for([&] { return r1.got() == 1; }));
        r2.start(eng, {4, 5}, 100);
        admit(1, 20);
        for (int k = 0; k < 10; ++k) {   // slot 1's tokens alone
            std::this_thread::sleep_for(100ms);
            say("BT 1 21\n");
        }
        CHECK(!r1.done && !r2.done);
        ENDS(r1);
        ENDS(r2);
        CHECK(r1.failed("EngineSilent") || r2.failed("EngineSilent"));
        CHECK(r1.failed("Engine") && r2.failed("Engine") && !eng.alive());
        eng.close();
    }
    {
        setup(2);
        LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
        eng.silence_s = kSilence;
        void* at = nullptr;
        std::thread encoder([&] {
            std::string why;
            at = eng.lend(0, 100, why);
        });
        CHECK(wait_heard("LEND ") == "LEND 0 100");
        say("LENT 4096 100 1 1\n");
        encoder.join();
        CHECK(at != nullptr);
        Run r;
        r.start(eng, {1, 2, 3}, 8);
        CHECK(!wait_heard("BGEN 0 ").empty());
        std::this_thread::sleep_for(1s);
        CHECK(!r.done);
        std::thread back([&] { eng.unlend(); });
        CHECK(!wait_heard("UNLEND").empty());
        say("UNLENT\n");
        back.join();
        admit(0, 12);
        say("BDONE 0 1 stop 1.0\n");
        ENDS(r);
        CHECK(r.error.empty() && r.tokens == std::vector<int32_t>{12});
        eng.close();
    }
}

/// requests whose clients hold their streams up while the engine dies and starts again: they end with their run, and
/// the next run's request reads its lines alone
void outlived_run(bool in_slot) {
    setup(1);
    LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
    Run old, next;
    old.read_to = in_slot ? 1 : 0;
    old.start(eng, {1, 2, 3}, 8);
    admit(0, 12);
    if (in_slot) say("BT 0 13\n");
    CHECK(wait_for([&] { return old.got() == (in_slot ? 2u : 1u); }));
    P::serve_io().end_input();   // the engine ends
    CHECK(wait_for([&] { return !eng.alive(); }));
    forget();
    eng.load();
    next.start(eng, {4, 5}, 8);
    if (in_slot) {   // (else the control lines are the old request's until it ends)
        admit(0, 20);
        CHECK(wait_for([&] { return next.got() == 1; }));
        CHECK(wait_for([&] { return slot_of(eng, 0).first == kSlotDecoding; }));
    }
    old.read_to = 1000;
    ENDS(old);
    CHECK(old.failed("EngineDied"));
    CHECK(old.tokens == (in_slot ? std::vector<int32_t>{12, 13} : std::vector<int32_t>{12}));
    if (!in_slot) admit(0, 20);
    say("BT 0 21\nBDONE 0 2 stop 3.0\n");
    ENDS(next);
    CHECK(next.error.empty() && next.tokens == (std::vector<int32_t>{20, 21}));
    CHECK(slot_of(eng, 0) == std::make_pair(std::string(kSlotIdle), (int64_t) 3));
    CHECK(eng.alive());
    eng.close();
}

/// a prompt's progress: from token 0, the reused ones in it; a request that arrives leaves it to the one being read
void progress() {
    setup(2);
    LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
    Run r1, r2;
    r1.start(eng, std::vector<int32_t>(110, 1), 8);
    CHECK(!wait_heard("BGEN 0 ").empty());
    say("RESUME 100\nPP 2 9 1.0 2000\n");
    const auto read_102 = [&] {
        const Engine::Progress p = eng.progress();
        return p.reused == 100 && p.read == std::make_pair((int64_t) 102, (int64_t) 109);
    };
    CHECK(wait_for(read_102));
    CHECK(eng.slots_view()[0]["prompt_read"] == 102);
    r2.start(eng, {4, 5}, 8);
    CHECK(wait_for([&] { return eng.admission().first == 1; }));
    CHECK(read_102());
    say("T 12\nDONE 1 110 1.0 0.25 length 0 0 100 0 0\nBADM 0 0\n");
    ENDS(r1);
    CHECK(!wait_heard("BGEN ").empty());
    admit(eng.slots_view()[0]["state"] == kSlotReading ? 0 : 1, 20);
    say("BDONE 0 1 stop 1.0\nBDONE 1 1 stop 1.0\n");
    ENDS(r2);
    CHECK(r1.error.empty() && r2.error.empty());
    eng.close();
}

/// an engine that cannot take its loan back ends: the loan is over, and the next run's lines are its own
void failed_unlend() {
    setup(2, [](const std::string& line) -> std::optional<int> {
        if (line.rfind("LEND ", 0) == 0) say("LENT 4096 100 1 1\n");
        if (line != "UNLEND") return std::nullopt;
        say("ERR refilling a lent slot failed\n");
        return 1;
    });
    LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
    std::string why;
    CHECK(eng.lend(0, 100, why) != nullptr);
    eng.unlend();
    CHECK(!eng.alive());
    eng.load();
    Run r;
    r.start(eng, {1, 2, 3}, 8);
    admit(0, 12);
    say("BDONE 0 1 stop 1.0\n");
    ENDS(r);
    CHECK(r.error.empty() && r.tokens == std::vector<int32_t>{12});
    CHECK(eng.lend(0, 100, why) != nullptr);
    eng.close();
}

/// an unloaded engine's slots hold nothing, and one that starts again nothing of the run before
void unloaded() {
    setup(2);
    LaminaEngine eng({"--max-context", "4096"}, "", false, peer::run);
    Run r;
    r.start(eng, {1, 2, 3}, 8);
    admit(0, 12);
    say("BT 0 13\nBDONE 0 2 stop 1.0\n");
    ENDS(r);
    CHECK(slot_of(eng, 0).second == 4);
    eng.unload();
    CHECK(eng.unloaded() && !eng.alive());
    CHECK(slot_of(eng, 0) == std::make_pair(std::string(kSlotIdle), (int64_t) 0));

    setup(0, [](const std::string& line) -> std::optional<int> {
        if (line.rfind("GEN ", 0) == 0) say("T 5\nDONE 1 1 1.0 1.0 length 0 0 0 0 0\n");
        return std::nullopt;
    });
    LaminaEngine one({"--max-context", "4096"}, "", false, peer::run);
    Run r1;
    r1.start(one, {1}, 1);
    ENDS(r1);
    CHECK(one.held && one.held->ids == (std::vector<int32_t>{1, 5}));
    one.unload();
    one.load();
    CHECK(!one.held && one.alive() && !one.unloaded());
    one.close();
    eng.close();
}

}   // namespace

int main(int argc, char** argv) {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"fatal_error", fatal_error},
        {"lost_engine", lost_engine},
        {"silent_engine", silent_engine},
        {"outlived_slot", [] { outlived_run(true); }},
        {"outlived_admission", [] { outlived_run(false); }},
        {"progress", progress},
        {"failed_unlend", failed_unlend},
        {"unloaded", unloaded},
    };
    for (const auto& [name, test] : tests)
        if (argc < 2 || name == argv[1]) test();
    if (fails) return 1;
    std::printf("engine_end_test: ok\n");
    return 0;
}
