// tests/server/service_slots_test.cpp - the service's requests in the engine's batch slots beside what needs the engine
// alone (Service, src/server/service.cpp and service_run.cpp; a scripted engine and a vocabulary of bytes, CPU only): a
// request that comes while the model unloads waits and has it loaded again; an unload and an image job wait for the
// requests that run, and those that come later wait for them; a wait for the engine ends with its client and its
// deadline; a stopped server stops the requests that begin after it too; the live status is the newest request's.
#include "../core/gguf_fixture.hpp"
#include "check.hpp"
#include "engine_peer.hpp"
#include "service.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;
using namespace peer;
using namespace std::chrono_literals;

namespace {

/// the bytes' tokens and ChatML's two markers
std::unique_ptr<Tokenizer> tokenizer() {
    std::vector<std::string> tokens;
    for (uint32_t b = 0, n = 0; b < 256; ++b) {   // the GPT-2 byte alphabet (tokenizer_test.cpp)
        const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        const uint32_t c = direct ? b : 256 + n++;
        tokens.push_back(c < 0x80 ? std::string(1, (char) c)
                                  : std::string{(char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F))});
    }
    tokens.push_back("<|im_start|>");
    tokens.push_back("<|im_end|>");
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "lamina_service_slots_test.gguf";
    fixture::write(path,
                   {fixture::str("tokenizer.ggml.model", "gpt2"), fixture::str("tokenizer.ggml.pre", "qwen35"),
                    fixture::strs("tokenizer.ggml.tokens", tokens), fixture::strs("tokenizer.ggml.merges", {})},
                   {});
    auto tok = Tokenizer::from_gguf(path.string());
    std::filesystem::remove(path);
    return tok;
}

/// a service over the scripted engine of `slots` batch slots
struct Served {
    std::shared_ptr<LaminaEngine> engine;
    Service svc;
    Served(const Tokenizer& tok, int slots, std::chrono::milliseconds free_s = {})
        : engine((
              setup(slots, nullptr, free_s),
              std::make_shared<LaminaEngine>(std::vector<std::string>{"--max-context", "4096"}, "", false, peer::run))),
          svc(engine, tok, nullptr, "m") {}
};

/// a request's generation on a thread of its own
struct Gen {
    Cancel cancel;
    std::thread th;
    std::atomic<bool> done{false};
    std::string error;    ///< its exception's type and words
    std::string finish;   ///< its answer's end
    std::string text;
    void start(Service& svc, size_t prompt) {
        th = std::thread([this, &svc, prompt] {
            Prepared p;
            p.ids.assign(prompt, 'a');
            p.thinking = false;
            p.max_new = 8;
            try {
                svc.run(p, nullptr, json::object(), cancel, std::nullopt,
                        [&](SinkKind kind, const json& value, const Event* ev) {
                            if (kind == SinkKind::kDone) finish = value["finish"].get<std::string>();
                            if (kind == SinkKind::kEvent) text += ev->text;
                            return true;
                        });
            } catch (const std::exception& e) {
                error = std::string(typeid(e).name()) + ": " + e.what();
            }
            done = true;
        });
    }
    /// its end, waited for; one that never comes fails the test at once
    void ends(int line) {
        if (wait_for([&] { return done.load(); })) return th.join();
        std::fprintf(stderr, "FAIL %s:%d: the request never ends\n", __FILE__, line);
        std::_Exit(1);
    }
    bool failed(const char* name) const { return error.find(name) != std::string::npos; }
};

/// a request's admission into slot `b`, its answer's first letter
void admit(int b, char letter) {
    const std::string slot = std::to_string(b);
    CHECK(!wait_heard("BGEN " + slot + " ").empty());
    say("T " + std::to_string((int) letter) + "\nDONE 1 3 1.0 0.25 length 0 0 0 0 0\nBADM " + slot + " 1\n");
}
/// its last one
void finish(int b, char letter) {
    const std::string slot = std::to_string(b);
    say("BT " + slot + " " + std::to_string((int) letter) + "\nBDONE " + slot + " 2 length 1.0\n");
}

/// a request that comes while the model unloads
void during_unload(const Tokenizer& tok) {
    Served s(tok, 2, 500ms);
    std::thread unloader([&] { CHECK(s.svc.unload() == UnloadResult::kUnloaded); });
    CHECK(!wait_heard("QUIT").empty());
    Gen r;
    r.start(s.svc, 3);
    unloader.join();
    admit(0, 'x');
    finish(0, 'y');
    r.ends(__LINE__);
    CHECK(r.error.empty() && r.text == "xy" && r.finish == "length");
}

/// what needs the engine alone (`job`: an image job, else an unload that waits) beside a request that runs and one that
/// comes later
void alone(const Tokenizer& tok, bool job) {
    Served s(tok, 2);
    Gen running, later;
    running.start(s.svc, 3);
    admit(0, 'x');
    CHECK(wait_for([&] { return s.svc.slots_busy(); }));
    std::atomic<bool> working{false}, work_done{false};
    std::thread other([&] {
        if (!job) {
            CHECK(s.svc.unload_waiting(30) == UnloadResult::kUnloaded);
            return;
        }
        s.svc.exclusive_job(nullptr, "generating an image", [&] {
            CHECK(!s.svc.slots_busy());
            CHECK(s.svc.live_view().cur.busy && s.svc.live_view().cur.req->phase == "generating an image");
            working = true;
            std::this_thread::sleep_for(300ms);
            work_done = true;
            CHECK(s.svc.live_view().cur.busy);
        });
    });
    std::this_thread::sleep_for(300ms);   // (it holds the turn and waits for the slots)
    CHECK(!s.svc.try_turn());
    later.start(s.svc, 4);
    std::this_thread::sleep_for(300ms);
    CHECK(heard("BGEN 1").empty() && !working);
    finish(0, 'y');
    running.ends(__LINE__);
    CHECK(running.error.empty() && running.text == "xy");
    CHECK(wait_for([&] {
        const std::lock_guard<std::mutex> g(state().mu);
        return std::count_if(state().heard.begin(), state().heard.end(),
                             [](const std::string& l) { return l.rfind("BGEN ", 0) == 0; }) == 2;
    }));
    CHECK(job ? work_done.load() : !heard("QUIT").empty());
    const int slot = heard("BGEN 1").empty() ? 0 : 1;
    say("T 122\nDONE 1 4 1.0 0.25 length 0 0 0 0 0\nBADM " + std::to_string(slot) + " 0\n");
    later.ends(__LINE__);
    CHECK(later.error.empty() && later.text == "z");
    other.join();
}

/// a request that has to load the engine waits for its turn: until its client leaves, or its deadline passes
void waits_end(const Tokenizer& tok) {
    Served s(tok, 2);
    CHECK(s.svc.unload() == UnloadResult::kUnloaded);
    const int starts = state().starts;
    const Hold held = s.svc.turn();   // (an image job's)
    Gen left;
    left.start(s.svc, 3);
    std::this_thread::sleep_for(300ms);
    left.cancel.set();
    s.svc.opt.queue_timeout_s = 0.3;
    Gen late;
    late.start(s.svc, 3);
    late.ends(__LINE__);
    CHECK(late.failed("QueueWaitExpired"));
    left.ends(__LINE__);
    CHECK(left.error.empty() && left.finish == "cancel");
    CHECK(state().starts == starts);
    CHECK(s.svc.live_view().queued == 0 && !s.svc.live_view().cur.busy);
}

/// the server's stop: the requests there are, and one that comes to the engine after it
void stopped(const Tokenizer& tok) {
    Served s(tok, 2);
    Cancel before, after;
    s.svc.own_cancel(before);
    CHECK(s.svc.cancel_owned_requests() == 1 && before.stopped());
    s.svc.disown_cancel(before);
    s.svc.own_cancel(after);
    CHECK(after.stopped() && s.svc.cancel_owned_requests() == 1);
    s.svc.disown_cancel(after);
    CHECK(s.svc.cancel_owned_requests() == 0);
}

/// the newest request's status, whichever order the requests' records lie in, and the reading speed while one reads
void newest(const Tokenizer& tok) {
    for (const bool swapped : {false, true}) {
        Served s(tok, 2);
        Gen a, b;
        Gen &first = swapped ? b : a, &second = swapped ? a : b;
        first.start(s.svc, 3);
        CHECK(!wait_heard("BGEN 0 ").empty());
        say("PP 1 2 1.0 1000\n");
        CHECK(wait_for([&] { return s.svc.prefill_tok_s_mean() == 1000.0; }));
        admit(0, 'x');
        CHECK(wait_for([&] { return s.svc.prefill_tok_s_mean() == 0.0; }));
        second.start(s.svc, 5);
        admit(1, 'x');
        CHECK(wait_for([&] {
            const LiveStatus v = s.svc.live_view();
            return v.cur.busy && v.cur.req->prompt_tokens == 5;
        }));
        finish(1, 'y');
        second.ends(__LINE__);
        CHECK(s.svc.live_view().cur.busy && s.svc.live_view().cur.req->prompt_tokens == 3);
        finish(0, 'y');
        first.ends(__LINE__);
        CHECK(!s.svc.live_view().cur.busy && s.svc.live_view().cur.req->prompt_tokens == 3);
        CHECK(s.svc.totals.requests == 2);
    }
}

}   // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<Tokenizer> tok = tokenizer();
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"during_unload", [&] { during_unload(*tok); }},
        {"unload_waits", [&] { alone(*tok, false); }},
        {"image_job", [&] { alone(*tok, true); }},
        {"waits_end", [&] { waits_end(*tok); }},
        {"stopped", [&] { stopped(*tok); }},
        {"newest", [&] { newest(*tok); }},
    };
    for (const auto& [name, test] : tests)
        if (argc < 2 || name == argv[1]) test();
    if (fails) return 1;
    std::printf("service_slots_test: ok\n");
    return 0;
}
