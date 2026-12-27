// The HTTP routes' answers where a request fails or is stopped, over a server of the test's own with a scripted engine
// (CPU only, no model): a stream that fails after its response started ends with its API's error event, a request the
// server stops is told so, never answered as a finished one, and which errors carry which code; who may post without an
// API key.
#include "../core/gguf_fixture.hpp"
#include "check.hpp"
#include "engine.hpp"
#include "frontend.hpp"
#include "http_client.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "prometheus.hpp"
#include "service.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace lamina;

namespace {

/// the bytes, ChatML's two markers and a template that refuses a message "refuse"
std::unique_ptr<Tokenizer> tokenizer() {
    std::vector<std::string> tokens;
    for (uint32_t b = 0, n = 0; b < 256; ++b) {   // the GPT-2 byte alphabet (tokenizer_test.cpp)
        const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        const uint32_t c = direct ? b : 256 + n++;
        tokens.push_back(c < 0x80 ? std::string(1, (char) c)
                                  : std::string{(char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F))});
    }
    std::vector<uint8_t> types;   // INT32, the count, a type a token: 1 plain, 3 a control token
    const auto put = [&types](uint64_t v, int n) {
        for (int i = 0; i < n; ++i) types.push_back((uint8_t) (v >> (8 * i)));
    };
    put(5, 4);
    put(tokens.size() + 2, 8);
    for (size_t i = 0; i < tokens.size() + 2; ++i) put(i < tokens.size() ? 1 : 3, 4);
    tokens.push_back("<|im_start|>");
    tokens.push_back("<|im_end|>");
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "lamina_http_answers_test.gguf";
    fixture::write(path,
                   {fixture::str("tokenizer.ggml.model", "gpt2"), fixture::str("tokenizer.ggml.pre", "qwen35"),
                    fixture::strs("tokenizer.ggml.tokens", tokens), fixture::raw("tokenizer.ggml.token_type", 9, types),
                    fixture::strs("tokenizer.ggml.merges", {}),
                    fixture::str("tokenizer.chat_template",
                                 "{% for m in messages %}{% if m.content == 'refuse' %}{{ raise_exception('out of "
                                 "context') }}{% endif %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
                                 "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")},
                   {});
    auto tok = Tokenizer::from_gguf(path.string());
    std::filesystem::remove(path);
    return tok;
}

/// an engine that begins an answer, then does what the test asks: `then` (a failure thrown), or writing on until the
/// request is cancelled
struct Scripted : MockEngine {
    using MockEngine::MockEngine;
    std::function<void()> then, on_load;
    std::atomic<bool> writes_on{false}, down{false};
    std::atomic<int> writing{0};
    bool alive() override { return !down; }
    void load() override {
        if (on_load) on_load();
    }
    void generate(const std::vector<int32_t>&, int64_t, const json&, Cancel& cancel, const std::string&,
                  const std::function<bool(int32_t)>& on_token, const std::function<bool()>&) override {
        for (const char c : std::string_view("so</think>\n\nYes"))   // (a byte's token has its number)
            if (!on_token(c)) return;
        if (then) then();
        ++writing;
        while (writes_on && !cancel.is_set()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        --writing;
        if (!cancel.is_set()) on_token(257);   // <|im_end|>
    }
};

struct Answer {
    int status = 0;
    std::string body;
    json error;   ///< the body's (a stream's last event's) error
};

/// one server of the test's engine
struct Server {
    std::shared_ptr<Scripted> engine;
    std::unique_ptr<Service> svc;
    std::unique_ptr<HttpServer> http;
    explicit Server(const Tokenizer& tok) : engine(std::make_shared<Scripted>(tok, std::vector<std::string>{"a"})) {
        svc = std::make_unique<Service>(engine, tok, std::make_shared<ChatTemplate>(tok.chat_template, tok.form), "m");
        http = std::make_unique<HttpServer>(*svc);
        http->latencies = std::make_shared<prometheus::Latencies>();
        http->bind("127.0.0.1", 0);
        http->start();
    }
    Answer post(const std::string& path, const json& body, HttpHeaders headers = {}) const {
        headers.emplace_back("Content-Type", "application/json");
        const HttpReply r = http_request("POST", "http://127.0.0.1:" + std::to_string(http->port()) + path, headers,
                                         py_dumps(body), 30);
        Answer a{r.status, r.body, nullptr};
        json j;
        if (py_loads(r.body, j)) a.error = jget(j, "error");
        for (const std::string& line : split(r.body, "\n"))
            if (starts_with(line, "data: {") && py_loads(line.substr(6), j)) {
                if (j.contains("error")) a.error = j["error"];
                if (jget(j, "response").is_object() && truthy(jget(j["response"], "error")))
                    a.error = j["response"]["error"];
            }
        return a;
    }
};

struct Api {
    const char* path;
    json body;
    const char* ended;   ///< what a stream whose answer is complete holds
};
std::vector<Api> apis(bool stream, const std::string& text = "Hi") {
    const json messages = json::array({{{"role", "user"}, {"content", text}}});
    return {
        {"/v1/chat/completions", {{"messages", messages}, {"stream", stream}}, "\"finish_reason\": \"stop\""},
        {"/v1/messages", {{"messages", messages}, {"max_tokens", 100}, {"stream", stream}}, "\"end_turn\""},
        {"/v1/responses", {{"input", text}, {"stream", stream}}, "response.completed"},
    };
}

void complete(const Tokenizer& tok) {
    const Server s(tok);
    for (const Api& api : apis(true)) {
        const Answer a = s.post(api.path, api.body);
        CHECK(a.status == 200 && a.error.is_null());
        CHECK(a.body.find(api.ended) != std::string::npos);
    }
    for (const Api& api : apis(false)) CHECK(s.post(api.path, api.body).status == 200);
}

void failing_streams(const Tokenizer& tok) {
    const Server s(tok);
    const std::vector<std::pair<const char*, std::function<void()>>> failures = {
        {"the GPU is busy", [] { throw GpuBusy("the GPU is busy", 5); }},
        {"the engine is starting", [] { throw EngineStarting("the engine is starting"); }},
        {"the engine did not end", [] { throw EngineStuck("the engine did not end"); }},
        {"something else", [] { throw std::runtime_error("something else"); }},
        {"the engine ended", [] { throw EngineDied("the engine ended"); }},
        {"the engine refused", [] { throw EngineError("the engine refused"); }}};
    for (const auto& [text, fail] : failures) {
        s.engine->then = fail;
        for (const Api& api : apis(true)) {
            const Answer a = s.post(api.path, api.body);
            CHECK(a.status == 200 && jstr(a.error, "message").find(text) != std::string::npos);
            CHECK(a.body.find(api.ended) == std::string::npos);
        }
    }
}

/// requests the server stops: one the engine writes, one that waits for its turn
void stopped(const Tokenizer& tok, bool stream) {
    for (const Api& api : apis(stream)) {
        const Server s(tok);
        s.engine->writes_on = true;
        Answer running, waiting;
        std::thread first([&] { running = s.post(api.path, api.body); });
        while (s.engine->writing == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::thread second([&] { waiting = s.post(api.path, api.body); });
        for (bool queued = false; !queued; std::this_thread::sleep_for(std::chrono::milliseconds(5))) {
            std::lock_guard<std::mutex> lk(s.svc->status_mu);
            queued = s.svc->status.queued > 0;
        }
        s.svc->begin_drain();
        CHECK(s.svc->cancel_owned_requests() == 2);
        first.join();
        second.join();
        for (const Answer* a : {&running, &waiting}) {
            CHECK(a->status == (stream ? 200 : 503));
            CHECK(jstr(a->error, "code") == "server_draining");
            CHECK(a->body.find(api.ended) == std::string::npos);
        }
        CHECK(jstr(s.post(api.path, api.body).error, "code") == "server_draining");   // and a new one
    }
}

/// a request stays in the server's hands between its rounds of generation (a tool loop's)
void between_rounds(const Tokenizer& tok) {
    const Server s(tok);
    json messages = json::array({{{"role", "user"}, {"content", "Hi"}}});
    Cancel cancel;
    {
        std::lock_guard<std::mutex> lk(s.svc->status_mu);
        s.svc->active_cancels.insert(&cancel);
    }
    const Prepared p = s.svc->prepare(messages, nullptr, json::object(), 100);
    s.svc->run(p, nullptr, json::object(), cancel, std::nullopt,
               [](SinkKind, const json&, const Event*) { return true; });
    CHECK(s.svc->cancel_owned_requests() == 1 && cancel.is_set());
}

void codes(const Tokenizer& tok) {
    const Server s(tok);
    for (Api api : apis(false, std::string(40000, 'x'))) {   // the context is 32768 tokens
        const Answer a = s.post(api.path, api.body);
        CHECK(a.status == 400 && jstr(a.error, "code") == "context_length_exceeded");
    }
    for (const Api& api : apis(false, "refuse")) {   // the template's own words: "out of context"
        const Answer a = s.post(api.path, api.body);
        CHECK(a.status == 400 && jstr(a.error, "message").find("out of context") != std::string::npos);
        CHECK(jstr(a.error, "code").empty());
    }
    // a load that fails is the same answer on both of its routes
    s.engine->down = true;
    s.engine->on_load = [] { throw EngineDied("the engine ended"); };
    for (const char* path : {"/load", "/v1/load"}) {
        const Answer a = s.post(path, json::object());
        CHECK(a.status == 503 && jstr(a.error, "message") == "the engine ended; the next request restarts it");
    }
}

void who_may_post(const Tokenizer& tok) {
    const Server s(tok);
    const HttpHeaders page = {{"Origin", "https://evil.example.com"}};
    for (const char* path : {"/v1/chat/completions", "/tokenize", "/detokenize", "/apply-template", "/settings",
                             "/unload", "/lora-adapters"}) {
        const Answer a = s.post(path, json::object(), page);
        CHECK(a.status == 403 && jstr(a.error, "type") == "forbidden");
    }
    CHECK(s.post("/tokenize", {{"content", "a"}}).status == 200);
    // a media type is read in any case
    const HttpReply r = http_request("POST", "http://127.0.0.1:" + std::to_string(s.http->port()) + "/unload",
                                     {{"Content-Type", "Application/JSON"}}, "", 30);
    CHECK(r.status == 200);
}

}   // namespace

int main() {
    const std::unique_ptr<Tokenizer> tok = tokenizer();
    complete(*tok);
    failing_streams(*tok);
    stopped(*tok, false);
    stopped(*tok, true);
    between_rounds(*tok);
    codes(*tok);
    who_may_post(*tok);
    if (fails) return 1;
    std::printf("http_answers_test: ok\n");
    return 0;
}
