// The MCP client against servers of the test's own (this program again over stdio, an httplib server over HTTP; CPU
// only): a start and a call, an answer in an event stream that comes in small pieces, a server that dies, one that
// never answers, and the hub closed while its servers start.
#include <httplib.h>

#include "check.hpp"
#include "mcp.hpp"
#include "process.hpp"
#include "sync.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

using lamina::json;

namespace {

/// a server's answer to a request: one tool, "echo", which says its text back
json answer(const json& req) {
    const std::string method = lamina::jstr(req, "method");
    json result = json::object();
    if (method == "initialize")
        result = {{"protocolVersion", "2025-06-18"}, {"serverInfo", {{"name", "test"}, {"version", "7"}}}};
    if (method == "tools/list")
        result = {{"tools", json::array({{{"name", "echo"}, {"description", "says it back"}}})}};
    if (method == "tools/call")
        result = {{"content", json::array({{{"type", "text"}, {"text", req["params"]["arguments"]["text"]}}})}};
    return {{"jsonrpc", "2.0"}, {"id", req["id"]}, {"result", result}};
}

/// this program as a stdio server: "echo", "silent" (it reads and answers nothing), "dies" (at its first call)
int serve_stdio(const std::string& how) {
    for (std::string line; std::getline(std::cin, line);) {
        json req;
        if (how == "silent" || !lamina::py_loads(line, req) || !req.contains("id")) continue;
        if (how == "dies" && lamina::jstr(req, "method") == "tools/call") {
            std::fputs("out of paper\n", stderr);
            return 3;
        }
        const std::string out = lamina::py_dumps(answer(req), false) + "\n";
        std::fwrite(out.data(), 1, out.size(), stdout);
        std::fflush(stdout);
    }
    return 0;
}

/// an MCP server at an address: its answers as an event stream sent `piece` bytes at a time (0: as plain JSON), or
/// none at all until it stops (`silent`)
struct HttpMcp {
    httplib::Server server;
    std::thread thread;
    int port = 0;
    std::atomic<bool> stopping{false};
    explicit HttpMcp(size_t piece, bool silent = false) {
        server.Post("/mcp", [this, piece, silent](const httplib::Request& req, httplib::Response& res) {
            while (silent && !stopping) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            json msg;
            if (!lamina::py_loads(req.body, msg) || !msg.contains("id")) {
                res.status = 202;
                return;
            }
            const std::string text = lamina::py_dumps(answer(msg), false);
            if (piece == 0) {
                res.set_content(text, "application/json");
                return;
            }
            const std::string events = ": hello\n\nevent: message\ndata: {\"method\": \"notifications/message\"}\n\n"
                                       "event: message\ndata: " +
                                       text + "\n\n";
            res.set_chunked_content_provider("text/event-stream", [events, piece](size_t at, httplib::DataSink& sink) {
                if (at >= events.size()) sink.done();
                else sink.write(events.data() + at, std::min(piece, events.size() - at));
                return true;
            });
        });
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
    }
    ~HttpMcp() {
        stopping = true;
        server.stop();
        thread.join();
    }
    json config() const { return {{"url", "http://127.0.0.1:" + std::to_string(port) + "/mcp"}}; }
};

/// a started hub of one server, its tools listed or its start failed
std::unique_ptr<lamina::McpHub> started(const json& server, const json& settings = json::object()) {
    auto hub = std::make_unique<lamina::McpHub>(json{{"t", server}}, settings);
    hub->start();
    hub->wait(20);
    return hub;
}

std::string state(lamina::McpHub& hub) { return hub.status()["servers"][0]["status"].get<std::string>(); }

void echoes(const json& server, const std::string& text) {
    const auto hub = started(server);
    CHECK(state(*hub) == "ready" && hub->status()["tools"] == 1);
    const json tools = hub->template_tools();
    CHECK(tools.size() == 1 && tools[0]["name"] == "t__echo" && tools[0]["description"] == "says it back");
    const json r = hub->call("t__echo", {{"text", text}});
    CHECK(r["ok"] == true && r["text"] == text);
    CHECK(hub->call("t__other", json::object())["ok"] == false);
}

void a_server_that_dies(const json& server) {
    const auto hub = started(server);
    CHECK(state(*hub) == "ready");
    const json r = hub->call("t__echo", {{"text", "x"}});
    const std::string text = r["text"].get<std::string>();
    CHECK(r["ok"] == false && text.find("the server stopped (exit code 3)") != std::string::npos);
    CHECK(text.find("out of paper") != std::string::npos);
    CHECK(state(*hub) == "stopped" && hub->template_tools().size() == 1);   // (the next call starts it again)
}

/// a hub whose servers never answer: it gives their start up at the deadline, and at once when it is closed
void no_answer(const json& server) {
    CHECK(state(*started(server, {{"start_timeout_s", 0.3}})) == "failed");
    lamina::McpHub hub(json{{"a", server}, {"b", server}}, {{"start_timeout_s", 30}});
    hub.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const double t0 = lamina::mono();
    hub.close();
    CHECK(lamina::mono() - t0 < 15);
    CHECK(hub.call("a__echo", json::object())["ok"] == false);
    hub.wait(5);
    CHECK(state(hub) == "stopped");
}

}   // namespace

int main(int argc, char** argv) {
    if (argc > 1) return serve_stdio(argv[1]);
    const std::string self = lamina::u8_str(std::filesystem::absolute(argv[0]));
    const auto stdio = [&](const char* how) { return json{{"command", self}, {"args", {how}}}; };
    echoes(stdio("echo"), "héllo\n\"there\"");
    a_server_that_dies(stdio("dies"));
    no_answer(stdio("silent"));
    {
        HttpMcp plain(0), pieces(7), chunks(16384), silent(0, true);
        echoes(plain.config(), "plain");
        echoes(pieces.config(), std::string(3000, 'x') + "é");
        echoes(chunks.config(), std::string(15000, 'y'));
        no_answer(silent.config());
    }
    if (fails) return 1;
    std::printf("mcp_server_test: ok\n");
    return 0;
}
