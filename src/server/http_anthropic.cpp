// src/server/http_anthropic.cpp - Anthropic's Messages route, and its token count.
#include "http_exchange.hpp"

#include "api.hpp"
#include "frontend.hpp"

namespace lamina::http {
namespace {
/// a failure after the response started: Anthropic's error event, {"type": "error", "error": {"type", "code",
/// "message"}}
json stream_error(const Failure& f) {
    using K = Failure::Kind;
    const bool later = f.kind == K::kGpuBusy || f.kind == K::kStarting || f.kind == K::kStuck || f.kind == K::kStopping;
    const char* const type = f.kind == K::kQueueWait ? "rate_limit_error" : later ? "overloaded_error" : "api_error";
    return {{"type", "error"}, {"error", error_json(f.told, type, f.code)["error"]}};
}
}   // namespace

void post_anthropic(std::shared_ptr<Exchange> xp, json req) {
    Exchange& x = *xp;
    Service& svc = x.svc;
    req = svc.with_shared(req, "anthropic");
    Converted conv = anthropic_to_messages(req, svc.convert_options());
    json messages = std::move(conv.messages), tools = std::move(conv.tools);
    const json kw = std::move(conv.kwargs);
    x.no_local_images(messages);
    if (tool_choice_of(jget(req, "tool_choice")).first == "none")
        tools = nullptr;                                                                     // {"type": "none"}:
                                                                                             // none offered
    const std::optional<std::string> force = forced_call(jget(req, "tool_choice"), tools);   // "any" / {"type": "tool"}
    const int64_t max_new = py_int(first_truthy({&jget(req, "max_tokens")}));                // 0/-1: the rest
                                                                                             // of the context
    check_fields(svc, req);   // a bad one is a 400 before the model loads
    svc.load();
    check_lora(svc, req);   // a "lora" list the adapters do not take (the engine's)
    Cancel& cancel = x.watch_client();
    Prepared p = svc.prepare(messages, tools, kw, max_new, force, &req, &cancel);
    debug_request("anthropic", req, messages, tools, p.max_new, p.thinking, p.ids.size());
    auto produce = [xp, req, p, tools, force](const EventSink& out) {
        Exchange& x = *xp;
        anthropic_events(x.svc, req, p, tools, *x.cancel, force, [&](const std::string* name, const json* e) {
            if (e != nullptr) x.capture("anthropic", *e);
            return out(name, e);
        });
    };
    if (!truthy(jget(req, "stream"))) {
        std::vector<std::pair<std::string, json>> events;
        produce([&](const std::string* name, const json* e) {
            if (name != nullptr) events.emplace_back(*name, *e);
            return true;
        });
        x.reply(200, anthropic_collect(events));
        return;
    }
    stream(
        xp,
        [produce](httplib::DataSink& sink) {
            bool there = true;
            produce([&](const std::string* name, const json* e) {
                there = write(sink, name == nullptr ? std::string(": keep-alive\n\n")
                                                    : "event: " + *name + "\ndata: " + py_dumps(*e, false) + "\n\n");
                return there;
            });
            return there;
        },
        [](httplib::DataSink& sink, const Failure& f) {
            const json err = stream_error(f);
            write(sink, "event: error\ndata: " + py_dumps(err) + "\n\n");
            return err["error"];
        });
}

void post_count_tokens(Exchange& x, json req) {
    // Anthropic's token count (Claude Code's context figures):
    // the prompt this server would read, rendered and tokenized
    Service& svc = x.svc;
    req = svc.with_shared(req, "anthropic");
    Converted conv = anthropic_to_messages(req, svc.convert_options());
    stop_strings(req);
    check_request_sampling(req);
    x.reply(200, {{"input_tokens", svc.encode_prompt(conv.messages, conv.tools, conv.kwargs, false).size()}});
}

}   // namespace lamina::http
