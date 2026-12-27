// src/server/http_responses.cpp - OpenAI's Responses route: stateless, on the chat path.
#include "http_exchange.hpp"

#include "api.hpp"
#include "frontend.hpp"
#include "log.hpp"
#include "responses.hpp"
#include "structured.hpp"

#include <algorithm>

namespace lamina::http {
namespace {
constexpr double kCodexBeatS = 15;   // a Responses stream's in_progress while a prompt is read

/// a failure before the response started, in the API's form, {"error": {"message", "type", "param", "code"}}: the
/// route's own answers while it prepares the request (`collecting` false) and while it collects an answer that is
/// not streamed; nullopt: do_post's (server_error_answer)
std::optional<ErrorAnswer> answer_of(const Failure& f, bool collecting) {
    using K = Failure::Kind;
    const auto server = [](int status, const std::string& message, const char* code) {
        return ErrorAnswer{status, responses::error_body(message, "server_error", nullptr, code)};
    };
    if (!collecting) {
        switch (f.kind) {
            case K::kResponses: return ErrorAnswer{f.status, f.body};
            case K::kModelBusy: return server(409, f.what, "model_busy");
            case K::kGpuBusy:
            case K::kStarting:
            case K::kDied: return server(503, f.what, "server_error");
            default: return std::nullopt;
        }
    }
    switch (f.kind) {
        case K::kStructured: return server(502, f.what, f.code.c_str());
        case K::kQueueWait: {
            ErrorAnswer a = server(429, f.what, f.code.c_str());
            a.retry_after = f.retry_after;
            return a;
        }
        case K::kDied: return server(503, f.told, "server_error");
        case K::kNonFinite: return server(503, f.what, "server_error");   // twice: not the request's fault
        case K::kToolCall: return server(502, f.what, f.code.c_str());
        case K::kInvalid:
        case K::kResponses: return server(500, f.what, "server_error");   // the engine's ERR line
        default: return std::nullopt;
    }
}

/// an event of a streamed answer; false: the client is gone
bool send_event(httplib::DataSink& sink, const json& e) {
    return write(sink, "event: " + jstr(e, "type") + "\ndata: " + py_dumps(e, false) + "\n\n");
}

void responses_ready(std::shared_ptr<Exchange> xp, const json& req, std::vector<json> events) {
    if (!truthy(jget(req, "stream"))) {
        xp->reply(200, responses::collect(events));
        return;
    }
    stream(
        xp,
        [events](httplib::DataSink& sink) {
            return std::all_of(events.begin(), events.end(), [&](const json& e) { return send_event(sink, e); });
        },
        [](httplib::DataSink&, const Failure& f) { return responses::error_body(f.told, "server_error")["error"]; });
}

/// The hosted tools a request names and this server cannot run, said once each
void note_skipped_tools(Service& svc, const std::vector<std::string>& skipped) {
    std::vector<std::string> fresh;
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        for (const auto& s : skipped)
            if (svc.hosted_tools_noted.insert(s).second) fresh.push_back(s);
    }
    if (fresh.empty()) return;
    std::sort(fresh.begin(), fresh.end());
    log_line("/v1/responses: left out the hosted tools " + joined(fresh, ", ") + " (this server cannot run them)");
}

/// The request's prompt with the tools `shown`, or where it is too long with those a compaction request keeps, with
/// its `tools` (`shown` then); what the request itself is refused for is its "input"'s error
Prepared prepare_input(Exchange& x, json& req, json& messages, const json& tools, json& shown, const json& kw,
                       Cancel& cancel) {
    const json& asked = jget(req, "max_output_tokens");
    const int64_t max_out = truthy(asked) ? py_int(asked) : 0;
    const auto prepare = [&] { return x.svc.prepare(messages, shown, kw, max_out, std::nullopt, &req, &cancel); };
    try {
        try {
            return prepare();
        } catch (const RequestError&) {
            if (shown == tools) throw;
        }
        shown = tools;
        return prepare();
    } catch (const responses::ResponsesError&) {
        throw;
    } catch (const std::invalid_argument& e) {   // too long for the context, an image without vision
        throw responses::ResponsesError(e.what(), "input", current_failure().code);
    }
}

/// The request asks for its reasoning as the encrypted item
bool wants_encrypted(const json& req) {
    const json& include = jget(req, "include");
    return include.is_array() &&
           std::find(include.begin(), include.end(), "reasoning.encrypted_content") != include.end();
}

}   // namespace

void post_responses(std::shared_ptr<Exchange> xp, json req) {
    Exchange& x = *xp;
    Service& svc = x.svc;
    std::optional<std::vector<json>> title;
    try {
        if (svc.opt.codex_thread_titles) title = responses::thread_title_events(req, svc.model_for(req));
    } catch (const responses::ResponsesError& e) {
        x.reply(e.status, e.body());
        return;
    }
    if (title) {
        responses_ready(xp, req, *title);
        return;
    }
    Cancel& cancel = x.watch_client();   // (before prepare, which can take long)
    Prepared p;
    json tools;
    std::shared_ptr<responses::Assembler> asm_;
    std::shared_ptr<const Validator> validator;
    try {
        responses::check_request(req);
        json messages = responses::input_messages(req, svc.convert_options().late_system);
        responses::RequestTools rt = responses::request_tools(req);
        tools = rt.tools;
        const json kw = responses::template_kwargs(req, {{"reasoning_effort", svc.effort_default()}});
        try {
            x.no_local_images(messages);   // as on the chat route: no file read for a foreign page
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(e.what(), "input");
        }
        try {
            auto [m, v] = prepare_format(responses::text_format(req), messages, truthy(tools), xp->req.body,
                                         {"text", "format", "schema"});
            messages = std::move(m);
            validator = v;
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(replace_all(e.what(), "response_format", "text.format"), "text.format");
        }
        note_skipped_tools(svc, rt.skipped);
        if (const json shared = svc.shared(); jget(req, "max_output_tokens").is_null() && shared.contains("max_tokens"))
            req["max_output_tokens"] = shared["max_tokens"];   // the shared Chat settings
        try {   // the request is also the sampling dict; a bad field is the error's param
            check_fields(svc, req);
            svc.load();
            check_lora(svc, req);
        } catch (const FieldError& e) {
            throw responses::ResponsesError(e.what(), e.field);
        }
        // opt-in: a Codex compaction request is rendered with its conversation's tools, so its prompt starts as
        // the cached one did; the parser and the response keep the request's own tools
        json shown = svc.opt.codex_compaction_cache ? responses::prompt_tools(req, tools) : tools;
        p = prepare_input(x, req, messages, tools, shown, kw, cancel);
        if (svc.opt.codex_compaction_cache) responses::prompt_made(req, shown);
        debug_request("responses", req, messages, tools, p.max_new, p.thinking, p.ids.size());
        asm_ = std::make_shared<responses::Assembler>(req, svc.model_for(req), (int64_t) p.ids.size(), rt.names,
                                                      wants_encrypted(req), validator != nullptr);
    } catch (...) {
        const std::optional<ErrorAnswer> a = answer_of(x.failure(), false);
        if (!a) throw;
        x.fail(*a);
        return;
    }
    auto produce = [xp, req, p, tools, asm_, validator](const std::function<bool(const json*)>& out) {
        Exchange& x = *xp;
        auto emit = [&](const json& e) {
            x.capture("responses", e);
            return out(&e);
        };
        for (const auto& e : asm_->start())
            if (!emit(e)) return;
        json done;
        bool gone = false;
        x.svc.run(p, tools, req, *x.cancel, std::nullopt, [&](SinkKind kind, const json& v, const Event* ev) -> bool {
            if (kind == SinkKind::kPing) {
                gone = gone || !out(nullptr);
            } else if (kind == SinkKind::kEvent) {
                const std::vector<json> events = asm_->feed(*ev);
                gone = gone || !std::all_of(events.begin(), events.end(), emit);
            } else if (kind == SinkKind::kDone) {
                done = v;
            }
            return !gone;
        });
        if (gone) return;
        if (done.is_null() || jstr(done, "finish") == "cancel") throw ClientGone();
        std::function<std::string(const std::string&, const std::string&)> check;
        if (validator != nullptr)
            check = [validator](const std::string& text, const std::string& finish) {
                return validated_json(text, validator.get(), finish);
            };
        for (const auto& e : asm_->finish(done, check))
            if (!emit(e)) return;
    };
    if (!truthy(jget(req, "stream"))) {
        std::vector<json> items;
        try {
            produce([&](const json* e) {
                items.push_back(e != nullptr ? *e : json(nullptr));
                return true;
            });
        } catch (...) {
            const std::optional<ErrorAnswer> a = answer_of(x.failure(), true);
            if (!a) throw;
            x.fail(*a);
            return;
        }
        x.reply(200, responses::collect(items));
        return;
    }
    stream(
        xp,
        [produce, asm_](httplib::DataSink& sink) {
            double last = mono();
            bool there = true;
            produce([&](const json* e) {
                // Codex's idle timeout counts events, not SSE comments: while a long prompt is read, a
                // response.in_progress every kCodexBeatS tells it the server is still working
                const bool beat = e == nullptr && mono() - last >= kCodexBeatS;
                there = e != nullptr ? send_event(sink, *e)
                        : beat       ? send_event(sink, asm_->in_progress())
                                     : write(sink, ": keep-alive\n\n");
                if (e != nullptr || beat) last = mono();
                return there;
            });
            return there;
        },
        [asm_](httplib::DataSink& sink, const Failure& f) {   // response.failed, then the stream ends
            const json e = asm_->failed(f.told, f.code.empty() ? "server_error" : f.code);
            send_event(sink, e);
            return e["response"]["error"];
        });
}

}   // namespace lamina::http
