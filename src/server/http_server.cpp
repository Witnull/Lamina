// src/server/http_server.cpp - the HTTP side of lamina (http_server.hpp).
#include "http_server.hpp"

#include "api.hpp"
#include "frontend.hpp"
#include "http_exchange.hpp"
#include "images.hpp"
#include "lamina/embedded.hpp"
#include "lamina/platform/whole_file.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "net.hpp"
#include "params.hpp"
#include "prometheus.hpp"
#include "responses.hpp"
#include "runconfig.hpp"
#include "structured.hpp"
#include "vision.hpp"

#include <httplib.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace lamina {
using namespace http;
namespace {

constexpr double kUnloadWaitMaxS = 3600;                // ?wait= of /unload and /v1/unload, at most
constexpr int kIoTimeoutS = 60;                         // a connection's read and write timeouts
constexpr const char* kAssetMaxAge = "max-age=86400";   // the web app's fonts and the generated images, a day
const std::string kImageMaxAge = std::string("private, ") + kAssetMaxAge;   // (an image's URL is its access)

constexpr size_t kChunkedBodyMax = 256u << 20;   // a million-token conversation with room to spare

// Anthropic clients add /v1/messages to their base URL: a base that already ends in /v1 posts /v1/v1/messages
const std::map<std::string, std::string> kV1V1 = {{"/v1/v1/messages", "/v1/messages"},
                                                  {"/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"}};

/// the `wait` of POST /unload?wait=...: absent / 0 / false: 0; 1 / true / yes: `dflt`; seconds above 1
double unload_wait(const std::optional<std::string>& value, double dflt) {
    if (!value) return 0.0;
    const std::string v = lower(strip(*value));
    if (v.empty() || v == "0" || v == "false" || v == "no" || v == "off") return 0.0;
    if (v == "1" || v == "true" || v == "yes" || v == "on") return dflt;
    try {
        return std::min(kUnloadWaitMaxS, std::max(0.0, std::stod(v)));
    } catch (const std::exception&) {
        return dflt;
    }
}

}   // namespace

size_t body_limit() {
    // the most a request body may hold (read into memory); a larger one is answered 413 before it is read
    const char* v = std::getenv("LAMINA_MAX_BODY_MIB");
    long long mib = 0;
    if (v != nullptr) {
        try {
            mib = std::stoll(v);
        } catch (const std::exception&) {
            mib = 0;
        }
    }
    return mib > 0 ? (size_t) mib << 20 : kChunkedBodyMax;
}

// ============================================================================================ the server
// the routes, by method (below)
void do_get(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_post(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
void do_options(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);

HttpServer::HttpServer(Service& svc) : svc_(svc), http_(std::make_unique<httplib::Server>()) {
    auto& h = *http_;
    h.set_payload_max_length(body_limit());
    h.set_read_timeout(kIoTimeoutS, 0);
    h.set_write_timeout(kIoTimeoutS, 0);
    // on Windows SO_REUSEADDR lets a second server bind a port that is already serving (requests then land on either);
    // without it a forgotten second start fails loudly
    h.set_socket_options([](socket_t sock) {
#ifdef _WIN32
        BOOL on = TRUE;
        setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &on, sizeof on);
#else
        int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
    });
    h.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        // with an API key a POST's body is read only once its key is right (here, before the body: up to 256 MiB of it)
        if (req.method == "POST" && truthy(svc_.opt.api_key) && !key_matches(given_key(req), svc_.opt.api_key)) {
            Exchange x(svc_, *this, req, res);
            x.authorized();                          // the 401, as a handler gives it
            res.set_header("Connection", "close");   // the unread body is not drained
            return httplib::Server::HandlerResponse::Handled;
        }
        // without an API key every request first passes the Host check (DNS rebinding); with a key a rebinding page
        // cannot authenticate, so tunnels and proxies that pass their own name keep working
        const std::string host = req.get_header_value("Host");
        const bool any = std::find(svc_.opt.allowed_hosts.begin(), svc_.opt.allowed_hosts.end(), "*") !=
                         svc_.opt.allowed_hosts.end();
        if (truthy(svc_.opt.api_key) || host_allowed(host, svc_.opt.host_names, any))
            return httplib::Server::HandlerResponse::Unhandled;
        log_line(
            "refused a request for Host " + py_repr_value(json(host)) + " from " + req.remote_addr +
            ": not a name this server answers to (add it to \"allowed_hosts\" in the config or LAMINA_ALLOWED_HOSTS, or "
            "set an API key)");
        res.status = 403;
        res.set_content(
            py_dumps(error_json("Host " + py_repr_value(json(host)) +
                                    " is not allowed (DNS rebinding protection). Reaching Lamina under this name on "
                                    "purpose? Add it to \"allowed_hosts\" in the config or to the LAMINA_ALLOWED_HOSTS "
                                    "environment variable, or set an API key (\"api_key\"), which turns this check off",
                                "forbidden"),
                     false),
            "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });
    h.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 413 && res.body.empty())
            res.set_content(
                py_dumps(error_json("the request body is larger than " + std::to_string(body_limit() >> 20) +
                                        " MiB (LAMINA_MAX_BODY_MIB raises the limit)",
                                    "invalid_request_error"),
                         false),
                "application/json");
    });
    h.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
        std::string what = "unknown error";
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {}
        log_line("500: " + what);
        res.status = 500;
        res.set_content(py_dumps(error_json(what, "server_error"), false), "application/json");
    });
    auto route = [this](void (*fn)(Service&, HttpServer&, const httplib::Request&, httplib::Response&)) {
        return [this, fn](const httplib::Request& req, httplib::Response& res) { fn(svc_, *this, req, res); };
    };
    h.Get(".*", route(&do_get));
    h.Post(".*", route(&do_post));
    h.Options(".*", route(&do_options));
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::bind(const std::string& host, int port) {
    if (port == 0) {
        port_ = http_->bind_to_any_port(host);
        if (port_ <= 0) throw std::runtime_error("cannot listen on " + host + ": no free port");
        return;
    }
    if (!http_->bind_to_port(host, port)) {
        const int code = probe_listen(host, port);
        throw std::runtime_error(listen_problem(host, port, code));
    }
    port_ = port;
}

void HttpServer::start() {
    thread_ = std::thread([this] { http_->listen_after_bind(); });
}

void HttpServer::stop() {
    if (http_ != nullptr) http_->stop();
    if (thread_.joinable()) thread_.join();
}

// ============================================================================================ GET
namespace {

json config_view(Service& svc);   // (with POST /config's, below)

void get_props(Exchange& x) {
    Service& svc = x.svc;
    const std::string model = x.param("model").value_or(svc.model);
    const auto names = svc.model_names();
    if (std::find(names.begin(), names.end(), model) == names.end()) {
        x.reply(404, error_json("model not found"));
        return;
    }
    if (!svc.loaded() && !svc.engine->unloaded()) {
        x.reply(503, error_json("the engine is not running"));
        return;
    }
    const json defaults = svc.sampling_base(true), shared = svc.shared();
    json params = json::object();
    for (auto it = defaults.begin(); it != defaults.end(); ++it) {
        static const std::set<std::string> keep = {
            "temperature",       "top_p",         "top_k", "min_p", "seed", "repetition_penalty", "presence_penalty",
            "frequency_penalty", "penalty_last_n"};
        if (!keep.count(it.key())) continue;
        const std::string k = it.key() == "repetition_penalty" ? "repeat_penalty"
                              : it.key() == "penalty_last_n"   ? "repeat_last_n"
                                                               : it.key();
        params[k] = it.value();
    }
    params["n_predict"] = shared.contains("max_tokens") ? shared["max_tokens"] : json(-1);
    json props = {{"default_generation_settings", {{"n_ctx", svc.reported_ctx()}, {"params", params}}},
                  {"total_slots", std::max(1, svc.engine->batch())},   // the batch slots
                  {"model_alias", svc.model},
                  {"chat_template", svc.tpl->source()},
                  {"chat_template_caps", svc.tpl->caps()},
                  {"modalities", {{"vision", svc.vision != nullptr}}},
                  {"models_autoload", svc.engine->auto_load()},
                  {"is_sleeping", !svc.loaded()}};
    if (!svc.engine->model_path.empty()) props["model_path"] = svc.engine->model_path;
    const json version = jget(svc.engine->info(), "version");
    if (truthy(version)) props["build_info"] = "Lamina " + py_str(version);
    x.reply(200, props);
}

void get_models(Exchange& x) {
    Service& svc = x.svc;
    bool loaded = svc.loaded();
    json model = {{"id", svc.model},
                  {"object", "model"},
                  {"status", {{"value", "loaded"}}},
                  {"meta", {{"n_ctx", svc.reported_ctx()}}},
                  {"architecture",
                   {{"input_modalities", svc.vision == nullptr                 ? json::array({"text"})
                                         : svc.vision->video_refusal().empty() ? json::array({"text", "image", "video"})
                                                                               : json::array({"text", "image"})},
                    {"output_modalities", json::array({"text"})}}}};
    // the folder whose files alone a request may name (absent, or "/": any file; "": none), so that a client on this
    // computer sends a file's path where the server reads it, and uploads it where not (POST /v1/media/check answers
    // it for a file)
    if (svc.vision != nullptr && (!svc.vision->media_path().empty() || !svc.vision->local_files()))
        model["meta"]["media_path"] = svc.vision->local_files() ? svc.vision->media_path() : "";
    if (!loaded && (svc.idle_unload_s || svc.engine->unloaded())) {
        model["status"] = {{"value", "unloaded"}};   // like llama-server's router: listed, loads on use
        loaded = true;
    }
    const std::vector<std::string> aliases = svc.aliases_now();
    if (!aliases.empty()) model["aliases"] = aliases;   // each alias listed under its own id too
    json data = json::array({model});
    for (const auto& a : aliases) {
        json m = model;
        m["id"] = a;
        m["alias_of"] = svc.model;
        data.push_back(m);
    }
    const json lm = svc.lora_models_now();   // the names that run with LoRA adapters, each with its scales
    for (auto it = lm.begin(); it != lm.end(); ++it) {
        json m = model;
        m["id"] = it.key();
        m["alias_of"] = svc.model;
        m["lora"] = it.value();
        data.push_back(m);
    }
    if (!loaded) data = json::array();
    if (svc.images != nullptr)   // the image model: POST /v1/images/generations
        data.push_back(
            {{"id", svc.images->model},
             {"object", "model"},
             {"status", {{"value", "loaded"}}},
             {"architecture",
              {{"input_modalities", json::array({"text"})}, {"output_modalities", json::array({"image"})}}}});
    x.reply(200, {{"object", "list"}, {"data", data}});
}

void get_slots(Exchange& x) {
    Service& svc = x.svc;
    const bool loaded = svc.engine->alive();
    bool busy;
    int64_t in_use;
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);
        busy = svc.status.cur.busy;
        // llama.cpp's name for what the slot's context holds (a context meter divides it by n_ctx)
        in_use = svc.status.cur.req ? svc.status.cur.req->prompt_tokens.value_or(0) : 0;
    }
    json slots = json::array();
    const json view = svc.engine->batch() ? svc.engine->slots_view() : json(nullptr);
    if (view.is_array()) {
        const int64_t n_ctx = svc.reported_ctx();
        for (const auto& s : view) {
            const json& pt = truthy(jget(s, "prompt_tokens")) ? s["prompt_tokens"] : jget(s, "held_tokens");
            slots.push_back({{"id", s["slot"]},
                             {"n_ctx", n_ctx},
                             {"is_processing", jstr(s, "state") != kSlotIdle},
                             {"n_prompt_tokens", pt.is_number() ? pt.get<int64_t>() : 0}});
        }
    } else {
        slots.push_back(
            {{"id", 0}, {"n_ctx", svc.reported_ctx()}, {"is_processing", busy}, {"n_prompt_tokens", in_use}});
    }
    x.reply(200, loaded ? slots : json::array());
}

void get_status(Exchange& x) {
    Service& svc = x.svc;
    json s = svc.live_view().to_json();
    if (truthy(jget(s, "busy")) && jget(s, "started").is_number()) {
        s["elapsed_s"] = py_round(now_s() - s["started"].get<double>(), 1);
        if (truthy(jget(s, "first_token"))) {
            s["tokens_per_s"] = py_round(svc.tok_s(), 1);
            s["tokens_per_s_mean"] = py_round(svc.tok_s_mean(), 1);
        }
    }
    s.erase("started");
    s.erase("first_token");
    x.reply(200, s);
}

/// an upload's facts: its id, the reference a request names it by, its size
json media_json(const std::string& id, uintmax_t bytes) {
    return {{"id", id}, {"object", "media"}, {"url", std::string(kMediaScheme) + id}, {"bytes", bytes}};
}

/// GET /v1/media/<id>: whether this server still has an upload (a client checks before it names one again)
void get_media(Exchange& x, const std::string& id) {
    const auto bytes = x.svc.vision != nullptr ? x.svc.vision->media_bytes(id) : std::nullopt;
    if (!bytes) {
        x.reply(404, error_json("no upload " + id +
                                    " on this server (it was restarted, or later uploads took its "
                                    "room): upload it again",
                                "invalid_request_error", "media_not_found"));
        return;
    }
    x.reply(200, media_json(id, *bytes));
}

void not_found(Exchange& x) { x.reply(404, error_json("not found")); }

void serve_asset(Exchange& x, const std::string& name, const char* type, const char* cache) {
    const EmbeddedFile* a = type != nullptr ? web_asset(name) : nullptr;
    if (a == nullptr) return not_found(x);
    x.raw(200, std::string(a->data), type, cache);
}

/// A page of the web app: never in another site's frame, as it acts with this server's rights (its MCP tools)
void serve_page(Exchange& x, const char* name) {
    x.res.set_header("Content-Security-Policy", "frame-ancestors 'none'");
    x.res.set_header("X-Frame-Options", "DENY");
    serve_asset(x, name, "text/html; charset=utf-8", nullptr);
}

/// A file name of the web app's in a URL: no folder in it
bool plain_name(std::string_view name) { return name.find_first_of("/\\") == std::string_view::npos; }

/// The web app's font (Outfit, OFL); else the system's
void get_font(Exchange& x, const std::string& name) {
    const bool font = plain_name(name) && ends_with(name, ".woff2");
    serve_asset(x, "fonts/" + name, font ? "font/woff2" : nullptr, kAssetMaxAge);
}

/// The web app's own files: same origin, no CDN
void get_web_file(Exchange& x, const std::string& name) {
    const char* type = !plain_name(name)         ? nullptr
                       : ends_with(name, ".css") ? "text/css; charset=utf-8"
                       : ends_with(name, ".js")  ? "text/javascript; charset=utf-8"
                       : ends_with(name, ".svg") ? "image/svg+xml"
                                                 : nullptr;
    serve_asset(x, name, type, "no-cache");
}

/// response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
void get_image(Exchange& x, const std::string& name) {
    const auto f = x.svc.images != nullptr ? x.svc.images->file(name) : std::nullopt;
    std::string body;
    if (f) lamina::platform::read_whole_file(*f, body);
    if (body.empty()) return x.reply(404, error_json("not found (the server keeps the newest images only)"));
    x.raw(200, std::move(body), "image/png", kImageMaxAge.c_str());
}

/// The last 12 requests, or with ?requests=all every one kept (the Monitor's "Show all"); for a scraper the text
/// format, vLLM's names
void get_metrics(Exchange& x) {
    if (x.param("format") == "prometheus" || prometheus::wants_prometheus(x.header("Accept")))
        x.raw(200, prometheus::render(x.svc.metrics(), x.server.latencies->snapshot()), prometheus::kContentType);
    else x.reply(200, x.svc.metrics(x.param("requests") == "all"));
}

void get_requests(Exchange& x) {
    const std::optional<std::string> id = x.param("id");
    const json records = x.svc.request_records(id.value_or(""));
    if (records.is_null()) return x.reply(404, error_json("request no longer retained"));
    if (id) return x.reply(200, records);
    x.reply(200, {{"requests", records},
                  {"retention", kApiMonitorKeep},
                  {"persistent", false},
                  {"loaded", x.svc.loaded()},
                  {"auto_load", x.svc.engine->auto_load()}});
}

void get_settings(Exchange& x) {
    const json shared = x.svc.shared();
    x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
}

/// The Settings view's keys, as this session runs them
void get_config(Exchange& x) {
    json view;
    try {
        std::lock_guard<std::mutex> lk(x.svc.config_mu);
        view = config_view(x.svc);
    } catch (const std::exception& e) {
        x.reply(500, error_json(std::string("the run config cannot be read: ") + e.what(), "server_error"));
        return;
    }
    x.reply(200, view);
}

void get_health(Exchange& x) {
    Service& svc = x.svc;
    x.reply(200, {{"status", "ok"},
                  {"max_context", svc.reported_ctx()},
                  {"model", svc.model},
                  {"images", svc.vision != nullptr},
                  {"videos", svc.vision != nullptr && svc.vision->video_refusal().empty()},
                  {"api_key", truthy(svc.opt.api_key)},
                  {"image_generation", svc.images != nullptr},
                  {"loaded", svc.loaded()},
                  {"service", "lamina"}});
}

struct GetRoute {
    void (*run)(Exchange& x);
    bool open = false;      ///< no API key is asked
    bool monitor = false;   ///< there with the API request monitor on (--api-monitor)
};

const std::map<std::string, GetRoute>& get_routes() {
    using X = Exchange&;
    static const std::map<std::string, GetRoute> routes = {
        {"", {.run = [](X x) { serve_page(x, "index.html"); }, .open = true}},
        {"/api-monitor", {.run = [](X x) { serve_page(x, "monitor.html"); }, .open = true, .monitor = true}},
        {"/api/requests", {.run = get_requests, .monitor = true}},
        {"/health", {.run = get_health, .open = true}},
        {"/api/health", {.run = get_health, .open = true}},
        {"/metrics", {.run = get_metrics}},
        {"/metrics/prometheus", {.run = [](X x) { x.raw(200, x.svc.prometheus(), prometheus::kContentType); }}},
        {"/status", {.run = get_status}},   // (with the end of the last answer)
        {"/v1/status", {.run = [](X x) { x.reply(200, x.svc.v1_status()); }}},
        {"/v1/models", {.run = get_models}},
        {"/models", {.run = get_models}},
        {"/props", {.run = get_props}},
        {"/slots", {.run = get_slots}},
        {"/settings", {.run = get_settings}},
        {"/config", {.run = get_config}},
        // the MCP servers, their state and tools (the web app's switch and Monitor card)
        {"/mcp",
         {.run =
              [](X x) {
                  const auto& hub = x.svc.mcp;
                  x.reply(200, hub != nullptr ? hub->status() : json{{"servers", json::array()}, {"tools", 0}});
              }}},
        // llama.cpp's: the adapters and the scales a request that names none takes
        {"/lora-adapters", {.run = [](X x) { x.reply(200, x.svc.lora_adapters()); }}},
    };
    return routes;
}

}   // namespace

void do_get(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    Exchange x(svc, server, req, res);
    if (const auto font = after_prefix(x.path, "/fonts/")) return get_font(x, std::string(*font));
    if (const auto file = after_prefix(x.path, "/web/")) return get_web_file(x, std::string(*file));
    if (const auto image = after_prefix(x.path, images::kImageFilesPath)) return get_image(x, std::string(*image));
    if (const auto media = after_prefix(x.path, "/v1/media/")) {
        if (x.authorized()) get_media(x, std::string(*media));
        return;
    }
    const auto route = get_routes().find(x.path);
    if (route == get_routes().end() || (route->second.monitor && !svc.api_monitor)) return not_found(x);
    if (route->second.open || x.authorized()) route->second.run(x);
}

void do_options(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    // a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
    Exchange x(svc, server, req, res);
    res.status = 204;
    x.cors();
}

// ============================================================================================ POST
namespace {

/// the image job's turn on the GPU (upstream's gpu_turn, serve/images.py): the service's exclusive job, the text
/// engine given room per the config's policy; -> the policy used
std::string image_turn(Service& svc, images::ImageGen& gen, const images::Job& job, Cancel* cancel,
                       const std::function<void()>& work) {
    std::string policy;
    svc.exclusive_job(cancel, "generating an image", [&] {
        const int64_t need = images::need_mib(gen.cfg, job.width, job.height);
        // auto -> keep or unload: the text engine stays unless the job's VRAM is not free beside it
        if (!svc.engine->alive() || !svc.engine->auto_load()) {
            policy = "keep";
        } else if (gen.policy != "auto") {
            policy = gen.policy;
        } else if (truthy(jget(gen.cfg, "uma"))) {
            policy = "keep";   // an APU: the job and the engine share the RAM either way
        } else {
            // the job's own card (-1: not known, the engine's main one); unloading frees nothing on a card the engine
            // does not use
            const int card = images::job_card(gen.cfg);
            const std::vector<int>& on = svc.opt.gpu_indices;
            const bool shared = card < 0 || on.empty() || std::find(on.begin(), on.end(), card) != on.end();
            const auto free = card < 0 ? svc.free_vram_mib() : svc.free_vram_mib(card);
            policy = !free || *free >= need || !shared ? "keep" : "unload";
        }
        const bool unloaded = policy == "unload";
        if (unloaded) {
            svc.engine->unload();
            if (svc.vision != nullptr) svc.vision->unload();
        }
        auto reload = [&] {
            if (!unloaded || gen.reload != "eager") return;
            try {
                svc.ensure_loaded();   // the turn is still held
            } catch (const std::exception& e) {
                gen.say(std::string("image job: the model did not load again yet (") + e.what() +
                        "); the next request loads it");
            }
        };
        try {
            work();
        } catch (...) {
            reload();
            throw;
        }
        reload();
    });
    return policy;
}

void post_images(Exchange& x, const json& req) {
    Service& svc = x.svc;
    if (svc.images == nullptr) {
        x.reply(
            404,
            error_json(
                "image generation is not set up on this server (the config's images section: docs/USING.md, Image generation)",
                "invalid_request_error", "images_not_set_up"));
        return;
    }
    images::ImageGen& gen = *svc.images;
    const images::Job job = images::parse_request(req, gen.cfg);   // ImageRequestError: a 400
    {
        std::lock_guard<std::mutex> lk(svc.status_mu);   // (the idle unload reads it under the lock)
        svc.last_request_at = now_s();
    }
    Cancel& cancel = x.watch_client();
    log_line("image: " + std::to_string(job.width) + "x" + std::to_string(job.height) + ", n=" + std::to_string(job.n) +
             ", " + std::to_string(job.steps) + " steps, seed " + std::to_string(job.seed));
    std::vector<std::string> pictures;
    json figures;
    std::string policy;
    try {
        policy = image_turn(svc, gen, job, &cancel, [&] { std::tie(pictures, figures) = gen.run(job, &cancel); });
    } catch (const images::ImageJobFailed& e) {
        if (cancel.is_set()) throw ClientGone();
        x.reply(500, error_json(e.what(), "server_error", "image_generation_failed"));
        return;
    }
    figures["gpu_policy"] = policy;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.1f", figures["seconds"].get<double>());
    log_line("image done in " + std::string(buf) + " s (" + policy + ")");
    std::string host = x.header("Host");
    if (host.empty()) host = "127.0.0.1:" + std::to_string(x.server.port());
    const std::string scheme = lower(x.header("X-Forwarded-Proto")) == "https" ? "https" : "http";
    x.reply(200, gen.response(pictures, job, figures, scheme + "://" + host));
}

void post_settings(Exchange& x, const json& req) {
    if (!req.contains("defaults"))
        throw RequestError("the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them");
    const json shared = x.svc.set_shared(req["defaults"]);
    if (truthy(shared)) {
        std::string list;
        for (auto it = shared.begin(); it != shared.end(); ++it)
            list += (list.empty() ? "" : ", ") + it.key() + "=" + py_str(it.value());
        log_line("other apps now use the Chat settings: " + list);
    } else {
        log_line("other apps use their own settings again");
    }
    x.reply(200, {{"shared", truthy(shared)}, {"defaults", shared}});
}

/// the session's config file as it is now, and the settings a start takes from it (its preset's under its own, for a
/// config that names a model and has no "args"); under config_mu
runconfig::FileSettings file_settings(const Service& svc, const json& file) {
    runconfig::FileSettings fs;
    fs.path = svc.opt.config_path;
    fs.file = file;
    fs.preset = svc.preset_config;
    fs.gives = svc.preset_config;
    merge_settings(fs.gives, file);
    fs.engine_options = jget(file, "args").is_array();
    return fs;
}

/// GET /config's answer: the session's values, marked against what the config file gives (when the session has
/// one); under config_mu
json config_view(Service& svc) {
    const std::vector<std::string> command_line(svc.command_line_keys.begin(), svc.command_line_keys.end());
    if (svc.opt.config_path.empty()) return runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
    json file;
    try {
        file = runconfig::load(svc.opt.config_path);
    } catch (const std::exception& e) {   // moved, or edited into something else: Apply still works, Save cannot
        json v = runconfig::view(svc.live_config, svc.started_config, command_line, nullptr);
        v["file"] = u8_str(u8_path(svc.opt.config_path).filename());
        v["note"] = "The config file cannot be read (" + std::string(e.what()) +
                    "): Apply's changes last for this "
                    "session, and Save configuration waits for the file.";
        return v;
    }
    const runconfig::FileSettings fs = file_settings(svc, file);
    return runconfig::view(svc.live_config, svc.started_config, command_line, &fs);
}

void post_config(Exchange& x, const json& req) {
    // a few documented keys: {"set": {...}} changes them for this session (Apply), "save": true also writes the
    // session's values into the config file (Save configuration): the keys whose value is not the one the file gives;
    // every other key of the file stays as it is
    Service& svc = x.svc;
    const std::string name = u8_str(u8_path(svc.opt.config_path).filename());
    json view;
    std::vector<std::string> changed, at_start, skipped;
    std::string bak;
    const json& set = jget(req, "set");
    const bool save = jget(req, "save") == true;
    if (save && svc.opt.config_path.empty())
        throw RequestError("this session runs without a config file: its changes last until the server stops");
    {
        std::lock_guard<std::mutex> lk(svc.config_mu);
        std::optional<json> file;   // the config file as it is now, read once; a save's before anything changes
        const auto file_now = [&]() -> const json& {
            try {
                if (!file) file = runconfig::load(svc.opt.config_path);
            } catch (const std::exception& e) {   // the file's fault, not the request's
                throw runconfig::ConfigFileError(name + " cannot be read: " + e.what());
            }
            return *file;
        };
        if (save) file_now();
        if (!save || (set.is_object() && !set.empty())) {
            for (auto it = set.is_object() ? set.begin() : set.end(); it != set.end(); ++it) {
                const runconfig::Editable* e = runconfig::editable(it.key());
                if (e == nullptr || e->live) continue;   // a start-up setting the session cannot keep is refused
                if (svc.opt.config_path.empty())
                    throw RequestError(it.key() + " is read when the server starts, and this session has no config "
                                                  "file to keep it in: the command line sets it");
                const runconfig::FileSettings fs = file_settings(svc, file_now());
                if (!runconfig::savable(*e, &fs))
                    throw RequestError(it.key() + " is an engine option, read when the server starts, and a config "
                                                  "without \"args\" holds none: the command line sets it (or a config "
                                                  "lamina write-config writes)");
            }
            json updated;
            std::tie(updated, changed) = runconfig::apply(svc.live_config, set);
            for (const auto& key : changed) {
                if (runconfig::editable(key)->live) svc.apply_setting(key, runconfig::value_of(updated, key));
                else at_start.push_back(key);
            }
            svc.live_config = std::move(updated);
        }
        if (save) {
            std::vector<std::string> in_file;
            const json written = runconfig::saved(svc.live_config, file_settings(svc, *file), in_file, skipped);
            try {
                if (!in_file.empty()) bak = runconfig::save(svc.opt.config_path, written);
            } catch (const std::exception& e) {
                throw runconfig::ConfigFileError(name + " cannot be written: " + e.what());
            }
        }
        view = config_view(svc);
    }
    if (!changed.empty()) {
        std::vector<std::string> now;
        for (const auto& k : changed)
            if (std::find(at_start.begin(), at_start.end(), k) == at_start.end()) now.push_back(k);
        std::string line = now.empty() ? "" : "applied " + joined(now) + " for this session";
        if (!at_start.empty())
            line += (line.empty() ? "changed " : "; ") + joined(at_start) + " for the next start (once saved)";
        log_line("the Settings view " + line);
    }
    if (save)
        log_line(
            "the Settings view saved the session's settings to " + name +
            (bak.empty() ? " (nothing new for it)" : " (the earlier file: " + u8_str(u8_path(bak).filename()) + ")") +
            (skipped.empty() ? "" : "; " + joined(skipped) + " not: a config without \"args\" holds no engine option"));
    view["changed"] = changed;
    view["at_start"] = at_start;
    view["saved"] = save;
    view["backup"] = bak.empty() ? json(nullptr) : json(u8_str(u8_path(bak).filename()));   // null: the file
                                                                                            // did not change
    view["skipped"] = skipped;
    x.reply(200, view);
}

json error_for(const std::string& path, const std::string& message, const char* kind, const std::string& code = {}) {
    return path == "/v1/responses"
               ? responses::error_body(message, kind, nullptr, code.empty() ? json(nullptr) : json(code))
               : error_json(message, kind, code);
}

/// a failure before the response started, in llama-server's form ({"error": {"type", "code", "message"}}): every
/// route's answer after its own (the Responses API's in its form for five of them, as Python's server answered them
/// there: error_for)
ErrorAnswer server_error_answer(const Failure& f, const std::string& path) {
    using K = Failure::Kind;
    switch (f.kind) {
        case K::kNonFinite:   // twice: not the request's fault
            return {503, error_for(path, f.what, "server_error"), std::nullopt, "503: " + f.what};
        case K::kToolCall:   // the model's output, not the request
            return {502, error_for(path, f.what, "server_error", f.code), std::nullopt, "502: " + f.what};
        case K::kInvalid:   // Python's ValueError
        case K::kResponses:
            return {400, error_for(path, f.what, "invalid_request_error", f.code), std::nullopt,
                    "400 invalid request: " + f.what};
        case K::kMalformed:   // a body that is JSON but of the wrong shape: a 400 that says so, not a dropped
                              // connection
            return {400, error_for(path, "the request is malformed (" + f.what + ")", "invalid_request_error"),
                    std::nullopt, "400 malformed request (" + f.what + ")"};
        case K::kModelBusy: return {409, error_json(f.what, "model_busy")};
        case K::kQueueWait: {
            const json error = error_json(f.what, "rate_limit_error", f.code);
            return {429, path == "/v1/responses" ? error_for(path, f.what, "server_error", f.code) : error,
                    f.retry_after, "", error};
        }
        case K::kStopping: return {503, error_for(path, f.what, "server_error", f.code), f.retry_after};
        case K::kStructured: return {502, error_json(f.what, "structured_output_failed", f.code)};
        case K::kGpuBusy:   // a refusal worth retrying
            return {503, error_json(f.what, "server_error"),
                    f.retry_after ? std::optional<int>(f.retry_after) : std::nullopt};
        case K::kDied: return {503, error_json(f.told, "server_error")};   // before the answer started (not streamed)
        case K::kStarting:
        case K::kStuck:   // an unload or restart that could not end the engine
            return {503, error_json(f.what, "server_error")};
        case K::kGone:
        case K::kOther: break;
    }
    return {0, nullptr, std::nullopt, "", {{"outcome", "disconnected"}}};
}

/// POST /v1/media: a picture's or video's bytes (the body as it is), kept so that requests name them by the answer's
/// "url" (lamina-media:<id>) in place of sending them again every turn
void post_media(Exchange& x) {
    const std::string& bytes = x.req.body;
    if (x.svc.vision == nullptr) {
        x.reply(400, error_json("this server reads no pictures or videos (it was started without the vision encoder), "
                                "so it keeps no uploads",
                                "invalid_request_error"));
        return;
    }
    try {
        x.reply(200, media_json(x.svc.vision->put_media(bytes), bytes.size()));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("an upload could not be kept: ") + e.what());
        x.reply(500, error_json(std::string("the upload could not be kept: ") + e.what(), "server_error"));
    }
}

/// POST /v1/media/check: whether a request would read a video, as it reads its last turn's: the body {"url",
/// "video_start"?, "video_end"?}, the video's URL and part as a request names them, answers {"object": "media", "url",
/// "bytes"} (the size of the file the server reads, where it reads one), else a 400 saying why, "code":
/// "media_unreadable" where the server does not read the file the URL names (none there, a path it may not read, an
/// upload it no longer has): a client then tries another way (a share's path, an upload), where any other refusal
/// (the part, the file's video) holds for every way
void post_media_check(Exchange& x, const json& req) {
    if (!jget(req, "url").is_string()) {
        x.reply(400, error_json("the body must be a JSON object with the video's \"url\" (and its part's "
                                "\"video_start\" and \"video_end\", seconds, where it names one)",
                                "invalid_request_error"));
        return;
    }
    json item = {{"type", "video"}, {"source", req["url"]}};
    copy_video_range(req, item);
    try {
        x.no_local_images(json::array({{{"role", "user"}, {"content", json::array({item})}}}));
        const std::shared_ptr<VideoJob> job = x.svc.plan_video_part(item, false, &x.watch_client());
        json out = {{"object", "media"}, {"url", req["url"]}};
        if (job->file != nullptr && job->file->bytes > 0) out["bytes"] = job->file->bytes;
        x.reply(200, out);
    } catch (const ClientGone&) {   // (nobody to answer)
    } catch (const MediaUnreadable& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error", "media_unreadable"));
    } catch (const std::invalid_argument& e) {
        x.reply(400, error_json(e.what(), "invalid_request_error"));
    } catch (const std::exception& e) {
        log_line(std::string("a video could not be checked: ") + e.what());
        x.reply(500, error_json(std::string("the video could not be checked: ") + e.what(), "server_error"));
    }
}

// ---- the controls: what they refuse, do_post answers
std::string unload_now(Exchange& x) {   // gives the GPU back between requests; the result's name, "busy" where one runs
    const double wait_s = unload_wait(x.param("wait"), Service::kUnloadWaitS);
    return unload_result_name(wait_s ? x.svc.unload_waiting(wait_s) : x.svc.unload());
}

void post_unload(Exchange& x) {
    const std::string result = unload_now(x);
    x.reply(result == unload_result_name(UnloadResult::kBusy) ? 409 : 200, {{"status", result}});
}

void post_load(Exchange& x) {   // now, ahead of a request
    x.svc.load();
    x.reply(200, {{"status", "loaded"}});
}

/// POST /v1/load and /v1/unload: a control's result with the server's status, a 409 while requests run or wait
void post_v1_control(Exchange& x, const json& req, bool load) {
    if (const json& model = jget(req, "model"); !model.is_null() && model != x.svc.model) {
        x.reply(404, error_json("model not found"));
        return;
    }
    const std::string busy = unload_result_name(UnloadResult::kBusy);
    const std::string result = !load ? unload_now(x) : x.svc.load_idle() ? "loaded" : busy;
    if (result == busy) throw ModelBusy("a request is running or queued");
    json out = {{"status", result}};
    const json st = x.svc.v1_status();
    for (auto it = st.begin(); it != st.end(); ++it) out[it.key()] = it.value();
    x.reply(200, out);
}

void post_lora(Exchange& x) {   // llama.cpp's: [{"id": N, "scale": X}, ...], the adapters left out at 0
    json scales;
    std::string err;
    if (!py_loads(x.req.body.empty() ? "[]" : x.req.body, scales, &err)) throw RequestError(err);
    x.svc.set_lora(scales);
    x.reply(200, {{"success", true}});
}

/// a POST route, and what do_post does before it
struct PostRoute {
    void (*run)(const std::shared_ptr<Exchange>& x, json body);   ///< `body`: the JSON object it holds (`object`)
    const char* own = nullptr;   ///< what Lamina's own page alone may do there (own_page's words); null: any page that
                                 ///< may use the API
    bool object = true;          ///< the body is a JSON object (else read by the route, or not at all)
    bool control = false;        ///< its body is small
    bool recorded = false;       ///< the request monitor keeps it
    bool admitted = false;       ///< it counts against the inference admission limit
};

const std::map<std::string, PostRoute>& post_routes() {
    using X = const std::shared_ptr<Exchange>&;
    constexpr const char* kLoads = "the model can be loaded or unloaded";
    static const std::map<std::string, PostRoute> routes = {
        {"/v1/chat/completions",
         {.run = [](X x, json b) { post_openai(x, std::move(b)); }, .recorded = true, .admitted = true}},
        {"/v1/messages",
         {.run = [](X x, json b) { post_anthropic(x, std::move(b)); }, .recorded = true, .admitted = true}},
        {"/v1/responses",
         {.run = [](X x, json b) { post_responses(x, std::move(b)); }, .recorded = true, .admitted = true}},
        {"/v1/choose", {.run = [](X x, json b) { post_choose(*x, b); }, .recorded = true}},
        {"/v1/messages/count_tokens", {.run = [](X x, json b) { post_count_tokens(*x, std::move(b)); }}},
        {"/tokenize", {.run = [](X x, json b) { post_tokenize(*x, b); }}},
        {"/detokenize", {.run = [](X x, json b) { post_detokenize(*x, b); }}},
        {"/apply-template", {.run = [](X x, json b) { post_apply_template(*x, std::move(b)); }}},
        {"/v1/images/generations", {.run = [](X x, json b) { post_images(*x, b); }}},
        {"/v1/media", {.run = [](X x, json) { post_media(*x); }, .object = false}},
        {"/v1/media/check", {.run = [](X x, json b) { post_media_check(*x, b); }}},
        // they change what every client gets
        {"/settings", {.run = [](X x, json b) { post_settings(*x, b); }, .own = "settings can be changed"}},
        {"/config", {.run = [](X x, json b) { post_config(*x, b); }, .own = "the run config can be changed"}},
        {"/lora-adapters",
         {.run = [](X x, json) { post_lora(*x); },
          .own = "the LoRA adapters' scales can be set",
          .object = false,
          .control = true}},
        // (else a plain form POST from any site unloads the model)
        {"/load", {.run = [](X x, json) { post_load(*x); }, .own = kLoads, .object = false, .control = true}},
        {"/unload", {.run = [](X x, json) { post_unload(*x); }, .own = kLoads, .object = false, .control = true}},
        {"/v1/load", {.run = [](X x, json b) { post_v1_control(*x, b, true); }, .own = kLoads}},
        {"/v1/unload", {.run = [](X x, json b) { post_v1_control(*x, b, false); }, .own = kLoads}},
    };
    return routes;
}

/// a place under the inference admission limit (given back by finish()); false: refused, and answered
bool admit(Exchange& x) {
    const std::optional<bool> free = x.svc.reserve_inference();
    x.reserved = free.value_or(false);
    if (!free) {
        x.fail(server_error_answer(server_stopping(), x.path));
    } else if (!*free) {
        const char* const why = "the inference admission limit is full; retry later";
        const char* const code = "admission_full";
        x.reply(429,
                x.path == "/v1/responses" ? responses::error_body(why, "server_error", nullptr, code)
                                          : error_json(why, "rate_limit_error", code),
                json::object(), 1);
    }
    return x.reserved;
}

void run_post(const std::shared_ptr<Exchange>& xp) {
    Exchange& x = *xp;
    const auto it = post_routes().find(x.path);
    if (it == post_routes().end()) {
        if (x.foreign_page()) return;
        x.reply(404, starts_with(x.path, "/v1/responses/")   // retrieve/delete/cancel/compact: nothing is stored
                         ? responses::error_body("this server keeps no responses (stateless); send the whole "
                                                 "conversation to POST /v1/responses",
                                                 "invalid_request_error", nullptr, "not_found")
                         : error_json("not found"));
        return;
    }
    const PostRoute& route = it->second;
    if (route.control && !x.control_body()) return;
    if (route.own != nullptr ? !x.own_page(route.own) : x.foreign_page(route.object)) return;
    if (route.admitted && !admit(x)) return;
    json body;
    if (route.object) {
        std::string err;
        if (!py_loads(x.req.body.empty() ? "{}" : x.req.body, body, &err)) throw RequestError(err);
        if (!body.is_object()) throw RequestError("send a JSON object");
    }
    if (route.recorded) x.record = x.svc.begin_request(x.path, body);
    route.run(xp, std::move(body));
}

}   // namespace

void do_post(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res) {
    const auto x = std::make_shared<Exchange>(svc, server, req, res);
    if (!x->authorized()) return;
    if (const auto at = kV1V1.find(x->path); at != kV1V1.end()) x->path = at->second;
    try {
        run_post(x);
    } catch (...) {
        const Failure f = x->failure();
        if (f.kind == Failure::Kind::kOther || (f.kind == Failure::Kind::kMalformed && x->streaming)) throw;
        x->fail(server_error_answer(f, x->path));
    }
}

}   // namespace lamina
