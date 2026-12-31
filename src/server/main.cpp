// src/server/main.cpp - lamina: the OpenAI, Anthropic and Responses APIs and the web app in front of the engine,
// which runs on a thread of this process (upstream's main, serve/server.py), and the commands that check and measure
// it.
//
//   lamina serve -m MODEL.gguf                      a model file, its config built from the preset for it
//   lamina serve --config FILE                      the model a run config names
//   lamina serve --engine mock --tokenizer <gguf>   a scripted engine (the tests')
//   lamina check -m MODEL.gguf                      this PC and the model, nothing loaded (model_check.hpp)
//   lamina check -m URL | FOLDER                    the models there, by their headers (remote_model.hpp)
//   lamina bench -m MODEL.gguf                      the model measured through this server's API (bench.hpp)
//   lamina write-config FILE -m MODEL.gguf          the config the command line runs, written
#include "bench.hpp"
#include "config.hpp"
#include "engine.hpp"
#include "family.hpp"
#include "frontend.hpp"
#include "http_server.hpp"
#include "images.hpp"
#include "keepawake.hpp"
#include "log.hpp"
#include "mcp.hpp"
#include "model_config.hpp"
#include "net.hpp"
#include "params.hpp"
#include "process.hpp"
#include "prometheus.hpp"
#include "remote_model.hpp"
#include "runconfig.hpp"
#include "service.hpp"
#include "telemetry.hpp"
#include "vision.hpp"

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/engine.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

using namespace lamina;

namespace {
constexpr double kCancelledDrainS = 5;   // a drain's cancelled requests (or a stop's at once) ending

// a config or a command line that asks for replicas (an engine on each group of the cards) is refused
constexpr const char* kOneEngine = "replicas are no longer supported, a server runs one engine";

std::atomic<int> g_stops{0};           // stop requests so far (a second Ctrl+C ends the engine at once)
std::atomic<bool> g_finished{false};   // the clean stop is over (a Windows console event waits for it)

void request_stop() {
    if (g_stops.fetch_add(1) >= 1) std::_Exit(kExitInterrupted);   // no waiting for the engine to free its memory
}

#ifdef _WIN32
// a clean stop's time after the console closes: the system ends the process soon after
constexpr auto kConsoleCloseWait = std::chrono::milliseconds(4500);

BOOL WINAPI on_console(DWORD event) {
    switch (event) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT: request_stop(); return TRUE;
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            request_stop();
            for (const auto until = std::chrono::steady_clock::now() + kConsoleCloseWait;
                 !g_finished && std::chrono::steady_clock::now() < until;)
                Sleep(100);
            return TRUE;
        default: return FALSE;
    }
}
#else
void on_signal(int) { request_stop(); }
#endif

void install_stop_handlers() {
    // every ordinary way of being asked to stop takes Ctrl+C's path (QUIT to the engine, then exit), installed before
    // anything slow starts
#ifdef _WIN32
    SetConsoleCtrlHandler(on_console, TRUE);
#else
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    struct sigaction old{};
    sigaction(SIGHUP, nullptr, &old);
    if (old.sa_handler != SIG_IGN) std::signal(SIGHUP, on_signal);   // nohup: a hangup ignored at start stays ignored
    std::signal(SIGPIPE, SIG_IGN);   // a write to a program that has ended fails instead (an MCP server's stdin)
#endif
}

std::string g_command;   // the command line's command ("": none yet)

void say_usage_error(const std::string& msg) {
    say_err("usage: " + command_usage(g_command) + " (lamina " + (g_command.empty() ? "help" : g_command + " --help") +
            " lists them)");
    say_err("lamina: error: " + msg);
}

/// a command line or a config lamina refuses: main says it under the command's usage line, exit code 2 (no
/// std::exception, which a step's own catch would take for its failure)
struct UsageError {
    std::string message;
};
[[noreturn]] void usage_error(const std::string& msg) { throw UsageError{msg}; }

void open_browser(const std::string& url) {
#ifdef _WIN32
    ShellExecuteW(nullptr, L"open", widen(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
    try {
        SpawnOptions o;
        o.args = {"xdg-open", url};
        o.in = SpawnOptions::null;
        o.out = SpawnOptions::null;
        o.err = SpawnOptions::null;
        o.contain = false;
        Process p(o);
        p.wait(-1);
    } catch (const std::exception&) {}
#endif
}

long self_pid() {
#ifdef _WIN32
    return (long) GetCurrentProcessId();
#else
    return (long) getpid();
#endif
}

/// a file removed when it goes out of scope, however the run ends (bench's copy of the expert profile, which the
/// engine saves into at its close: declared before the engine, so removed after it)
struct RemovedAtEnd {
    std::string path;
    RemovedAtEnd() = default;
    RemovedAtEnd(const RemovedAtEnd&) = delete;
    RemovedAtEnd& operator=(const RemovedAtEnd&) = delete;
    ~RemovedAtEnd() {
        if (path.empty()) return;
        std::error_code ec;
        std::filesystem::remove(u8_path(path), ec);
    }
};

std::string server_names(const McpHub& hub) {
    std::string out;
    for (const auto& srv : hub.servers) out += (out.empty() ? "" : ", ") + srv->name;
    return out;
}

/// "k=v, ..." as Python prints a dict's items
std::string items(const json& d) {
    std::string out;
    for (auto it = d.begin(); it != d.end(); ++it)
        out += (out.empty() ? "" : ", ") + it.key() + "=" +
               (it.value().is_string() ? it.value().get<std::string>() : py_repr_value(it.value()));
    return out;
}

/// the command line's engine options as the engine's own parser reads them, for the family of the config's model:
/// false when it refuses one (said, the engine's line above it)
bool engine_options_ok(const json& cfg, const std::vector<EngineOption>& opts) {
    std::vector<std::string> args{"--native", model_file(cfg)};
    for (const EngineOption& o : opts) args.insert(args.end(), o.begin(), o.end());
    if (engine_takes(args)) return true;
    log_err("the engine of this model does not take an option of the command line (above)");
    return false;
}

/// -m: the GPU the engine runs on, as the args name it now (an engine option may have named another)
void say_main_gpu(const json& cfg, const std::vector<GpuInfo>& gpus) {
    const std::vector<int> on = engine_gpus(cfg, gpus, "");
    for (const GpuInfo& g : gpus)
        if (!on.empty() && g.index == on.front())
            log_line("it runs on GPU " + std::to_string(g.index) + ", " + g.name + " (--gpu names another)");
}

/// a model the file or the command line names for a config with its own engine options: in place of their --native,
/// and of the vision section's model
void use_model(json& cfg, const std::string& model) {
    json args = jget(cfg, "args").is_array() ? cfg["args"] : json::array();
    bool named = false;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--native") {
            args[i + 1] = model;
            named = true;
        }
    if (!named) {
        args.push_back("--native");
        args.push_back(model);
    }
    cfg["args"] = std::move(args);
    if (jget(cfg, "vision").is_object()) cfg["vision"]["model"] = model;
}

/// the pictures as the merged settings have them: "vision" false (--no-mmproj) takes --vision out of the engine's args;
/// a section that names no model file reads the model's, one without a projector is refused
void settle_vision(json& cfg) {
    const json& v = jget(cfg, "vision");
    if (v.is_object()) {
        if (jstr(v, "mmproj").empty())
            usage_error("the vision section (--vision-*) names no image projector: --mmproj FILE, or --no-mmproj");
        if (jstr(v, "model").empty()) cfg["vision"]["model"] = model_file(cfg);
        return;
    }
    if (!cfg.contains("vision") || !jget(cfg, "args").is_array()) return;
    json args = json::array();
    for (const auto& x : cfg["args"])
        if (x != "--vision") args.push_back(x);
    cfg["args"] = std::move(args);
}

/// Why the image encoder cannot borrow the engine's VRAM for its pictures (the vision section's "lend"), "" when it
/// can: the loan is memory of an engine in this process, on a card the engine works on (Flash-Next lends a card's
/// expert cache, the main GPU's or a tier's; Hy4-flash and Inkling 2 their main GPU's slots; the others VRAM they
/// leave free or a part of their weights, EncoderLoan).  `arch`: the model's ("": not read).
std::string no_lending(const json& cfg, const std::string& arch, std::vector<GpuInfo>& gpus) {
    const json& v = jget(cfg, "vision");
    if (!truthy(jget(v, "gpu"))) return "the encoder runs on the CPU";
    const json& dev = jget(v, "cuda_device");
    if (dev.is_null()) return "";
    if (gpus.empty()) gpus = nvidia_gpus();
    const std::vector<int> on = engine_gpus(cfg, gpus, arch);
    const int card = find_gpu(dev.is_string() ? dev.get<std::string>() : py_dumps(dev), gpus);
    if (card < 0 || on.empty()) return "";   // (nvidia-smi lists nothing: the engine answers when asked)
    if (std::find(on.begin(), on.end(), card) == on.end()) return "the engine does not work on the encoder's card";
    if (const char* why = lamina::family_facts(arch).lends_main_only; *why != '\0' && card != on.front()) return why;
    return "";
}

/// a vision section that asks for a GPU and names none: the card pick_vision_gpu chooses, by its UUID, said in the
/// window (the encoder would otherwise take CUDA's first); one that names its card by nvidia-smi's number: that
/// card's UUID (the encoder finds its card among this process's CUDA devices, whose order is another).  With
/// "lend", a section that names no card gets the engine's main GPU, where every engine lends, and one without it does
/// where the PC has no other card; for one that names its
/// card `lend_no` is why the engine cannot lend there (no_lending; "": it can), and the encoder then keeps its VRAM
/// on that card.  `tell`: the card picked said (not where check's pictures line names it).
void settle_vision_gpu(json& cfg, std::vector<GpuInfo>& gpus, const std::string& arch, std::string& lend_no,
                       bool tell = true) {
    lend_no.clear();
    // "gpu" naming a card (a name, a UUID's start, a PCI bus id, a number): the encoder on it, by its UUID
    if (const json& g = jget(jget(cfg, "vision"), "gpu"); g.is_string() && !strip(g.get<std::string>()).empty()) {
        if (gpus.empty()) gpus = nvidia_gpus();
        std::string why;
        const int i = find_gpu(g.get<std::string>(), gpus, &why);
        if (i < 0) usage_error("vision.gpu " + g.get<std::string>() + ": " + why);
        for (const GpuInfo& x : gpus)
            if (x.index == i) cfg["vision"]["cuda_device"] = x.uuid;
        cfg["vision"]["gpu"] = true;
    }
    const json& v = jget(cfg, "vision");
    const json& dev = jget(v, "cuda_device");
    const bool named = !dev.is_null() && !(dev.is_string() && strip(dev.get<std::string>()).empty());
    if (!v.is_object() || !truthy(jget(v, "gpu"))) return;
    const bool lend_asked = truthy(jget(v, "lend"));
    if (named) {
        const std::string spec(strip(dev.is_string() ? dev.get<std::string>() : py_dumps(dev)));
        if (const std::optional<int> k = lamina::core::card_number(spec)) {
            if (gpus.empty()) gpus = nvidia_gpus();
            for (const GpuInfo& g : gpus)
                if (g.index == *k && !g.uuid.empty()) cfg["vision"]["cuda_device"] = g.uuid;
        }
        if (lend_asked) lend_no = no_lending(cfg, arch, gpus);
        return;
    }
    if (gpus.empty()) gpus = nvidia_gpus();
    const std::vector<int> engine = engine_gpus(cfg, gpus, arch);
    // "lend": the engine's main GPU, where every engine lends; without it a card beside that one, or where there is
    // none that GPU, which then lends unless the section says no
    const int main_gpu = engine.empty() ? -1 : engine.front();
    const int pick = lend_asked && main_gpu >= 0 ? main_gpu : pick_vision_gpu(gpus, main_gpu);
    const bool lend = pick == main_gpu && (lend_asked || !v.contains("lend"));
    if (lend) cfg["vision"]["lend"] = true;
    for (const GpuInfo& g : gpus)
        if (g.index == pick) {
            cfg["vision"]["cuda_device"] = g.uuid;
            if (tell)
                log_line("the image encoder on GPU " + std::to_string(g.index) + ", " + g.name +
                         (lend ? ", the engine's main one, which lends it VRAM for a picture" : "") +
                         " (--vision-cuda-device names another)");
        }
}

/// a line on the console as say() writes it, past a SayRedirect
void print_line(std::FILE* f, std::string_view text) {
    std::fwrite(text.data(), 1, text.size(), f);
    if (text.empty() || text.back() != '\n') std::fputc('\n', f);
    std::fflush(f);
}

/// what check -m URL read: the URL, the commit, the files and bytes, the time
std::string remote_read(const RemoteModels& r) {
    char secs[32];
    std::snprintf(secs, sizeof secs, "%.1f", r.seconds);
    char mb[32];
    std::snprintf(mb, sizeof mb, "%.1f", (double) r.copies->bytes_read() / 1e6);
    const size_t files = r.copies->files_read();
    return r.listing.url + (r.listing.commit.empty() ? "" : " at commit " + r.listing.commit.substr(0, 12)) +
           ": the headers of " + std::to_string(files) + (files == 1 ? " file, " : " files, ") + mb + " MB, read in " +
           secs + " s";
}

/// where a run config's settings come from
struct RunSources {
    bool from_preset = false;   // -m, or a config's "model" when it has no "args": the preset's config under the rest
    std::string model;          // the model's file (-m's, the file's, a download's copy)
    std::string mmproj;         // the vision section's projector ("": the one beside the model)
    bool no_mmproj = false;     // --no-mmproj
    std::string written;        // the config file that describes the run: what it writes goes beside it
    std::vector<int> allowed_gpus;                       // --gpu: the cards the engine sees
    const json* file = nullptr;                          // the config file's settings
    const json* settings = nullptr;                      // the command line's
    const std::vector<EngineOption>* engine = nullptr;   // the command line's engine options
};

/// what a start, a check or write-config runs
struct RunConfig {
    json cfg = json::object();
    std::string model_arch;                 // the preset's model's general.architecture
    std::vector<std::string> preset_keys;   // its keys, which write-config renews
    std::vector<std::string> notes;         // the preset's lines for the window: the model, the pictures, the log
    json preset_base = json::object();      // the preset's settings, under the file's (the Settings view compares)
    bool options_ok = true;                 // the engine of this model takes the command line's options (else said)
};

/// Whether the run names a PLE table's file (--ple-gguf: the command line's, the config file's or the settings' args)
bool names_ple_table(const RunSources& s) {
    for (const EngineOption& o : *s.engine)
        if (!o.empty() && o[0] == "--ple-gguf") return true;
    for (const json* j : {s.file, s.settings})
        if (j != nullptr)
            for (const std::string& a : config_args(*j))
                if (a == "--ple-gguf") return true;
    return false;
}

/// a run config: the preset's (from_preset), the file's settings over it, the command line's over both; its args in
/// one form; the command line's engine options in place of the preset's or the config's, read as the engine reads them;
/// the vision section settled. ConfigError
RunConfig build_run_config(const RunSources& s, std::vector<GpuInfo>& gpus) {
    RunConfig rc;
    json& cfg = rc.cfg;
    if (s.from_preset) {
        ModelOptions mo;
        mo.model = s.model;
        mo.no_mmproj = s.no_mmproj;
        mo.mmproj = s.mmproj;
        mo.written = s.written;
        mo.allowed_gpus = s.allowed_gpus;
        mo.table_apart = names_ple_table(s);
        ModelConfig mc = config_from_model(mo, gpus);
        cfg = std::move(mc.cfg);
        rc.preset_base = cfg;
        rc.model_arch = mc.model.arch;
        rc.preset_keys = std::move(mc.preset_keys);
        rc.notes = std::move(mc.notes);
    }
    merge_settings(cfg, *s.file);
    merge_settings(cfg, *s.settings);
    // -m with "gpu" numbers (the cards it may use): the preset's cards as config_from_model picked them among those
    if (s.from_preset && !gpu_list(cfg).empty() && gpu_cards(rc.preset_base)) cfg["gpu"] = rc.preset_base["gpu"];
    if (!s.from_preset && !s.model.empty()) use_model(cfg, s.model);
    split_joined_args(cfg);
    lift_reasoning_effort_arg(cfg);
    if (!s.engine->empty()) {
        apply_engine_options(cfg, *s.engine);
        rc.options_ok = engine_options_ok(cfg, *s.engine);
        if (!rc.options_ok) return rc;
    }
    settle_vision(cfg);
    return rc;
}

/// write-config: the run config in the form a config is written in now (its cards, its options past the engine's
/// defaults, an object; an earlier file kept as <path>.bak), and the draft layer or the drafter as a start would find
/// them said; the exit code
int write_config_file(const std::string& path, const json& cfg, const RunConfig& rc) {
    json out;
    std::string arch = rc.model_arch;   // (a config's own args: its model file's)
    try {
        if (arch.empty()) arch = read_model(model_file(cfg), true).arch;
        out = modern_config(cfg, arch == "qwen4exp");
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    try {
        const std::vector<std::string> kept = write_config(path, out, rc.preset_keys);
        json probe = cfg;   // the draft layer, or the drafter, as a start would find it
        if (const std::string w = resolve_draft_layer(probe, arch); !w.empty()) say(w);
        if (const std::string w = resolve_drafter(probe, arch); !w.empty()) say(w);
        log_line(
            "wrote " + path +
            (kept.empty() ? "" : " (kept from the earlier file, now " + path + ".bak: " + joined(kept, ", ") + ")") +
            "; start it with  lamina serve --config " + path);
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    return 0;
}

std::string folder_of(const std::string& path) {
    const size_t cut = path.rfind('/');
    return cut == std::string::npos ? std::string() : path.substr(0, cut);
}

/// GB, MB under one, KB under one of those
std::string size_text(uint64_t b) {
    char buf[32];
    if (b >= 1000000000ull) std::snprintf(buf, sizeof buf, "%.1f GB", (double) b / 1e9);
    else if (b >= 1000000ull) std::snprintf(buf, sizeof buf, "%.1f MB", (double) b / 1e6);
    else std::snprintf(buf, sizeof buf, "%.1f KB", (double) b / 1e3);
    return buf;
}

/// What build_run_config takes of the settings: `file` and `settings` as they stand, `files` applied to their paths
RunSources run_sources(const std::string& model, bool from_preset, const json& given, const json& file,
                       const json& settings, const CommandLine& cl,
                       const std::function<std::string(const std::string&)>& files) {
    RunSources s;
    s.from_preset = from_preset;
    s.model = from_preset ? files(model) : model;
    const json& v = jget(given, "vision");
    s.no_mmproj = v.is_boolean() && !v.get<bool>();
    s.mmproj = v.is_object() ? files(jstr(v, "mmproj")) : "";
    s.written = !cl.write_config.empty() ? cl.write_config : cl.config;   // what a run writes goes beside it
    s.allowed_gpus = gpu_list(given);
    s.file = &file;
    s.settings = &settings;
    s.engine = &cl.engine;
    return s;
}

/// The files of a URL or a folder that holds several models, a row each: whether Lamina reads one, whether a model
/// would start here (its config built as -m builds one, with the file's and the command line's settings), and why not
class CheckTable {
public:
    CheckTable(const RemoteModels& r, const json& file_cfg, const json& given, const CommandLine& cl,
               std::vector<GpuInfo>& gpus)
        : r_(r), given_(given), cl_(cl), gpus_(gpus), pc_stops_(check_pc(gpus, false)), file_(file_cfg),
          settings_(cl.settings), from_preset_(!jget(file_cfg, "args").is_array()) {
        settings_.erase("model");   // (each row's own)
        file_.erase("model");
    }

    /// The rows, printed with the verdict; 0 when a model can start
    int run() {
        if (r_.copies != nullptr) say(remote_read(r_));
        for (const RemoteFound* f : r_.models()) rows_.push_back(model_row(*f));
        models_ = rows_.size();
        // the other GGUF files beside them: drafters, projectors, adapters, control vectors, Engram tables ...
        for (const RemoteFound& f : r_.found)
            if (f.kind != "model") rows_.push_back(other_row(f));
        std::sort(rows_.begin(), rows_.end(), [](const Row& a, const Row& b) { return a.path < b.path; });
        print_rows();
        return print_verdict();
    }

private:
    struct Row {
        std::string path, kind, arch;   // the file (a split model's first shard), what it is, its architecture
        size_t shards = 0;
        uint64_t bytes = 0;
        std::string reads = "-";   // "yes", "no": the engine, the drafter's path or the image encoder reads it
        std::string here = "-";    // a model's: "can start", "would not start"
        std::vector<std::string> why = {};   // said with --verbose
        std::string local = {};              // its copy here; "": none
    };
    struct ReadModel {
        std::string arch, local, path;
    };

    /// A row of the file's name, size and general.architecture
    Row row_of(const RemoteFound& f, const std::string& kind) const {
        Row row{f.model.path, kind, "-", f.model.shards.size(), f.model.bytes};
        row.local = r_.local(f.model.path);
        if (row.local.empty()) return row;
        try {
            const GgufFile g(row.local);
            const MetaValue* a = g.get("general.architecture");
            if (a != nullptr && a->type == MetaType::STRING && !a->s.empty()) row.arch = a->s;
        } catch (const std::exception&) {}
        return row;
    }

    /// What the check of the model's copy says; an option of the command line its engine does not take is a stop
    ModelCheck check_copy(const std::string& local) {
        // the model's lines: none, its verdict in the row (an error's line, a usage error's before it exits, said)
        const SayRedirect quiet([](std::string_view text, bool err) {
            if (err) print_line(stderr, text);
        });
        ModelCheck mc;
        try {
            const auto as_given = [](const std::string& path) { return path; };
            RunConfig rc =
                build_run_config(run_sources(local, from_preset_, given_, file_, settings_, cl_, as_given), gpus_);
            if (!rc.options_ok) {
                mc.stops.push_back("the engine of this model does not take an option of the command line");
                return mc;
            }
            std::string lend_no;
            settle_vision_gpu(rc.cfg, gpus_, read_model(local).arch, lend_no, false);
            mc = check_model(rc.cfg, gpus_);
        } catch (const std::exception& e) {   // (ConfigError: a model no preset is for, one the guard refuses)
            mc.refused = e.what();
        }
        return mc;
    }

    Row model_row(const RemoteFound& f) {
        Row row = row_of(f, "model");
        const auto plain = [&](std::string why) {   // without the copy's path before it, the download's paths in it
            if (!row.local.empty() && starts_with(why, row.local + ": ")) why = why.substr(row.local.size() + 2);
            return shown_remote(r_, why);
        };
        row.reads = "no";
        if (!f.error.empty() || row.local.empty()) {
            row.why.push_back(plain(f.error.empty() ? "not read" : f.error));
            return row;
        }
        const ModelCheck mc = check_copy(row.local);
        row.why = f.notes;
        if (!mc.refused.empty()) {
            row.why.push_back(plain(mc.refused));
            return row;
        }
        row.reads = "yes";
        try {   // which projectors are made for it, and beside it; its LoRAs
            widths_.insert(read_model(row.local).n_embd);
        } catch (const std::exception&) {}
        read_.push_back({row.arch, row.local, row.path});
        folders_.insert(folder_of(row.path));
        const bool starts = mc.stops.empty() && pc_stops_.empty();
        row.here = starts ? "can start" : "would not start";
        can_ += starts;
        for (const std::string& s : mc.stops) row.why.push_back(plain(s));
        return row;
    }

    /// The models a projector `width` values wide in `folder` is made for
    std::string projector_for(int64_t width, const std::string& folder) const {
        const std::string wide = std::to_string(width) + " wide";
        if (widths_.empty()) return "made for a model " + wide;
        if (widths_.count(width) == 0) {
            std::vector<std::string> list;
            for (const int64_t each : widths_) list.push_back(std::to_string(each));
            return "made for another model, " + wide + "; these are " + joined(list, ", ");
        }
        return (widths_.size() == 1 ? std::string("made for these models") : "made for the models " + wide) +
               (folders_.count(folder) == 0 ? "; in no model's folder: pictures take one beside the model" : "");
    }

    /// An adapter against a model here of its architecture: the message, or the model added to `what`
    std::string lora_problem(const Row& row, std::string& what) const {
        const auto m = std::find_if(read_.begin(), read_.end(), [&](const ReadModel& x) { return x.arch == row.arch; });
        if (m == read_.end()) return "";
        try {
            const GgufModel model = GgufModel::open(m->local);
            const std::string problem = core::lora_file_problem(GgufFile(row.local), &model);
            if (!problem.empty()) return "for " + m->path + ": " + problem;
            what += "; made for " + m->path;
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    /// A file that is no model: what it is, how Lamina reads it or why not
    Row other_row(const RemoteFound& f) const {
        Row row = row_of(f, f.kind);
        std::string what = f.what, problem = f.problem, use = f.use;
        if (f.kind == "drafter") {   // (its architecture is the row's own column: "DFly drafter")
            if (const std::string tail = ", architecture " + row.arch; ends_with(what, tail)) {
                what.resize(what.size() - tail.size());
                if (what.find("drafter") == std::string::npos) what += " drafter";
            }
        } else if (f.kind == "projector") {   // the image encoder's verdict, and the models it is made for
            int64_t width = 0;
            if (row.local.empty()) problem = f.error.empty() ? "not read" : f.error;
            else problem = projector_check(row.local, &width);
            if (problem.empty()) {
                what = projector_for(width, folder_of(row.path));
                use.clear();
            }
        } else if (f.kind == "LoRA" && problem.empty() && !row.local.empty()) {
            problem = lora_problem(row, what);
        }
        for (const char* judged : {"drafter", "projector", "LoRA", "control vector", "engram"})
            if (f.kind == judged) row.reads = problem.empty() ? "yes" : "no";
        if (!problem.empty()) what += "; Lamina does not read it: " + problem;
        else if (!use.empty()) what += "; Lamina reads it: " + use;
        row.why = {what};
        row.why.insert(row.why.end(), f.notes.begin(), f.notes.end());
        return row;
    }

    /// The table, a file a row, an empty line before and after it
    void print_rows() const {
        const auto pad = [](std::string s, size_t n) {
            if (s.size() < n) s.append(n - s.size(), ' ');
            return s;
        };
        const Row head{"file", "kind", "architecture", 0, 0, "Lamina", "this PC"};
        size_t w_path = head.path.size(), w_kind = head.kind.size(), w_arch = head.arch.size(),
               w_here = head.here.size();
        for (const Row& row : rows_) {
            w_path = std::max(w_path, row.path.size());
            w_kind = std::max(w_kind, row.kind.size());
            w_arch = std::max(w_arch, row.arch.size());
            w_here = std::max(w_here, row.here.size());
        }
        const auto line = [&](const Row& row, const std::string& shards, const std::string& size) {
            constexpr size_t kShards = 6;   // "shards"
            say("  " + pad(row.path, w_path) + "  " + pad(row.kind, w_kind) + "  " + pad(row.reads, head.reads.size()) +
                "  " + pad(row.here, w_here) + "  " + pad(row.arch, w_arch) + "  " +
                std::string(kShards - std::min(kShards, shards.size()), ' ') + shards + "  " + size);
        };
        say("");
        line(head, "shards", "size");
        for (const Row& row : rows_) {
            line(row, std::to_string(row.shards), size_text(row.bytes));
            if (cl_.verbose)
                for (const std::string& y : row.why) say("      " + y);
        }
        say("");
    }

    /// What --verbose would add, as a sentence
    std::string more() const {
        if (cl_.verbose) return "";
        const auto untold = [&](bool model) {
            return std::any_of(rows_.begin(), rows_.end(),
                               [&](const Row& row) { return (row.kind == "model") == model && !row.why.empty(); });
        };
        const bool models = untold(true), files = untold(false);
        if (models && files) return " --verbose says why the rest cannot, and what the other files are.";
        if (models) return " --verbose says why the rest cannot.";
        if (!files) return "";
        return models_ == 0 ? " --verbose says what each is." : " --verbose says what the other files are.";
    }

    int print_verdict() const {
        if (models_ == 0) {   // the files a model is run with: 0 where Lamina reads one
            const bool any = std::any_of(rows_.begin(), rows_.end(), [](const Row& row) { return row.reads == "yes"; });
            say(std::string("No model here; Lamina reads ") +
                (any ? "the files marked yes beside one." : "none of these files.") + more());
            return any ? 0 : 1;
        }
        if (!pc_stops_.empty()) {
            say("This PC would start none of them:");
            for (const std::string& s : pc_stops_) say("  - " + s);
        } else {
            const bool url = r_.copies != nullptr;
            say(std::to_string(can_) + " of the " + std::to_string(models_) + " models can start" +
                (url ? " once downloaded." : ".") + more() + " lamina check -m <a model's " + (url ? "URL" : "file") +
                "> says more of one.");
        }
        return can_ > 0 ? 0 : 1;
    }

    const RemoteModels& r_;
    const json& given_;
    const CommandLine& cl_;
    std::vector<GpuInfo>& gpus_;
    const std::vector<std::string> pc_stops_;   // (said in the verdict alone)
    json file_, settings_;
    const bool from_preset_;
    std::vector<Row> rows_;
    size_t models_ = 0, can_ = 0;
    std::set<int64_t> widths_;        // of the models the engine reads
    std::set<std::string> folders_;   // ... their folders
    std::vector<ReadModel> read_;
};

// ============================================================================================ a run's steps
/// lamina's end after what ended it was said: run() returns its code
struct Exit {
    int code;
};

/// the answers before a command line is read: the commands (none given too), a command's options, the version;
/// else the command named, for the usage line before an error of its command line
std::optional<int> answer_early(int argc, char** argv) {
    const std::string first = argc > 1 ? argv[1] : "help";
    if (first == "help" || first == "-h" || first == "--help") {
        const std::string of = argc > 2 ? argv[2] : "";
        if (of.empty()) {
            std::fputs(commands_help().c_str(), stdout);
            return 0;
        }
        if (of != "serve" && of != "check" && of != "bench" && of != "write-config")
            usage_error("help " + of + ": '" + of + "' is no command with options");
        std::fputs(command_help(of).c_str(), stdout);
        return 0;
    }
    if (first == "version" || first == "-v" || first == "--version") {
        std::fputs(LAMINA_VERSION "\n", stdout);
        return 0;
    }
    for (const Command& c : kCommands)
        if (c.name == first) g_command = first;
    return std::nullopt;
}

/// bench's options from the command line, and the command its report names
bench::Options bench_options(const CommandLine& cl) {
    bench::Options o;
    o.runs = cl.bench_runs;
    o.clients = cl.bench_clients;
    o.long_prompt = cl.bench_long;
    o.think = cl.bench_think;
    o.out = cl.bench_out;
    o.compare = cl.bench_compare.empty() ? "" : cl.bench_compare[0];
    o.command = !cl.bench_url.empty() ? "lamina bench --url " + cl.bench_url : "lamina bench";
    if (cl.bench_clients > 0) o.command += " --clients " + std::to_string(cl.bench_clients);
    if (cl.bench_long) o.command += " --long";
    if (cl.bench_think) o.command += " --think";
    if (cl.bench_runs != 3) o.command += " --runs " + std::to_string(cl.bench_runs);
    return o;
}

/// the engine options the server sets itself: a usage error
void refuse_server_options(const std::vector<EngineOption>& engine) {
    for (const EngineOption& eo : engine) {
        if (eo[0] == "--replicas" || starts_with(eo[0], "--replica-") || eo[0] == "--no-replica-cpus")
            usage_error(eo[0] + ": " + kOneEngine +
                        "; for engines on other cards start a server for each, with its own "
                        "--gpu and --port");
        if (eo[0] == "--native") usage_error("--native: the model is -m MODEL.gguf, or the config's");
        if (eo[0] == "--serve") usage_error("--serve: the server runs the engine in serve mode itself");
        if (eo[0] == "--vision")
            usage_error("--vision: pictures come with a projector (--mmproj; with -m one beside the model, in a config "
                        "its \"vision\" section)");
    }
}

/// bench --url: a server that runs, measured from here (nothing is loaded here: the client alone)
int bench_attached(const CommandLine& cl, const bench::Options& o) {
    if (!cl.config.empty() || cl.settings.contains("model") || !cl.engine.empty())
        usage_error("--url measures a server that runs: no -m, --config or engine options with it");
    std::string url(rstrip_chars(cl.bench_url, "/"));
    const json given = cl.settings.contains("api_key") ? cl.settings["api_key"] : json(nullptr);
    const char* env_key = std::getenv("LAMINA_API_KEY");
    const std::vector<std::string> keys = key_list(truthy(given) ? given : json(env_key != nullptr ? env_key : ""));
    return bench::run({url, keys.empty() ? "" : keys[0]}, json(nullptr), o, "", 0, [] { return g_stops.load() > 0; });
}

/// the config file's settings (none: an empty object), its path made absolute first (before the change to its cwd),
/// its folder where its relative paths start (set_config_origin); the keys lamina does not read, said. Exit: a file it
/// cannot read, one that asks for replicas
json read_file_config(CommandLine& cl) {
    if (!cl.config.empty()) cl.config = u8_str(std::filesystem::absolute(u8_path(cl.config)));
    std::error_code ec;
    set_config_origin(cl.config.empty() ? std::filesystem::current_path(ec) : u8_path(cl.config).parent_path());
    json file_cfg = json::object();
    try {
        if (!cl.config.empty()) file_cfg = read_config(cl.config);
    } catch (const ConfigError& e) {
        log_err(e.what());
        throw Exit{1};
    }
    if (file_cfg.contains("replicas")) {   // refused, not run as one engine on every card of its "gpu"
        log_err(std::string("config \"replicas\": ") + kOneEngine +
                "; remove the key, and for engines on other "
                "cards start a server for each, with its own \"gpu\" and \"port\"");
        throw Exit{1};
    }
    for (const std::string& k : unknown_keys(file_cfg))
        log_line("the config's \"" + k + "\" is no key lamina reads (lamina serve --help lists them): ignored");
    return file_cfg;
}

/// What check -m found at a URL or in a folder. A table where it holds no model or several, or files beside the one
/// model that its report does not take up (a LoRA adapter, a control vector, an Engram table ...): its exit code. One
/// model: the settings' "model" its file
std::optional<int> check_found(const RemoteModels& r, CommandLine& cl, json& file_cfg, json& given,
                               std::vector<GpuInfo>& gpus) {
    const std::vector<const RemoteFound*> found = r.models();
    const bool others = std::any_of(r.found.begin(), r.found.end(), [](const RemoteFound& f) {
        return f.kind != "model" && f.kind != "projector" && f.kind != "drafter";
    });
    if (found.size() != 1 || others) return CheckTable(r, file_cfg, given, cl, gpus).run();
    const RemoteFound& one = *found.front();
    const std::string local = r.local(one.model.path);
    if (!one.error.empty() || local.empty())
        return check_report(nullptr, gpus, one.error.empty() ? one.model.path + ": not read" : one.error) ? 0 : 1;
    for (json* j : {&given, &cl.settings, &file_cfg})
        if (j->contains("model")) (*j)["model"] = local;
    return std::nullopt;
}

/// -m FOLDER, check's alone: the GGUF files in it, read where they are; the exit code, or none for one model's report
std::optional<int> read_folder(const std::string& dir, CommandLine& cl, json& file_cfg, json& given,
                               std::vector<GpuInfo>& gpus) {
    if (!cl.check)
        usage_error("-m " + dir + ": a folder: name a model's file in it (lamina check -m " + dir + " lists them)");
    gpus = nvidia_gpus();
    log_err("reading the GGUF files' headers in " + dir);
    try {
        return check_found(read_folder_models(dir), cl, file_cfg, given, gpus);
    } catch (const RemoteError& e) {
        return check_report(nullptr, gpus, e.what()) ? 0 : 1;
    }
}

/// -m URL, check's alone: the model's files' headers read into copies laid out as a download keeps them (the Hub's
/// listing at one commit, or the file the URL names); the exit code, or none for one model's report, its lines from
/// here with the download's paths (`lines`)
std::optional<int> read_url_models(const std::string& url, CommandLine& cl, json& file_cfg, json& given,
                                   std::vector<GpuInfo>& gpus, std::unique_ptr<RemoteModels>& remote,
                                   std::optional<SayRedirect>& lines) {
    if (!cl.check)
        usage_error("-m " + url +
                    ": a model at a URL is checked (lamina check -m URL), not run here: download its "
                    "files, then name the first one's path");
    gpus = nvidia_gpus();
    log_err("reading the GGUF files' headers at " + url);
    try {
        remote = std::make_unique<RemoteModels>(read_remote_models(url));
    } catch (const std::exception& e) {
        return check_report(nullptr, gpus, e.what()) ? 0 : 1;
    }
    const RemoteModels& r = *remote;
    if (const std::optional<int> answered = check_found(r, cl, file_cfg, given, gpus)) return answered;
    lines.emplace([&r](std::string_view text, bool err) { print_line(err ? stderr : stdout, shown_remote(r, text)); });
    say(remote_read(r) + "; below, <download> is the folder a download of it keeps its files in");
    return std::nullopt;
}

/// a run's checks before the minutes of loading, and the server's options from them: where the config's relative
/// paths start (its log's made absolute), the ready file, the drain's time, the queue, where it listens, its API key.
/// A usage error for a value out of its range; Exit (said) for a key that cannot be one
struct ServerOptions {
    std::string cfg_cwd;
    std::filesystem::path cfg_dir;
    bool cfg_chdir = false;   // the engine runs in cfg_dir: a config file's run, or a "cwd"
    std::string ready_path;
    std::optional<double> shutdown_timeout;
    json max_queue, queue_timeout;
    std::string host;
    int port = kDefaultPort;
    json api_key;
    bool loopback = true;
};

/// "ready_file": a file to make once the server answers, in a folder that is there ("": none asked for)
std::string ready_file(const json& cfg) {
    const std::string file = jstr(cfg, "ready_file");
    if (file.empty()) return "";
    const std::filesystem::path p = u8_path(file);
    std::error_code ec;
    if (!p.is_absolute()) usage_error("ready_file (--ready-file) must be an absolute path");
    if (!std::filesystem::is_directory(p.parent_path(), ec))
        usage_error("ready_file (--ready-file): its folder must exist");
    if (std::filesystem::exists(std::filesystem::symlink_status(p, ec)))
        usage_error("ready_file (--ready-file) already exists; verify and remove a stale file before reuse");
    return file;
}

/// "shutdown_timeout", "max_queue" and "queue_timeout" into `so`
void read_limits(const json& cfg, ServerOptions& so) {
    const auto seconds = [](const json& v, double lo, double hi) {   // (a NaN is in no range)
        return v.is_number() && v.get<double>() >= lo && v.get<double>() <= hi;
    };
    if (const json& st = jget(cfg, "shutdown_timeout"); !st.is_null()) {
        if (!seconds(st, 0, kShutdownTimeoutMaxS))
            usage_error("shutdown_timeout (--shutdown-timeout) must be in 0.." + std::to_string(kShutdownTimeoutMaxS) +
                        " seconds");
        so.shutdown_timeout = st.get<double>();
    }
    so.max_queue = jget(cfg, "max_queue");
    if (const json& n = so.max_queue;
        !n.is_null() && (!n.is_number_integer() || n.get<int64_t>() < 0 || n.get<int64_t>() > kMaxQueueMax))
        usage_error("max_queue (--max-queue) must be a whole number in 0.." + std::to_string(kMaxQueueMax));
    so.queue_timeout = jget(cfg, "queue_timeout");
    if (so.queue_timeout.is_null()) return;
    if (!seconds(so.queue_timeout, kQueueTimeoutMinS, kQueueTimeoutMaxS))
        usage_error("queue_timeout (--queue-timeout) must be finite seconds in " + py_repr(kQueueTimeoutMinS) + ".." +
                    std::to_string(kQueueTimeoutMaxS));
    if (so.max_queue.is_null())
        usage_error("queue_timeout (--queue-timeout) needs max_queue (--max-queue) to bound pending calls");
}

/// The sessions asked for: "parallel", which goes with no --batch of the config's args
void check_parallel(const json& cfg, const CommandLine& cl) {
    try {
        parallel_of(cfg);   // the command line's or the config's
    } catch (const ConfigError& e) {
        usage_error(e.what());
    }
    say_parallel_limit(cfg);
    const json& args = jget(cfg, "args");
    if (cl.settings.contains("parallel") && args.is_array() &&
        std::any_of(args.begin(), args.end(), [](const json& x) { return x == "--batch" || x == "--slots"; }))
        usage_error("--parallel conflicts with an explicit --batch/--slots in the saved engine args");
}

/// The Settings view's keys by the rules a change there is checked by (the sampling block's are its reader's,
/// sampling_defaults_from_config; an engine option the engine's)
void check_editable(const json& cfg) {
    for (const runconfig::Editable& e : runconfig::kEditable) {
        if (e.kind == "sampling" || e.kind == "arg") continue;
        const auto p = std::find_if(kParams.begin(), kParams.end(), [&](const Param& x) { return x.key == e.key; });
        const std::string key(e.key);
        try {
            runconfig::checked(e, jget(cfg, key), p != kParams.end() ? key + " (" + std::string(p->flag) + ")" : key);
        } catch (const RequestError& x) {
            usage_error(x.what());
        }
    }
}

/// The API key: the command line's, else $LAMINA_API_KEY, else the config's
json api_key_given(const json& cfg, const CommandLine& cl) {
    json key = cfg.contains("api_key") ? cfg["api_key"] : json("");
    const char* const env = cl.settings.contains("api_key") ? nullptr : std::getenv("LAMINA_API_KEY");
    if (env != nullptr) key = env;
    const bool given = env != nullptr || cl.settings.contains("api_key");
    if (given && key.is_string() && strip(key.get<std::string>()).empty()) {
        log_err("an API key was given but it is empty: set a key, or leave it out");
        throw Exit{2};
    }
    try {
        return api_key_of(key);
    } catch (const std::invalid_argument& e) {
        log_err(std::string(e.what()) + ": set a key, or leave it out");
        throw Exit{2};
    }
}

ServerOptions server_options(json& cfg, const CommandLine& cl) {
    ServerOptions so;
    // the config's relative paths start from its folder, or from its cwd (a relative one from its folder), some read
    // before the change to it
    so.cfg_cwd = jstr(cfg, "cwd");
    so.cfg_dir = config_base(cfg);
    so.cfg_chdir = !so.cfg_cwd.empty() || !cl.config.empty();
    if (const std::string log = jstr(cfg, "log"); !log.empty() && !u8_path(log).is_absolute())
        cfg["log"] = u8_str(so.cfg_dir / u8_path(log));   // the engine's stderr goes to it
                                                          // before the change, the rest after
    so.ready_path = ready_file(cfg);
    read_limits(cfg, so);
    check_parallel(cfg, cl);
    check_editable(cfg);
    so.host = jstr(cfg, "host").empty() ? kDefaultHost : jstr(cfg, "host");
    if (cfg.contains("port")) {
        if (!cfg["port"].is_number_integer() || cfg["port"].get<int64_t>() < 0 || cfg["port"].get<int64_t>() > 65535)
            usage_error("port (--port) must be a whole number in 0..65535");
        so.port = (int) cfg["port"].get<int64_t>();
    }
    so.api_key = api_key_given(cfg, cl);
    so.loopback = loopback_host(so.host);
    if (!so.loopback && !truthy(so.api_key)) {
        log_err("a non-loopback bind requires an inference API key");
        throw Exit{2};
    }
    if (so.port != 0) {   // before the minutes of loading: is the port free?
        if (const int code = probe_listen(so.host, so.port)) usage_error(listen_problem(so.host, so.port, code));
    }
    return so;
}

/// what a start made: the engine and the image encoder (started, or lazy: on the first request), what the config
/// asked of them that the service takes up
struct Started {
    std::shared_ptr<Engine> engine;
    std::shared_ptr<Vision> vision;
    json sampling_defaults = json::object();
    std::optional<std::vector<std::string>> effort_end;
    bool lazy = false;
    // the Monitor's cards, read before the engine loads: engine_gpus runs nvidia-smi when the args name a card,
    // and on Linux a child forked once the expert arena is pinned would copy it where madvise refuses MADV_DONTFORK
    // (platform::keep_from_children)
    std::optional<std::vector<int>> monitor_gpus;
    uint64_t bench_log_from = 0;   // bench: the report's excerpt, this run's part of the engine's log
};

/// the engine (the mock's scripts, or lamina-engine's in this process) and the image encoder; ConfigError and others
/// thrown, said by the caller
Started start_engine(json& cfg, const json& file_cfg, const ServerOptions& so, const Tokenizer& tok,
                     std::vector<GpuInfo>& gpus, const std::string& lend_no, bool mock, bool bench) {
    Started st;
    if (mock) {
        std::vector<std::string> scripts;
        for (const auto& x : jget(cfg, "scripts"))
            scripts.push_back(x.is_string() ? x.get<std::string>() : py_dumps(x));
        if (scripts.empty()) scripts.push_back("Thinking about it.</think>\n\nHello from the mock engine.");
        const json& delay = jget(cfg, "script_delay");
        st.engine = std::make_shared<MockEngine>(tok, scripts, MockEngine::kDefaultContext,
                                                 delay.is_number() ? delay.get<double>() : 0.0,
                                                 jget(cfg, "script_cycle") == true);
        return st;
    }
    const std::string log = jstr(cfg, "log");
    if (bench && !log.empty()) {   // the report's excerpt: this run's part of the log
        std::error_code ec;
        const auto size = std::filesystem::file_size(u8_path(log), ec);
        st.bench_log_from = ec ? 0 : (uint64_t) size;
    }
    const bool offline = jget(cfg, "offline") == true;
    apply_engine_env(cfg, offline);   // the engine runs in this process: its environment is this one
    show_vision_gpu(cfg, gpus);       // and the image encoder's
    if (!log.empty()) {   // the engine's messages go to its log; the server's stay here, with the engine's notices
        redirect_stderr(log);
        lamina::platform::set_notice_sink([](const std::string& text) { log_line(text); });
    }
    st.monitor_gpus = engine_gpus(cfg, tok.architecture);   // in the config's "env", before the engine and the image
                                                            // encoder start
    st.sampling_defaults = sampling_defaults_from_config(cfg);
    if (!st.sampling_defaults.empty()) log_line("sampling defaults from the config: " + items(st.sampling_defaults));
    std::vector<std::string> args = engine_args(cfg);
    if (const std::vector<std::string> old = deprecated_options(file_cfg, args); !old.empty()) {
        log_line("deprecated options, still taken (lamina write-config FILE writes a config with what "
                 "takes their place; a --gpu card is an item of its \"gpu\"):");
        for (const std::string& o : old) say("         " + o);
    }
    st.lazy = jget(cfg, "lazy_load") == true;
    const bool lazy = st.lazy;
    bool vision_lends = false;   // its section's "lend", where the engine can lend
    if (truthy(jget(cfg, "vision"))) {
        if (!vision_built()) throw ConfigError(std::string("\"vision\": ") + vision_not_built());
        say(lazy ? "vision encoder unloaded; it starts with the model ..." : "loading the vision encoder ...");
        // in this process, before the engine: what it takes of a GPU is taken when the engine sizes its caches
        json vcfg = cfg["vision"];   // a relative path from where the config's start, as for the engine
        for (const char* key : {"mmproj", "ffmpeg", "ffprobe", "temp_dir", "cache_dir"})
            if (const std::string f = jstr(vcfg, key); !f.empty()) vcfg[key] = config_path(cfg, f);
        // "lend": where the engine can lend VRAM on the encoder's card; else the encoder keeps its own (the
        // CPU's borrows none: said where its card was settled)
        // the server's own "media_path" and "media_allow_private_urls": the encoder reads the files and fetches the
        // URLs requests name. Listening beyond this computer, it reads none of its files without a "media_path".
        if (const std::string mp = jstr(cfg, "media_path"); !mp.empty()) {
            vcfg["media_path"] = media_path_any(mp) ? mp : config_path(cfg, mp);
        } else if (!so.loopback) {
            vcfg["media_local_files"] = false;
            log_line(
                "listening beyond this computer (" + so.host +
                "): a request's local files (paths, file:// URLs) are refused as pictures and videos; "
                "--media-path DIR (the config's \"media_path\") lets requests name the files in a folder (/: any)");
        }
        vcfg["media_allow_private_urls"] = truthy(jget(cfg, "media_allow_private_urls"));
        if (truthy(jget(vcfg, "lend")) && !truthy(jget(vcfg, "gpu"))) vcfg["lend"] = false;
        if (truthy(jget(vcfg, "lend")) && !lend_no.empty()) {
            log_line("the vision section's \"lend\" is left out (" + lend_no +
                     "): the image encoder keeps "
                     "its VRAM");
            vcfg["lend"] = false;
        }
        vision_lends = truthy(jget(vcfg, "lend"));
        st.vision = std::make_shared<Vision>(vcfg, lazy);
    }
    say(lazy ? "model unloaded; the first request loads it ..."
             : "loading the model (the first start takes a minute or two) ...");
    const double silence = engine_silence_s(cfg);   // checked by server_options
    st.effort_end = effort_end_args(cfg, tok);
    if (st.effort_end) args.insert(args.end(), st.effort_end->begin(), st.effort_end->end());
    if (so.cfg_chdir) {
        std::error_code ec;
        std::filesystem::current_path(so.cfg_dir, ec);   // the engine's relative paths start where the config's do
        if (ec)
            throw ConfigError(so.cfg_cwd.empty() ? "its folder " + u8_str(so.cfg_dir) + " cannot be entered"
                                                 : "\"cwd\": " + u8_str(so.cfg_dir) + " is not a directory");
    }
    auto le = std::make_shared<LaminaEngine>(args, log, lazy);
    le->silence_s = silence;
    st.engine = le;
    if (st.vision != nullptr && vision_lends) {   // the encoder's loans for its pictures, and the first one now
        std::shared_ptr<Engine> engine = st.engine;
        st.vision->set_lender(
            [engine](int device, uint64_t bytes, std::string& why) { return engine->lend(device, bytes, why); },
            [engine] { engine->unlend(); });
        if (!lazy) st.vision->warm_up();
    }
    return st;
}

/// an option of a config's that only `true` turns on
bool config_on(const json& cfg, const char* key) { return jget(cfg, key) == true; }
/// ... and one that only `false` turns off
bool config_not_off(const json& cfg, const char* key) { return jget(cfg, key) != false; }

/// a config's true or false, `otherwise` where it names none; ConfigError for another value
bool config_switch(const json& cfg, const char* key, bool otherwise) {
    const json& v = jget(cfg, key);
    if (v.is_null()) return otherwise;
    if (!v.is_boolean())
        throw ConfigError("\"" + std::string(key) + "\" must be true or false, not " + py_repr_value(v));
    return v.get<bool>();
}

/// ... its count
int64_t config_count(const json& cfg, const char* key, int64_t otherwise) {
    const json& v = jget(cfg, key);
    if (v.is_null()) return otherwise;
    if (!v.is_number_integer() || v.get<int64_t>() < 0)
        throw ConfigError("\"" + std::string(key) + "\" must be a whole number, 0 or more, not " + py_repr_value(v));
    return v.get<int64_t>();
}

/// the engine's slots asked for: "parallel", else its --batch (or --slots, its other name)
int64_t slots_asked(const json& cfg) {
    const json& parallel = jget(cfg, "parallel");
    if (!parallel.is_null()) return parallel.is_number_integer() ? std::max<int64_t>(1, parallel.get<int64_t>()) : 1;
    try {
        if (const auto n = EngineArgs(config_args(cfg)).value_of({"--batch", "--slots"}))
            return std::max(1, std::stoi(*n));
    } catch (const std::exception&) {}
    return 1;
}

/// What the config asks of the service
struct ServiceSetup {
    ServiceOptions opt;
    json lora_models = json::object();
    std::shared_ptr<images::ImageGen> images;   ///< image generation (docs/USING.md, Image generation), where asked for
    bool prevent_sleep = false;
};

std::shared_ptr<images::ImageGen> image_generation(const json& cfg) {
    if (!truthy(jget(cfg, "images"))) return nullptr;
    json section = cfg["images"];
    for (const char* k : {"exe", "diffusion_model", "vae", "llm", "out_dir"})
        if (jget(section, k).is_string()) section[k] = config_path(cfg, section[k].get<std::string>());
    return std::make_shared<images::ImageGen>(section, jstr(cfg, "log"));
}

/// "reasoning_loop_recovery": what ends a loop in the thinking ("" none, "stop", "recover")
std::string loop_recovery(const json& cfg) {
    const json& v = jget(cfg, "reasoning_loop_recovery");
    if (v.is_null() || v == false) return "";
    if (v == true) return "recover";
    if (v != "stop" && v != "recover")
        throw ConfigError("\"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", not " +
                          py_repr_value(v));
    return v.get<std::string>();
}

/// The service's settings read from the config, before the model's minutes of loading: ConfigError or
/// std::invalid_argument for a value it refuses.  `model`: the name it answers to
ServiceSetup service_setup(const json& cfg, const ServerOptions& so, const Tokenizer& tok, bool mock,
                           const std::string& model) {
    ServiceSetup s;
    ServiceOptions& o = s.opt;
    o.offline = config_on(cfg, "offline");
    if (!so.max_queue.is_null()) o.max_queue = so.max_queue.get<int64_t>();
    if (!so.queue_timeout.is_null()) o.queue_timeout_s = so.queue_timeout.get<double>();
    if (!mock) {   // the model card's sampling when nothing else is said
        o.model_arch =
            jstr(cfg, "arch").empty() ? family_key(tok.architecture, tok.embedding_length) : jstr(cfg, "arch");
        o.requested_slots = slots_asked(cfg);
    }
    o.answer_room = config_not_off(cfg, "answer_room");
    o.literal_markers = config_not_off(cfg, "literal_markers");
    o.short_opening_tokens = config_count(cfg, "short_opening_tokens", o.short_opening_tokens);
    o.repeat_stop_tokens = config_count(cfg, "repeat_stop_tokens", o.repeat_stop_tokens);   // (0: off)
    o.codex_thread_titles = config_on(cfg, "codex_thread_titles");
    o.codex_compaction_cache = config_on(cfg, "codex_compaction_cache");
    o.tool_call_recovery = config_switch(cfg, "tool_call_recovery", false);
    o.env_to_user = config_switch(cfg, "env_to_user", false);
    s.images = image_generation(cfg);
    s.prevent_sleep = config_switch(cfg, "prevent_sleep", false);
    s.lora_models = lora_models_of(jget(cfg, "lora_models"), model);
    // who may use the server: the API key, the web pages' origins, the host names
    o.api_key = so.api_key;
    o.cors_origins = origins_of(jget(cfg, "cors_origins"), "cors_origins", true);
    o.trusted_origins = origins_of(jget(cfg, "trusted_origins"), "trusted_origins", false);
    const char* const env_hosts = std::getenv("LAMINA_ALLOWED_HOSTS");
    o.allowed_hosts = allowed_hosts_of(jget(cfg, "allowed_hosts"), env_hosts != nullptr ? env_hosts : "");
    // what must be there or run before the engine loads
    if (const json& mib = jget(cfg, "min_free_vram_mib"); mib.is_number()) o.min_free_vram_mib = mib.get<int64_t>();
    if (truthy(jget(cfg, "before_load"))) o.before_load = cfg["before_load"];
    if (const json& timeout = jget(cfg, "before_load_timeout_s"); timeout.is_number() && truthy(timeout))
        o.before_load_timeout_s = timeout.get<double>();
    o.before_load_ignore_failure = config_on(cfg, "before_load_ignore_failure");
    o.before_load_strict = config_on(cfg, "before_load_strict");
    // the thinking of requests that say nothing of it
    o.reasoning_close_retry = config_on(cfg, "reasoning_close_retry");
    if (const json& effort = jget(cfg, "reasoning_effort"); !effort.is_null())
        o.config_effort = jstr(clean_shared_defaults({{"reasoning_effort", effort}}), "reasoning_effort");
    o.reasoning_loop_recovery = loop_recovery(cfg);
    return s;
}

/// image generation, said as it is set up
void say_images(const images::ImageGen& gen, const json& section) {
    const std::vector<std::string> gone = gen.missing();
    if (!gone.empty())
        log_line("image generation: missing " + joined(gone, ", ") +
                 " - requests fail until the images section names files that are there");
    log_line("image generation: " + py_str(gen.model) + " " + jstr(section, "quant") + " on " +
             (jstr(section, "backend").empty() ? "?" : jstr(section, "backend")) +
             " (POST /v1/images/generations; GPU policy " + gen.policy + ")");
}

/// the model's other names: aliases, and those that pick LoRA adapters
void set_names(Service& svc, const json& cfg, const json& lora_models) {
    svc.set_aliases(jget(cfg, "aliases"));
    if (!svc.aliases_now().empty()) log_line("model aliases: " + joined(svc.aliases_now(), ", "));
    svc.set_lora_models(lora_models);
    std::vector<std::string> names;
    for (auto it = lora_models.begin(); it != lora_models.end(); ++it) names.push_back(it.key());
    if (!names.empty()) log_line("LoRA model names: " + joined(names, ", "));
}

/// who may use the server, said; and whether it keeps their requests
void say_access(Service& svc, const json& cfg) {
    const auto any = [](const std::vector<std::string>& v) { return std::find(v.begin(), v.end(), "*") != v.end(); };
    const ServiceOptions& o = svc.opt;
    const bool keyed = truthy(o.api_key);
    if (!keyed && cfg.contains("api_key"))   // written, but empty: a warning, not a stop
        say_err(
            "[lamina] the api_key in the config is empty: this server has no API key (anyone who can reach it can use "
            "it); set one, or leave api_key out");
    if (!o.allowed_hosts.empty())
        say(any(o.allowed_hosts)
                ? "[lamina] Host check off: any name reaches this server (allowed_hosts \"*\")"
                : "[lamina] also answers to the host names " + joined(o.allowed_hosts, ", ") + " (allowed_hosts)");
    svc.api_monitor = jget(cfg, "api_monitor") == true;
    if (svc.api_monitor)
        log_line(std::string("API request monitor on (/api-monitor): the last ") + std::to_string(kApiMonitorKeep) +
                 " requests' prompts and answers are kept in memory" +
                 (keyed ? "" : "; anyone who can reach this server can read them (no API key)"));
    if (!o.cors_origins.empty())
        log_line("CORS on /v1/* for " + joined(o.cors_origins, ", ") +
                 (keyed || !any(o.cors_origins) ? "" : " - WARNING: any web page may use the model (no API key)"));
}

/// the thinking of requests that say nothing of it: its level and its budget, said
void set_thinking(Service& svc, const json& cfg) {
    svc.anthropic_think_unasked = jget(cfg, "anthropic_thinking") != "on_request";
    if (!svc.opt.config_effort.empty())
        log_line("thinking level: " + svc.opt.config_effort +
                 " (reasoning_effort in the config; a request, or the Chat "
                 "settings shared with other apps, can set its own)");
    if (jget(cfg, "reasoning_budget_tokens").is_null()) return;
    svc.set_reasoning_budget_tokens(cfg["reasoning_budget_tokens"]);
    const auto budget = svc.reasoning_budget(json::object());
    if (budget && *budget)
        log_line("thinking budget: " + std::to_string(*budget) +
                 " tokens (reasoning_budget_tokens; a request can set its own)");
}

/// The service set up as `s` says, and what a user should know of it said
void configure_service(Service& svc, ServiceSetup s, const json& cfg, const Tokenizer& tok, const Started& st) {
    svc.opt = std::move(s.opt);
    svc.opt.effort_end = st.effort_end.has_value();
    // the Monitor reads every card the engine uses, the first its own
    svc.opt.gpu_indices = st.monitor_gpus ? *st.monitor_gpus : engine_gpus(cfg, tok.architecture);
    svc.opt.gpu_index = svc.opt.gpu_indices.empty() ? 0 : svc.opt.gpu_indices[0];
    svc.images = std::move(s.images);
    if (svc.images != nullptr) say_images(*svc.images, cfg["images"]);
    svc.keep_awake = KeepAwake::create(s.prevent_sleep);   // Windows only
    set_names(svc, cfg, s.lora_models);
    say_access(svc, cfg);
    svc.idle_unload_s = jget(cfg, "idle_unload_s").is_number() ? cfg["idle_unload_s"].get<double>() : 0.0;
    if (const json& timeout = jget(cfg, "before_load_timeout_s"); truthy(timeout) && !timeout.is_number())
        log_line("\"before_load_timeout_s\" in the config is not a number; using " +
                 py_g(svc.opt.before_load_timeout_s) + " s");
    set_thinking(svc, cfg);
}

/// the Settings view's settings - this session's (the merged config), the preset's under the file's, the keys
/// the command line set - and the Chat settings shared with other apps, from last time
void settings_view(Service& svc, const json& cfg, const json& preset_base, const CommandLine& cl) {
    svc.live_config = cfg;
    svc.started_config = cfg;
    svc.preset_config = preset_base;
    for (const auto& e : runconfig::kEditable) {
        bool on_line = false;
        if (e.kind == "arg") {
            for (const EngineOption& eo : cl.engine) on_line = on_line || eo[0] == e.rule;
        } else {
            const json* at = &cl.settings;
            for (const std::string& part : split(std::string(e.key), "."))
                at = at != nullptr && at->is_object() && at->contains(part) ? &(*at)[part] : nullptr;
            on_line = at != nullptr;
        }
        if (on_line) svc.command_line_keys.insert(std::string(e.key));
    }
    if (cl.config.empty()) return;
    svc.opt.config_path = cl.config;   // the web page's Settings view saves into it
    std::filesystem::path sp = u8_path(cl.config);
    sp.replace_extension("");
    svc.opt.shared_path = u8_str(sp) + ".shared-settings.json";
    try {
        std::string text;
        json saved;
        if (lamina::platform::read_whole_file(u8_path(svc.opt.shared_path), text) && py_loads(text, saved)) {
            const json shared = svc.set_shared(saved, false);
            if (!shared.empty()) log_line("other apps use the Chat settings: " + items(shared));
        }
    } catch (const std::exception&) {
        svc.set_shared(json::object(), false);
    }
}

/// the HTTP side: the server bound and serving, its ready lines (and ready file), the requests until a stop (bench:
/// its suite against it), then the drain and the stop in order; the exit code
int serve(Service& svc, const json& cfg, const ServerOptions& so, const CommandLine& cl, const Started& st,
          const std::shared_ptr<McpHub>& hub, const json& bench_cfg, const bench::Options& bench_opts) {
    const std::string& host = so.host;
    svc.opt.host_names = host_names_for(host, svc.opt.allowed_hosts, svc.opt.trusted_origins);
    svc.telemetry = std::make_shared<Telemetry>(
        [&svc] {
            return json{{"tok_s", svc.tok_s()},
                        {"tok_s_mean", svc.tok_s_mean()},
                        {"prefill_tok_s_mean", svc.prefill_tok_s_mean()}};
        },
        svc.opt.gpu_index, svc.opt.gpu_indices);
    HttpServer http(svc);
    http.latencies = std::make_shared<prometheus::Latencies>();
    auto lat = http.latencies;
    svc.observe_latencies = [lat](std::optional<double> ttft, int64_t n, double decode_s, double total_s) {
        lat->observe(ttft, n, decode_s, total_s);
    };
    std::shared_ptr<Vision> vision = st.vision;
    // what has started, stopped in this order: at the end, and where the start fails after the model's load
    auto stop_all = [&] {
        http.stop();
        if (svc.telemetry != nullptr) svc.telemetry->close();
        try {
            st.engine->close();
        } catch (const EngineStuck& e) {
            log_err(e.what());
            std::_Exit(1);
        }
        vision.reset();   // its directory goes with it
        if (hub != nullptr) hub->close();
    };
    try {
        http.bind(host, so.port);
    } catch (const std::exception& e) {   // the port was free at the start's probe: taken during the load
        say_usage_error(e.what());
        stop_all();
        return 2;
    }
    http.start();
    svc.start_idle_unload();
    const int bound = http.port();
    const std::string here = local_url_host(host);
    say("ready: http://" + here + ":" + std::to_string(bound) +
        "/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
        "context " +
        std::to_string(st.engine->max_context()) + " tokens" + (st.vision != nullptr ? ", images on" : "") +
        (truthy(svc.opt.api_key) ? ", API key required" : "") + ")");
    if (!cl.bench)
        say("       open http://" + here + ":" + std::to_string(bound) +
            "/ in a browser to chat; close this window to stop the model");
    if (!so.loopback) {   // reachable from other devices - at which address, and what can still block it
        const std::vector<std::string> ips = lan_addresses();
        for (const auto& ip : ips)
            say("       from other devices: http://" + ip + ":" + std::to_string(bound) + "/   (API: http://" + ip +
                ":" + std::to_string(bound) + "/v1)");
        if (ips.empty()) say("       from other devices: http://<this PC's IP address>:" + std::to_string(bound) + "/");
#ifdef _WIN32
        say("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for lamina, or run in an "
            "admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Lamina " +
            std::to_string(bound) +
            "\" -Direction "
            "Inbound -Protocol TCP -LocalPort " +
            std::to_string(bound) +
            " -Action Allow -Profile Private\n       (and set "
            "this network to Private in Windows' network settings)");
#endif
    }
    if (jget(cfg, "open_browser") == true) {   // --open-browser (--open), or the config's
        const std::string url = "http://" + here + ":" + std::to_string(bound) + "/";
        std::thread([url] { open_browser(url); }).detach();
    }
    if (!so.ready_path.empty()) {
        json record = {{"api_state", "ready"},  {"api_url", "http://" + here + ":" + std::to_string(bound)},
                       {"bound_host", host},    {"bound_port", bound},
                       {"created_at", now_s()}, {"instance_id", svc.instance_id},
                       {"model_id", svc.model}, {"model_state", st.lazy ? "unloaded" : "ready"},
                       {"pid", self_pid()},     {"schema_version", 1}};   // sorted keys, as json.dumps(sort_keys=True)
        std::FILE* f = std::fopen(so.ready_path.c_str(), "wx");
        if (f == nullptr || std::fputs((py_dumps(record, false) + "\n").c_str(), f) < 0 || std::fclose(f) != 0) {
            log_err("could not write ready file (OSError)");
            stop_all();
            return kExitReadyFile;
        }
    }
    int bench_rc = 0;
    if (cl.bench) {   // the suite against this server, then the stop as after Ctrl+C
        const std::vector<std::string> keys = key_list(svc.opt.api_key);
        bench_rc = bench::run({"http://127.0.0.1:" + std::to_string(bound), keys.empty() ? "" : keys[0]}, bench_cfg,
                              bench_opts, jstr(cfg, "log"), st.bench_log_from, [] { return g_stops.load() > 0; });
    } else {
        while (g_stops.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    say("\n[lamina] stopping (Ctrl+C again to end the engine at once) ...");
    bool drained = true;
    if (so.shutdown_timeout) {
        int64_t pending = svc.begin_drain();
        if (pending)
            log_line("draining " + std::to_string(pending) + " inference call(s) for up to " +
                     py_g(*so.shutdown_timeout) + " s ...");
        pending = svc.wait_for_drain(*so.shutdown_timeout);
        if (pending) {
            const int64_t cancelled = svc.cancel_owned_requests();
            log_line("drain deadline expired; cancelling " + std::to_string(cancelled) + " owned request(s) ...");
            svc.wait_for_drain(kCancelledDrainS);
            drained = false;
        }
    } else {   // no time given to finish: the running and the queued requests stop now (a console close allows 4.5 s)
        svc.begin_drain();
        if (const int64_t n = svc.cancel_owned_requests())
            log_line("stopping " + std::to_string(n) + " request(s) ...");
        svc.wait_for_drain(kCancelledDrainS);
    }
    stop_all();
    if (!so.ready_path.empty()) {   // only this instance's own record
        std::string text;
        json rec;
        if (lamina::platform::read_whole_file(u8_path(so.ready_path), text) && py_loads(text, rec) &&
            jstr(rec, "instance_id") == svc.instance_id && jget(rec, "pid") == self_pid()) {
            std::error_code ec;
            std::filesystem::remove(u8_path(so.ready_path), ec);
        }
    }
    g_finished = true;
    log_line("stopped");
    if (bench_rc != 0) return bench_rc;
    return drained ? 0 : kExitNotDrained;
}

/// The pictures' card in the config, and with "lend" why this model's engine cannot lend ("": it can); `say_it`: the
/// card said (the check's pictures line names it)
std::string place_vision(json& cfg, std::string arch, std::vector<GpuInfo>& gpus, bool mock, bool say_it) {
    const json& v = jget(cfg, "vision");
    if (!mock && arch.empty() && v.is_object() && truthy(jget(v, "lend"))) {
        try {
            arch = read_model(model_file(cfg), true).arch;
        } catch (const std::exception&) {}   // (the start says what is wrong with the file)
    }
    std::string lend_no;
    settle_vision_gpu(cfg, gpus, arch, lend_no, say_it);
    return lend_no;
}

/// The vision section's files from where the config's paths start, for the check and the start
void root_vision_files(json& cfg) {
    if (!cfg.contains("vision") || !cfg["vision"].is_object()) return;
    json& v = cfg["vision"];
    for (const char* key : {"mmproj", "model", "ffmpeg", "ffprobe", "temp_dir", "cache_dir"})
        if (const std::string f = jstr(v, key); !f.empty()) v[key] = config_path(cfg, f);
}

/// The config made this benchmark's server's: this PC only, on a port of its own (not the one the user's clients use),
/// loaded at once and kept loaded, the expert profile saved into a copy (`scratch`).  False, said, where a Lamina
/// server has the GPUs
bool bench_server(json& cfg, const CommandLine& cl, RemovedAtEnd& scratch) {
    const int64_t listed = jget(cfg, "port").is_number_integer() ? cfg["port"].get<int64_t>() : kDefaultPort;
    const std::string port = std::to_string(listed);
    if (listed > 0 && bench::lamina_answers("http://127.0.0.1:" + port)) {
        log_err("a Lamina server answers on port " + port +
                ": the benchmark needs the GPUs to itself. Stop that server, or measure it as it runs:  lamina bench "
                "--url http://127.0.0.1:" +
                port);
        return false;
    }
    cfg["host"] = kDefaultHost;
    if (!cl.settings.contains("port")) cfg["port"] = 0;
    cfg["lazy_load"] = false;
    cfg["idle_unload_s"] = 0;
    cfg["open_browser"] = false;
    for (const char* unused : {"ready_file", "mcp_servers", "mcpServers", "mcp_config"}) cfg.erase(unused);
    scratch.path = u8_str(u8_path(temp_dir()) / ("lamina-bench-" + std::to_string(self_pid()) + ".profile.bin"));
    cfg = bench::without_profile_save(cfg, scratch.path);
    return true;
}

/// "offline" with what would reach the network: a usage error
void refuse_offline(const json& cfg, bool mcp_servers) {
    if (jget(cfg, "offline") != true) return;
    if (mcp_servers || truthy(jget(cfg, "before_load")))
        usage_error("offline (--offline) requires MCP servers and before_load commands to be disabled in this profile");
    if (const std::vector<std::string> blocked = offline_blockers(cfg); !blocked.empty())
        usage_error("offline (--offline) cannot be strict for this profile: " + joined(blocked, "; "));
}

/// The config's chat_template_file in place of the GGUF's template; false, said, where it cannot be read
bool read_chat_template(const json& cfg, Tokenizer& tok) {
    const std::string file = jstr(cfg, "chat_template_file");
    if (file.empty()) return true;
    const std::filesystem::path path = u8_path(config_path(cfg, file));
    std::string text;
    if (!lamina::platform::read_whole_file(path, text)) {
        log_err("config \"chat_template_file\": cannot read " + u8_str(path));
        return false;
    }
    tok.set_chat_template(text);
    log_line("chat template: " + u8_str(path));
    return true;
}

/// The settled run started - the model's tokenizer, the service's settings, the engine - and served until it is
/// stopped, or benched.  What the settings have wrong stops it before the engine loads
int start_and_serve(RunConfig& rc, const json& file_cfg, const CommandLine& cl, std::vector<GpuInfo>& gpus,
                    const std::string& lend_no, bool mock, const bench::Options& bench_opts) {
    json& cfg = rc.cfg;
    json bench_cfg;   // bench: the config as the report shows it
    RemovedAtEnd bench_scratch;
    if (cl.bench) {
        bench_cfg = cfg;
        if (!bench_server(cfg, cl, bench_scratch)) return 2;
    }
    const ServerOptions so = server_options(cfg, cl);
    // the model's file: its tokenizer and chat template (and, for the engine, its weights)
    const std::string gguf = mock ? config_path(cfg, jstr(cfg, "tokenizer")) : model_file(cfg);
    if (gguf.empty()) usage_error("the config's args name no model file (--native <gguf>)");
    std::unique_ptr<Tokenizer> tok;
    try {
        tok = Tokenizer::from_gguf(gguf);
    } catch (const std::exception& e) {
        log_err(std::string("the model's tokenizer could not be read from ") + gguf + ": " + e.what());
        return 1;
    }
    if (!mock) {   // Flash-Next's draft layer and Inkling 2's drafter,
                   // found beside the model or warned about in this window
        if (const std::string w = resolve_draft_layer(cfg, tok->architecture); !w.empty()) say(w);
        if (const std::string w = resolve_drafter(cfg, tok->architecture); !w.empty()) say(w);
    }
    std::shared_ptr<McpHub> hub;
    try {
        // before the minutes of loading: a bad entry stops here
        hub = hub_from_config(cfg, config_path(cfg, jstr(cfg, "mcp_config")));
    } catch (const std::invalid_argument& e) {
        log_err(e.what());
        return 1;
    }
    refuse_offline(cfg, hub != nullptr);
    if (!read_chat_template(cfg, *tok)) return 1;
    const std::string model_name = default_model_name(cfg, family_key(tok->architecture, tok->embedding_length));
    ServiceSetup setup;
    try {
        setup = service_setup(cfg, so, *tok, mock, model_name);
    } catch (const ConfigError& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    } catch (const std::invalid_argument& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    }
    Started st;
    try {
        st = start_engine(cfg, file_cfg, so, *tok, gpus, lend_no, mock, cl.bench);
    } catch (const ConfigError& e) {
        log_err(std::string("config ") + e.what());
        return 1;
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
    const auto tpl = std::make_shared<ChatTemplate>(tok->chat_template, tok->form);
    Service svc(st.engine, *tok, tpl, model_name, st.vision, st.sampling_defaults,
                jget(cfg, "fit_max_tokens") != false);
    configure_service(svc, std::move(setup), cfg, *tok, st);
    settings_view(svc, cfg, rc.preset_base, cl);
    if (hub != nullptr) {
        svc.mcp = hub;
        log_line("starting " + std::to_string(hub->servers.size()) + " MCP server" +
                 (hub->servers.size() != 1 ? "s" : "") + " for the web app's chat: " + server_names(*hub));
        hub->start();
    }
    return serve(svc, cfg, so, cl, st, hub, bench_cfg, bench_opts);
}

int run(int argc, char** argv) {
    no_throttle_self();   // a minimized console window must not slow the engine down
    if (const std::optional<int> early = answer_early(argc, argv)) return *early;
    CommandLine cl;
    try {
        cl = parse_command_line(argc, argv);
    } catch (const std::invalid_argument& e) {
        usage_error(e.what());
    }
    if (cl.help) {
        std::fputs(command_help(cl.command).c_str(), stdout);
        return 0;
    }
    if (cl.version) {
        std::fputs(LAMINA_VERSION "\n", stdout);
        return 0;
    }
    const bool attached = !cl.bench_url.empty();   // bench --url: a server that runs, measured from here
    if (cl.bench_compare.size() == 2) {            // bench --compare OLD NEW: two reports side by side, nothing run
        if (attached || cl.bench_options || !cl.config.empty() || !cl.settings.empty() || !cl.engine.empty())
            usage_error("--compare OLD NEW compares two reports: nothing is run, and no other option goes with it");
        return bench::compare_only(cl.bench_compare[0], cl.bench_compare[1]);
    }
    const bench::Options bench_opts = bench_options(cl);
    refuse_server_options(cl.engine);
    install_stop_handlers();
    if (attached) return bench_attached(cl, bench_opts);
    json file_cfg = read_file_config(cl);
    // the settings: the preset's (with -m, or a config's "model" when it has no "args"), the file's over them, the
    // command line's over both
    json given = file_cfg;
    merge_settings(given, cl.settings);
    const std::string engine_kind = jstr(given, "engine").empty() ? "lamina" : jstr(given, "engine");
    if (engine_kind != "lamina" && engine_kind != "mock")
        usage_error("engine (--engine): lamina or mock, not '" + engine_kind + "'");
    const bool mock = engine_kind == "mock";
    read_visible_cards(file_cfg);
    std::vector<GpuInfo> gpus;   // nvidia-smi's: the preset's main GPU, check's list
    std::unique_ptr<RemoteModels> remote;
    std::optional<SayRedirect> remote_lines;
    std::optional<int> answered;   // a URL's or a folder's models
    std::error_code ec;
    if (const std::string named = mock ? "" : jstr(given, "model"); is_url(named))
        answered = read_url_models(named, cl, file_cfg, given, gpus, remote, remote_lines);
    else if (const std::string dir = config_path(file_cfg, named); std::filesystem::is_directory(u8_path(dir), ec))
        answered = read_folder(dir, cl, file_cfg, given, gpus);
    if (answered) return *answered;
    const std::string model = jstr(given, "model");
    if (mock) {
        if (cl.check || !cl.write_config.empty() || !cl.engine.empty())
            usage_error("the mock engine runs with serve or bench alone, and takes no engine options");
        if (jstr(given, "tokenizer").empty())
            usage_error("the mock engine needs --tokenizer <a model's .gguf> (its tokenizer and chat template)");
    } else if (model.empty() && !jget(file_cfg, "args").is_array() && !cl.check) {
        usage_error("a model is needed: -m MODEL.gguf (a model file) or --config FILE (a run config)");
    }
    const bool from_preset = !mock && !model.empty() && !jget(file_cfg, "args").is_array();
    if ((from_preset || cl.check) && gpus.empty()) gpus = nvidia_gpus();
    RunConfig rc;
    try {
        // a relative path of the file's starts from its folder or its cwd (the command line's are absolute already)
        const auto files = [&](const std::string& p) { return config_path(file_cfg, p); };
        rc = build_run_config(run_sources(model, from_preset, given, file_cfg, cl.settings, cl, files), gpus);
    } catch (const ConfigError& e) {
        if (cl.check) return check_report(nullptr, gpus, e.what()) ? 0 : 1;
        log_err(e.what());
        return 1;
    }
    if (!rc.options_ok) return 2;
    json& cfg = rc.cfg;
    if (from_preset && !cl.check) {
        for (const std::string& n : rc.notes) say(n);
        // the log as the settings left it (--log, a config file's), not the preset's
        if (const std::string log = config_path(cfg, jstr(cfg, "log")); !log.empty())
            say("[lamina] the engine's log: " + log);
        say_main_gpu(cfg, gpus);
    }
    const std::string lend_no = place_vision(cfg, rc.model_arch, gpus, mock, !cl.check);
    if (!cl.write_config.empty()) return write_config_file(cl.write_config, cfg, rc);
    root_vision_files(cfg);   // (a config written above keeps them as given)
    if (cl.check) {
        say_parallel_limit(cfg);
        return check_report(cl.config.empty() && model.empty() ? nullptr : &cfg, gpus, "",
                            remote ? "Once downloaded, it can start." : "It can start.")
                   ? 0
                   : 1;
    }
    return start_and_serve(rc, file_cfg, cl, gpus, lend_no, mock, bench_opts);
}

}   // namespace

int main(int argc, char** argv) {
    // the GPUs numbered as nvidia-smi numbers them (the configs' cards, --gpu, the image encoder's), before any CUDA
    // call in this process: the engine runs in it, and an image encoder on a GPU starts CUDA before the engine would
    // set the order (CUDA's own, fastest first, then held for both)
    lamina::platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID", false);
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // the check of peer copies between GPUs, in a process of its own (core::PeerLinks: the engine in this process
    // and lamina check start it)
    if (argc > 1 && std::strcmp(argv[1], "--peer-probe") == 0) return lamina::core::peer_probe_main(argc, argv);
    lamina::core::peer_probe_answered(true);
    try {
        return run(argc, argv);
    } catch (const UsageError& e) {
        say_usage_error(e.message);
        return 2;
    } catch (const Exit& e) {
        return e.code;
    } catch (const std::exception& e) {
        log_err(e.what());
        return 1;
    }
}
