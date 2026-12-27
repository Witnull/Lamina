// src/server/runconfig.cpp - the Settings view of the run config: the editable keys and their checks, a change made to
// a copy that keeps every other key, and the file written over the earlier one (kept as <name>.bak).
#include "runconfig.hpp"

#include "config.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "params.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>

namespace lamina::runconfig {

const std::vector<Editable> kEditable = {
    {"sampling.temperature",
     "sampling",
     "",
     {},
     "Default temperature for requests that send none (0 = greedy; without it the model card's: Qwen 1.0 thinking "
     "and 0.7 not, Inkling 2 1.0; Hy4-flash has none, greedy)"},
    {"sampling.top_p", "sampling", "", {}, "Default top_p for requests that send none"},
    {"sampling.top_k", "sampling", "", {}, "Default top_k for requests that send none (0 or -1: off; 64 at most)"},
    {"sampling.min_p", "sampling", "", {}, "Default min_p for requests that send none"},
    {"reasoning_budget_tokens",
     "rule",
     "",
     {},
     "Cap the thinking of every request at this many tokens (0, -1 or empty: no cap)"},
    {"fit_max_tokens",
     "bool",
     "",
     {},
     "Shorten a max_tokens that does not fit the context (on by default); off: answer 400 like llama.cpp"},
    {"anthropic_thinking",
     "enum",
     "",
     {"model", "on_request"},
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"},
    {"effort_position",
     "enum",
     "",
     {"start", "end"},
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)",
     false},
    {"aliases", "names", "", {}, "Other model names the server lists and answers to (comma-separated)"},
    {"idle_unload_s", "rule", "", {}, "Unload the model after this many seconds without requests (0 or empty: never)"},
    {"lazy_load", "bool", "", {}, "Start without loading the model; the first request loads it (text only)", false},
    {"engine_silence_s",
     "rule",
     "",
     {},
     "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"},
    {"api_monitor", "bool", "", {}, "Keep the last 100 requests' prompts and answers in memory for /api-monitor"},
    {"open_browser", "bool", "", {}, "Open the chat page in the browser when the model is ready", false},
    {"vram_reserve_mib",
     "arg",
     "--vram-reserve-mib",
     {},
     "VRAM in MiB the engine leaves free for other programs (default: 1,536 where the desktop uses the GPU, else 700)",
     false,
     "reserve"},
};

namespace {

constexpr size_t npos = std::string::npos;

const Editable* spec(std::string_view key) {
    for (const auto& e : kEditable)
        if (e.key == key) return &e;
    return nullptr;
}

// ---------------------------------------------------------------------------------------------- Python's ==
/// an int, a bool (0 / 1) or an unsigned up to int64's top as int64; false for an unsigned beyond it
bool as_i64(const json& v, int64_t& out) {
    if (v.is_boolean()) {
        out = v.get<bool>() ? 1 : 0;
        return true;
    }
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        out = (int64_t) u;
        return u <= (uint64_t) std::numeric_limits<int64_t>::max();
    }
    out = v.get<int64_t>();
    return true;
}

/// two numbers (bools count as 0 / 1) by their exact values, as Python compares int and float
bool num_eq(const json& a, const json& b) {
    if (a.is_number_float() && b.is_number_float()) return a.get<double>() == b.get<double>();
    if (a.is_number_float() || b.is_number_float()) {
        const double d = a.is_number_float() ? a.get<double>() : b.get<double>();
        const json& i = a.is_number_float() ? b : a;
        if (!std::isfinite(d) || d != std::trunc(d)) return false;
        if (i.is_number_unsigned()) return d >= 0 && d < kTwoPow64 && (uint64_t) d == i.get<uint64_t>();
        int64_t x;
        as_i64(i, x);
        return d >= -kTwoPow63 && d < kTwoPow63 && (int64_t) d == x;
    }
    int64_t x, y;
    const bool small_a = as_i64(a, x), small_b = as_i64(b, y);
    if (small_a && small_b) return x == y;
    return !small_a && !small_b && a.get<uint64_t>() == b.get<uint64_t>();
}

/// Python's ==: numbers across int, float and bool; objects whatever their keys' order
bool py_eq(const json& a, const json& b) {
    const bool an = a.is_number() || a.is_boolean(), bn = b.is_number() || b.is_boolean();
    if (an || bn) return an && bn && num_eq(a, b);
    if (a.type() != b.type()) return false;
    if (a.is_array()) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (!py_eq(a[i], b[i])) return false;
        return true;
    }
    if (a.is_object()) {
        if (a.size() != b.size()) return false;
        for (auto it = a.begin(); it != a.end(); ++it) {
            const auto f = b.find(it.key());
            if (f == b.end() || !py_eq(it.value(), *f)) return false;
        }
        return true;
    }
    return a == b;   // null, string
}

// ---------------------------------------------------------------------------------------------- files
/// an OSError from errno: "[Errno 2] No such file or directory: 'path'"
[[noreturn]] void os_error(int err, const std::string& filename = "") {
    std::string msg = "[Errno " + std::to_string(err) + "] " + std::strerror(err);
    if (!filename.empty()) msg += ": " + py_repr_str(filename);
    throw ConfigFileError(msg);
}

struct File {
    FILE* f;
    explicit File(FILE* file) : f(file) {}
    ~File() {
        if (f != nullptr) std::fclose(f);
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    /// fclose and its error: a write that fails only as it is flushed (a full disk)
    void close() {
        FILE* g = f;
        f = nullptr;
        if (std::fclose(g) != 0) os_error(errno);
    }
};

/// open() in binary, read or write (truncated); Python's OSError when it cannot
FILE* open_file(const std::string& path, bool write) {
    FILE* f = platform::open_utf8(path, write);
    if (f == nullptr) os_error(errno, path);
    return f;
}

std::string read_file(const std::string& path) {
    File in(open_file(path, false));
    std::string data;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, in.f)) > 0) data.append(buf, n);
    if (std::ferror(in.f)) os_error(errno);
    return data;
}

/// shutil.copyfile: the bytes, not the metadata
void copy_file(const std::string& src, const std::string& dst) {
    File in(open_file(src, false));
    File out(open_file(dst, true));
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, in.f)) > 0)
        if (std::fwrite(buf, 1, n, out.f) != n) os_error(errno);
    if (std::ferror(in.f)) os_error(errno);
    out.close();
}

void write_text(const std::string& path, const std::string& text) {
    File out(open_file(path, true));
    if (std::fwrite(text.data(), 1, text.size(), out.f) != text.size()) os_error(errno);
    out.close();
}

/// `src` moved over `dst`
void replace_file(const std::string& src, const std::string& dst) {
    std::error_code ec;
    std::filesystem::rename(u8_path(src), u8_path(dst), ec);
    if (ec) throw ConfigFileError(ec.message() + ": " + py_repr_str(src) + " -> " + py_repr_str(dst));
}

std::string file_name(const std::string& path) { return u8_str(u8_path(path).filename()); }

// ---------------------------------------------------------------------------------------------- the keys
/// the position of `flag` in args but the last item (Python's `flag in a[:-1]`, then a.index(flag)), or npos
size_t flag_at(const json& a, std::string_view flag) {
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (is_str(a[i], flag)) return i;
    return npos;
}

/// int() of a string of ASCII digits; beyond 64 bits a float, as json.hpp holds such an integer
json digits_value(const std::string& v) {
    uint64_t u = 0;
    const auto r = std::from_chars(v.data(), v.data() + v.size(), u);
    if (r.ec == std::errc() && r.ptr == v.data() + v.size()) return u;
    double d = 0.0;
    std::from_chars(v.data(), v.data() + v.size(), d);
    return d;
}

/// the value after the flag in "args": an int when it is all digits (str.isdigit, ASCII digits here)
json arg_value(const json& cfg, std::string_view flag) {
    const json& a = jget(cfg, "args");
    if (!a.is_array()) return nullptr;
    const size_t i = flag_at(a, flag);
    if (i == npos) return nullptr;
    const std::string v = py_str(a[i + 1]);
    const bool digits = !v.empty() && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; });
    return digits ? digits_value(v) : json(v);
}

/// "gpu"'s cards when the first, the main GPU's, takes `e.card` (auto as the first takes no settings); none for an
/// "arg" without a card setting, for "gpu" as numbers and for cards the engine would refuse (the flag stays theirs)
std::optional<std::vector<json>> main_cards(const json& cfg, const Editable& e) {
    if (e.card.empty()) return std::nullopt;
    std::optional<std::vector<json>> cards;
    try {
        cards = card_objects(cfg);
    } catch (const ConfigError&) {
        return std::nullopt;
    }
    if (!cards || cards->empty() || lower((*cards)[0]["id"].get<std::string>()) == "auto") return std::nullopt;
    return cards;
}

/// an "arg"'s value: the main GPU card's setting in MiB when it gives one (the engine takes it over the flag), else
/// the flag's
json arg_or_card(const json& cfg, const Editable& e) {
    if (const auto cards = main_cards(cfg, e)) {
        const json& v = jget((*cards)[0], std::string(e.card));
        uint64_t bytes = 0;
        std::string err;
        if (v.is_string() && program::parse_size(v.get_ref<const std::string&>(), bytes, err))
            return json((int64_t) (bytes >> 20));
    }
    return arg_value(cfg, e.rule);
}

/// int(d) of a whole float: beyond 64 bits it stays a float, as json.hpp holds such an integer
json whole_value(double d) {
    if (d >= -kTwoPow63 && d < kTwoPow63) return (int64_t) d;
    if (d >= 0 && d < kTwoPow64) return (uint64_t) d;
    return d;
}

/// `v` when `rule` takes it (a whole float as the integer), else a RequestError that calls it `name`
json number(const std::string& name, const json& v, const SettingRule& rule) {
    if (!setting_ok(rule, v)) throw RequestError(name + ": expected " + rule.says + ", not " + py_repr_value(v));
    return rule.integer && v.is_number_float() ? whole_value(v.get<double>()) : v;
}

/// `e`'s entry in `cfg` (a null one too), or nullptr when it has none; not for an engine option
const json* entry(const json& cfg, const Editable& e) {
    const bool sampling = e.kind == "sampling";
    const json& in = sampling ? jget(cfg, "sampling") : cfg;
    if (!in.is_object()) return nullptr;
    const auto it = in.find(std::string(sampling ? e.key.substr(e.key.find('.') + 1) : e.key));
    return it == in.end() ? nullptr : &*it;
}

/// `e` set to `v` in `cfg`: null takes the entry out, or with `keep_null` writes it as null (over a preset's value,
/// which that clears); whether `cfg` changed
bool put(json& cfg, const Editable& e, const json& v, bool keep_null) {
    const std::string key(e.key);
    if (e.kind == "arg") {
        if (py_eq(arg_or_card(cfg, e), v)) return false;
        json a = jget(cfg, "args").is_array() ? cfg["args"] : json::array();
        const size_t i = flag_at(a, e.rule);
        if (std::optional<std::vector<json>> cards = main_cards(cfg, e)) {   // the card's setting, the flag out
            json& m = cards->front();
            if (v.is_null()) m.erase(std::string(e.card));
            else m[std::string(e.card)] = py_str(v) + "M";
            cfg["gpu"] = cards_json(*cards);
            if (i == npos) return true;
            a.erase(a.begin() + (std::ptrdiff_t) i, a.begin() + (std::ptrdiff_t) i + 2);
        } else if (i != npos) {
            if (v.is_null()) a.erase(a.begin() + (std::ptrdiff_t) i, a.begin() + (std::ptrdiff_t) i + 2);
            else a[i + 1] = py_str(v);
        } else if (!v.is_null()) {
            a.push_back(e.rule);
            a.push_back(py_str(v));
        }
        cfg["args"] = std::move(a);
        return true;
    }
    const json* at = entry(cfg, e);
    const bool kept = !v.is_null() || keep_null;   // the entry stays
    if (kept ? at != nullptr && py_eq(*at, v) : at == nullptr) return false;
    if (e.kind == "sampling") {
        json s = jget(cfg, "sampling").is_object() ? cfg["sampling"] : json::object();
        const std::string sub = key.substr(key.find('.') + 1);
        if (kept) s[sub] = v;
        else s.erase(sub);
        if (!s.empty()) cfg["sampling"] = std::move(s);
        else cfg.erase("sampling");
    } else if (kept) {
        cfg[key] = v;
    } else {
        cfg.erase(key);
    }
    return true;
}

}   // namespace

const Editable* editable(std::string_view key) { return spec(key); }

json value_of(const json& cfg, std::string_view key) {
    const Editable* e = spec(key);
    if (e == nullptr) throw std::out_of_range(py_repr_str(key));   // Python's KeyError
    if (e->kind == "sampling") {
        const json& s = jget(cfg, "sampling");
        return s.is_object() ? jget(s, key.substr(key.find('.') + 1)) : json(nullptr);
    }
    if (e->kind == "arg") return arg_or_card(cfg, *e);
    return jget(cfg, key);
}

bool savable(const Editable& e, const FileSettings* file) {
    return file != nullptr && (e.kind != "arg" || file->engine_options);
}

json view(const json& live, const json& started, const std::vector<std::string>& command_line,
          const FileSettings* file) {
    json keys = json::array();
    for (const auto& e : kEditable) {
        const bool numeric = e.kind == "sampling" || e.kind == "rule" || e.kind == "arg";
        const json v = value_of(live, e.key);
        const bool keeps = savable(e, file);
        json k = {{"key", e.key},
                  {"value", v},
                  {"help", e.help},
                  {"kind", numeric ? std::string_view("number") : e.kind},
                  {"engine_option", e.kind == "arg"},
                  {"live", e.live},
                  {"savable", keeps},
                  {"command_line", std::find(command_line.begin(), command_line.end(), e.key) != command_line.end()},
                  {"pending", !e.live && !py_eq(v, value_of(started, e.key))},
                  {"unsaved", keeps && !py_eq(v, value_of(file->gives, e.key))}};
        if (e.kind == "enum") k["choices"] = e.choices;
        keys.push_back(std::move(k));
    }
    return {{"file", file != nullptr ? json(file_name(file->path)) : json(nullptr)},
            {"keys", std::move(keys)},
            {"note", file != nullptr
                         ? "Apply uses a change in this session at once; a start-up setting waits for the server's "
                           "next start, once Save configuration has written it into the config file."
                         : "This session runs without a config file: Apply's changes last until the server stops, "
                           "and the start-up settings come from the command line."}};
}

json saved(const json& live, const FileSettings& file, std::vector<std::string>& changed,
           std::vector<std::string>& skipped) {
    json out = file.file;
    for (const auto& e : kEditable) {
        const json v = value_of(live, e.key);   // the session's: checked when applied, or read at the start
        if (py_eq(v, value_of(file.gives, e.key))) continue;
        if (!savable(e, &file)) {
            skipped.push_back(std::string(e.key));
            continue;
        }
        const bool presets = py_eq(v, value_of(file.preset, e.key));
        if (put(out, e, presets ? json(nullptr) : v, !presets && v.is_null())) changed.push_back(std::string(e.key));
    }
    return out;
}

json checked(const Editable& e, const json& v, const std::string& name) {
    if (v.is_null()) return nullptr;
    const std::string_view k = e.kind;
    if (k == "bool") {
        if (!v.is_boolean()) throw RequestError(name + ": expected true or false, not " + py_repr_value(v));
        return v;
    }
    if (k == "enum") {
        const bool known = v.is_string() && std::find(e.choices.begin(), e.choices.end(),
                                                      v.get_ref<const std::string&>()) != e.choices.end();
        if (!known) {
            std::string choices;
            for (const auto c : e.choices) choices += (choices.empty() ? "" : ", ") + std::string(c);
            throw RequestError(name + ": expected one of " + choices + ", not " + py_repr_value(v));
        }
        return v;
    }
    if (k == "names") {
        json names = v;
        if (v.is_string()) {   // comma-separated
            names = json::array();
            const std::vector<std::string> parts = split(v.get_ref<const std::string&>(), ",");
            for (const auto& x : parts)
                if (!strip(x).empty()) names.push_back(std::string(strip(x)));
        }
        bool ok = names.is_array();
        for (size_t i = 0; ok && i < names.size(); ++i) {
            const json& x = names[i];
            ok = x.is_string() && !strip(x.get_ref<const std::string&>()).empty() &&
                 utf8_len(x.get_ref<const std::string&>()) <= 128;
        }
        if (!ok) throw RequestError(name + ": expected a list of model names, not " + py_repr_value(names));
        return names.empty() ? json(nullptr) : names;
    }
    if (k == "arg") {   // (every engine option listed is a size in MiB)
        static const SettingRule mib{"", true, 0.0, std::nullopt, false, "a whole number of MiB >= 0"};
        return number(name, v, mib);
    }
    const bool sampling = k == "sampling";   // a sampling key (a float as Python's float() makes it) or a "rule" one
    const std::string_view key = sampling ? after_prefix(e.key, "sampling.").value_or(e.key) : e.key;
    const SettingRule& rule = *(sampling ? sampling_rule(key) : setting_rule(key));
    const json n = number(name, v, rule);
    return sampling && !rule.integer ? json(n.get<double>()) : n;
}

json check(const std::string& key, const json& v, const json& cfg) {
    const Editable* e = spec(key);
    if (e == nullptr)
        throw RequestError(py_repr_str(key) + " cannot be changed here (only the keys the Settings view lists)");
    json out = checked(*e, v, key);
    if (key == "lazy_load" && out == true && truthy(jget(cfg, "vision")))
        throw RequestError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")");
    return out;
}

std::pair<json, std::vector<std::string>> apply(const json& cfg, const json& changes) {
    if (!changes.is_object() || changes.empty())
        throw RequestError("send {\"set\": {\"<key>\": <value or null>, ...}}");
    std::vector<std::pair<std::string, json>> checked;
    for (auto it = changes.begin(); it != changes.end(); ++it)
        checked.emplace_back(it.key(), check(it.key(), *it, cfg));
    json out = cfg;   // a deep copy: the caller's config is left alone
    std::vector<std::string> changed;
    for (const auto& [key, v] : checked)
        if (put(out, *spec(key), v, false)) changed.push_back(key);
    return {std::move(out), std::move(changed)};
}

std::string save(const std::string& path, const json& cfg) {
    // "args" in the file's form: a list into an object when the file has one
    json out = cfg;
    if (jget(out, "args").is_array()) {
        json was;
        std::string text;
        try {
            text = read_file(path);
        } catch (const std::exception&) {}
        if (starts_with(text, "\xEF\xBB\xBF")) text.erase(0, 3);
        if (py_loads(text, was) && jget(was, "args").is_object())
            if (const std::optional<json> obj = args_as_object(out["args"])) out["args"] = *obj;
    }
    const std::string bak = path + ".bak", tmp = path + ".tmp";
    copy_file(path, bak);
    write_text(tmp, py_dumps(out, true, false, 2) + "\n");   // the form write-config writes: LF, a final line end
    replace_file(tmp, path);
    return bak;
}

json load(const std::string& path) {
    std::string text = read_file(path);
    constexpr std::string_view bom = "\xEF\xBB\xBF";
    if (starts_with(text, bom)) text.erase(0, bom.size());   // utf-8-sig
    if (starts_with(text, bom))                              // json.loads' own check
        throw RequestError("Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)");
    json cfg;
    std::string err;
    if (!py_loads(text, cfg, &err)) throw RequestError(err);   // the parser's words, not CPython's json module's
    if (!cfg.is_object()) throw RequestError(file_name(path) + " is not a JSON object");
    args_to_list(cfg);
    return cfg;
}

}   // namespace lamina::runconfig
