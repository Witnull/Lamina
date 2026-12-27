// src/server/config.cpp - the run config as the server reads it (config.hpp).
#include "config.hpp"

#include "family.hpp"
#include "lamina/artifact/draft_layer.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/sessions.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "log.hpp"
#include "params.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <set>

namespace lamina {
namespace {

using platform::set_env;

bool is_flag(const std::string& s) { return s.size() > 2 && starts_with(s, "--"); }

std::vector<std::string> args_of(const json& cfg) {
    std::vector<std::string> out;
    for (const auto& a : args_as_list(jget(cfg, "args"))) out.push_back(value_text(a));
    return out;
}

/// an expert profile's (layers, experts per layer) from its header (tools/make_profile.py's format)
std::optional<std::pair<uint32_t, uint32_t>> profile_shape(const std::string& path) {
    std::string bytes;
    if (!lamina::platform::read_whole_file(u8_path(path), bytes)) return std::nullopt;
    const std::streamoff size = (std::streamoff) bytes.size();
    unsigned char head[24];
    if (bytes.size() < sizeof head || std::memcmp(bytes.data(), "STRP", 4) != 0) return std::nullopt;
    std::memcpy(head, bytes.data(), sizeof head);
    auto u32 = [&](int i) {
        return (uint32_t) head[4 + 4 * i] | (uint32_t) head[5 + 4 * i] << 8 | (uint32_t) head[6 + 4 * i] << 16 |
               (uint32_t) head[7 + 4 * i] << 24;
    };
    const uint32_t nl = u32(1), ne = u32(2), n = u32(4);
    if (size < 24 + 4 * (std::streamoff) n) return std::nullopt;
    return std::make_pair(nl, ne);
}

std::filesystem::path& config_origin() {
    static std::filesystem::path origin;
    return origin;
}

}   // namespace

std::string value_text(const json& a) { return a.is_string() ? a.get<std::string>() : py_dumps(a); }

std::vector<std::filesystem::path> files_in(const std::filesystem::path& folder,
                                            const std::function<bool(const std::string&)>& keep) {
    namespace fs = std::filesystem;
    std::vector<std::pair<std::uintmax_t, fs::path>> found;
    std::error_code ec, own;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
        if (keep(u8_str(it->path().filename())) && it->is_regular_file(own))
            found.emplace_back(it->file_size(own), it->path());
    std::sort(found.begin(), found.end());
    std::vector<fs::path> out;
    for (auto& [size, path] : found) out.push_back(std::move(path));
    return out;
}

void set_config_origin(const std::filesystem::path& folder) { config_origin() = folder; }

std::filesystem::path config_base(const json& cfg) {
    std::error_code ec;
    const std::filesystem::path origin = config_origin().empty() ? std::filesystem::current_path(ec) : config_origin();
    const std::string cwd = jstr(cfg, "cwd");
    // (an absolute "cwd" stands alone: the operator / of an absolute path is that path)
    return std::filesystem::absolute(cwd.empty() ? origin : origin / u8_path(cwd), ec).lexically_normal();
}

std::string config_path(const json& cfg, const std::string& p) {
    if (p.empty() || p == core::kBuiltinExpertProfile || u8_path(p).is_absolute()) return p;
    return u8_str((config_base(cfg) / u8_path(p)).lexically_normal());
}

json read_config(const std::string& path) {
    std::string text;
    if (!lamina::platform::read_whole_file(u8_path(path), text)) throw ConfigError(path + " cannot be read");
    if (starts_with(text, "\xEF\xBB\xBF")) text.erase(0, 3);   // Notepad adds a BOM
    json cfg;
    std::string err;
    if (!py_loads(text, cfg, &err))
        throw ConfigError(
            path + " is not valid JSON: " + err +
            ". Check the commas between the entries of \"args\" (each "
            "option and each value is its own quoted entry, e.g. \"--ple-io\", \"mmap\",) and that no entry is "
            "followed by a comma at the end of a list.");
    if (!cfg.is_object()) throw ConfigError(path + " is not a JSON object");
    args_to_list(cfg);
    return cfg;
}

json args_as_list(const json& args) {
    json out = json::array();
    if (args.is_array()) return args;
    if (!args.is_object()) return out;
    for (auto it = args.begin(); it != args.end(); ++it) {
        const json& v = it.value();
        if (v.is_null()) continue;
        if (v.is_boolean()) {
            out.push_back((v.get<bool>() ? "--" : "--no-") + it.key());
            continue;
        }
        out.push_back("--" + it.key());
        if (v.is_array())
            for (const json& x : v) out.push_back(value_text(x));
        else out.push_back(value_text(v));
    }
    return out;
}

std::optional<json> args_as_object(const json& args) {
    if (!args.is_array()) return std::nullopt;
    auto value = [](const std::string& s) -> json {   // a number when the text is one that writes back the same
        json j;
        if (!s.empty() && (std::isdigit((unsigned char) s[0]) || s[0] == '-') && py_loads(s, j) && j.is_number() &&
            py_dumps(j) == s)
            return j;
        return s;
    };
    json out = json::object();
    for (size_t i = 0; i < args.size();) {
        const std::string f = value_text(args[i]);
        if (!is_flag(f)) return std::nullopt;   // a value before any flag
        size_t j = i + 1;
        while (j < args.size() && !is_flag(value_text(args[j]))) ++j;
        std::string key = f.substr(2);
        json v;
        if (j == i + 1) {
            const bool no = starts_with(key, "no-");
            v = !no;
            if (no) key = key.substr(3);
        } else if (j == i + 2) {
            v = value(value_text(args[i + 1]));
        } else {
            v = json::array();
            for (size_t k = i + 1; k < j; ++k) v.push_back(value(value_text(args[k])));
        }
        if (out.contains(key)) return std::nullopt;   // a flag twice: the list says it, the object could not
        out[key] = std::move(v);
        i = j;
    }
    return out;
}

void args_to_list(json& cfg) {
    if (cfg.is_object() && jget(cfg, "args").is_object()) cfg["args"] = args_as_list(cfg["args"]);
}

void split_joined_args(json& cfg) {
    if (!jget(cfg, "args").is_array()) return;
    static const std::regex joined(R"(^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$)");
    static const std::regex flag(R"(^--[A-Za-z0-9][A-Za-z0-9-]*$)");
    json out = json::array();
    std::vector<std::string> changed;
    for (const auto& a : cfg["args"]) {
        std::smatch m;
        const std::string s = a.is_string() ? a.get<std::string>() : "";
        const bool value_place =
            !out.empty() && out.back().is_string() && std::regex_match(out.back().get_ref<const std::string&>(), flag);
        if (!a.is_string() || !std::regex_match(s, m, joined) || value_place) {
            out.push_back(a);
            continue;
        }
        out.push_back(m[1].str());
        out.push_back(std::string(strip(m[2].str())));
        changed.push_back(s);
    }
    if (changed.empty()) return;
    cfg["args"] = out;
    std::string list;
    for (const auto& c : changed) list += (list.empty() ? "" : ", ") + py_repr_value(json(c));
    log_line("the config's args hold " + list +
             " as one element each: split into the flag and its value (write them "
             "as two elements, e.g. \"--ple-io\", \"mmap\")");
}

void lift_reasoning_effort_arg(json& cfg) {
    if (!jget(cfg, "args").is_array()) return;
    json out = json::array(), value;
    const json& args = cfg["args"];
    for (size_t i = 0; i < args.size();) {
        const std::string a = args[i].is_string() ? args[i].get<std::string>() : "";
        if (a == "--reasoning-effort" && i + 1 < args.size()) {
            value = args[i + 1];
            i += 2;
        } else if (starts_with(a, "--reasoning-effort=")) {
            value = a.substr(a.find('=') + 1);
            ++i;
        } else {
            out.push_back(args[i]);
            ++i;
        }
    }
    if (value.is_null()) return;
    cfg["args"] = out;
    if (jget(cfg, "reasoning_effort").is_null()) cfg["reasoning_effort"] = value;
    log_line("'--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking level "
             "is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
             py_repr_value(cfg["reasoning_effort"]));
}

namespace {

/// `s` as a shell takes it as one word
std::string shell_word(const std::string& s) { return s.find(' ') == std::string::npos ? s : "\"" + s + "\""; }

/// this platform's script that downloads the draft layer, by its path where it lies (beside the program, as a release
/// has it; in the config's folder or the one above the program's, as in a clone), else by its name
std::string draft_layer_script(const json& cfg) {
    const std::filesystem::path self = u8_path(self_dir());
    std::error_code ec;
    for (const std::filesystem::path& dir :
         {self, std::filesystem::absolute(u8_path(config_path(cfg, ".")), ec), self.parent_path()}) {
        const std::filesystem::path script = dir / kDraftLayerScript;
        if (std::filesystem::is_regular_file(script, ec)) return shell_word(u8_str(script.lexically_normal()));
    }
#ifdef _WIN32
    return kDraftLayerScript;
#else
    return std::string("./") + kDraftLayerScript;
#endif
}

/// The args' drafter flags (--drafter and its earlier names, artifact/drafter.hpp) down to the last one, the one the
/// engine takes, the others taken out: its index (its file after it), or -1 where none names a file
ptrdiff_t last_drafter(json& args) {
    std::vector<size_t> at;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i].is_string() && lamina::is_drafter_flag(args[i].get<std::string>(), value_text(args[i + 1])))
            at.push_back(i++);
    if (at.empty()) return -1;
    for (size_t k = at.size() - 1; k-- > 0;) {   // the earlier ones, from the back: the indices before them hold
        args.erase(at[k]);
        args.erase(at[k]);
    }
    return (ptrdiff_t) (at.back() - 2 * (at.size() - 1));
}

bool is_gguf(const std::string& name) { return ends_with(lower(name), ".gguf"); }

/// Inkling 2's DSpark beside the model: the smallest dspark-*.gguf in its folder, else in its dspark/ folder (unsloth's
/// layout), else the checkpoint's own mtp.safetensors beside it (the same weights in BF16; Lucebox's files carry it),
/// made Q8_0 as the engine loads it; empty where none is
std::filesystem::path find_dspark(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    const auto named = [](const std::string& n) { return starts_with(n, "dspark-") && is_gguf(n); };
    for (const fs::path& dir : {model_dir, model_dir / "dspark"})
        if (const std::vector<fs::path> found = files_in(dir, named); !found.empty()) return found.front();
    std::error_code ec;
    if (const fs::path mtp = model_dir / "mtp.safetensors";
        fs::is_regular_file(mtp, ec) && lamina::inkling2::mtp_file(u8_str(mtp)))
        return mtp;
    return {};
}

/// Hy4-flash's DFly in `dir` as its checkpoint has it (DFly2; Hy4.1-flash's DFly2.1): a safetensors shard of
/// model.dfly_layers.* (the checkpoint's last) with the checkpoint's config.json beside it, which names DFly's layers
/// (dfly_target_kv_layers); of several shards the first by name; empty where none is
std::filesystem::path dfly_in(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::string text;
    if (!lamina::platform::read_whole_file(dir / "config.json", text)) return {};
    if (text.find("\"dfly_target_kv_layers\"") == std::string::npos) return {};
    std::vector<fs::path> shards = files_in(dir, [](const std::string& n) { return ends_with(n, ".safetensors"); });
    std::sort(shards.begin(), shards.end());
    for (const fs::path& s : shards)   // (each shard's header alone is read)
        if (lamina::drafter_kind(u8_str(s)) == lamina::DrafterKind::DFly2) return s;
    return {};
}

/// Hy4-flash's DFly beside the model, else in a folder inside the model's (the first by name that holds one; the
/// hidden ones not looked into); empty where none is
std::filesystem::path find_dfly(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::path p = dfly_in(model_dir); !p.empty()) return p;
    std::vector<fs::path> dirs;
    for (fs::directory_iterator it(model_dir, ec), end; !ec && it != end; it.increment(ec))
        if (std::error_code own; it->is_directory(own) && !starts_with(u8_str(it->path().filename()), "."))
            dirs.push_back(it->path());
    std::sort(dirs.begin(), dirs.end());
    for (const fs::path& d : dirs)
        if (fs::path p = dfly_in(d); !p.empty()) return p;
    return {};
}

/// Gemma 4's drafter beside the model: the smallest gemma4-assistant GGUF in its folder made for the model's width
/// (embedding_length_out: unsloth's mtp-*.gguf); empty where none is
std::filesystem::path find_assistant(const std::filesystem::path& model_dir, const std::string& model) {
    namespace fs = std::filesystem;
    int64_t width = -1;
    try {
        const GgufFile f(model);
        if (const MetaValue* n = f.get(std::string(gemma4::kArch) + ".embedding_length"); n != nullptr && n->is_int())
            width = (int64_t) n->u;
    } catch (const std::exception&) {
        return {};
    }
    for (const fs::path& p : files_in(model_dir, is_gguf)) {
        try {
            const GgufFile d(u8_str(p));
            const MetaValue* a = d.get("general.architecture");
            const MetaValue* out = d.get(std::string(gemma4::kDraftArch) + ".embedding_length_out");
            if (a != nullptr && a->s == gemma4::kDraftArch && out != nullptr && out->is_int() &&
                (int64_t) out->u == width)
                return p;
        } catch (const std::exception&) {}
    }
    return {};
}

/// What a file's MTP block must share with its model's trunk: the width, the experts, the trunk's layers (block_count
/// less the next-token layers) and their experts' widths (one for all: qwen4exp's; one a layer: nemochonk's); empty
/// where one is missing
std::vector<uint64_t> trunk_facts(const GgufFile& f, const std::string& arch) {
    std::vector<uint64_t> out;
    for (const char* k : {".embedding_length", ".expert_count", ".block_count"}) {
        const MetaValue* v = f.get(arch + k);
        if (v == nullptr || !v->is_int()) return {};
        out.push_back(v->u);
    }
    const uint64_t blocks = out.back();
    const MetaValue* n = f.get(arch + ".nextn_predict_layers");
    const uint64_t own = n != nullptr && n->is_int() ? n->u : 0;
    if (own >= blocks) return {};
    out.back() -= own;
    std::vector<uint64_t> widths;
    if (!f.numbers_or_one(arch + ".expert_feed_forward_length", (size_t) blocks, widths).empty()) return {};
    out.insert(out.end(), widths.begin(), widths.begin() + (ptrdiff_t) (blocks - own));
    return out;
}

/// An MTP head beside the model `model` of architecture `arch`, whose files hold no block of their own: of the GGUF
/// files in its folder holding a block alone (gguf_mtp_head: unsloth's mtp-*.gguf) that follows the model's trunk, the
/// one of the fewest bytes in VRAM (its block's: a head's copies of the embedding and the head are not read, the
/// model's are); empty where none is
std::filesystem::path find_mtp_head(const std::filesystem::path& model_dir, const std::string& model,
                                    const std::string& arch) {
    namespace fs = std::filesystem;
    std::vector<uint64_t> trunk;
    try {
        trunk = trunk_facts(GgufFile(gguf_split_paths(model, true).front()), arch);
    } catch (const std::exception&) {
        return {};
    }
    if (trunk.empty()) return {};
    fs::path best;   // (of two alike the smaller file: files_in's order)
    uint64_t best_block = 0;
    for (const fs::path& p : files_in(model_dir, is_gguf)) {
        uint64_t block = 0;
        try {
            const GgufFile f(u8_str(p));
            const MetaValue* a = f.get("general.architecture");
            if (a == nullptr || a->s != arch || !lamina::gguf_mtp_head(f, arch) || trunk_facts(f, arch) != trunk)
                continue;
            for (const TensorInfo& t : f.tensors())
                if (block_layer(t.name) >= 0) block += tensor_payload_bytes(t);
        } catch (const std::exception&) {
            continue;
        }
        if (best.empty() || block < best_block) {
            best = p;
            best_block = block;
        }
    }
    return best;
}

/// Whether the model file `path` (any of its shards) has an MTP block of its own (`arch`.nextn_predict_layers:
/// Qwen4-35B-A3B's), which the engine drafts with where no --drafter names a layer
bool own_mtp_block(const std::string& path, const std::string& arch) {
    try {
        const GgufFile f(gguf_split_paths(path, true).front());
        const MetaValue* n = f.get(arch + ".nextn_predict_layers");
        return n != nullptr && n->is_int() && n->u > 0;
    } catch (const std::exception&) {
        return false;
    }
}

}   // namespace

std::string resolve_draft_layer(json& cfg, const std::string& arch) {
    if (lamina::family_facts(arch).drafts != lamina::DraftSource::kDraftLayer || !jget(cfg, "args").is_array())
        return "";
    namespace fs = std::filesystem;
    json& args = cfg["args"];
    std::error_code ec;
    const fs::path model_dir = fs::absolute(u8_path(model_file(cfg)), ec).parent_path().lexically_normal();
    // a model file with an MTP block of its own drafts with it (--no-mtp: none): no layer added, none asked for
    const bool own = own_mtp_block(model_file(cfg), arch);
    // the warning's parts: why, the folder the download goes to, what the config needs then
    std::string why, into = shell_word(u8_str(model_dir)), then = ": the server takes it from beside the model";
    bool named = false;
    if (const ptrdiff_t i = last_drafter(args); i >= 0) {
        const std::string flag = value_text(args[i]), name = value_text(args[i + 1]);
        const fs::path at = fs::absolute(u8_path(config_path(cfg, name)), ec).lexically_normal();
        if (fs::is_regular_file(at, ec)) return "";   // the engine reads it (and refuses a file of another kind)
        if (own) {                                    // (the engine stops at a file it cannot read)
            args.erase((size_t) i);
            args.erase((size_t) i);
            return "[lamina] " + flag + " " + name + " is not there: the model file's MTP block drafts";
        }
        const bool folder = fs::is_directory(at, ec);
        std::string gone;   // a folder of the earlier layout: what the engine cannot do without
        for (const char* f : {"dense.txt", "dense.bin", "experts.bin"})
            if (folder && !fs::is_regular_file(at / f, ec)) gone += (gone.empty() ? "" : ", ") + std::string(f);
        if (folder && gone.empty()) return "";
        named = true;
        why = flag + " " + name +
              (folder ? " is a folder without " + gone + " (the layer's earlier layout)" : " is not there");
        if (!folder && at.filename() == kDraftLayerFile) {   // download it where the config names it
            into = shell_word(u8_str(at.parent_path()));
            then.clear();
        } else {
            then = ",\n         then take \"" + flag + "\", \"" + name +
                   "\" out of the config's \"args\": the server takes "
                   "the file from beside the model";
        }
        args.erase((size_t) i);   // the engine stops at a file it cannot read
        args.erase((size_t) i);
    }
    if (!named && own) return "";
    if (!named) {   // none named: the layer's file beside the model, else beside the program
        for (const fs::path& dir : {model_dir, u8_path(self_dir())}) {
            const fs::path at = (dir / kDraftLayerFile).lexically_normal();
            if (fs::is_regular_file(at, ec)) {
                args.push_back(lamina::kDrafterFlag);
                args.push_back(u8_str(at));
                return "[lamina] draft layer: " + u8_str(at);
            }
        }
        why = std::string("no ") + kDraftLayerFile +
              " beside the model or the program, and the config's \"args\" name no "
              "--drafter";
    }
    if (const fs::path head = find_mtp_head(model_dir, model_file(cfg), arch); !head.empty()) {
        args.push_back(lamina::kDrafterFlag);
        args.push_back(u8_str(head));
        return "[lamina] draft layer: " + u8_str(head) + ", an MTP head (" + why + ")";
    }
    return "[lamina] WARNING: no draft layer (" + why +
           "): generation runs without its drafts, a verify window a "
           "token, and is slower.\n         Download it (0.8 GB) with  " +
           draft_layer_script(cfg) + " " + into + "  (or from\n         " + kDraftLayerUrl + ")" + then;
}

namespace {
/// the drafter file of a family's drafts' `source` beside the model in `model_dir`; empty where none is (or the source
/// is no file: an MTP head where the model's file has its own block)
std::filesystem::path drafter_beside(DraftSource source, const std::filesystem::path& model_dir,
                                     const std::string& model, const std::string& arch) {
    switch (source) {
        case DraftSource::kDSpark: return find_dspark(model_dir);
        case DraftSource::kDFly2: return find_dfly(model_dir);
        case DraftSource::kAssistant: return find_assistant(model_dir, model);
        case DraftSource::kMtpHead:
            return own_mtp_block(model, arch) ? std::filesystem::path() : find_mtp_head(model_dir, model, arch);
        default: return {};
    }
}
}   // namespace

std::string resolve_drafter(json& cfg, const std::string& arch) {
    const lamina::DraftSource source = lamina::family_facts(arch).drafts;
    const bool dfly = source == lamina::DraftSource::kDFly2;
    if ((source != lamina::DraftSource::kDSpark && !dfly && source != lamina::DraftSource::kAssistant &&
         source != lamina::DraftSource::kMtpHead) ||
        !jget(cfg, "args").is_array())
        return "";
    namespace fs = std::filesystem;
    json& args = cfg["args"];
    std::error_code ec;
    const std::string per_step = EngineArgs(args_of(cfg)).value("--drafts-per-step").value_or("");
    // drafts asked for: Inkling 2's 7, Gemma 4's 3 and Mistral 5 Nano's 2 by default, Hy4-flash's none (its preset's
    // 4)
    const bool drafts = per_step.empty() ? !dfly : per_step != "0";
    if (const ptrdiff_t i = last_drafter(args); i >= 0) {
        const std::string flag = value_text(args[i]), name = value_text(args[i + 1]);
        if (fs::is_regular_file(fs::absolute(u8_path(config_path(cfg, name)), ec), ec)) return "";
        args.erase((size_t) i);   // the engine stops at a file that is not there (Hy4-flash's with no drafts asked too)
        args.erase((size_t) i);
        if (!drafts) return "";
        return "[lamina] WARNING: no drafter (" + flag + " " + name + " is not there): " +
               (dfly ? "the model file's MTP block drafts instead (none with --no-mtp)"
                : source == lamina::DraftSource::kMtpHead && own_mtp_block(model_file(cfg), arch)
                    ? "the model file's MTP block drafts instead"
                    : "generation runs without its drafts");
    }
    if (!drafts) return "";
    const fs::path model_dir = fs::absolute(u8_path(model_file(cfg)), ec).parent_path().lexically_normal();
    const fs::path found = drafter_beside(source, model_dir, model_file(cfg), arch);
    if (found.empty()) return "";
    args.push_back(lamina::kDrafterFlag);
    args.push_back(u8_str(found.lexically_normal()));
    return "[lamina] drafter: " + u8_str(found.lexically_normal());
}

namespace {

/// the "gpu" value's items: numbers, cards' texts (a comma inside one is its settings') or objects; a text of numbers
/// and commas ("0,2") its numbers, a JSON text ("[0, 2]") its items
std::vector<json> gpu_items(const json& g) {
    std::vector<json> out;
    auto text = [&](const std::string& raw) {
        const std::string s(strip(raw));
        if (s.empty()) return;
        if (s[0] == '[' || s[0] == '{') {
            json j;
            if (py_loads(s, j)) {
                if (j.is_array())
                    for (const json& x : j) out.push_back(x);
                else out.push_back(j);
                return;
            }
        }
        const std::vector<std::string> parts = split(s, ",");
        const bool numbers = std::all_of(parts.begin(), parts.end(),
                                         [](const std::string& p) { return core::card_number(strip(p)).has_value(); });
        if (!numbers) {
            out.push_back(s);
            return;
        }
        for (const std::string& p : parts) out.push_back(*core::card_number(strip(p)));
    };
    if (g.is_array()) {
        for (const json& x : g) {
            if (x.is_string()) text(x.get<std::string>());
            else if (!x.is_null()) out.push_back(x);
        }
    } else if (g.is_string()) {
        text(g.get<std::string>());
    } else if (!g.is_null()) {
        out.push_back(g);
    }
    return out;
}

bool numbers_only(const std::vector<json>& items) {
    return std::all_of(items.begin(), items.end(), [](const json& x) { return x.is_number_integer(); });
}

/// a JSON value as a card setting's text: text as it is, a number as JSON writes it
}   // namespace

std::vector<int> gpu_list(const json& cfg) {
    const std::vector<json> items = gpu_items(jget(cfg, "gpu"));
    std::vector<int> out;
    if (!numbers_only(items)) return out;   // cards: gpu_cards
    for (const json& x : items) out.push_back(x.get<int>());
    return out;
}

std::optional<std::vector<std::string>> gpu_cards(const json& cfg) {
    const std::vector<json> items = gpu_items(jget(cfg, "gpu"));
    if (items.empty() || numbers_only(items)) return std::nullopt;
    std::vector<std::string> out;
    for (const json& x : items) {
        std::string text;
        if (x.is_object()) {
            const json& id = jget(x, "id");
            if (id.is_null())
                throw ConfigError("\"gpu\": " + py_repr_value(x) + " names no card: {\"id\": \"RTX 3090\", ...}");
            text = value_text(id);
            for (auto it = x.begin(); it != x.end(); ++it)
                if (it.key() != "id") text += "," + it.key() + "=" + value_text(it.value());
        } else {
            text = value_text(x);
        }
        program::GpuCard card;
        std::string why;
        if (!program::parse_gpu_card(text, card, why)) throw ConfigError("\"gpu\": " + why);
        out.push_back(text);
    }
    return out;
}

std::optional<std::vector<json>> card_objects(const json& cfg) {
    const std::optional<std::vector<std::string>> texts = gpu_cards(cfg);
    if (!texts) return std::nullopt;
    std::vector<json> out;
    for (const std::string& t : *texts) {   // "id,key=value,..." as parse_gpu_card took it
        const std::vector<std::string> items = split(t, ",");
        json c = {{"id", std::string(strip(items[0]))}};
        for (size_t i = 1; i < items.size(); ++i) {
            const std::string item(strip(items[i]));
            const size_t eq = item.find('=');
            if (eq != std::string::npos)
                c[lower(std::string(strip(item.substr(0, eq))))] = std::string(strip(item.substr(eq + 1)));
        }
        out.push_back(std::move(c));
    }
    return out;
}

json cards_json(const std::vector<json>& cards) {
    auto number = [](const json& c) {
        const std::string id = value_text(c["id"]);
        return c.size() == 1 && core::card_number(id).has_value();
    };
    const bool objects = std::all_of(cards.begin(), cards.end(), number);
    json out = json::array();
    for (const json& c : cards) out.push_back(c.size() == 1 && !objects ? c["id"] : c);
    return out;
}

json gpu_canonical(const json& g) {
    const std::vector<json> items = gpu_items(g);
    if (items.empty()) return g;
    json out = json::array();
    for (const json& x : items) out.push_back(x);
    return out;
}

EngineArgs::EngineArgs(const std::vector<std::string>& words) {
    // an option's words: the engine's own table, else the next word that is no option
    auto words_of = [](const std::string& flag) -> int {
        for (const program::OptionHelp& o : program::engine_options())
            if (flag == o.flag) return *o.value == '\0' ? 0 : 1;
        if (const program::DeprecatedOption* d = program::deprecated_option(flag.c_str()))
            return *d->value == '\0' ? 0 : 1;
        return -1;
    };
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        if (!is_flag(w)) continue;   // (a word no option took)
        const int n = words_of(w);
        if (n == 0) {
            opts_.emplace_back(w, "");
        } else if (i + 1 < words.size() && (n == 1 || !is_flag(words[i + 1]))) {
            opts_.emplace_back(w, words[++i]);
        } else if (n < 0) {
            opts_.emplace_back(w, "");   // (one the table does not list, no word after it: a switch)
        }
    }
}

std::optional<std::string> EngineArgs::value(std::string_view flag) const {
    for (auto it = opts_.rbegin(); it != opts_.rend(); ++it)
        if (it->first == flag) return it->second;
    return std::nullopt;
}

std::optional<std::string> EngineArgs::value_of(std::initializer_list<std::string_view> names) const {
    for (auto it = opts_.rbegin(); it != opts_.rend(); ++it)
        if (std::find(names.begin(), names.end(), it->first) != names.end()) return it->second;
    return std::nullopt;
}

std::vector<std::string> config_args(const json& cfg) { return args_of(cfg); }

std::vector<std::string> EngineArgs::values(std::string_view flag) const {
    std::vector<std::string> out;
    for (const auto& [f, v] : opts_)
        if (f == flag) out.push_back(v);
    return out;
}

namespace {
bool names_tiers(const std::string& flag) { return flag == "--second-gpu" || flag == "--tier-gpus"; }

/// the GPUs --second-gpu's value names (a negative number: none)
std::vector<std::string> tier_names(const std::string& list) {
    std::vector<std::string> out;
    for (const std::string& x : split(list, ",")) {
        const std::string s(strip(x));
        if (!s.empty() && s[0] != '-') out.push_back(s);
    }
    return out;
}

/// `args` without the GPUs they name
std::vector<std::string> without_gpu_names(const std::vector<std::string>& args) {
    std::vector<std::string> out;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if ((a == "--main-gpu" || a == "--gpu" || names_tiers(a)) && i + 1 < args.size()) ++i;
        else out.push_back(a);
    }
    return out;
}
}   // namespace

std::vector<std::string> engine_cards(const json& cfg) {
    if (auto cards = gpu_cards(cfg)) return *cards;
    const std::vector<std::string> args = args_of(cfg);
    std::vector<std::string> out = EngineArgs(args).values("--gpu");
    if (!out.empty()) return out;
    std::optional<std::string> main;
    std::vector<std::string> tiers;
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == "--main-gpu") main = args[i + 1];
        if (names_tiers(args[i])) tiers = tier_names(args[i + 1]);
    }
    if (!main && tiers.empty()) return out;
    out.push_back(main.value_or(""));
    out.insert(out.end(), tiers.begin(), tiers.end());
    return out;
}

namespace {
// CUDA_VISIBLE_DEVICES as the process started with it or the config's "env" sets it (the server sets its own for the
// engine later): the cards CUDA shows this process, numbers in the bus order (main sets it) or UUIDs or their starts;
// nullopt: not set, or a form read here as all of them (MIG)
std::optional<std::vector<std::string>> visible_cards(const char* v) {
    std::optional<std::vector<std::string>> out;
    if (v == nullptr) return out;
    out.emplace();
    for (std::string item : split(v, ",")) {
        item = std::string(strip(item));
        if (item.empty()) break;   // (CUDA stops at the first item it cannot read)
        if (lower(item).rfind("mig-", 0) == 0) return std::optional<std::vector<std::string>>();
        out->push_back(lower(item));
    }
    return out;
}
std::optional<std::vector<std::string>> g_visible = visible_cards(std::getenv("CUDA_VISIBLE_DEVICES"));

bool visible(const GpuInfo& g) {
    if (!g_visible) return true;
    for (const std::string& v : *g_visible) {
        const std::optional<int> number = core::card_number(v);
        if (number ? *number == g.index : lower(g.uuid).rfind(v, 0) == 0) return true;
    }
    return false;
}
}   // namespace

void read_visible_cards(const json& cfg) {
    if (const json& v = jget(jget(cfg, "env"), "CUDA_VISIBLE_DEVICES"); !v.is_null())
        g_visible = visible_cards(value_text(v).c_str());
}

std::optional<GpuInfo> gpu_from_smi(const std::string& line) {
    std::vector<std::string> f = split(line, ",");
    for (auto& x : f) x = std::string(strip(x));
    auto digits = [](const std::string& s) { return !s.empty() && std::all_of(s.begin(), s.end(), ::isdigit); };
    if (f.size() != 8 || !digits(f[0])) return std::nullopt;
    GpuInfo g{(int) std::strtol(f[0].c_str(), nullptr, 10), f[1], f[2], f[3]};
    g.memory_mib = digits(f[4]) ? std::atoll(f[4].c_str()) : -1;
    const size_t dot = f[5].find('.');   // "8.6"; "[N/A]" where the driver does not say
    if (dot != std::string::npos && std::isdigit((unsigned char) f[5][0]))
        g.cc = std::atoi(f[5].c_str()) * 10 + std::atoi(f[5].c_str() + dot + 1);
    g.display = lower(f[6]) == "enabled";
    g.driver = f[7];
    return g;
}

namespace {
// a PCI bus id's domain, bus and device, nvidia-smi's ("00000000:01:00.0") and CUDA's ("0000:01:00.0") alike
bool same_bus(const std::string& a, const std::string& b) {
    const std::optional<core::PciBus> x = core::parse_pci_bus(a);
    return x && x == core::parse_pci_bus(b);
}
}   // namespace

std::vector<GpuInfo> nvidia_gpus() {
    std::vector<GpuInfo> out;
    try {
        SpawnOptions o;
        const char* smi = std::getenv("LAMINA_NVIDIA_SMI");
        o.args = {smi != nullptr && *smi != '\0' ? smi : "nvidia-smi",
                  "--query-gpu=index,name,pci.bus_id,uuid,memory.total,compute_cap,display_active,"
                  "driver_version",
                  "--format=csv,noheader,nounits"};
        o.in = SpawnOptions::null;
        o.out = SpawnOptions::pipe;
        o.err = SpawnOptions::null;
        Process p(o);
        std::string line;
        while (p.read_line(line, 30) == 1) {
            std::optional<GpuInfo> g = gpu_from_smi(line);
            if (!g) continue;
            bool known = false;   // (the display flag reads off while a monitor sleeps: NVML's desktop use too)
            g->display = g->display || core::gpu_in_desktop_use(g->bus_id, known);
            g->display_known = known || g->display;
            if (visible(*g)) out.push_back(std::move(*g));
        }
        p.wait(30);
    } catch (const std::exception&) {}
    const bool unknown = std::any_of(out.begin(), out.end(), [](const GpuInfo& g) { return g.memory_mib < 0; });
    if (out.empty() || unknown) {
        // CUDA's own list (its CUDA_VISIBLE_DEVICES applied; the bus order, main sets it): a card's memory nvidia-smi
        // does not say (a GPU of unified memory: the system's), or every card where it lists none (no nvidia-smi)
        const std::vector<core::GpuInfo> cuda = core::list_gpus(true);
        if (out.empty()) {
            for (const core::GpuInfo& c : cuda) {
                GpuInfo g{c.ordinal, c.name, c.bus_id, c.uuid};
                g.memory_mib = (int64_t) (c.memory >> 20);
                g.cc = c.cc;
                g.display_known = false;
                out.push_back(std::move(g));
            }
        } else {
            for (GpuInfo& g : out)
                for (const core::GpuInfo& c : cuda)
                    if (g.memory_mib < 0 && same_bus(g.bus_id, c.bus_id)) g.memory_mib = (int64_t) (c.memory >> 20);
        }
    }
    for (GpuInfo& g : out) g.speed = core::gpu_speed(g.bus_id);
    if (const int64_t cap = (int64_t) (core::vram_cap_bytes() >> 20); cap > 0)
        for (GpuInfo& g : out) g.memory_mib = std::min(g.memory_mib, cap);
    return out;
}

int pick_main_gpu(const std::vector<GpuInfo>& gpus, const std::vector<int>& allowed) {
    std::vector<core::MainCard> cards;   // (a compute capability nvidia-smi does not say: the engine's check decides)
    for (const GpuInfo& g : gpus)
        cards.push_back({g.index, g.cc, g.display, g.memory_mib,
                         allowed.empty() || std::find(allowed.begin(), allowed.end(), g.index) != allowed.end()});
    return core::pick_main_card(cards);
}

int find_gpu(const std::string& spec_in, const std::vector<GpuInfo>& gpus, std::string* why) {
    // a number (or, when no card has it, a word of a name: "3090"), a UUID or its start, a PCI bus id, or a name or a
    // part of one (a whole name first): core::find_cards, nvidia-smi's numbers
    const std::string s(strip_chars(strip(spec_in), "\"'"));
    std::vector<core::CardName> cards;
    for (const GpuInfo& g : gpus) cards.push_back({g.index, g.name, g.bus_id, g.uuid});
    const std::vector<size_t> hits = core::find_cards(cards, s);
    if (hits.size() == 1) return gpus[hits[0]].index;
    if (why != nullptr) {   // the engine's words (core::find_gpu), nvidia-smi's list in place of CUDA's
        const bool num = !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (gpus.empty()) {
            *why = "nvidia-smi lists no GPU";
        } else if (hits.empty() && num) {
            *why = "no GPU " + s + " (nvidia-smi lists " + std::to_string(gpus.size()) + ") or GPU named so";
        } else if (hits.empty()) {
            *why = "no GPU is " + s;
        } else {
            *why = "several GPUs match " + s + " (name one by its UUID):";
            for (const size_t i : hits)
                *why += " " + std::to_string(gpus[i].index) + " " + gpus[i].name + " " + gpus[i].uuid + ";";
            why->pop_back();
        }
    }
    return -1;
}

std::vector<int> engine_gpus(const json& cfg, const std::string& arch) { return engine_gpus(cfg, nvidia_gpus(), arch); }

std::vector<int> engine_gpus(const json& cfg, const std::vector<GpuInfo>& gpus, const std::string& arch,
                             std::string* why) {
    // "gpu" as numbers: the cards the engine sees, by their places there
    const std::vector<int> listed = gpu_list(cfg);
    std::vector<GpuInfo> seen = listed.empty() ? gpus : std::vector<GpuInfo>(listed.size());
    for (size_t i = 0; i < listed.size(); ++i) {
        for (const GpuInfo& g : gpus)
            if (g.index == listed[i]) seen[i] = g;
        seen[i].index = (int) i;
    }
    const std::vector<std::string> cards = engine_cards(cfg);
    if (cards.empty() && seen.empty()) return {};
    // none named (or auto first): the first of the numbers, else the engine's pick, core::pick_main_gpu's rule (0 where
    // nvidia-smi lists nothing)
    const int picked = listed.empty() ? pick_main_gpu(seen, {}) : 0;
    int main_gpu = picked >= 0 && !seen.empty() ? seen[(size_t) picked].index : 0;
    auto name = [](const std::string& card) { return std::string(strip(card.substr(0, card.find(',')))); };
    auto index = [&](const std::string& spec, std::string* w) {   // a number as given when nvidia-smi lists nothing
        if (const std::optional<int> k = core::card_number(spec); seen.empty() && k) return *k;
        return find_gpu(spec, seen, w);
    };
    std::vector<std::string> tiers;
    if (const std::string m = cards.empty() ? "" : name(cards[0]); m == "auto") {
        tiers.push_back("auto");
    } else if (!m.empty()) {
        std::string w;
        main_gpu = index(m, &w);
        if (main_gpu < 0) {   // the engine stops at it; said with what named it
            const char* by = gpu_cards(cfg)                          ? "\"gpu\""
                             : EngineArgs(args_of(cfg)).has("--gpu") ? "--gpu"
                                                                     : "--main-gpu";
            if (why != nullptr) *why = std::string(by) + " " + m + ": " + w;
            return {};
        }
    }
    for (size_t i = 1; i < cards.size(); ++i) tiers.push_back(name(cards[i]));
    const int most = family_facts(arch).most_cards;
    std::vector<int> out = {main_gpu};
    auto add = [&](int i) {
        if (i >= 0 && std::find(out.begin(), out.end(), i) == out.end() && (most == 0 || (int) out.size() < most))
            out.push_back(i);
    };
    if (tiers.size() == 1 && tiers[0] == "auto") {   // as the engine's auto: the cards it runs on
        for (const GpuInfo& g : seen)
            if (g.cc == 0 || g.cc >= 80) add(g.index);
    } else {
        for (const std::string& t : tiers) add(index(t, nullptr));   // (one no card matches the engine leaves out)
    }
    for (int& i : out)
        if (!listed.empty()) i = listed[(size_t) i];
    return out;
}

std::optional<std::vector<std::string>> effort_end_args(const json& cfg, const Tokenizer& tok) {
    if (jget(cfg, "effort_position") != "end") return std::nullopt;
    const std::vector<int32_t> role = tok.encode("system", true);
    if (role.size() != 1) {
        log_line("effort_position \"end\" needs the role \"system\" to be one token: the reasoning effort stays at the "
                 "top of the prompt");
        return std::nullopt;
    }
    log_line(
        "effort_position end: a request's non-default reasoning effort goes right before the answer, so changing it "
        "keeps the cached conversation");
    return std::vector<std::string>{"--tail-role-token", std::to_string(role[0])};
}

double engine_silence_s(const json& cfg) {
    const json& v = jget(cfg, "engine_silence_s");
    return v.is_number() ? v.get<double>() : kEngineSilenceDefaultS;
}

std::optional<int64_t> parallel_of(const json& cfg) {
    const json& n = jget(cfg, "parallel");
    if (n.is_null() || n == false) return std::nullopt;
    if (!n.is_number_integer() || n.get<int64_t>() < 1 || n.get<int64_t>() > kParallelFlagMax)
        throw ConfigError("parallel (--parallel) must be a whole number of requests in 1.." +
                          std::to_string(kParallelFlagMax) + ", not " + py_repr_value(n));
    return n.get<int64_t>();
}

void say_parallel_limit(const json& cfg) {
    const std::optional<int64_t> n = parallel_of(cfg);
    const std::string most = std::to_string(core::kMostSessions);
    if (n && *n > core::kMostSessions)
        log_line("\"parallel\": " + std::to_string(*n) + " - the engine runs at most " + most +
                 " requests together; it will use " + most);
}

std::vector<std::string> engine_args(const json& cfg) {
    std::vector<std::string> args = args_of(cfg);
    // the config's "model" when its args name none
    if (!EngineArgs(args).has("--native") && !jstr(cfg, "model").empty())
        args.insert(args.begin(), {"--native", config_path(cfg, jstr(cfg, "model"))});
    // "gpu" as cards: a --gpu each, in place of the args' own GPU names; as numbers (the cards the engine sees): the
    // first runs the model where the args name no main GPU
    if (const auto cards = gpu_cards(cfg)) {
        args = without_gpu_names(args);
        for (const std::string& c : *cards) args.insert(args.end(), {"--gpu", c});
    } else if (const EngineArgs ea(args); !gpu_list(cfg).empty() && !ea.has("--gpu") && !ea.has("--main-gpu")) {
        args.insert(args.begin(), {"--gpu", "0"});   // (before a --second-gpu: a --gpu after one takes its place)
    }
    // "p2p": the GPUs' peer access, the engine's --p2p - its text, or {"CARD+CARD": "MODE", ...} as its rules in order
    if (const json& p2p = jget(cfg, "p2p"); !p2p.is_null() && !EngineArgs(args).has("--p2p")) {
        std::string text;
        if (p2p.is_string()) {
            text = p2p.get<std::string>();
        } else if (p2p.is_boolean()) {
            text = p2p.get<bool>() ? "auto" : "off";
        } else if (p2p.is_object()) {
            for (const auto& [pair, mode] : p2p.items())
                text +=
                    (text.empty() ? "" : ",") + pair + "=" + (mode.is_string() ? mode.get<std::string>() : mode.dump());
        }
        if (!text.empty()) args.insert(args.end(), {"--p2p", text});
    }
    // the "vision" section is the engine's --vision (without it the server advertised images and the engine
    // refused every picture)
    if (jget(cfg, "vision").is_object() && !EngineArgs(args).has("--vision")) args.push_back("--vision");
    // opt-in: "parallel": N - up to N requests decode together in the engine's batch slots
    const std::optional<int64_t> n = parallel_of(cfg);
    if (const EngineArgs ea(args); n && *n > 1 && !ea.has("--batch") && !ea.has("--slots"))
        args.insert(args.end(), {"--batch", std::to_string(*n)});
    // opt-in: "expert_profile_save": the engine saves what its adaptive tier learned there, and the next start
    // begins from it when it is a profile of the same model
    const json& save = jget(cfg, "expert_profile_save");
    if (!save.is_string() || strip(save.get<std::string>()).empty() || EngineArgs(args).has("--expert-profile-save"))
        return args;
    args.insert(args.end(), {"--expert-profile-save", save.get<std::string>()});
    const json& every = jget(cfg, "expert_profile_save_every");
    if (every.is_number() && every.get<double>() >= 0)
        args.insert(args.end(),
                    {"--expert-profile-save-every",
                     every.is_number_integer() ? std::to_string(every.get<int64_t>()) : py_repr(every.get<double>())});
    // the profile the engine would start from: the args' --expert-profile, else (--serve) the built-in one of the
    // model's shape (the one a config's earlier path to the clone's data/expert-profile.bin stands for too)
    auto at = std::find(args.begin(), args.end(), "--expert-profile");
    const bool named = at != args.end() && at + 1 != args.end();
    const auto learned = profile_shape(config_path(cfg, save.get<std::string>()));
    const bool builtin = !named || *(at + 1) == core::kBuiltinExpertProfile ||
                         core::legacy_expert_profile_path(config_path(cfg, *(at + 1)));
    const auto base = !builtin ? profile_shape(config_path(cfg, *(at + 1)))
                      : learned && !core::builtin_expert_profile(learned->first, learned->second).empty()
                          ? learned
                          : std::nullopt;
    if (learned && learned == base) {
        if (named) *(at + 1) = save.get<std::string>();
        else args.insert(args.end(), {"--expert-profile", save.get<std::string>()});
    }
    return args;
}

std::vector<std::string> deprecated_options(const json& file, const std::vector<std::string>& line) {
    std::vector<std::string> out;
    auto add = [&](const std::string& note) {
        if (std::find(out.begin(), out.end(), note) == out.end()) out.push_back(note);
    };
    if (EngineArgs(args_of(file)).has("--native")) add("--native: the config's \"model\"");
    auto scan = [&](const std::vector<std::string>& args) {
        for (size_t i = 0; i < args.size(); ++i) {
            const program::DeprecatedOption* d = program::deprecated_option(args[i].c_str());
            if (d == nullptr) continue;
            std::string used = args[i];
            if (*d->value && i + 1 < args.size()) used += " " + shell_word(args[++i]);
            add(used + ": " + d->instead);
        }
    };
    scan(line);
    return out;
}

namespace {
/// the command line's older GPU flags over the config's cards, whose places they take as the engine has a later flag
/// take an earlier --gpu's: --main-gpu the first card's (its settings stay), --second-gpu the others' (-1: none)
void place_named_gpus(json& cfg, std::vector<EngineOption>& opts) {
    std::optional<std::vector<json>> cards = card_objects(cfg);
    std::optional<std::string> main, tiers;
    for (const EngineOption& o : opts) {
        if (o.size() > 1 && o[0] == "--main-gpu") main = o[1];
        if (o.size() > 1 && names_tiers(o[0])) tiers = o[1];
    }
    if (!cards || (!main && !tiers)) return;
    const bool pick = lower(value_text(cards->front()["id"])) == "auto";   // the engine's pick, every other GPU a tier
    if (pick && !main) {   // its pick with these tiers: no card says that, the flag alone does
        cfg.erase("gpu");
        cfg["args"] = without_gpu_names(args_of(cfg));
        return;
    }
    if (pick) *cards = {json{{"id", *main}}, json{{"id", "auto"}}};
    else if (main) cards->front()["id"] = *main;
    if (tiers) {
        cards->resize(1);
        for (const std::string& t : tier_names(*tiers)) cards->push_back(json{{"id", t}});
    }
    cfg["gpu"] = cards_json(*cards);
    std::erase_if(opts, [](const EngineOption& o) { return o[0] == "--main-gpu" || names_tiers(o[0]); });
}
}   // namespace

void apply_engine_options(json& cfg, std::vector<EngineOption> opts) {
    place_named_gpus(cfg, opts);
    if (opts.empty()) return;
    std::set<std::string> drop;
    bool drafter = false;   // the line names a drafter: the args' own go under any of its names
    for (const EngineOption& o : opts) {
        drop.insert(o[0]);
        const bool file = lamina::is_drafter_flag(o[0], o.size() > 1 ? o[1] : "");
        drafter = drafter || file;
        // its other form; not between a drafter's --mtp FILE and Hy4-flash's --no-mtp (the file's MTP block left
        // out), which are no one option's two forms
        const auto on = after_prefix(o[0], "--no-");
        const std::string other = on ? "--" + std::string(*on) : "--no-" + o[0].substr(2);
        const auto& names = lamina::drafter_flags();
        if (!file && std::find(names.begin(), names.end(), other) == names.end()) drop.insert(other);
    }
    const std::vector<std::string> args = args_of(cfg);
    json out = json::array();
    for (size_t i = 0; i < args.size();) {
        if (is_flag(args[i]) &&
            (drop.count(args[i]) > 0 ||
             (drafter && lamina::is_drafter_flag(args[i], i + 1 < args.size() ? args[i + 1] : "")))) {
            for (++i; i < args.size() && !is_flag(args[i]);) ++i;   // its values
            continue;
        }
        out.push_back(args[i++]);
    }
    for (const EngineOption& o : opts)
        for (const std::string& w : o) out.push_back(w);
    cfg["args"] = std::move(out);
}

std::string model_file(const json& cfg) {
    if (const auto native = EngineArgs(args_of(cfg)).value("--native")) return config_path(cfg, *native);
    const std::string model = jstr(cfg, "model");   // the config's "model" when its args name none
    return model.empty() ? "" : config_path(cfg, model);
}

const std::vector<std::pair<std::string, std::string>>& offline_env() {
    // what the common runtimes honour (Hugging Face, Transformers, pip, the proxies): an accidental call fails fast
    static const std::vector<std::pair<std::string, std::string>> env = {{"HF_HUB_OFFLINE", "1"},
                                                                         {"TRANSFORMERS_OFFLINE", "1"},
                                                                         {"HF_HUB_DISABLE_TELEMETRY", "1"},
                                                                         {"DO_NOT_TRACK", "1"},
                                                                         {"PIP_NO_INDEX", "1"},
                                                                         {"PIP_DISABLE_PIP_VERSION_CHECK", "1"},
                                                                         {"NO_PROXY", "*"},
                                                                         {"no_proxy", "*"},
                                                                         {"HTTP_PROXY", ""},
                                                                         {"HTTPS_PROXY", ""},
                                                                         {"http_proxy", ""},
                                                                         {"https_proxy", ""}};
    return env;
}

void apply_engine_env(const json& cfg, bool offline) {
    const std::vector<int> gpus = gpu_list(cfg);
    if (!gpus.empty()) {   // the GPU(s) as nvidia-smi numbers them (CUDA's own order can differ)
        std::string v;
        for (const int g : gpus) v += (v.empty() ? "" : ",") + std::to_string(g);
        set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        set_env("CUDA_VISIBLE_DEVICES", v);
    }
    const json& env = jget(cfg, "env");   // engine settings the config carries
    if (env.is_object())
        for (auto it = env.begin(); it != env.end(); ++it) set_env(it.key(), value_text(it.value()));
    if (offline)   // last, so the config's own "env" cannot remove the policy
        for (const auto& [k, v] : offline_env()) set_env(k, v);
}

void show_vision_gpu(const json& cfg, std::vector<GpuInfo>& gpus) {
    const std::vector<int> engine = gpu_list(cfg);
    const json& v = jget(cfg, "vision");
    const json& dev = jget(v, "cuda_device");
    if (engine.empty() || !v.is_object() || !truthy(jget(v, "gpu")) || dev.is_null()) return;
    const std::string spec(strip(value_text(dev)));
    if (spec.empty()) return;
    if (gpus.empty()) gpus = nvidia_gpus();
    const int index = find_gpu(spec, gpus);   // -1 where nvidia-smi lists nothing: the name as it is
    const int named = index >= 0 ? index : core::card_number(spec).value_or(-1);
    if (named >= 0 && std::find(engine.begin(), engine.end(), named) != engine.end()) return;   // one of the engine's
    std::string list;
    for (const int g : engine) list += (list.empty() ? "" : ",") + std::to_string(g);
    set_env("CUDA_VISIBLE_DEVICES", list + "," + (named >= 0 ? std::to_string(named) : spec));
    core::engine_gpu_count((int) engine.size());
}

std::vector<std::string> offline_blockers(const json& cfg) {
    std::vector<std::string> needs;
    const json& servers = truthy(jget(cfg, "mcp_servers")) ? cfg["mcp_servers"] : jget(cfg, "mcpServers");
    if (truthy(servers))
        needs.push_back("the config declares " +
                        std::to_string(servers.is_object() || servers.is_array() ? servers.size() : 1) +
                        " MCP server(s), which are started as subprocesses and may fetch tools");
    for (const char* key : {"before_load", "beforeLoad"})
        if (truthy(jget(cfg, key)))
            needs.push_back(std::string("the config declares a ") + key +
                            " command, which runs before the model loads");
    for (const char* key : {"images", "vision"}) {
        const json& section = jget(cfg, key);
        if (!section.is_object()) continue;
        for (const char* field : {"remote_sources", "allowed_hosts", "url"})
            if (truthy(jget(section, field)))
                needs.push_back(std::string("the config's ") + key + "." + field + " permits network sources");
    }
    return needs;
}

namespace {

/// `args` with the last place of each option alone, as the engine takes a repeated one: a switch and its --no- form
/// are one, those the engine adds up keep every place
std::vector<std::string> last_places(const std::vector<std::string>& args) {
    static const std::set<std::string> kAdded = {"--gpu", "--lora", "--lora-scaled", "--control-vector",
                                                 "--control-vector-scaled"};
    std::vector<std::vector<std::string>> options;   // each with its values
    for (const std::string& w : args) {
        if (is_flag(w) || options.empty()) options.emplace_back();
        options.back().push_back(w);
    }
    auto key = [](const std::vector<std::string>& o) {
        if (o.size() > 1) return o[0] + "=";
        const auto off = after_prefix(o[0], "--no-");
        return off ? "--" + std::string(*off) : o[0];
    };
    std::map<std::string, size_t> last;
    for (size_t i = 0; i < options.size(); ++i) last[key(options[i])] = i;
    std::vector<std::string> out;
    for (size_t i = 0; i < options.size(); ++i)
        if (last[key(options[i])] == i || kAdded.count(options[i][0]) > 0)
            out.insert(out.end(), options[i].begin(), options[i].end());
    return out;
}

/// an older flag's number with its unit
std::string with_unit(const std::string& number, const char* u) {
    char b[48];
    std::snprintf(b, sizeof b, "%g%s", std::atof(number.c_str()), u);
    return b;
}

/// the tiers' options under their older names in `a` renamed, a value given its unit
void rename_older(std::vector<std::string>& a) {
    struct Rename {
        const char *from, *to, *unit;
    };
    static const Rename kRenames[] = {{"--second-gpu-clocks-hold", "--clocks-hold", "s"},
                                      {"--second-gpu-clocks-lead", "--clocks-lead", "s"},
                                      {"--second-gpu-min-mb", "--tier-min", "M"},
                                      {"--second-gpu-adapt", "--tier-adapt", nullptr},
                                      {"--no-second-gpu-adapt", "--no-tier-adapt", nullptr}};
    for (size_t i = 0; i < a.size(); ++i)
        for (const Rename& r : kRenames) {
            if (a[i] != r.from) continue;
            a[i] = r.to;
            if (r.unit != nullptr && i + 1 < a.size() && !is_flag(a[i + 1]))
                a[i + 1] =
                    std::string(r.unit) == "s" && std::atof(a[i + 1].c_str()) < 0 ? "off" : with_unit(a[i + 1], r.unit);
        }
}

/// The engine's arguments, word by word
struct ArgWords {
    std::vector<std::string> a;

    /// after the option at i and its values
    size_t end_of(size_t i) const {
        ++i;
        while (i < a.size() && !is_flag(a[i])) ++i;
        return i;
    }
    void erase(size_t from, size_t to) { a.erase(a.begin() + (std::ptrdiff_t) from, a.begin() + (std::ptrdiff_t) to); }
    /// the option and its values
    void erase(const std::string& flag) {
        const auto it = std::find(a.begin(), a.end(), flag);
        if (it == a.end()) return;
        const size_t i = (size_t) (it - a.begin());
        erase(i, end_of(i));
    }
    /// the word after the flag
    std::optional<std::string> value(const std::string& flag) const {
        const auto it = std::find(a.begin(), a.end(), flag);
        if (it == a.end() || it + 1 == a.end() || is_flag(*(it + 1))) return std::nullopt;
        return *(it + 1);
    }
    /// ... a list's items
    std::vector<std::string> list(const std::string& flag) const {
        std::vector<std::string> v;
        if (const auto s = value(flag))
            for (const std::string& x : split(*s, ",")) v.push_back(std::string(strip(x)));
        return v;
    }
};

/// A card's setting where it has none of its own; true: set
bool set_on(json& card, const char* key, const std::string& v) {
    if (card.contains(key)) return false;
    card[key] = v;
    return true;
}

bool positive(const std::string& number) { return std::atof(number.c_str()) > 0; }

/// The main GPU's older flags
struct MainFlags {
    std::optional<std::string> cache, reserve, only;

    explicit MainFlags(const ArgWords& w)
        : cache(w.value("--expert-cache")), reserve(w.value("--vram-reserve-mib")), only(w.value("--vram-pin-gib")) {}
    bool any() const { return cache || reserve || only; }
    bool put(json& card) const {
        bool set = false;
        if (cache && *cache != program::option_default("--expert-cache")) set |= set_on(card, "cache", *cache);
        if (reserve && *reserve != program::option_default("--vram-reserve-mib"))
            set |= set_on(card, "reserve", with_unit(*reserve, "M"));
        if (only && positive(*only)) set |= set_on(card, "vram-only", with_unit(*only, "G"));
        return set;
    }
};

/// The tiers' older flags: lists of a value a tier, the last one the further tiers' too
struct TierFlags {
    std::vector<std::string> gib, reserve, prefetch, clocks, sleep;
    std::optional<std::string> pin;   ///< the first tier's alone

    explicit TierFlags(const ArgWords& w)
        : gib(w.list("--second-gpu-gib")), reserve(w.list("--second-gpu-reserve-mib")),
          prefetch(w.list("--second-gpu-prefetch-mb")), clocks(w.list("--second-gpu-clocks")),
          sleep(w.list("--second-gpu-sleep-us")), pin(w.value("--second-gpu-pin-gib")) {}
    bool any() const {
        return !gib.empty() || !reserve.empty() || !prefetch.empty() || !clocks.empty() || !sleep.empty() || pin;
    }
    static std::string of(const std::vector<std::string>& v, size_t tier) {
        return v.empty() ? std::string() : v[std::min(tier, v.size() - 1)];
    }
    bool put(json& card, size_t tier) const {
        bool set = false;
        if (positive(of(gib, tier))) set |= set_on(card, "cache", with_unit(of(gib, tier), "G"));
        if (!reserve.empty()) set |= set_on(card, "reserve", with_unit(of(reserve, tier), "M"));
        if (!prefetch.empty()) set |= set_on(card, "prefetch", with_unit(of(prefetch, tier), "M"));
        if (const std::string k = of(clocks, tier); !k.empty() && k != "0") set |= set_on(card, "clocks", k);
        if (positive(of(sleep, tier))) set |= set_on(card, "sleep", with_unit(of(sleep, tier), "us"));
        if (tier == 0 && pin && positive(*pin)) set |= set_on(card, "vram-only", with_unit(*pin, "G"));
        return set;
    }
};

/// The GPUs as cards: "gpu"'s, else --main-gpu's and --second-gpu's (--tier-gpus') names; the older per-card flags
/// their settings where a card has none of its own (its own wins, as in the engine).  The flags stay beside a "gpu" of
/// numbers (the cards the engine sees), where they name or set a card and none is the main GPU (the engine picks it),
/// and where a setting would go to an auto card (it takes none as the first, an auto tier's stay the per-tier lists')
void flags_to_cards(json& cfg, ArgWords& w) {
    if (!gpu_list(cfg).empty()) return;
    std::optional<std::vector<json>> cards = card_objects(cfg);
    const bool given = cards.has_value();
    const auto main = w.value("--main-gpu");
    const bool main_named = given || main;
    if (!given) {
        cards.emplace({json{{"id", main.value_or("")}}});
        for (const std::string& t : tier_names(w.value("--second-gpu").value_or(w.value("--tier-gpus").value_or(""))))
            cards->push_back(json{{"id", t}});
    }
    const auto is_auto = [](const json& c) { return lower(value_text(c["id"])) == "auto"; };
    const bool auto_main = is_auto(cards->front());
    const bool auto_tier = auto_main || std::any_of(cards->begin() + 1, cards->end(), is_auto);
    const MainFlags main_flags(w);
    const TierFlags tier_flags(w);
    if ((main_flags.any() && auto_main) || (tier_flags.any() && auto_tier)) return;
    bool changed = main_flags.put(cards->front());
    for (size_t t = 0; t + 1 < cards->size(); ++t) changed |= tier_flags.put((*cards)[t + 1], t);
    // "gpu" as it was unless a card took a setting; from the flags, unless they leave the engine's default
    const bool cards_say = changed || (!given && (main || cards->size() > 1));
    if (cards_say && !main_named) return;
    if (cards_say) cfg["gpu"] = cards_json(*cards);
    // the rest: at their default, a card's own in their place, per-tier lists without a tier, or (beside "gpu"'s cards)
    // the names, which the engine reads no more
    for (const char* f : {"--main-gpu", "--second-gpu", "--tier-gpus", "--expert-cache", "--vram-reserve-mib",
                          "--vram-pin-gib", "--second-gpu-gib", "--second-gpu-reserve-mib", "--second-gpu-prefetch-mb",
                          "--second-gpu-clocks", "--second-gpu-sleep-us", "--second-gpu-pin-gib"})
        w.erase(f);
}

/// `v` says what the option's default does: the same words or the same number
bool is_default(const std::string& flag, const std::string& v, const std::string& def) {
    if (v == def || (flag == "--prefill" && v == "auto")) return true;
    char* v_end = nullptr;
    char* def_end = nullptr;
    const double x = std::strtod(v.c_str(), &v_end), y = std::strtod(def.c_str(), &def_end);
    return v_end != v.c_str() && *v_end == '\0' && def_end != def.c_str() && *def_end == '\0' && x == y;
}

/// Qwen3.8-Flash-Next's options at the engine's default left out (the qwen35 path's defaults are its own)
void drop_defaults(ArgWords& w) {
    for (size_t i = 0; i < w.a.size();) {
        const size_t end = w.end_of(i), values = end - i - 1;
        const std::string def = is_flag(w.a[i]) ? program::option_default(w.a[i].c_str()) : "";
        // (without a value: a switch the engine has on anyway)
        const bool same =
            !def.empty() && ((values == 0 && def == "on") || (values == 1 && is_default(w.a[i], w.a[i + 1], def)));
        if (same) w.erase(i, end);
        else i = end;
    }
}

}   // namespace

json modern_config(json cfg, bool flash) {
    ArgWords w{last_places(args_of(cfg))};
    flags_to_cards(cfg, w);
    rename_older(w.a);
    if (flash) drop_defaults(w);
    // the model as "model", the pictures as their section says
    if (const auto v = w.value("--native"); v && (jstr(cfg, "model").empty() || jstr(cfg, "model") == *v)) {
        cfg["model"] = *v;
        w.erase("--native");
    }
    if (jget(cfg, "vision").is_object()) {
        w.erase("--vision");
        if (!jstr(cfg, "model").empty() && jstr(cfg["vision"], "model") == jstr(cfg, "model"))
            cfg["vision"].erase("model");
    }
    cfg.erase("lib_dirs");   // taken and not read: the engine runs in the server's process
    json list = json::array();
    for (const std::string& x : w.a) list.push_back(x);
    cfg["args"] = args_as_object(list).value_or(list);   // an empty one stays: a config without "args" is a preset's
    // the model, its cards and its options first
    json out = json::object();
    for (const char* k : {"model", "gpu", "args"})
        if (cfg.contains(k)) out[k] = cfg[k];
    for (auto it = cfg.begin(); it != cfg.end(); ++it)
        if (!out.contains(it.key())) out[it.key()] = it.value();
    return out;
}

}   // namespace lamina
