// src/server/model_config.cpp - the config -m builds, write-config and check (model_config.hpp).
#include "model_config.hpp"

#include "family.hpp"
#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cache_options.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/expert_split.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/sessions.hpp"
#include "lamina/embedded.hpp"
#include "lamina/gemma4/geometry.hpp"
#include "lamina/gemma4/split.hpp"
#include "lamina/hy4/engram_table.hpp"
#include "lamina/hy4/kernel_limits.hpp"
#include "lamina/inkling2/geometry.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/nemochonk/split.hpp"
#include "lamina/platform/cgroup.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/text.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "log.hpp"
#include "process.hpp"
#include "runconfig.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <regex>
#include <string_view>
#include <thread>
#include <utility>

namespace lamina {
namespace fs = std::filesystem;
namespace {

std::string fixed(double v, int digits = 1) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}
std::string gib(double bytes) { return fixed(bytes / kGiB) + " GiB"; }
std::string gb(double bytes) { return fixed(bytes / 1e9) + " GB"; }

int64_t meta_int(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    return v != nullptr && v->is_int() ? (int64_t) v->u : 0;
}

/// a routed expert tensor: blk.N.ffn_gate_exps, ffn_up_exps, ffn_down_exps or ffn_gate_up_exps
bool expert_tensor(const std::string& name) {
    static const std::regex re(R"(^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight$)");
    return std::regex_match(name, re);
}

/// the name clients see: the first shard's file name without its shard suffix and .gguf, in lower case
std::string model_name(const std::string& first_shard) {
    std::string n = u8_str(u8_path(first_shard).filename());
    if (ends_with(lower(n), ".gguf")) n.resize(n.size() - 5);
    static const std::regex shard(R"(-\d{5}-of-\d{5}$)");
    return lower(std::regex_replace(n, shard, ""));
}

std::string absolute_path(const std::string& p) {
    std::error_code ec;
    return u8_str(fs::absolute(u8_path(p), ec).lexically_normal());
}

const GpuInfo* gpu_by_index(const std::vector<GpuInfo>& gpus, int index) {
    for (const GpuInfo& g : gpus)
        if (g.index == index) return &g;
    return nullptr;
}

std::string gpu_line(const GpuInfo& g) { return "GPU " + std::to_string(g.index) + " (" + g.name + ")"; }

}   // namespace

GgufRole gguf_role(const std::string& path) {
    GgufRole r;
    try {
        const GgufFile g(path);
        const std::string arch = meta_string(g, "general.architecture"), type = meta_string(g, "general.type");
        const MetaValue* no = g.get("split.no");
        const MetaValue* count = g.get("split.count");
        if (arch == "clip") {
            r.kind = "projector";
            r.what = "an image projector of the type " + projector_type(path);
            r.use = "for pictures, beside its model";
            r.problem = projector_check(path);
        } else if (const GgufDrafter d = gguf_drafter(path); !d.what.empty()) {
            r.kind = "drafter";
            r.what = d.what;
            if (d.read) r.use = "beside its model (--drafter)";
            else r.problem = "a drafter of another engine";
        } else if (type == "adapter") {
            const std::string at = meta_string(g, "adapter.type");
            r.kind = at == "lora" ? "LoRA" : "adapter";
            const MetaValue* alpha = g.get("adapter.lora.alpha");
            r.what = (at == "lora" ? "a LoRA adapter of " : "an adapter (" + at + ") of ") + arch +
                     (alpha != nullptr && alpha->is_num() ? ", alpha " + fixed(alpha->num(), 0) : "");
            r.problem = at == "lora" ? core::lora_file_problem(g) : "an adapter of a type Lamina does not read";
            if (r.problem.empty()) r.use = "--lora, on Qwen3.6-35B-A3B and Qwen3.8-27B";
        } else if (arch == "controlvector") {
            const std::string hint = meta_string(g, "controlvector.model_hint");
            r.kind = "control vector";
            r.what = "a control vector for " + (hint.empty() ? std::string("a model it does not name") : hint) + ", " +
                     std::to_string(g.tensors().size()) + " layers";
            if (const char* const model = core::control_vector_model(g, r.problem); model != nullptr)
                r.use = std::string("--control-vector, on ") + model;
        } else if (g.tensors().size() == 1 && g.tensors().front().name == "per_layer_token_embd.weight") {
            // an Engram (per-layer embedding) table alone, a model's own shard or a table to swap in
            const TensorInfo& t = g.tensors().front();
            r.kind = "engram";
            r.what =
                std::string("an Engram table of ") + t.type_name() + " rows of " +
                std::to_string(t.shape.empty() ? 0 : t.shape[0]) + " values" +
                (no != nullptr && count != nullptr && count->u > 1
                     ? ", shard " + std::to_string(no->u + 1) + " of " + std::to_string(count->u) + " of a split model"
                     : "");
            const bool hy4 = !t.shape.empty() && t.shape[0] == (uint64_t) hy4::kReleasedRowValues &&
                             hy4::engram_type_readable(t.type, hy4::kReleasedRowValues);
            if (!hy4) r.problem = core::ple_table_problem(path);
            if (r.problem.empty())
                r.use = hy4 ? "--ple-gguf, Hy4-flash's Engram table" : "--ple-gguf, Qwen3.8-Flash-Next's PLE table";
        } else if (type == "imatrix" || g.get("imatrix.chunk_count") != nullptr) {
            r.kind = "imatrix";
            r.what = "an importance matrix (quantizers read it)";
            r.problem = "no model";
        } else if (arch.empty() && no != nullptr && count != nullptr && no->u > 0) {
            r.kind = "shard";
            r.what = "shard " + std::to_string(no->u + 1) + " of " + std::to_string(count->u) + " of a split model";
            r.problem = "a model's later shard, read with its first";
        } else if (arch.empty()) {
            r.kind = "other";
            r.what = "a GGUF that names no architecture";
            r.problem = "no model";
        }
    } catch (const std::exception&) {   // (no GGUF the reader takes: the model's own check says what it is)
    }
    return r;
}

std::string role_refusal(const GgufRole& r) {
    static const std::map<std::string, std::string> noun = {{"projector", "an image projector"},
                                                            {"drafter", "a drafter"},
                                                            {"LoRA", "a LoRA adapter"},
                                                            {"adapter", "an adapter"},
                                                            {"control vector", "a control vector"},
                                                            {"engram", "an Engram table"},
                                                            {"shard", "a split model's later shard"},
                                                            {"imatrix", "an importance matrix"},
                                                            {"other", "a GGUF"}};
    const auto it = noun.find(r.kind);
    return (it != noun.end() ? it->second : "a " + r.kind) + ", not a model: " + r.what +
           (!r.problem.empty() ? "; Lamina does not read it (" + r.problem + ")"
            : !r.use.empty()   ? "; Lamina reads it " + r.use
                               : "");
}

namespace {

// Gemma 4's decode attention's partial sums: a float each of a verify window's 8 rows' query values, and two, a
// 256-cell chunk
constexpr double kGemma4PartsPerCell = 8.0 / 256.0;

/// Gemma 4's split facts: a layer's own K and V a cell or over its ring, the drafter's first layer, its partial sums
void gemma4_facts(const GgufFile& f, ModelFacts& m) {
    gemma4::Geometry g;
    if (!gemma4::read_geometry(f, g).empty()) return;
    m.layer_cell_bytes.assign((size_t) g.n_layers, 0);
    m.layer_cell_bytes_q8.assign((size_t) g.n_layers, 0);
    m.layer_state_bytes.assign((size_t) g.n_layers, 0);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint64_t b = gemma4::cell_bytes(g, l, false);
        (g.full(l) ? m.layer_cell_bytes : m.layer_state_bytes)[(size_t) l] = b;
        (g.full(l) ? m.cell_bytes_fp16 : m.state_bytes) += b;
        if (!g.full(l)) continue;
        m.layer_cell_bytes_q8[(size_t) l] = gemma4::cell_bytes(g, l, true);
        m.cell_bytes_q8 += m.layer_cell_bytes_q8[(size_t) l];
    }
    m.draft_from = gemma4::last_card_from(g, true);
    m.one_card = gemma4::one_card(g);
    m.n_expert = g.n_expert;
    m.card_cell_bytes = (uint64_t) ((double) g.q_width(g.last_full()) * sizeof(float) * kGemma4PartsPerCell);
}

/// NemoChonk's split facts: an attention layer's cell, a DeltaProduct layer's state, the indexer's scores, the
/// embedding in pinned RAM; its trunk's layers (`n_layers`: its MTP block's, the engine's not to read)
void nemochonk_facts(const GgufFile& f, ModelFacts& m, int64_t& n_layers) {
    nemochonk::Geometry g;
    if (!nemochonk::read_geometry(f, g).empty()) return;
    n_layers = g.n_layers;
    m.layer_cell_bytes.assign((size_t) g.n_layers, 0);
    m.layer_cell_bytes_q8.assign((size_t) g.n_layers, 0);
    m.layer_state_bytes.assign((size_t) g.n_layers, 0);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool attn = g.attn(l);
        const uint64_t b = attn ? nemochonk::cell_bytes(g, false) : nemochonk::layer_state_bytes(g);
        (attn ? m.layer_cell_bytes : m.layer_state_bytes)[(size_t) l] = b;
        (attn ? m.cell_bytes_fp16 : m.state_bytes) += b;
        if (!attn) continue;
        m.layer_cell_bytes_q8[(size_t) l] = nemochonk::cell_bytes(g, true);
        m.cell_bytes_q8 += m.layer_cell_bytes_q8[(size_t) l];
    }
    m.card_cell_bytes = nemochonk::card_cell_bytes(nemochonk::kPrefillRows);
    m.n_expert = g.n_expert;
}

/// The tensor the family's engine keeps in pinned RAM, a row a token read across the bus ("": none): Gemma 4's
/// per-layer table, NemoChonk's embedding
std::string_view host_tensor(ModelFamily f) {
    if (f == ModelFamily::Gemma4) return "per_layer_token_embd.weight";
    if (f == ModelFamily::NemoChonk) return "token_embd.weight";
    return {};
}

/// A model's facts from its shards, the first one first; `finish` once every shard is read
class FactsReader {
public:
    explicit FactsReader(ModelFacts& m) : m_(m) {}
    void header(const GgufFile& f);
    void tensors(const GgufFile& f);
    void finish();

private:
    void block_tensor(size_t l, const TensorInfo& t, bool expert);
    void qwen35_facts(const GgufFile& f);
    void inkling_layers();
    void drop_unread_layers();
    void hy4_held_experts();

    ModelFacts& m_;
    ModelFamily family_{};
    std::optional<inkling2::Geometry> ink_;   // Inkling 2's
    std::vector<core::ExpertTensors> experts_;
    int64_t trunk_layers_ = -1;                                         // NemoChonk's: the later ones its MTP block's
    std::map<size_t, std::map<std::string, TensorInfo>> hy4_experts_;   // a layer's three, by the name's end
};

void FactsReader::header(const GgufFile& f) {
    if (const MetaValue* n = f.get("split.count"); n != nullptr && n->is_int() && n->u > 1) m_.split_count = n->u;
    m_.arch = meta_string(f, "general.architecture");
    m_.name = meta_string(f, "general.name");
    m_.quantized_by = meta_string(f, "general.quantized_by");
    m_.n_embd = meta_int(f, m_.arch + ".embedding_length");
    m_.mtp_layers = meta_int(f, m_.arch + ".nextn_predict_layers");
    m_.context = meta_int(f, m_.arch + ".context_length");
    const GgufRole role = gguf_role(m_.path);
    m_.no_model = !role.kind.empty();
    m_.unsupported = m_.no_model ? role_refusal(role) : check_architecture(f);
    family_ = model_family_from_arch(m_.arch);
    if (family_ == ModelFamily::Gemma4) gemma4_facts(f, m_);
    else if (family_ == ModelFamily::NemoChonk) nemochonk_facts(f, m_, trunk_layers_);
    else if (family_ == ModelFamily::Qwen35 || family_ == ModelFamily::Qwen35Moe) qwen35_facts(f);
    else if (family_ == ModelFamily::Inkling2)
        if (inkling2::Geometry g; inkling2::read_geometry(f, g).empty()) ink_ = g;
}

/// Qwen3.6's and Qwen3.8-27B's: a cell's K and V, of the attention layers and the MTP block
void FactsReader::qwen35_facts(const GgufFile& f) {
    core::ModelGeometry g;
    std::string why;
    if (!core::geometry_from_gguf(f, g, why) || g.qsa_interval <= 0) return;
    int64_t attn = g.n_mtp_layers > 0 ? 1 : 0;
    for (int64_t l = 0; l < g.n_layers; ++l) attn += core::is_qsa_layer(g, l) ? 1 : 0;
    m_.cell_bytes_fp16 = (uint64_t) (attn * g.n_head_kv * g.head_dim * 2 * 2);
}

void FactsReader::tensors(const GgufFile& f) {
    constexpr int64_t kMostLayers = 4096;   // (a name's number above it is no layer's)
    m_.bytes += f.file_size();
    const std::string_view host = host_tensor(family_);   // (in any shard)
    for (const TensorInfo& t : f.tensors()) {
        if (!host.empty() && t.name == host) m_.host_bytes = tensor_payload_bytes(t);
        const bool expert = expert_tensor(t.name);
        if (expert) m_.expert_bytes += tensor_payload_bytes(t);
        m_.bf16_experts = m_.bf16_experts || (expert && t.type == GgmlType::BF16);
        if (const int64_t l = block_layer(t.name); l >= 0 && l < kMostLayers) block_tensor((size_t) l, t, expert);
    }
}

void FactsReader::block_tensor(size_t l, const TensorInfo& t, bool expert) {
    if (m_.layer_bytes.size() <= l) m_.layer_bytes.resize(l + 1);
    if (m_.layer_expert_bytes.size() <= l) m_.layer_expert_bytes.resize(l + 1);
    m_.layer_bytes[l] += tensor_payload_bytes(t);
    if (!expert) return;
    m_.layer_expert_bytes[l] += tensor_payload_bytes(t);
    if (family_ == ModelFamily::HyV4Flash) hy4_experts_[l].emplace(t.name.substr(t.name.rfind(".ffn_") + 1), t);
    if (experts_.size() <= l) experts_.resize(l + 1);
    experts_[l].add(t);
}

/// Inkling 2's layers: the full-attention applications each makes a token, and the loop
void FactsReader::inkling_layers() {
    if (!ink_ || (size_t) ink_->n_layers != m_.layer_bytes.size()) return;
    const inkling2::Geometry& g = *ink_;
    for (int64_t l = 0; l < g.n_layers; ++l) m_.layer_full.push_back(!g.full(l) ? 0 : g.looped(l) ? (int) g.n_pass : 1);
    m_.cell_pair_bytes = (uint64_t) g.kv_width() * 4;   // K and V, a half a value
    if (g.n_pass > 1) {
        m_.loop_first = (int) g.loop_start;
        m_.loop_last = (int) g.loop_end - 1;
    }
}

/// The layers after the trunk's, which NemoChonk's engine does not read
void FactsReader::drop_unread_layers() {
    if (trunk_layers_ < 0 || m_.layer_bytes.size() <= (size_t) trunk_layers_) return;
    for (size_t l = (size_t) trunk_layers_; l < m_.layer_bytes.size(); ++l) m_.unread_bytes += m_.layer_bytes[l];
    m_.layer_bytes.resize((size_t) trunk_layers_);
    m_.layer_expert_bytes.resize((size_t) trunk_layers_);
}

void FactsReader::hy4_held_experts() {
    for (const auto& [l, t] : hy4_experts_) {
        const auto gate = t.find("ffn_gate_exps.weight"), up = t.find("ffn_up_exps.weight"),
                   down = t.find("ffn_down_exps.weight");
        m_.layer_held_experts.resize(l + 1);
        if (gate != t.end() && up != t.end() && down != t.end())   // (else the file check refuses the model)
            m_.layer_held_experts[l] = hy4::held_expert_bytes(gate->second, up->second, down->second);
    }
}

void FactsReader::finish() {
    inkling_layers();
    drop_unread_layers();
    for (const core::ExpertTensors& e : experts_) m_.layer_expert_pad.push_back(e.pad(m_.n_expert));
    hy4_held_experts();
    if (m_.layer_full.empty() && m_.layer_cell_bytes.size() != m_.layer_bytes.size()) m_.layer_bytes.clear();
}

}   // namespace

ModelFacts read_model(const std::string& path, bool table_apart) {
    ModelFacts m;
    for (const std::string& s : gguf_split_paths(path, table_apart))
        m.shards.push_back(absolute_path(s));   // a missing shard throws
    m.path = m.shards.front();
    FactsReader facts(m);
    for (const std::string& s : m.shards) {
        const GgufFile f(s);
        if (s == m.path) facts.header(f);
        facts.tensors(f);
    }
    facts.finish();
    return m;
}

std::string preset_name(const std::string& family, const std::string& quantized_by) {
    // (ISTA-DASLab's Qwen3.8-Flash-Next files take a preset of their own)
    if (model_family_from_arch(family) == ModelFamily::Qwen4Exp && quantized_by == "ISTA DASLab") return "iq3_s";
    return family_facts(family).preset;
}

json preset(const std::string& name) {
    const EmbeddedFile* f = preset_file(name + ".json");
    json cfg;
    if (f == nullptr || !py_loads(f->data, cfg) || !cfg.is_object())
        throw std::runtime_error("this build holds no preset " + name + " (examples/" + name + ".json)");
    args_to_list(cfg);
    return cfg;
}

int pick_vision_gpu(const std::vector<GpuInfo>& gpus, int main) {
    const GpuInfo* best = nullptr;
    for (const bool any : {false, true}) {   // the cards that drive no display first
        for (const GpuInfo& g : gpus) {
            if (g.index == main || (g.cc != 0 && g.cc < 80) || (!any && g.display)) continue;
            if (best != nullptr &&
                (g.memory_mib > best->memory_mib || (g.memory_mib == best->memory_mib && g.index < best->index)))
                continue;
            best = &g;
        }
        if (best != nullptr) return best->index;
    }
    for (const GpuInfo& g : gpus)
        if (g.index == main) return main;
    return -1;
}

std::string gpu_spec(const GpuInfo& g, const std::vector<GpuInfo>& gpus) {
    const auto same = std::count_if(gpus.begin(), gpus.end(), [&](const GpuInfo& x) { return x.name == g.name; });
    return same == 1 ? g.name : g.uuid;
}

std::string projector_check(const std::string& path, int64_t* width) {
    try {
        const GgufFile g(path);
        const MetaValue* enc = g.get("clip.has_vision_encoder");
        if (meta_string(g, "general.architecture") != "clip" || enc == nullptr || enc->u == 0)
            return "not an image projector (a GGUF of the architecture clip with a vision encoder)";
        if (width != nullptr) *width = meta_int(g, "clip.vision.projection_dim");
        if (const std::string type = projector_type(path); vision::projector_type_named(type) == nullptr)
            return (type.empty() ? std::string("it names no type") : "its type is " + type) +
                   ", and the image encoder reads " + vision::projector_types_text();
        return projector_refusal(path);   // (the encoder's own: its tower, the tensors it reads)
    } catch (const std::exception& e) {
        return e.what();
    }
}

std::string projector_problem(const std::string& path, const ModelFacts& m) {
    int64_t dim = 0;
    if (std::string why = projector_check(path, &dim); !why.empty()) return why;
    if (m.n_embd > 0 && dim != m.n_embd)
        return "the projector of a model " + std::to_string(dim) + " wide, and this one is " + std::to_string(m.n_embd);
    return "";
}

bool projector_name(const std::string& name) {
    const std::string n = lower(name);
    return n.find("mmproj") != std::string::npos && ends_with(n, ".gguf");
}

std::vector<std::string> projectors_beside(const ModelFacts& m, std::string* refused) {
    std::vector<std::string> out;
    for (const fs::path& p : files_in(u8_path(m.path).parent_path(), projector_name)) {
        std::string path = u8_str(p.lexically_normal());
        const std::string why = projector_problem(path, m);
        if (why.empty()) out.push_back(std::move(path));
        else if (refused != nullptr) *refused += (refused->empty() ? "" : "; ") + u8_str(p.filename()) + ": " + why;
    }
    return out;
}

namespace {

/// The name of the preset for a model Lamina runs; ConfigError: why it runs it not
std::string preset_of(const ModelFacts& m) {
    if (m.no_model) throw ConfigError(m.path + ": " + m.unsupported);
    const std::string name = preset_name(family_key(m.arch, m.n_embd), m.quantized_by);
    if (name.empty())
        throw ConfigError(
            m.path + ": not a model Lamina runs: its architecture is " + (m.arch.empty() ? "not named" : m.arch) +
            ", and Lamina runs Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, "
            "Inkling 2 Mini, Gemma 4 and Mistral 5 Nano");
    if (!m.unsupported.empty()) throw ConfigError(m.path + ": " + m.unsupported);
    return name;
}

/// The image projector, in a build with the image encoder: the one named, else the one beside the model; "": none, as
/// `why_not` says
std::string find_mmproj(const ModelOptions& o, const ModelFacts& m, std::string& why_not) {
    if (o.no_mmproj) {
        why_not = "--no-mmproj";
        return "";
    }
    if (!o.mmproj.empty()) {
        const std::string path = absolute_path(o.mmproj);
        if (const std::string why = projector_problem(path, m); !why.empty())
            throw ConfigError("--mmproj " + o.mmproj + ": " + why);
        if (!vision_built()) throw ConfigError("--mmproj " + o.mmproj + ": " + vision_not_built());
        return path;
    }
    const std::vector<std::string> found = projectors_beside(m);
    if (found.empty())
        why_not = "no image projector made for it (a GGUF named *mmproj*) beside the model; --mmproj names one";
    else if (!vision_built()) why_not = vision_not_built();
    else return found.front();
    return "";
}

/// The preset's args for this model and this PC.  `main_card`: the main GPU picked ("": the engine picks its own);
/// `in_cards`: "gpu" names it
json args_from_preset(const json& preset, const std::string& model, bool pictures, const std::string& main_card,
                      bool in_cards) {
    json args = json::array();
    const json& from = jget(preset, "args");
    bool main_named = in_cards;
    for (size_t i = 0; from.is_array() && i < from.size(); ++i) {
        const std::string a = value_text(from[i]), v = i + 1 < from.size() ? value_text(from[i + 1]) : std::string();
        // (the preset's drafter - --drafter, or an earlier name of it - is found beside the model: resolve_draft_layer,
        // resolve_drafter; its profile is the engine's own)
        const bool found_later = a == "--expert-profile" || is_drafter_flag(a, v);
        if (a == "--vision" && !pictures) continue;
        if (i + 1 >= from.size() || !(a == "--native" || a == "--main-gpu" || found_later)) {
            args.push_back(from[i]);
            continue;
        }
        ++i;   // its value
        if (a == "--native") {
            args.push_back(a);
            args.push_back(model);
        } else if (a == "--main-gpu" && !main_card.empty()) {
            args.push_back(a);
            args.push_back(main_card);
            main_named = true;
        }
    }
    if (!main_card.empty() && !main_named) {
        args.push_back("--main-gpu");
        args.push_back(main_card);
    }
    return args;
}

/// The preset's cards: the first the main GPU picked (its settings kept), the others the preset's, or with "gpu"
/// numbers given (the cards it may use) the others of those, in their order
json cards_from_preset(const std::vector<std::string>& preset_cards, const std::vector<int>& allowed,
                       const std::vector<GpuInfo>& gpus, int main_gpu) {
    json cards = json::array();
    if (preset_cards.empty()) return cards;
    const std::string& first = preset_cards.front();
    const size_t comma = first.find(',');
    // (none picked: the engine picks its own, as the note says)
    cards.push_back((main_gpu >= 0 ? gpu_spec(gpus[(size_t) main_gpu], gpus) : std::string("0")) +
                    (comma == std::string::npos ? "" : first.substr(comma)));
    for (size_t i = 1; allowed.empty() && i < preset_cards.size(); ++i) cards.push_back(preset_cards[i]);
    for (const int number : allowed) {
        if (main_gpu >= 0 && number == gpus[(size_t) main_gpu].index) continue;
        for (const GpuInfo& g : gpus)
            if (g.index == number) cards.push_back(gpu_spec(g, gpus));
    }
    return cards;
}

/// The preset's encoder ("gpu", "lend": on the engine's main GPU, its VRAM borrowed from the engine for each new
/// picture) on this PC's cards (no "cuda_device"), its CPU threads the encoder's default for the pictures that find no
/// VRAM there (a physical core each, at most 16)
json vision_from_preset(const json& preset, const std::string& mmproj, const std::string& model) {
    json v = json::object();
    for (auto it = preset.begin(); it != preset.end(); ++it)
        if (it.key() != "exe" && it.key() != "cuda_device" && it.key() != "threads") v[it.key()] = *it;
    v["mmproj"] = mmproj;
    v["model"] = model;
    return v;
}

}   // namespace

ModelConfig config_from_model(const ModelOptions& o, const std::vector<GpuInfo>& gpus) {
    ModelConfig mc;
    try {
        mc.model = read_model(o.model, o.table_apart);
    } catch (const std::exception& e) {
        throw ConfigError(o.model + ": " + e.what());
    }
    const ModelFacts& m = mc.model;
    mc.preset = preset_of(m);
    json p;
    try {
        p = preset(mc.preset);
    } catch (const std::exception& e) {
        throw ConfigError(e.what());
    }
    const std::string name = model_name(m.path);
    mc.notes.push_back("[lamina] model: " + m.path + " (" + (m.name.empty() ? m.arch : m.name) +
                       (m.quantized_by.empty() ? "" : ", quantized by " + m.quantized_by) + "), preset " + mc.preset);

    const int main_gpu = pick_main_gpu(gpus, o.allowed_gpus);
    if (main_gpu < 0)
        mc.notes.push_back(gpus.empty()
                               ? "[lamina] nvidia-smi lists no GPU: the engine picks its own"
                               : "[lamina] no GPU of compute capability 8.0 or newer: the engine starts on its "
                                 "GPU 0");

    std::string why_not = "its preset reads none";
    std::string mmproj = find_mmproj(o, m, why_not);
    if (!jget(p, "vision").is_object()) mmproj.clear();
    mc.notes.push_back(mmproj.empty() ? "[lamina] no pictures: " + why_not
                                      : "[lamina] pictures: " + mmproj + " (--no-mmproj: none)");

    // the files a run writes: beside the written config, else beside the program
    std::error_code ec;
    fs::path dir = u8_path(self_dir());
    std::string stem = name;
    if (!o.written.empty()) {
        const fs::path w = fs::absolute(u8_path(o.written), ec).lexically_normal();
        dir = w.parent_path();
        stem = u8_str(w.stem());
    }

    const std::optional<std::vector<std::string>> preset_cards = gpu_cards(p);
    json& cfg = mc.cfg;
    cfg = json::object();
    for (auto it = p.begin(); it != p.end(); ++it) mc.preset_keys.push_back(it.key());
    for (auto it = p.begin(); it != p.end(); ++it) {
        const std::string& k = it.key();
        if (k == "cwd" || k == "lib_dirs")
            continue;   // the paths are absolute; the release loads no library of its own
        if (k != "vision") cfg[k] = *it;
        else if (!mmproj.empty()) cfg[k] = vision_from_preset(*it, mmproj, m.path);
    }
    const auto replace = [&](const char* key, json value) {
        if (cfg.contains(key)) cfg[key] = std::move(value);
    };
    replace("model", m.path);
    replace("args", args_from_preset(p, m.path, !mmproj.empty(),
                                     main_gpu >= 0 ? gpu_spec(gpus[(size_t) main_gpu], gpus) : std::string(),
                                     preset_cards.has_value()));
    if (preset_cards) replace("gpu", cards_from_preset(*preset_cards, o.allowed_gpus, gpus, main_gpu));
    replace("model_name", name);
    replace("log", u8_str(dir / (stem + ".log")));
    replace("expert_profile_save", u8_str(dir / (stem + "-learned.bin")));
    return mc;
}

std::vector<std::string> write_config(const std::string& path, json cfg, const std::vector<std::string>& renewed) {
    std::vector<std::string> kept;
    std::error_code ec;
    try {
        if (fs::exists(u8_path(path), ec)) {   // written again: the earlier file's own keys stay
            const json old = runconfig::load(path);
            for (auto it = old.begin(); it != old.end(); ++it)
                if (!cfg.contains(it.key()) && std::find(renewed.begin(), renewed.end(), it.key()) == renewed.end()) {
                    cfg[it.key()] = *it;
                    kept.push_back(it.key());
                }
            runconfig::save(path, cfg);   // the earlier file kept as <name>.bak
            return kept;
        }
    } catch (const std::exception& e) {
        throw ConfigError(path + ": " + e.what());
    }
    std::ofstream f(u8_path(path), std::ios::binary);
    f << py_dumps(cfg, true, false, 2) << "\n";
    f.close();
    if (!f) throw ConfigError(path + " cannot be written");
    return kept;
}

std::vector<std::string> check_pc(const std::vector<GpuInfo>& gpus, bool show) {
    std::vector<std::string> stops;   // why no model would start
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    auto say = [show](const std::string& line) {
        if (show) lamina::say(line);
    };
    say("Lamina " LAMINA_VERSION " in " + self_dir());
    // a container's limits (docker --cpus, --memory), which the engine keeps to
    const platform::CgroupLimits limits = platform::cgroup_limits();
    char quota[64] = "";
    if (limits.cpus > 0 && limits.cpus < cores)
        std::snprintf(quota, sizeof quota, " (its control group's quota: %.1f)", limits.cpus);
#if defined(__aarch64__) || defined(_M_ARM64)
    say("CPU: arm64, " + std::to_string(cores) + " logical cores" + quota);
#else
    const bool avx512 = kernels::cpu::cpu_avx512_ok(), avx2 = kernels::cpu::cpu_avx2_ok();
    say(std::string("CPU: ") +
        (avx512 ? "AVX-512"
         : avx2 ? "AVX2 (no AVX-512)"
                : "no AVX2") +
        ", " + std::to_string(cores) + " logical cores" + quota);
    if (const char* missing = kernels::cpu::cpu_floor_missing())   // the start refuses before this (cpu_floor.cpp)
        stops.push_back(std::string("the CPU has no ") + missing + ", which the engine's CPU kernels need");
#endif
    uint64_t total = 0, avail = 0;
    if (platform::total_ram(total) && platform::available_ram(avail))
        say("RAM: " + gib((double) total) + (limits.ram <= total ? " (its control group's limit)" : "") + ", " +
            gib((double) avail) + " available");
    if (gpus.empty()) {
        say("GPUs: neither nvidia-smi nor CUDA lists one (no NVIDIA driver)");
        stops.push_back("no NVIDIA GPU");
    } else {
        say(gpus.front().driver.empty() ? std::string("GPUs (CUDA's: nvidia-smi lists none):")
                                        : "GPUs (NVIDIA driver " + gpus.front().driver + "):");
        for (const GpuInfo& g : gpus)
            say("  " + std::to_string(g.index) + "  " + g.name + ", " +
                (g.memory_mib < 0 ? std::string("its memory not said") : gib((double) g.memory_mib * kMiB)) +
                (g.cc ? ", compute capability " + std::to_string(g.cc / 10) + "." + std::to_string(g.cc % 10) : "") +
                (g.display ? ", drives a display" : "") +
                (g.cc != 0 && g.cc < 80 ? " (older than the RTX 30 series: the engine leaves it out)" : ""));
        if (pick_main_gpu(gpus, {}) < 0)
            stops.push_back("no GPU of compute capability 8.0 or newer (the RTX 30 series)");
        // the cards' peer access as the engine's "p2p": "auto" finds it, checked in a process of its own (not with a
        // stand-in nvidia-smi: tests)
        std::vector<std::string> buses, names;
        for (const GpuInfo& g : gpus)
            if ((g.cc == 0 || g.cc >= 80) && !g.bus_id.empty()) {
                buses.push_back(g.bus_id);
                names.push_back("GPU " + std::to_string(g.index));
            }
        if (show && buses.size() >= 2 && std::getenv("LAMINA_NVIDIA_SMI") == nullptr) {
            say("Peer access between them (\"p2p\": \"auto\", the copies checked in a process of its own):");
            for (const std::string& l : lamina::core::PeerLinks::get().describe(buses, names)) say("  " + l);
        }
    }
    return stops;
}

namespace {
// ---- lamina check's estimate for Inkling 2: what its engine's start keeps on a card beside the model's weights and
// the context's cells (the start measures them; these are a little above)
constexpr double kInkBesideModelGiB = 1.5;   // beside the whole model on its card: the window layers' cells, a prompt
                                             // chunk's buffers, the graphs
constexpr double kInkOtherCardGiB = 1.0;     // on a card after it: its own buffers and the reserve
constexpr double kInkSplitFirstGiB = 2.3;    // beside a layer split's first share: a second set of a prompt chunk's
                                             // rows with the rest
constexpr double kInkSplitSecondGiB = 1.9;   // beside its second share
constexpr double kInkSplitPromptGiB = 2.6;   // of the fuller card's room past the shared cells: longer prompts' chunks
// a card that draws the desktop and has a reserve=: kept beside the desktop's own
constexpr double kInkDesktopReserveGiB = 0.5;
// beside the dense weights with the experts in RAM, and the VRAM the card leaves free
constexpr double kInkDenseGiB = 1.5;
constexpr double kInkDrafterGiB = 0.16;         // the drafter's buffers beside its weights and rings
constexpr double kKvKibFp16 = 32.0;             // a token's K and V of the full-attention applications, KiB, in FP16
constexpr double kKvKibQ8 = 17.0;               // and in q8_0 ("kv": "q8_0")
constexpr double kLeastCellsAlone = 32768.0;    // the least context of a card alone (the engine's start: its floor)
constexpr double kLeastCellsShared = 16384.0;   // and where cards after it take cells
// Qwen3.6 / Qwen3.8-27B: what the engine keeps on a GPU beside its layers (1.5 GiB, a prompt chunk's buffers, the CUDA
// context, a split's layer that did not fit: two RTX 3090s at reserve=8G held the 27B at 122,880 cells), the reserve
// of its own (a card's reserve= past it stays free), the context without a "max-context"
constexpr double kQwenBesideGiB = 3.8;
constexpr double kQwenReserve = 768.0 * 1024 * 1024;
constexpr double kQwenDefaultCtx = 32768.0;
constexpr double kMoveBelowShare = 0.8;     // the start moves the looped layers where the first card would keep
                                            // under this share of the experts
constexpr double kEncoderSlackMiB = 64.0;   // beside the image encoder's projector on its card
// Gemma 4: what its engine keeps on its card beside the weights, the drafter, the cells and their partial sums: a
// prompt chunk's buffers and the CUDA context (the 31B's start with its drafter, measured, and a margin)
constexpr double kGemma4BesideGiB = 1.9;
// ... with experts in RAM, its prompt chunks of 2,048 rows
constexpr double kGemma4RamBesideGiB = 2.4;
// NemoChonk's shared prompt workspace, other row buffers, attention partials and CUDA context, with a margin.
constexpr double kNemoChonkBesideGiB = 2.0;
constexpr double kNemoChonkRamBesideGiB = 3.1;   // (with experts in RAM, its chunks of 4,096 rows)
// ... in an expert split, its chunks of 2,048 rows: a card's, what one that runs layers has besides, and a card's
// buffers for each other one whose layers' experts it computes
constexpr double kNemoChonkPeerBesideGiB = 1.47, kNemoChonkLayersGiB = 0.53, kNemoChonkServiceGiB = 0.3;

/// lamina check's summary of a model whose file the engine reads: where the start puts it, what it takes of this PC,
/// its drafts and its pictures (said), and why it would not start (`stops`)
class ModelReport {
public:
    ModelReport(const json& c, const std::vector<GpuInfo>& gpus, const ModelFacts& m, std::vector<std::string>& stops,
                std::optional<uint64_t> ram_free)
        : c(c), gpus(gpus), m(m), stops(stops), ram_free(ram_free), family(model_family_from_arch(m.arch)) {}
    void say_all() {
        where();
        if (family == ModelFamily::Qwen4Exp) flash();
        else if (family == ModelFamily::Inkling2) inkling();
        else if (family == ModelFamily::Gemma4) gemma4();
        else if (family == ModelFamily::NemoChonk) nemochonk();
        else layered();
        pictures();
    }

private:
    void where();
    void flash();
    void inkling();
    void gemma4();
    void nemochonk();
    /// A layer split's plan (Gemma 4's, NemoChonk's engines): its cards, the bytes the engines plan by (core::RamSplit:
    /// the layers', the cards' rooms, the experts in pinned RAM) and the stages over them at the plan's cells:
    /// --max-context's, else `default_cells`, or with `longest` the longest context the split holds in steps of `grain`
    struct SplitPlan {
        std::string drafter;   // as the start finds it
        int64_t asked = 0;     // --max-context's cells (asked_context)
        double draft_bytes = 0, plan_cells = 0, default_cells = 0, on_card = 0;
        double beside = 0, ram_beside = 0;           // what the engine keeps on a card, and with experts in RAM (GiB)
        uint64_t card_cell = 0, ram_card_cell = 0;   // ... a cell of its context (ModelFacts::card_cell_bytes)
        bool longest = false;
        int64_t grain = 1;
        core::RamSplit split;               // (its last_from and last_cell the family's)
        double host_extra = 0;              // the bytes of the experts in pinned RAM, beside m.host_bytes
        std::string host_what, last_what;   // what the engine keeps in pinned RAM, what the last card takes besides
        std::vector<int> fixed;             // --layer-split's stages
        std::string refused;                // why the start refuses --layer-split
        std::vector<const GpuInfo*> cards;
        std::vector<int> ends;
    };
    void split_ends(SplitPlan& p) const;
    void split_model(const SplitPlan& p);
    void split_bytes(SplitPlan& p) const;
    void split_counts(SplitPlan& p) const;
    void split_none(const SplitPlan& p);
    void split_one_card(const SplitPlan& p);
    void split_cards(const SplitPlan& p);
    /// --expert-split: a model's layers over its cards, each layer's experts, or the engine's choice
    core::SplitBy split_what() const {
        return family == ModelFamily::NemoChonk
                   ? core::split_by(EngineArgs(engine_args(c)).value("--expert-split").value_or(""))
                   : core::SplitBy::Layers;
    }
    core::ExpertAsk expert_ask(SplitPlan p) const;
    void split_experts(const SplitPlan& p);
    bool experts_instead(const SplitPlan& p);
    void say_experts(const SplitPlan& p, const core::ExpertPlan& x);
    /// --max-context's cells as the split engines take them: 0 for none (auto), the trained context at most
    int64_t asked_context() const {
        const std::string n = EngineArgs(engine_args(c)).value("--max-context").value_or("");
        return std::clamp<int64_t>(std::atoll(n.c_str()), 0, (int64_t) whole);
    }
    /// A split model's context line, or its stop (`stop`: none fits): `fits` cells, `asked` of --max-context
    void split_context(double fits, int64_t asked, const std::string& stop);
    /// The split's bytes, then the experts its cards leave in pinned RAM at --max-context's cells (else `plan_cells`),
    /// as the engines' plan_stages
    void split_ram(SplitPlan& p, double plan_cells) const;
    /// The RAM line's experts: how many of which layers p.split leaves there
    std::string ram_what(const SplitPlan& p) const;
    /// The start picks the prompt chunks' rows (no --prefill N)
    bool prefill_auto() const { return EngineArgs(engine_args(c)).value("--prefill").value_or("auto") == "auto"; }
    void g4_drafts(const json& probe, const SplitPlan& p);
    void ink_split();
    void ink_in_ram();
    void ink_whole();
    void layered();
    bool qwen_room();
    void read_kept();
    void read_encoder();
    void hy4_drafts();
    double hy4_in_ram() const;
    void mtp_drafts();
    void pictures();
    // a card's reserve, the image encoder's bytes on it; Inkling 2's figures
    std::optional<double> set_reserve(const GpuInfo& g) const;   // what the config has `g` leave free
    double keeps(const GpuInfo& g) const;
    double beside_it(const GpuInfo& g) const { return g.index == enc_gpu ? enc : 0.0; }
    double drafter_at(bool in_ram) const;
    std::string on_others() const;
    void context(double tokens, const std::string& where, const std::string& tail) const;
    std::string kv_q8_hint(double tokens) const;
    bool shares(int lo, int hi, double& w2, double& kv1, double& kv2) const;
    static std::string kt(double tokens);
    static std::string no(const GpuInfo& g) { return "GPU " + std::to_string(g.index); }

    const json& c;
    const std::vector<GpuInfo>& gpus;
    const ModelFacts& m;
    std::vector<std::string>& stops;
    const std::optional<uint64_t> ram_free;   // (nullopt: this PC's)
    const ModelFamily family;
    std::vector<int> on;   // the engine's cards, its main one first
    const GpuInfo* main = nullptr;
    // (Inkling 2, as its switch reads the cards after the first: one with layers=A-B runs those layers, one with
    // cache= holds the RAM experts' copies, the others the context's cells)
    int split_gpu = -1, split_lo = -1, split_hi = -1, xgpu = -1;
    std::string split_layers;
    const GpuInfo* split_card = nullptr;
    const GpuInfo* x_card = nullptr;
    // Inkling 2's: its K/V cache, a token's bytes of it, the drafter, each card's reserve= by its name in the config,
    // the image encoder where it stays on a card, the room for K and V on the first card and on the others
    bool q8 = false;
    double qwen_in_ram = 0;   // qwen_room's: the experts' bytes the first GPU has no room for
    double per = 0;
    /// a layer's cells' bytes a cell and every layer's, in the format the config's --kv sets (q8 where the path has
    /// q8_0 rows: the facts' layer_cell_bytes_q8)
    bool cells_q8() const { return q8 && !m.layer_cell_bytes_q8.empty(); }
    uint64_t layer_cell(size_t l) const { return (cells_q8() ? m.layer_cell_bytes_q8 : m.layer_cell_bytes)[l]; }
    uint64_t cell_total() const { return cells_q8() ? m.cell_bytes_q8 : m.cell_bytes_fp16; }
    std::string drafter_named;
    int64_t reach_set = -1, ctx_set = 0;
    double drafter = 0;
    std::vector<std::pair<std::string, double>> kept;   // the cards' reserve=, by the names the config gives them
    std::optional<double> main_reserve;                 // --vram-reserve-mib: the first card's where it has none
    double enc = 0;
    int enc_gpu = -1;
    double room = 0, others = 0;
    std::vector<std::pair<const GpuInfo*, double>> rooms;
    double whole = 0;   // the model's context, tokens
};

void ModelReport::where() {
    std::string gpu_why;
    on = engine_gpus(c, gpus, m.arch, &gpu_why);
    if (!gpu_why.empty() && !gpus.empty()) stops.push_back(gpu_why);   // none listed: said above
    main = on.empty() ? nullptr : gpu_by_index(gpus, on.front());
    if (family == ModelFamily::Inkling2) {
        const std::vector<std::string> cards = engine_cards(c);
        for (size_t i = 1; i < cards.size(); ++i) {
            program::GpuCard gc;
            std::string e;
            if (!program::parse_gpu_card(cards[i].c_str(), gc, e) || gc.name == "auto") continue;
            if (gc.layers) {
                split_gpu = find_gpu(gc.name, gpus);
                split_lo = (int) gc.layers->first;
                split_hi = (int) gc.layers->second;
            } else if (gc.has_cache()) {
                xgpu = find_gpu(gc.name, gpus);
            }
        }
    }
    split_layers = std::to_string(split_lo) + "-" + std::to_string(split_hi);
    split_card = split_gpu < 0 ? nullptr : gpu_by_index(gpus, split_gpu);
    x_card = xgpu < 0 ? nullptr : gpu_by_index(gpus, xgpu);
    std::vector<std::string> others_on;   // (the cards after the first but those named above)
    for (size_t i = 1; i < on.size(); ++i)
        if (const GpuInfo* g = gpu_by_index(gpus, on[i]); g != nullptr && g->index != xgpu && g->index != split_gpu)
            others_on.push_back(gpu_line(*g));
    const std::string more = platform::and_list(others_on);
    const bool tiers = family_facts(family).expert_tiers;
    if (main != nullptr)
        say("  runs on " + gpu_line(*main) +
            (split_card != nullptr ? ", layers " + split_layers + " on " + gpu_line(*split_card) : "") +
            (more.empty()                             ? ""
             : tiers                                  ? ", the experts used most also on " + more
             : family == ModelFamily::Inkling2        ? ", the context also on " + more
             : split_what() == core::SplitBy::Experts ? ", each layer's experts also on " + more
             : split_what() == core::SplitBy::Auto
                 ? ", its layers or their experts also on " + more + " where one card does not hold them"
                 : ", its layers also on " + more + " where one card does not hold them") +
            (x_card != nullptr ? ", copies of the experts in RAM on " + gpu_line(*x_card) : ""));
}

void ModelReport::flash() {
    // Qwen3.8-Flash-Next and Qwen4-35B-A3B: their experts pinned in RAM; Flash-Next's draft layer, the other's MTP
    // block or a DFlash2 drafter
    const platform::RamFit ram = platform::ram_fit(m.expert_bytes);
    say("  RAM: its experts take " + gib((double) m.expert_bytes) + ", pinned");
    if (ram.too_much()) stops.push_back(ram.say("the model's experts", "a smaller quant of the model takes less"));
    else if (ram.tight())
        say("  note: " + ram.say("the model's experts", "close other programs, or use a smaller quant"));
    json probe = c;   // the draft layer as the start finds it
    const std::string line = resolve_draft_layer(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const std::string layer = drafter_arg(pa);   // (--drafter, or an earlier name of it)
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    else if (!layer.empty())
        say((drafter_kind(config_path(c, layer)) == DrafterKind::DFlash2 ? "  drafts: the DFlash2 drafter "
                                                                         : "  draft layer: ") +
            layer);
    else if (m.mtp_layers > 0)
        say(EngineArgs(pa).has("--no-mtp") ? "  drafts: none (--no-mtp)" : "  drafts: the file's MTP block");
}

// ---- Inkling 2: the whole file and its buffers on the first card, K and V of the full-attention layer applications
// in what is left of it and on the other cards; a layer split's two shares; a card smaller than the model keeps its
// dense weights and the experts used most, the others in RAM
std::optional<double> ModelReport::set_reserve(const GpuInfo& g) const {
    for (const auto& [name, bytes] : kept)
        if (name != "auto" && find_gpu(name, gpus) == g.index) return bytes;
    return main != nullptr && g.index == main->index ? main_reserve : std::nullopt;
}

double ModelReport::keeps(const GpuInfo& g) const {
    // (in place of the VRAM the card leaves free by its use, as the engine's gpu_default_reserve)
    if (const std::optional<double> set = set_reserve(g)) return *set;
    return (double) (g.display || !g.display_known ? core::kReserveDesktop : core::kReserveHeadless);
}

double ModelReport::drafter_at(bool in_ram) const {
    // the drafter's file, its rings at its reach (131,072 cells, 32,768 with experts in RAM, no more than a set
    // context) and its buffers
    if (drafter_named.empty()) return 0.0;
    const std::string file = config_path(c, drafter_named);   // (a relative name from the config's folder)
    std::error_code ec;
    const auto size = std::filesystem::file_size(u8_path(file), ec);
    if (ec) return 0.0;
    const int64_t reach = inkling2::drafter_reach(reach_set, in_ram, ctx_set);
    uint64_t rings = 0;
    try {
        rings = inkling2::drafter_file_rings_bytes(file, reach, q8);
    } catch (const std::exception&) {}
    // (the checkpoint's mtp.safetensors: its matrices as the engine makes them, Q8_0)
    return (double) inkling2::drafter_weights_bytes(file, size) + (double) rings + kInkDrafterGiB * kGiB;
}

std::string ModelReport::kt(double tokens) {   // "1,762K"
    return with_commas((uint64_t) (std::max(0.0, tokens) / 1000.0)) + "K";
}

std::string ModelReport::on_others() const {   // "439K on GPU 0, 730K on GPU 2"
    std::string s;
    for (const auto& [g, bytes] : rooms) s += (s.empty() ? "" : ", ") + kt(bytes / per) + " on " + no(*g);
    return s;
}

void ModelReport::context(double tokens, const std::string& where, const std::string& tail) const {
    // the context said plainly: how many of the model's tokens the cards have room for, in thousands, and where; `tail`
    // after it where they are fewer
    if (tokens >= whole) {
        say("  context: the model's whole context, " + with_commas((uint64_t) whole) + " tokens, fits" +
            (where.empty() ? "" : " (room for " + kt(tokens) + ": " + where + ")"));
        return;
    }
    say("  context: about " + kt(tokens) + " of the model's " + with_commas((uint64_t) whole) + " tokens fit" +
        (where.empty() ? "" : " (" + where + ")") + tail);
}

std::string ModelReport::kv_q8_hint(double tokens) const {
    // "kv": "q8_0" stores a token in 17 KiB where FP16 takes 32 (its room: 32/17 more)
    if (q8) return "";
    const double more = tokens * kKvKibFp16 / kKvKibQ8;
    return "; with \"kv\": \"q8_0\", which stores a token in about half the memory, " +
           (more >= whole ? std::string("all of them") : "about " + kt(more));
}

bool ModelReport::shares(int lo, int hi, double& w2, double& kv1, double& kv2) const {
    // a layer split's two shares: the layers' weights (the file's other tensors with the first card's) and their
    // full-attention applications' K and V a token
    w2 = kv1 = kv2 = 0;
    if (lo < 0 || hi < lo || (size_t) hi >= m.layer_bytes.size()) return false;
    const double pair = (double) m.cell_pair_bytes * (q8 ? kKvKibQ8 / kKvKibFp16 : 1.0);
    for (size_t l = 0; l < m.layer_bytes.size(); ++l) {
        const bool there = (int) l >= lo && (int) l <= hi;
        if (there) w2 += (double) m.layer_bytes[l];
        (there ? kv2 : kv1) += pair * m.layer_full[l];
    }
    return kv1 > 0 && kv2 > 0;
}

void ModelReport::inkling() {
    json probe = c;   // the drafter as the start finds it
    const std::string line = resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const EngineArgs ea(pa);
    auto arg = [&](const char* flag) { return ea.value(flag).value_or(""); };
    q8 = arg("--kv") == "q8_0";
    per = (q8 ? kKvKibQ8 : kKvKibFp16) * 1024.0;
    reach_set = arg("--dspark-reach").empty() ? -1 : std::atoll(arg("--dspark-reach").c_str());
    ctx_set = std::atoll(arg("--max-context").c_str());
    drafter_named = drafter_arg(pa);   // (--drafter, or an earlier name of it)
    drafter = drafter_at(false);
    whole = (double) (m.context > 0 ? m.context : inkling2::kTrainedContext);
    auto bare = [](const std::string& l) { return std::string(after_prefix(l, kLogPrefix).value_or(l)); };
    if (!drafter_named.empty()) say(!line.empty() ? "  " + bare(line) : "  drafter: " + drafter_named);
    else if (!line.empty()) say("  " + bare(line));
    read_kept();
    read_encoder();
    if (main != nullptr)
        room = (double) main->memory_mib * kMiB - (double) m.bytes - drafter - kInkBesideModelGiB * kGiB -
               beside_it(*main) - keeps(*main);
    for (size_t i = 1; i < on.size(); ++i)
        if (const GpuInfo* g = gpu_by_index(gpus, on[i]); g != nullptr && g->index != split_gpu && g->index != xgpu) {
            rooms.emplace_back(
                g, std::max(0.0, (double) g->memory_mib * kMiB - kInkOtherCardGiB * kGiB - beside_it(*g) - keeps(*g)));
            others += rooms.back().second;
        }
    if (split_card != nullptr) ink_split();
    else if (main != nullptr && room < (on.size() > 1 ? kLeastCellsShared : kLeastCellsAlone) * per) ink_in_ram();
    else if (main != nullptr) ink_whole();
}

void ModelReport::ink_split() {
    // A layer split: the model's weights are over the two cards, each with its layers' cells.  The two hold the cells
    // of as many tokens as the fuller one has room for; the other holds older cells of every application in what it
    // has free (less the room a longer prompt's chunks take), and the cards after them hold more.
    const GpuInfo* g = split_card;
    double w2 = 0, kv1 = 0, kv2 = 0;
    if (main != nullptr && shares(split_lo, split_hi, w2, kv1, kv2)) {
        const double r1 = (double) main->memory_mib * kMiB - ((double) m.bytes - w2) - drafter -
                          kInkSplitFirstGiB * kGiB - beside_it(*main) - keeps(*main);
        // (a card that draws the desktop and has a reserve= keeps that free beside the desktop's own)
        const double r2 = (double) g->memory_mib * kMiB - w2 - kInkSplitSecondGiB * kGiB - beside_it(*g) - keeps(*g) -
                          (g->display && set_reserve(*g) ? kInkDesktopReserveGiB * kGiB : 0.0);
        const double near_ = std::max(0.0, std::min(r1 / kv1, r2 / kv2));
        const bool first_spare = r1 - near_ * kv1 >= r2 - near_ * kv2;
        const double spare =
            std::max(0.0, (first_spare ? r1 - near_ * kv1 : r2 - near_ * kv2) - kInkSplitPromptGiB * kGiB) / per;
        say("  VRAM: layers " + split_layers + " on " + no(*g) + " (" + gib(w2) + "), the other layers on " +
            no(*main) + " (" + gib((double) m.bytes - w2) + "), each card with the context of its own layers");
        const double tokens = near_ + spare + others / per;
        context(tokens, "", kv_q8_hint(tokens));
    } else {
        say("  VRAM: layers " + split_layers + " on " + no(*g) + ", the other layers on " +
            (main != nullptr ? no(*main) : std::string("the first card")) +
            ", each card with the context of its own layers");
        say("  context: what the cards hold between them, which the engine's start says");
    }
}

void ModelReport::ink_in_ram() {
    // A card smaller than the model and the least context: the experts in RAM, the card's VRAM for those used most
    // (fewer as the context grows); the ones RAM has no room for stay on the card.
    const double experts = (double) m.expert_bytes, dense = (double) m.bytes - experts;
    const double beside = (double) main->memory_mib * kMiB - dense - drafter_at(true) - kInkDenseGiB * kGiB -
                          beside_it(*main) - keeps(*main);
    const int64_t reserve_mib = core::CacheOptions{}.ram_reserve_mib;   // (--ram-reserve-mib's default)
    uint64_t avail = ram_free.value_or(0);
    const double ram = ram_free || platform::available_ram(avail)
                           ? std::max(0.0, (double) avail - (double) (reserve_mib >> 10) * kGiB)
                           : experts;
    const double alone = std::max(0.0, experts - ram);
    const double first =
        std::max(0.0, std::min(experts, beside - (on.size() > 1 ? kLeastCellsShared : kLeastCellsAlone) * per));
    say("  VRAM: the model does not fit " + no(*main) + " beside a context, so the card keeps its dense weights (" +
        gib(dense) + ") and the experts used most: about " + gib(first) + " of the " + gib(experts) +
        " of experts with a short context, fewer as the context grows");
    say("  RAM: " +
        (alone > 0 ? gib(ram) + " of the experts (no more is free above the " + std::to_string(reserve_mib >> 10) +
                         " GiB left to the system: \"ram-reserve-mib\"), the other " + gib(alone) + " on " + no(*main) +
                         " alone"
                   : "all " + gib(experts) + " of experts, pinned") +
        "; the CPU computes the experts a token needs that the GPU does not hold");
    const double tokens = (std::max(0.0, beside - alone) + others) / per;
    context(tokens,
            (rooms.empty() ? std::string() : on_others() + ", ") + "up to " + kt(std::max(0.0, beside - alone) / per) +
                " on " + no(*main) + " in place of experts",
            kv_q8_hint(tokens));
    // (the start's own split: the looped layers on a card after it - the fastest link of those that hold their
    // share - where the first would keep under four fifths of the experts and both cards hold their shares of the
    // fewest cells: 32,768 tokens', a few units' where cards after them take cells)
    double w2 = 0, kv1 = 0, kv2 = 0;
    const GpuInfo* next = on.size() > 1 ? gpu_by_index(gpus, on[1]) : nullptr;
    const double least = on.size() > 2 ? kLeastCellsShared : kLeastCellsAlone;
    if (next != nullptr && first < kMoveBelowShare * experts && shares(m.loop_first, m.loop_last, w2, kv1, kv2) &&
        (double) next->memory_mib * kMiB - w2 - kInkSplitSecondGiB * kGiB - keeps(*next) > least * kv2 &&
        (double) main->memory_mib * kMiB - ((double) m.bytes - w2) - drafter - kInkSplitFirstGiB * kGiB - keeps(*main) >
            least * kv1)
        say("  note: with about " + std::to_string((long long) (100.0 * first / std::max(1.0, experts))) +
            "% of the experts on " + no(*main) + " (under " + std::to_string(std::lround(kMoveBelowShare * 100)) +
            "%), the engine's start moves layers " + std::to_string(m.loop_first) + "-" + std::to_string(m.loop_last) +
            " (" + gib(w2) + ") to " + gpu_line(*next) +
            " instead and keeps every expert on a GPU; its start says which it chose "
            "(\"layer-split\": 0 keeps the experts in RAM)");
    if (alone > first)
        stops.push_back("the model's " + gib(experts) + " of experts fit neither " + gpu_line(*main) +
                        " nor the RAM that is free: a smaller quant of the model");
}

void ModelReport::ink_whole() {
    say("  VRAM: the whole model on " + no(*main) + " (" +
        gib((double) m.bytes + drafter + kInkBesideModelGiB * kGiB + beside_it(*main)) + " with its buffers" +
        (drafter > 0 ? " and the drafter" : "") + "), the rest of the card's " + gib((double) main->memory_mib * kMiB) +
        " for the context");
    const double tokens = (std::max(0.0, room) + others) / per;
    context(tokens, kt(room / per) + " on " + no(*main) + (rooms.empty() ? "" : ", " + on_others()),
            kv_q8_hint(tokens));
}

void ModelReport::layered() {
    // Hy4-flash, Qwen3.6, Qwen3.8-27B: the layers over the GPUs, the experts they cannot hold in RAM
    const bool hy4 = family == ModelFamily::HyV4Flash;
    double vram = 0;
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) vram += (double) g->memory_mib * kMiB;
    bool fits = (double) m.bytes <= vram;
    const std::string lead = main != nullptr ? "GPU " + std::to_string(main->index) : std::string("its first GPU");
    if (hy4)
        say("  VRAM: " + lead +
            " holds the dense weights and the context, the GPUs' other memory the experts used most (the model is " +
            gib((double) m.bytes) + ", its GPUs " + gib(vram) + " in all)");
    else fits = qwen_room();
    if (m.expert_bytes > 0 && !fits) {
        const double in_ram = hy4 ? hy4_in_ram() : qwen_in_ram;
        const platform::RamFit ram = platform::ram_fit((uint64_t) in_ram);
        say("  RAM: up to " + gib(in_ram) + " of experts, those the GPUs do not hold");
        if (ram.too_much()) stops.push_back(ram.say("the model's experts", "a smaller quant of the model takes less"));
    }
    if (hy4) hy4_drafts();
    else mtp_drafts();
}

bool ModelReport::qwen_room() {
    // Qwen3.6, Qwen3.8-27B: the model and its context's K and V against the GPUs' room, each GPU's VRAM less what the
    // engine keeps beside its layers (kQwenBesideGiB) and the reserve past its own 768 MiB (the card's reserve=, else
    // the desktop's share); --max-context auto: the longest context that fits, in 4,096-cell steps (none: a model
    // with experts in RAM at 32,768 cells); true: every weight in VRAM, else qwen_in_ram: the experts the first GPU,
    // which then runs the model alone, has no room for
    const EngineArgs ea(engine_args(c));
    q8 = ea.value("--kv").value_or("") == "q8_0";
    whole = (double) (m.context > 0 ? m.context : kQwenDefaultCtx);
    const std::string set = ea.value("--max-context").value_or(ea.value("--ctx").value_or(""));
    const bool fit_auto = set == "auto";
    double ctx = fit_auto ? whole : set.empty() ? kQwenDefaultCtx : (double) std::atoll(set.c_str());
    read_kept();
    double gpu_room = 0, first_room = 0, vram = 0;
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) {
            vram += (double) g->memory_mib * kMiB;
            double past =
                g->display || !g->display_known ? (double) (core::kReserveDesktop - core::kReserveHeadless) : 0.0;
            if (const std::optional<double> own = set_reserve(*g)) past = std::max(0.0, *own - kQwenReserve);
            const double holds = std::max(0.0, (double) g->memory_mib * kMiB - kQwenBesideGiB * kGiB - past);
            gpu_room += holds;
            if (i == on.front()) first_room = holds;
        }
    const double cell = (double) m.cell_bytes_fp16 * (q8 ? kKvKibQ8 / kKvKibFp16 : 1.0);
    const double longest = cell > 0 ? std::floor((gpu_room - (double) m.bytes) / cell / 4096.0) * 4096.0 : whole;
    bool fits = (double) m.bytes + ctx * cell <= gpu_room;
    if (!fits && fit_auto && longest >= 4096.0) {
        ctx = std::min(longest, whole);
        fits = true;
    } else if (!fits && fit_auto && m.expert_bytes > 0) {
        ctx = std::min(whole, kQwenDefaultCtx);
    }
    qwen_in_ram = std::clamp((double) m.bytes + ctx * cell - first_room, 0.0, (double) m.expert_bytes);
    const bool counted = on.size() > 1 && !ea.value("--layer-split").value_or("").empty();
    say("  VRAM: the model (" + gib((double) m.bytes) + ") and K and V at " + with_commas((uint64_t) ctx) + " cells (" +
        gib(ctx * cell) + (fits ? ") fit its GPUs' room (" : ") are more than its GPUs' room (") + gib(gpu_room) +
        " of their " + gib(vram) + ")" +
        (fits && counted      ? ": --layer-split sets the layers each takes"
         : fits               ? ": its layers go to as few of them as hold them"
         : m.expert_bytes > 0 ? ": the experts they cannot hold stay in RAM"
                              : ""));
    if (fits && fit_auto) context(ctx, "", kv_q8_hint(ctx));
    if (!fits && m.expert_bytes == 0)
        stops.push_back("its GPUs do not hold the model at " +
                        (fit_auto ? std::string("any context") : with_commas((uint64_t) ctx) + " cells") +
                        (longest >= 4096.0
                             ? ": \"max-context\": \"auto\" takes the longest they hold, about " + kt(longest)
                             : ": another GPU, or a smaller quant of the model"));
    return fits;
}

void ModelReport::read_kept() {
    kept.clear();
    const auto flag = EngineArgs(engine_args(c)).value("--vram-reserve-mib");
    main_reserve = flag ? std::optional<double>((double) std::atoll(flag->c_str()) * kMiB) : std::nullopt;
    for (const std::string& card : engine_cards(c)) {
        program::GpuCard gc;
        std::string e;
        if (program::parse_gpu_card(card.c_str(), gc, e) && gc.reserve)
            kept.emplace_back(gc.name, (double) *gc.reserve);
    }
}

void ModelReport::read_encoder() {
    // the pictures' encoder on a GPU: its projector and buffers on its card, where it does not borrow them
    const json& v = jget(c, "vision");
    if (!v.is_object() || !truthy(jget(v, "gpu")) || truthy(jget(v, "lend")) || jget(v, "cuda_device").is_null())
        return;
    std::error_code ec;
    const auto size = std::filesystem::file_size(u8_path(config_path(c, jstr(v, "mmproj"))), ec);
    enc_gpu = find_gpu(value_text(v["cuda_device"]), gpus);
    enc = ec ? 0.0 : (double) size + kEncoderSlackMiB * kMiB;
}

void ModelReport::gemma4() {
    // Gemma 4: the whole model, its drafter and the context's cells on its card, or its layers split over the fewest
    // of its cards that hold them at --max-context's cells, else gemma4::kPlanCells (the engine's plan,
    // lamina/gemma4/split.hpp; E2B and E4B on one card); without --max-context the start takes what the cards' room
    // above their reserves holds, up to the trained context
    json probe = c;   // the drafter as the start finds it
    const std::string line = resolve_drafter(probe, m.arch);
    q8 = EngineArgs(engine_args(c)).value("--kv").value_or("") == "q8_0";
    SplitPlan p;
    p.drafter = drafter_arg(engine_args(probe));
    std::error_code ec;
    const auto draft_size = p.drafter.empty() ? 0 : fs::file_size(u8_path(config_path(c, p.drafter)), ec);
    p.draft_bytes = p.drafter.empty() || ec ? 0.0 : (double) draft_size;
    whole = (double) (m.context > 0 ? m.context : kQwenDefaultCtx);
    p.default_cells = std::min(whole, (double) gemma4::kPlanCells);
    p.beside = kGemma4BesideGiB;
    p.ram_beside = kGemma4RamBesideGiB;
    p.card_cell = p.ram_card_cell = m.card_cell_bytes;
    p.host_what = "the per-layer inputs' table";
    p.last_what = p.drafter.empty() ? "the embedding" : "the embedding and the drafter";
    p.split.last_from = p.drafter.empty() ? (int) m.layer_bytes.size() - 1 : (int) m.draft_from;   // (last_card_from)
    read_kept();   // (the cards' reserves and the encoder's VRAM before the RAM plan, as the split's after it)
    read_encoder();
    split_ram(p, (double) gemma4::kPlanCells);
    if (p.host_extra > 0) p.host_what = ram_what(p);
    split_ends(p);
    split_model(p);
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    g4_drafts(probe, p);
}

void ModelReport::nemochonk() {
    // NemoChonk: its layers split over the fewest of its cards that hold them at --max-context's cells, else at the
    // longest context they hold, or its experts over them (the engine's plan, lamina/nemochonk/split.hpp), the
    // embedding in pinned RAM; where it drafts, its MTP block (the file's, else an MTP head beside it) with the last
    // card: its weights, its buffers at a prompt chunk's rows, its cells
    json probe = c;   // the drafter as the start finds it
    const std::string line = resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const std::string asked = EngineArgs(pa).value("--drafts-per-step").value_or("");
    q8 = EngineArgs(pa).value("--kv").value_or("") == "q8_0";
    const std::string head = drafter_arg(pa);
    double block = (double) m.unread_bytes;   // (the file's own block)
    if (!head.empty()) {
        block = 0.0;
        try {
            const GgufFile f(config_path(c, head));
            for (const TensorInfo& t : f.tensors())
                if (block_layer(t.name) >= 0) block += (double) tensor_payload_bytes(t);
        } catch (const std::exception&) {}
    }
    const bool drafts = asked != "0" && block > 0.0 && !m.layer_cell_bytes.empty();
    whole = (double) (m.context > 0 ? m.context : kQwenDefaultCtx);
    SplitPlan p;
    p.longest = true;
    p.grain = nemochonk::kCellGrain;
    p.beside = kNemoChonkBesideGiB;
    p.ram_beside = kNemoChonkRamBesideGiB;
    p.card_cell = m.card_cell_bytes;
    p.ram_card_cell = nemochonk::card_cell_bytes(nemochonk::kPrefillRamRows);
    p.host_what = "the embedding";
    p.split.last_from = (int) m.layer_bytes.size() - 1;
    p.last_what = drafts ? "the head and the MTP block" : "the head";
    if (drafts) {
        p.drafter = head.empty() ? "the file's MTP block" : head;
        p.draft_bytes = block + (double) nemochonk::mtp_buffer_bytes(m.n_embd, nemochonk::kPrefillRows);
        const std::vector<uint64_t>& cells = cells_q8() ? m.layer_cell_bytes_q8 : m.layer_cell_bytes;
        p.split.last_cell = *std::max_element(cells.begin(), cells.end());   // (the MTP block's)
    }
    read_kept();   // (the cards' reserves and the encoder's VRAM before the RAM plan, as the split's after it)
    read_encoder();
    if (split_what() == core::SplitBy::Experts) split_experts(p);
    else {
        split_ram(p, (double) nemochonk::kRamPlanCells);
        split_ends(p);
        if (!experts_instead(p)) {
            if (p.host_extra > 0) p.host_what = "the embedding and " + ram_what(p);
            split_model(p);
        }
    }
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    if (asked == "0") say("  drafts: none (--drafts-per-step 0)");
    else if (!drafts) say("  drafts: none (no MTP block in the model's file, and no MTP head, mtp-*.gguf, beside it)");
    else
        say("  drafts: " + std::string(head.empty() ? "the file's MTP block" : "the MTP head beside the model") +
            ", up to " +
            (!asked.empty()
                 ? asked
                 : std::to_string(p.host_extra > 0 ? nemochonk::kRamDraftsPerStep : nemochonk::kDraftsPerStep)) +
            " a window");
}

void ModelReport::split_ends(SplitPlan& p) const {   // the stages, at the cells the start plans with
    if (main == nullptr || !p.refused.empty()) return;
    const auto ends = [&](int64_t cells) { return p.split.ends_at(p.fixed, cells); };
    if (p.asked > 0) p.plan_cells = (double) p.asked;
    else if (p.longest && p.cards.size() > 1 && !m.layer_bytes.empty())
        p.plan_cells = (double) std::max(
            p.grain, core::most_cells(p.grain, (int64_t) whole, [&](int64_t cells) { return !ends(cells).empty(); }));
    else p.plan_cells = p.longest ? whole : p.default_cells;
    p.ends = p.split.start_ends(p.fixed, (int64_t) p.plan_cells, (int64_t) (p.asked > 0 ? p.plan_cells : whole));
    // (Gemma 4's engine starts on the counts as given, its context what they leave)
    if (p.ends.empty() && family == ModelFamily::Gemma4) p.ends = p.fixed;
}

void ModelReport::split_model(const SplitPlan& p) {
    if (main == nullptr) return;
    if (!p.refused.empty()) {
        stops.push_back(p.refused);
        return;
    }
    if (p.ends.empty() && p.cards.size() > 1) split_none(p);
    else if (p.ends.size() == 1 || p.cards.size() == 1) split_one_card(p);
    else split_cards(p);
}

void ModelReport::split_bytes(SplitPlan& p) const {
    // the split's candidates, the main card first, each card's room past its reserve, the engine's buffers and an
    // encoder there; each layer's weights and state, its cells, its experts; the last card's: the head or the
    // embedding, the drafter
    p.cards.clear();
    for (const int i : on)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) p.cards.push_back(g);
    const size_t nl = m.layer_bytes.size();
    if (m.one_card || m.layer_cell_bytes.size() != nl) p.cards.resize(1);   // (or its layers unread)
    core::RamSplit b = core::RamSplit::of(nl, m.n_expert);
    b.last_from = p.split.last_from;
    b.last_cell = p.split.last_cell;
    for (const GpuInfo* g : p.cards) b.speed.push_back(g->speed);
    for (size_t i = 0; i < p.cards.size(); ++i) {
        const double left =
            (double) p.cards[i]->memory_mib * kMiB - keeps(*p.cards[i]) - p.beside * kGiB - beside_it(*p.cards[i]);
        b.room.push_back((uint64_t) std::max(0.0, left));
    }
    b.stream = !m.bf16_experts && EngineArgs(engine_args(c)).value("--ram-stream").value_or("1") != "0";
    b.buffers = [cell = p.card_cell](int64_t cells) { return cell * (uint64_t) cells; };
    p.on_card = (double) (m.bytes - m.host_bytes - m.unread_bytes);
    b.last = (uint64_t) (p.on_card + p.draft_bytes);
    const auto at = [](const std::vector<uint64_t>& v, size_t l) { return l < v.size() ? v[l] : 0; };   // (dense: none)
    for (size_t l = 0; l < nl; ++l) {
        b.last -= m.layer_bytes[l];
        b.weights[l] = m.layer_bytes[l] + m.layer_state_bytes[l];
        b.per_cell[l] = layer_cell(l);
        const uint64_t pad = at(m.layer_expert_pad, l);
        b.add_experts(l, at(m.layer_expert_bytes, l), pad);
        p.on_card += (double) pad;
    }
    p.split = std::move(b);
}

void ModelReport::split_counts(SplitPlan& p) const {   // --layer-split's stages, or why the start refuses them
    p.fixed.clear();
    p.refused.clear();
    const std::string list = EngineArgs(engine_args(c)).value("--layer-split").value_or("");
    std::vector<int> counts;
    if (std::string err; !program::parse_number_list(list, counts, err)) {
        p.refused = "--layer-split: " + err;
        return;
    }
    if (counts.empty() || m.layer_bytes.empty() || on.size() < 2) return;   // (one GPU takes every layer)
    if (m.one_card) p.refused = gemma4::kOneCardSplit;
    else if (p.cards.size() > 1)
        p.fixed =
            core::counted_stages(counts, p.cards.size(), (int) m.layer_bytes.size(), p.split.last_from, p.refused);
}

void ModelReport::split_ram(SplitPlan& p, double plan_cells) const {
    p.asked = asked_context();
    p.host_extra = 0;
    if (main == nullptr) return;
    const double beside = p.beside;
    const auto plan = [&] {
        split_bytes(p);
        split_counts(p);
        if (p.refused.empty()) p.split.fill_ram(p.fixed, p.asked > 0 ? p.asked : (int64_t) std::min(whole, plan_cells));
    };
    plan();
    if (!p.split.held.empty() && prefill_auto()) {   // (planned again with the larger chunks' buffers, as the engines)
        p.beside = p.ram_beside;
        p.card_cell = p.ram_card_cell;
        plan();
        p.beside = beside;
    }
    for (size_t l = 0; l < p.split.held.size(); ++l) p.host_extra += (double) p.split.ram_bytes(l);
    p.on_card -= p.host_extra;
}

std::string ModelReport::ram_what(const SplitPlan& p) const {
    std::vector<int64_t> layers;
    int64_t least = p.split.n_expert, most = 0;
    for (size_t l = 0; l < p.split.held.size(); ++l) {
        const int64_t n = p.split.in_ram(l);
        if (n == 0) continue;
        layers.push_back((int64_t) l);
        least = std::min(least, n);
        most = std::max(most, n);
    }
    return (least == most ? "" : std::to_string(least) + "-") + std::to_string(most) + " of the " +
           std::to_string(p.split.n_expert) + " experts of layers " + platform::ranges_text(layers) +
           " (a text's least used: slower)";
}

void ModelReport::split_none(const SplitPlan& p) {   // no split over its cards holds it
    std::vector<std::string> names;
    for (const GpuInfo* g : p.cards) names.push_back(no(*g));
    say("  VRAM: the model (" + gib(p.on_card) + ")" + (p.drafter.empty() ? "" : ", its drafter") +
        " and K and V for " + with_commas((uint64_t) p.plan_cells) + " tokens are more than " +
        platform::and_list(names) + " hold");
    stops.push_back("its GPUs do not hold the model at " + with_commas((uint64_t) p.plan_cells) + " cells" +
                    (p.fixed.empty() ? "" : " with --layer-split's counts: others,") + (p.fixed.empty() ? ": " : " ") +
                    "another GPU, or a smaller quant of the model");
}

void ModelReport::split_one_card(const SplitPlan& p) {   // the model on its card, the context what its room holds
    const double cell = (double) (cell_total() + p.card_cell + p.split.last_cell);
    const double free_room = (double) p.split.room[0] - p.on_card - p.draft_bytes - (double) m.state_bytes -
                             (double) p.split.stage(0, p.split.weights.size());
    const double fits = cell > 0 ? std::max(0.0, std::floor(free_room / cell)) : 0.0;
    if (m.host_bytes + p.host_extra > 0)
        say("  RAM: " + p.host_what + ", " + gib((double) m.host_bytes + p.host_extra) + ", pinned");
    say("  VRAM: " + no(*main) + " holds the model (" + gib(p.on_card) + ")" +
        (p.drafter.empty() ? "" : ", its drafter") + " and K and V for about " + kt(std::min(fits, whole)) +
        " tokens (" + std::to_string(cell_total() >> 10) + " KiB a token)");
    split_context(fits, p.asked,
                  no(*main) + " does not hold the model with room for its context: a larger GPU, or another beside "
                              "it in its config's \"gpu\"");
}

void ModelReport::split_cards(const SplitPlan& p) {   // each card its layers, their cells and states, its sums
    std::vector<std::string> where;
    double fits = whole;
    for (size_t i = 0; i < p.ends.size(); ++i) {
        const int lo = i == 0 ? 0 : p.ends[i - 1], hi = p.ends[i];
        const bool last = i + 1 == p.ends.size();
        double weights = last ? (double) p.split.last : 0.0, states = 0.0,
               cell = (double) (p.card_cell + (last ? p.split.last_cell : 0));
        for (size_t l = (size_t) lo; l < (size_t) hi; ++l) {
            weights += (double) (p.split.weights[l] - m.layer_state_bytes[l] - p.split.ram_bytes(l));
            states += (double) m.layer_state_bytes[l];
            cell += (double) p.split.per_cell[l];
        }
        const double stage = (double) p.split.stage((size_t) lo, (size_t) hi);
        fits = std::min(fits, std::floor(((double) p.split.room[i] - stage - weights - states) / cell));
        where.push_back("layers " + std::to_string(lo) + "-" + std::to_string(hi - 1) + " on " + no(*p.cards[i]) +
                        " (" + gib(weights) + ")");
    }
    if (m.host_bytes + p.host_extra > 0)
        say("  RAM: " + p.host_what + ", " + gib((double) m.host_bytes + p.host_extra) + ", pinned");
    say("  VRAM: " + platform::and_list(where) + ", the last with " + p.last_what + "; K and V for about " +
        kt(std::min(std::max(0.0, fits), whole)) + " tokens (" + std::to_string(cell_total() >> 10) + " KiB a token)");
    split_context(fits, p.asked, "its GPUs do not hold the model's context");
}

/// What a split of `p`'s model by its experts over p.cards is planned for (the engine's expert_ask)
core::ExpertAsk ModelReport::expert_ask(SplitPlan p) const {
    const std::vector<const GpuInfo*> cards = p.cards;
    p.beside = kNemoChonkPeerBesideGiB;
    p.card_cell = m.card_cell_bytes;
    split_bytes(p);
    p.split.room.resize(cards.size());
    p.split.speed.resize(cards.size());
    core::ExpertAsk ask;
    ask.speed = p.split.speed;
    ask.n_layers = (int) m.layer_bytes.size();
    ask.ctx = p.asked;
    ask.grain = p.grain;
    ask.most = (int64_t) whole;
    ask.ample = nemochonk::kAmpleCells;
    ask.bytes = [b = p.split](const core::DenseCards& dense) {
        core::RamSplit placed = b;
        placed.room = core::in_order(b.room, dense.order);
        core::ExpertSplit e =
            core::ExpertSplit::of(placed, dense.dense, (uint64_t) (kNemoChonkServiceGiB * kGiB), 0, 0);
        e.buffers = [rows = e.buffers](int64_t n) { return rows(n) + (uint64_t) (kNemoChonkLayersGiB * kGiB); };
        return e;
    };
    return ask;
}

/// --expert-split 1: each layer's experts over all of the cards, the dense parts as --layer-split says, else on the
/// fastest
void ModelReport::split_experts(const SplitPlan& asked) {
    if (main == nullptr) return;
    SplitPlan p = asked;
    p.asked = asked_context();
    split_bytes(p);
    const std::string list = EngineArgs(engine_args(c)).value("--layer-split").value_or("");
    std::vector<int> counts;
    std::string why = core::expert_split_refused(p.cards.size());
    core::DenseCards set;
    if (why.empty() && !list.empty() && !program::parse_number_list(list, counts, why)) why = "--layer-split: " + why;
    if (why.empty() && !counts.empty() && !m.layer_bytes.empty())
        set.dense = core::dense_stages(counts, p.cards.size(), (int) m.layer_bytes.size(), why);
    if (!why.empty()) {
        stops.push_back(why);
        return;
    }
    if (m.layer_bytes.empty()) return;
    const core::ExpertAsk ask = expert_ask(p);
    for (int i = 0; i < (int) p.cards.size(); ++i) set.order.push_back(i);
    core::ExpertPlan x = counts.empty() ? ask.fastest() : ask.plan(set);
    if (x.held.empty()) x.held = x.split.held(x.split.longest(ask.grain, ask.most));
    if (x.held.empty()) {
        p.plan_cells = (double) x.cells;
        split_none(p);
        return;
    }
    say_experts(p, x);
}

/// --expert-split auto: the split by experts where the engine takes it in place of the layers' (its experts_instead)
bool ModelReport::experts_instead(const SplitPlan& p) {
    if (main == nullptr || split_what() != core::SplitBy::Auto || !p.refused.empty() || !p.fixed.empty() ||
        p.cards.size() < 2 || m.layer_bytes.empty())
        return false;
    const bool all = !p.ends.empty() && p.split.held.empty();
    SplitPlan q = p;
    if (all) q.cards.resize(p.ends.size());
    if (q.cards.size() < 2) return false;
    const int64_t cells = (int64_t) p.plan_cells;
    const core::ExpertPlan x =
        expert_ask(q).in_place_of_layers(all ? cells : std::min<int64_t>(cells, nemochonk::kRamPlanCells));
    if (x.held.empty()) return false;
    say_experts(q, x);
    return true;
}

void ModelReport::say_experts(const SplitPlan& p, const core::ExpertPlan& x) {
    const std::vector<const GpuInfo*> cards = core::in_order(p.cards, x.on.order);
    const core::Stages& dense = x.on.dense;
    const core::ExpertSplit& split = x.split;
    const std::vector<int>& held = x.held;
    const int64_t longest = split.longest(p.grain, (int64_t) whole);
    std::vector<std::string> shares;
    for (size_t i = 0; i < held.size(); ++i) shares.push_back(std::to_string(held[i]) + " on " + no(*cards[i]));
    say("  RAM: " + p.host_what + ", " + gib((double) m.host_bytes) + ", pinned");
    std::string layers;
    for (int s = 0; s < dense.count(); ++s) {
        const auto card = (size_t) dense.dev[(size_t) s];
        layers += (s == 0 ? "" : ", ") +
                  (dense.count() == 1
                       ? "every layer"
                       : "layers " + std::to_string(dense.begin(s)) + "-" + std::to_string(dense.end[(size_t) s] - 1)) +
                  " on " + no(*cards[card]) + " (" + gib((double) split.cards[card].dense) + " beside their experts)";
    }
    say("  VRAM: " + layers + " with " + p.last_what + ", each layer's " + std::to_string(split.n_expert) +
        " experts over its GPUs: " + platform::and_list(shares) + "; K and V for about " + kt((double) longest) +
        " tokens (" + std::to_string(cell_total() >> 10) + " KiB a token)");
    split_context((double) longest, p.asked, "its GPUs do not hold the model's context");
}

void ModelReport::split_context(double fits, int64_t asked, const std::string& stop) {
    if (fits < 1.0) stops.push_back(stop);
    else if ((double) asked > fits)
        stops.push_back("--max-context " + std::to_string(asked) + " is past the about " + kt(fits) +
                        " tokens its GPUs hold K and V for");
    else if (asked == 0) context(fits, "", fits >= whole ? "" : " (--max-context N sets fewer)");
}

void ModelReport::g4_drafts(const json& probe, const SplitPlan& p) {
    const std::string per_step =
        EngineArgs(engine_args(probe)).value("--drafts-per-step").value_or(std::to_string(gemma4::kDraftsPerStep));
    if (per_step == "0") say("  drafts: none (--drafts-per-step 0)");
    else if (p.drafter.empty())
        say(std::string("  drafts: none (no ") + gemma4::kDraftArch +
            " drafter, unsloth's mtp-*.gguf, beside the model)");
    else say("  drafts: up to " + per_step + " a window");
}

double ModelReport::hy4_in_ram() const {
    // every routed expert, the MTP block's where the start loads it: no DFly named or beside the model, no --no-mtp
    json probe = c;
    (void) resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const bool mtp = drafter_arg(pa).empty() && !EngineArgs(pa).has("--no-mtp");
    const size_t unread = mtp ? 0 : std::min((size_t) m.mtp_layers, m.layer_held_experts.size());
    return std::accumulate(m.layer_held_experts.begin(), m.layer_held_experts.end() - (std::ptrdiff_t) unread, 0.0);
}

void ModelReport::hy4_drafts() {
    // its drafts as the start takes them: DFly named or found beside the model, else its MTP block, where it has one
    json probe = c;
    const std::string line = resolve_drafter(probe, m.arch);
    const std::vector<std::string> pa = engine_args(probe);
    const EngineArgs ea(pa);
    const std::string per_step = ea.value("--drafts-per-step").value_or("");
    const std::string dfly = drafter_arg(pa);
    if (!line.empty()) say("  " + std::string(after_prefix(line, kLogPrefix).value_or(line)));
    const std::string none = ea.value("--spec-lookup").value_or("") == "0" ? "none" : "the prompt lookup's alone";
    if (per_step.empty() || per_step == "0") say("  drafts: " + none + " (--drafts-per-step N: up to N a window)");
    else if (!dfly.empty())
        say("  drafts: DFly (" + dfly + "), up to " + per_step + " a window, ~0.8 GiB of the first GPU" +
            (m.mtp_layers > 0 ? "; the file's MTP block is not loaded (3.6 GiB of RAM)" : ""));
    else if (m.mtp_layers <= 0) say("  drafts: " + none + " (no MTP block in the file, no DFly beside it)");
    else if (ea.has("--no-mtp")) say("  drafts: " + none + " (--no-mtp, and no DFly beside the model)");
    else
        say("  drafts: the file's MTP block, up to " + per_step +
            " a window (DFly's shard and config.json beside the model, or in a folder inside the model's, draft in its "
            "place)");
}

void ModelReport::mtp_drafts() {
    // Qwen3.6 / Qwen3.8-27B: the file's MTP block drafts, where it holds one
    const std::string per_step = EngineArgs(engine_args(c)).value("--drafts-per-step").value_or("");
    if (m.mtp_layers <= 0)
        say("  drafts: none (the file holds no MTP block, as a model converted without it: one token a step)");
    else if (per_step.empty() || per_step == "0")
        say("  drafts: none (--drafts-per-step N: up to N a window from the file's MTP block)");
    else say("  drafts: the file's MTP block, up to " + per_step + " a window");
}

void ModelReport::pictures() {
    const json& v = jget(c, "vision");
    if (!v.is_object()) {
        // why: none asked for, none built, or the projectors beside the model (projector_name) and why each is none the
        // start would take
        std::string why;
        if (v.is_boolean() && !v.get<bool>()) {
            why = "--no-mmproj";
        } else if (!vision_built()) {
            why = vision_not_built();
        } else if (!projectors_beside(m, &why).empty()) {
            why = "the config names no projector; --mmproj names one";
        } else if (why.empty()) {
            why = "no image projector made for the model (a GGUF named *mmproj*) beside it";
        }
        say("  pictures: off (" + why + ")");
        return;
    }
    const std::string mmproj = jstr(v, "mmproj");
    const std::string why = projector_problem(mmproj, m);
    if (!why.empty()) stops.push_back("the vision section's projector " + mmproj + ": " + why);
    if (!vision_built()) stops.push_back(std::string("the config has a \"vision\" section, and ") + vision_not_built());
    // (the encoder's card by its number and name, as the line that says where the model runs names them)
    std::string card = jget(v, "cuda_device").is_null() ? std::string("a GPU") : value_text(v["cuda_device"]);
    if (const int i = jget(v, "cuda_device").is_null() ? -1 : find_gpu(card, gpus); i >= 0)
        if (const GpuInfo* g = gpu_by_index(gpus, i)) card = gpu_line(*g);
    say("  pictures: " + mmproj + ", encoded " +
        (truthy(jget(v, "gpu"))
             ? "on " + card +
                   (truthy(jget(v, "lend"))
                        ? ", in VRAM borrowed from the engine for each new picture where it can lend"
                        : "")
             : "on the CPU (" + (jget(v, "threads").is_null() ? std::string("its default") : value_text(v["threads"])) +
                   " threads)"));
}

/// What the file check reads of `c`'s engine arguments, its path starting where the engine's do (config_base)
core::FileCheckOptions config_check_options(const json& c) {
    core::FileCheckOptions o = core::file_check_options(engine_args(c));
    o.ple_gguf = config_path(c, o.ple_gguf);
    return o;
}
/// engine_takes of `c`'s arguments, their paths starting where the engine's do (config_base)
bool engine_takes_args(const json& c) {
    std::error_code ec;
    const fs::path here = fs::current_path(ec);
    fs::current_path(config_base(c), ec);
    const bool ok = engine_takes(engine_args(c));
    fs::current_path(here, ec);
    return ok;
}
}   // namespace

bool engine_takes(const std::vector<std::string>& args) {
    std::vector<std::string> line{"lamina-engine", "--serve"};
    line.insert(line.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& w : line) argv.push_back(w.data());
    argv.push_back(nullptr);
    return program::check_args((int) line.size(), argv.data()) == 0;
}

ModelCheck check_model(const json& c, const std::vector<GpuInfo>& gpus) {
    ModelCheck out;
    const std::string path = model_file(c);
    ModelFacts m;
    try {
        m = read_model(path, !config_check_options(c).ple_gguf.empty());
    } catch (const std::exception& e) {
        out.refused = e.what();
        out.stops.push_back(path + ": " + e.what());
    }
    if (m.path.empty()) return out;
    say("Model: " + m.path);
    say("  " + (m.name.empty() ? std::string("(no name)") : m.name) + ", architecture " + m.arch +
        (m.quantized_by.empty() ? "" : ", quantized by " + m.quantized_by) + ": " +
        (m.split_count > m.shards.size()
             ? std::to_string(m.shards.size()) + " of " + std::to_string(m.split_count) +
                   " shards (the Engram table's from --ple-gguf), "
             : std::to_string(m.shards.size()) + (m.shards.size() == 1 ? " file, " : " shards, ")) +
        gb((double) m.bytes));
    // what the engine's load refuses of the files, read from their headers as it reads them: the options the start
    // would give it, the drafter found beside the model among them
    json probe = c;
    (void) resolve_draft_layer(probe, m.arch);
    (void) resolve_drafter(probe, m.arch);
    if (m.unsupported.empty()) m.unsupported = core::model_file_problem(m.path, config_check_options(probe));
    if (!m.unsupported.empty()) {   // (where it would run and what it would take: moot)
        out.refused = m.unsupported;
        out.stops.push_back("the engine does not read this file: " + m.unsupported);
        return out;
    }
    try {
        (void) Tokenizer::from_gguf(m.path);
    } catch (const std::exception& e) {
        out.stops.push_back(std::string("its tokenizer: ") + e.what());
    }
    const std::vector<std::string> pa = engine_args(probe);
    const bool drafts = EngineArgs(pa).value("--drafts-per-step").value_or("") != "0";   // (else not read)
    const std::string drafter = drafter_arg(pa);
    if (const std::string e =
            drafts && !drafter.empty() ? core::drafter_file_problem(m.path, config_path(c, drafter)) : std::string();
        !e.empty())
        out.stops.push_back("its drafter: " + e);
    else if (!engine_takes_args(probe)) out.stops.push_back("its engine does not take one of its options (above)");
    report_model(c, gpus, m, out.stops);
    return out;
}

namespace {
/// The sessions the config's "parallel" or --batch has the engine keep, each with cells and states of its own
int config_sessions(const json& cfg) {
    const std::optional<std::string> n = EngineArgs(engine_args(cfg)).value_of({"--batch", "--slots"});
    return n ? core::session_count(*n) : 1;
}

/// `m` with the cells and states of `n` sessions
ModelFacts with_sessions(ModelFacts m, uint64_t n) {
    for (std::vector<uint64_t>* v : {&m.layer_cell_bytes, &m.layer_cell_bytes_q8, &m.layer_state_bytes})
        for (uint64_t& b : *v) b *= n;
    for (uint64_t* b : {&m.cell_bytes_fp16, &m.cell_bytes_q8, &m.state_bytes}) *b *= n;
    return m;
}
}   // namespace

void report_model(const json& cfg, const std::vector<GpuInfo>& gpus, const ModelFacts& m,
                  std::vector<std::string>& stops, std::optional<uint64_t> ram_free) {
    const int n = config_sessions(cfg);
    const ModelFacts facts = with_sessions(m, (uint64_t) n);
    if (n > 1) say("  parallel: " + std::to_string(n) + " requests at once, each with a context of its own");
    ModelReport(cfg, gpus, facts, stops, ram_free).say_all();
}

bool check_report(const json* cfg, const std::vector<GpuInfo>& gpus, const std::string& model_error,
                  const std::string& ready) {
    std::vector<std::string> stops;   // why the model would not start
    if (!model_error.empty()) stops.push_back(model_error);
    // this PC's lines where no model is asked about; a model's report is its summary and verdict (this PC's own
    // reasons not to start among them)
    for (std::string& s : check_pc(gpus, cfg == nullptr && model_error.empty())) stops.push_back(std::move(s));
    if (cfg != nullptr)
        for (std::string& s : check_model(*cfg, gpus).stops) stops.push_back(std::move(s));
    if (stops.empty()) {
        say(cfg != nullptr ? ready : "This PC runs Lamina; -m MODEL.gguf or --config FILE checks a model.");
        return true;
    }
    say("It would not start:");
    for (const std::string& s : stops) say("  - " + s);
    return false;
}

}   // namespace lamina
