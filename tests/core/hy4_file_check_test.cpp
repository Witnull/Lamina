// tests/core/hy4_file_check_test.cpp - Hy4-flash's file check (hy4_file_problem: the engine's load and lamina check)
// on synthetic GGUFs, no model and no GPU: a small file at the widths the path's kernels are built for passes; one of
// those widths changed (its tensors laid out to match, so the layout check passes) is refused, naming the limit (the
// embedding's rows too).  A file whose MTP block holds a matrix the path does not read is refused where the start
// loads that block, under the options a server's config gives (file_check_options); one that names no MTP block is
// taken, and so are float vectors, matrices and a head in the types the load dequantizes.  The Engram table is taken in
// FP8 and in what the GPU dequantizes, from the model or from --ple-gguf's file, whose shape must be the model's.
// Routed experts of a type the GGUF reader sizes but ggml-cpu's type table lacks (MXFP8, a trellis type, whose kernels
// take Flash-Next's widths alone) are refused, naming it.
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/hy4/kernel_limits.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() / ("lamina-hy4-file-check-test-" +
                                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// A one-layer model (a sparse layer with an indexer and an Engram module, routed experts), with `mtp` its MTP block
/// after it (blk.1): the kernels' widths, everything else small.
struct Dims {
    uint64_t embd = 256, q_lora = 32, kv_lora = 512, k_head = 256, v_head = 32, n_rot = 64, heads = 32;
    uint64_t idx_heads = 16, idx_dim = 128, idx_pool = 4, idx_tail = 1, hc = 4, experts = 4, top_k = 2, eng_dim = 128,
             vocab = 8, mtp = 0;
    uint64_t exp_width = 32;                      // the routed experts' latent and hidden
    uint32_t exp_type = lamina::GgmlType::BF16;   // and their type
    bool names_mtp = true;                        // nextn_predict_layers written
};

/// Tensors whose type is not tensors_of's, by name
using Types = std::map<std::string, uint32_t>;

std::vector<fixture::Kv> metadata(const Dims& d) {
    using namespace fixture;
    const std::string p = "hy_v4_flash.";
    const uint64_t blocks = 1 + d.mtp;   // the per-block arrays': the trunk's layer and the MTP block
    std::vector<Kv> kv = {str("general.architecture", "hy_v4_flash"),
                          u32(p + "block_count", blocks),
                          u32(p + "embedding_length", d.embd),
                          f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
                          u32(p + "attention.head_count_kv", 1),
                          u32(p + "attention.q_lora_rank", d.q_lora),
                          u32(p + "attention.kv_lora_rank", d.kv_lora),
                          u32(p + "attention.key_length_mla", d.k_head),
                          u32(p + "attention.value_length_mla", d.v_head),
                          u32(p + "rope.dimension_count", d.n_rot),
                          u32(p + "attention.sliding_window", 8),
                          f32(p + "rope.freq_base", 10000.0f),
                          f32(p + "rope.freq_base_swa", 10000.0f),
                          u32(p + "attention.indexer.head_count", d.idx_heads),
                          u32(p + "attention.indexer.key_length", d.idx_dim),
                          u32(p + "attention.indexer.top_k", 8),
                          u32(p + "attention.indexer.kpool", d.idx_pool),
                          u32(p + "attention.indexer.kpool_select_tail", d.idx_tail),
                          u32(p + "hyper_connection.count", d.hc),
                          f32(p + "hyper_connection.epsilon", 1e-6f),
                          f32(p + "hyper_connection.magnitude", 2.0f),
                          u32(p + "leading_dense_block_count", 0),
                          u32(p + "feed_forward_length", 32),
                          u32(p + "expert_count", d.experts),
                          u32(p + "expert_used_count", d.top_k),
                          u32(p + "expert_feed_forward_length", d.exp_width),
                          u32(p + "expert_latent_length", d.exp_width),
                          u32(p + "expert_shared_count", 1),
                          f32(p + "expert_weights_scale", 1.0f),
                          u32(p + "expert_weights_norm", 1),
                          u32(p + "expert_gating_func", 2),
                          u32(p + "ple.ngram_size", 3),
                          u32(p + "ple.heads_per_ngram", 1),
                          u32(p + "embedding_length_per_layer_input", d.eng_dim),
                          u32(p + "engram.pad_token_id", 0),
                          u32s(p + "attention.head_count", std::vector<uint64_t>(blocks, d.heads)),
                          u32s(p + "attention.sliding_window_pattern", std::vector<uint64_t>(blocks, 0)),
                          u32s(p + "attention.indexer.types", {1}),
                          u32s(p + "swiglu_clamp_exp", std::vector<uint64_t>(blocks, 7)),
                          u32s(p + "ple.layers", {0}),
                          u32s(p + "ple.layer_multipliers", {1, 2, 3}),   // [module][ngram]
                          u32s(p + "ple.head_offsets", {0, 5}),           // [module][head]
                          u32s(p + "ple.head_vocab_sizes", {5, 7})};
    if (d.names_mtp) kv.push_back(u32(p + "nextn_predict_layers", d.mtp));
    std::vector<uint64_t> map;
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < d.vocab; ++i) {
        map.push_back(i);
        tokens.push_back("t" + std::to_string(i));
    }
    kv.push_back(u32s(p + "engram.token_map", map));
    kv.push_back(str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// The tensors Hy4's layout table names for `g`, the MTP block's too, of the types the file check takes: the dense
/// matrices Q8_0, the head BF16, the routed experts `experts`, the Engram table F8_E4M3, the rest F32, but for `types`.
std::vector<fixture::Tensor> tensors_of(const lamina::hy4::Geometry& g, const Types& types, uint32_t experts) {
    static const char* const q8[] = {"attn_q_a.weight",
                                     "attn_q_b.weight",
                                     "attn_kv_a_mqa.weight",
                                     "attn_k_b.weight",
                                     "attn_v_b.weight",
                                     "attn_output.weight",
                                     "attn_gate.weight",
                                     "indexer.attn_q_b.weight",
                                     "indexer.attn_k.weight",
                                     "indexer_compressor_value.weight",
                                     "indexer_compressor_gate.weight",
                                     "engram_kv.weight",
                                     "ffn_routed_down.weight",
                                     "ffn_routed_up.weight",
                                     "ffn_gate_shexp.weight",
                                     "ffn_up_shexp.weight",
                                     "ffn_down_shexp.weight",
                                     "token_embd.weight"};
    auto type_of = [&](const std::string& name) -> uint32_t {
        if (const auto it = types.find(name); it != types.end()) return it->second;
        const std::string base = name.rfind("blk.", 0) == 0 ? name.substr(name.find('.', 4) + 1) : name;
        for (const char* n : q8)
            if (base == n) return lamina::GgmlType::Q8_0;
        if (base.find("_exps.weight") != std::string::npos) return experts;
        if (base == "output.weight") return lamina::GgmlType::BF16;
        if (base == "per_layer_token_embd.weight") return lamina::GgmlType::F8_E4M3;
        return lamina::GgmlType::F32;
    };
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        ts.push_back({name, std::vector<uint64_t>(shape.begin(), shape.end()), type_of(name), seed++});
    };
    for (const auto& w : lamina::hy4::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp; ++l)
        for (const auto& w : lamina::hy4::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

/// hy4_file_problem, under `o`, of a file of `d`: its metadata, then the tensors its geometry names (of `types`) but
/// `without`
std::string problem(const fs::path& dir, const Dims& d, const lamina::core::FileCheckOptions& o = {},
                    const Types& types = {}, const std::string& without = "") {
    const fs::path meta = dir / "meta.gguf", file = dir / "hy4.gguf";
    const std::vector<fixture::Kv> kv = metadata(d);
    fixture::write(meta, kv, {});
    lamina::hy4::Geometry g;
    if (std::string e = lamina::hy4::read_geometry(lamina::GgufFile(meta.string()), g); !e.empty())
        return "geometry: " + e;
    std::vector<fixture::Tensor> ts = tensors_of(g, types, d.exp_type);
    std::erase_if(ts, [&](const fixture::Tensor& t) { return t.name == without; });
    fixture::write(file, kv, ts);
    try {   // (what the reader throws of a file is a refusal too: model_file_problem)
        return lamina::core::hy4_file_problem(lamina::GgufModel::open(file.string()), o);
    } catch (const std::exception& e) {
        return std::string("the reader: ") + e.what();
    }
}

/// The Engram table: in the types the path reads, from the model or from a file of its own (--ple-gguf)
void engram_tables(const fs::path& dir, const Dims& d) {
    using lamina::GgmlType;
    const std::string table = lamina::hy4::kEngramTensor;
    for (const uint32_t t : {(uint32_t) GgmlType::IQ4_NL, (uint32_t) GgmlType::Q5_0, (uint32_t) GgmlType::Q5_1,
                             (uint32_t) GgmlType::Q8_0, (uint32_t) GgmlType::BF16}) {
        const std::string e = problem(dir, d, {}, {{table, t}});
        check(e.empty(),
              std::string("a table in ") + lamina::ggml_type_name(t) + " taken" + (e.empty() ? "" : " (" + e + ")"));
    }
    for (const uint32_t t : {(uint32_t) GgmlType::F32, (uint32_t) GgmlType::F16}) {
        const std::string e = problem(dir, d, {}, {{table, t}});
        check(e.find(lamina::ggml_type_name(t)) != std::string::npos, std::string("a table in ") +
                                                                          lamina::ggml_type_name(t) + ": refused (" +
                                                                          (e.empty() ? "accepted" : e) + ")");
    }
    check(problem(dir, d, {}, {}, table).find("missing " + table) != std::string::npos, "no table: refused");
    const fs::path apart = dir / "engram.gguf_file";
    lamina::core::FileCheckOptions o;
    o.ple_gguf = apart.string();
    const std::vector<uint64_t> shape = {d.eng_dim, 12};   // (metadata's two heads: 5 and 7 rows)
    fixture::write(apart, {}, {{table, shape, GgmlType::IQ4_NL, 1}});
    std::string e = problem(dir, d, o, {}, table);
    check(e.empty(), "a table of its own file, none in the model" + (e.empty() ? "" : " (" + e + ")"));
    e = problem(dir, d, o, {{table, GgmlType::F32}});
    check(e.empty(), "a table of its own file in place of the model's" + (e.empty() ? "" : " (" + e + ")"));
    fixture::write(apart, {}, {{table, {d.eng_dim, 11}, GgmlType::IQ4_NL, 1}});
    e = problem(dir, d, o, {}, table);
    check(e.find("11 rows") != std::string::npos, "another model's table: refused (" + e + ")");
    fixture::write(apart, {}, {{"x.weight", {32}, GgmlType::F32, 1}});
    e = problem(dir, d, o, {}, table);
    check(e.find("holds no") != std::string::npos, "a file without a table: refused (" + e + ")");
}
}   // namespace

int main() {
    TempDir dir;
    std::printf("hy4_file_check_test\n");
    const Dims base;
    {
        const std::string e = problem(dir.path, base);
        check(e.empty(), "the kernels' widths pass" + (e.empty() ? "" : " (" + e + ")"));
    }
    struct Case {
        const char* what;
        void (*set)(Dims&);
        const char* names;   // in the refusal
    };
    const Case cases[] = {
        {"a latent of 256", [](Dims& d) { d.kv_lora = 256; }, "latent"},
        {"32 rotated values a head", [](Dims& d) { d.n_rot = 32; }, "rotated"},
        {"query heads of 128 values", [](Dims& d) { d.k_head = 128; }, "query head"},
        {"an indexer of 8 heads", [](Dims& d) { d.idx_heads = 8; }, "indexer"},
        {"an indexer of 96-value keys", [](Dims& d) { d.idx_dim = 96; }, "indexer"},
        {"an indexer over 2 cells a key", [](Dims& d) { d.idx_pool = 2; }, "indexer"},
        {"an indexer without the query's own cells", [](Dims& d) { d.idx_tail = 0; }, "indexer"},
        {"48 heads (not whole groups of 32)", [](Dims& d) { d.heads = 48; }, "heads"},
        {"8 hyper-connection streams", [](Dims& d) { d.hc = 8; }, "hyper-connection"},
        {"1,056 experts", [](Dims& d) { d.experts = 1056; }, "experts"},
        {"96 experts a token",
         [](Dims& d) {
             d.experts = 128;
             d.top_k = 96;
         },
         "experts"},
        {"Engram rows of 288 values", [](Dims& d) { d.eng_dim = 288; }, "Engram"},
        {"rows of 32 values (the embedding kernel's are whole 256)", [](Dims& d) { d.embd = 32; }, "token_embd"},
    };
    for (const Case& c : cases) {
        Dims d = base;
        c.set(d);
        const std::string e = problem(dir.path, d);
        check(e.find(c.names) != std::string::npos && e.rfind("geometry:", 0) != 0,
              std::string(c.what) + ": refused (" + (e.empty() ? "accepted" : e) + ")");
    }
    engram_tables(dir.path, base);
    {
        Dims d = base;
        d.names_mtp = false;
        const std::string e = problem(dir.path, d);
        check(e.empty(), "a file that names no MTP block" + (e.empty() ? "" : " (" + e + ")"));
    }
    // the MTP block's matrix in MXFP8: checked where the start loads the block (hy4_serve: not --no-mtp, no drafter
    // file;
    // --mtp N, a number, is the earlier releases' --drafts-per-step and keeps it)
    {
        Dims d = base;
        d.mtp = 1;
        const std::string odd = "blk.1.attn_q_a.weight";
        struct Opts {
            std::vector<std::string> args;
            bool loads;   // the start loads the MTP block
        };
        const Opts opts[] = {{{}, true},
                             {{"--mtp", "3"}, true},
                             {{"--mtp=3"}, true},
                             {{"--drafts-per-step", "3"}, true},
                             {{"--no-mtp"}, false},
                             {{"--drafter", "dfly.safetensors"}, false},
                             {{"--mtp", "mtp.gguf"}, false}};
        for (const Opts& o : opts) {
            std::string args;
            for (const std::string& a : o.args) args += " " + a;
            const std::string e =
                problem(dir.path, d, lamina::core::file_check_options(o.args), {{odd, lamina::GgmlType::MXFP8}});
            check(o.loads ? e.find(odd) != std::string::npos : e.empty(),
                  "an MXFP8 matrix in the MTP block," + (args.empty() ? std::string(" no options") : args) + ": " +
                      (o.loads ? "refused" : "taken") + " (" + (e.empty() ? "accepted" : e) + ")");
        }
    }
    // NVFP4 experts, whose rows need scales this path's kernels do not have
    {
        Dims d = base;
        d.exp_type = lamina::GgmlType::NVFP4;
        d.exp_width = 64;   // a whole block
        const std::string e = problem(dir.path, d);
        check(e.find("NVFP4") != std::string::npos, "routed experts in NVFP4: refused (" + e + ")");
    }
    // routed experts of a type past ggml-cpu's type table (which ggml indexes unchecked): refused, named
    for (const uint32_t t :
         {(uint32_t) lamina::GgmlType::MXFP8, (uint32_t) lamina::GgmlType::TQ2_T, (uint32_t) lamina::GgmlType::TQP5}) {
        Dims d = base;
        d.exp_type = t;
        d.exp_width = 128;   // whole blocks of either type
        const std::string e = problem(dir.path, d);
        check(e.find(lamina::ggml_type_name(t)) != std::string::npos && e.rfind("geometry:", 0) != 0,
              std::string("routed experts in ") + lamina::ggml_type_name(t) + ": refused (" +
                  (e.empty() ? "accepted" : e) + ")");
    }
    // a layer whose gate and up differ (held in Q8_0), and a down in another type than theirs
    {
        const Types mixed = {{"blk.0.ffn_gate_exps.weight", lamina::GgmlType::IQ2_S},
                             {"blk.0.ffn_up_exps.weight", lamina::GgmlType::IQ3_XXS},
                             {"blk.0.ffn_down_exps.weight", lamina::GgmlType::IQ3_S}};
        Dims d = base;
        d.exp_width = 256;   // whole blocks of each
        std::string e = problem(dir.path, d, {}, mixed);
        check(e.empty(), "a gate and an up of two types taken" + (e.empty() ? "" : " (" + e + ")"));
        Types odd = mixed;
        odd["blk.0.ffn_up_exps.weight"] = lamina::GgmlType::MXFP8;
        e = problem(dir.path, d, {}, odd);
        check(e.find("dequantizer") != std::string::npos, "one of them without a dequantizer: refused (" + e + ")");
    }
    // what the load dequantizes: float vectors, and the tensors llama.cpp's quantizer leaves in any of its types
    const Types taken = {
        {"output_norm.weight", lamina::GgmlType::F16},       {"blk.0.attn_norm.weight", lamina::GgmlType::F16},
        {"blk.0.hc_attn_fn.weight", lamina::GgmlType::Q5_K}, {"blk.0.indexer.proj.weight", lamina::GgmlType::Q6_K},
        {"blk.0.attn_gate.weight", lamina::GgmlType::Q6_K},  {"output.weight", lamina::GgmlType::Q6_K}};
    for (const auto& [name, type] : taken) {
        const std::string e = problem(dir.path, base, {}, {{name, type}});
        check(e.empty(), name + " in " + lamina::ggml_type_name(type) + " taken" + (e.empty() ? "" : " (" + e + ")"));
    }
    // a layer's experts in RAM: the file's bytes, but Q8_0 for BF16 and for a gate and an up of two types
    {
        const auto t = [](uint32_t type) {
            lamina::TensorInfo i;
            i.type = type;
            i.shape = {256, 64, 4};
            return i;
        };
        const uint64_t blocks = 256 * 64 * 4 / 32, q8 = blocks * 34, q4 = blocks * 18;
        using T = lamina::GgmlType;
        using lamina::hy4::held_expert_bytes;
        check(held_expert_bytes(t(T::Q4_0), t(T::Q4_0), t(T::Q8_0)) == 2 * q4 + q8,
              "experts held as the file has them");
        check(held_expert_bytes(t(T::BF16), t(T::BF16), t(T::BF16)) == 3 * q8, "BF16 experts held in Q8_0");
        check(held_expert_bytes(t(T::Q4_0), t(T::Q8_0), t(T::Q4_0)) == 2 * q8 + q4, "a mixed gate and up held in Q8_0");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
