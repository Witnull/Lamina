// include/lamina/hy4/geometry.hpp - Hy4-flash and Hy4.1-flash (GGUF architecture hy_v4_flash): the geometry read from
// a file's metadata, and its layout table (every tensor by name and GGUF shape) checked against the file's directory.
//
// The model as llama.cpp computes it (src/models/hy-v4-flash.cpp): a trunk of `n_layers` layers, each with four
// hyper-connection streams (iHC) around gated MLA attention and an FFN, sandwich norms; the sliding-window layers
// attend their last `n_swa` cells, the sparse ones at most `idx_top_k` cells an indexer picks by groups of `idx_pool`;
// layer 0's FFN is dense, the others' latent experts; Engram rows from an n-gram hash join the streams before
// `eng_layers`; one MTP block after the trunk (a sparse layer without iHC).  Header-only and GPU-free: the engine path,
// the tools and the tests share it.
#pragma once

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace lamina::hy4 {

struct Geometry {
    int64_t n_layers = 0;   ///< the trunk (block_count - nextn_predict_layers)
    int64_t n_mtp = 0;      ///< nextn_predict_layers: the MTP blocks after the trunk (a file without them may omit it)
    int64_t n_embd = 0;     ///< embedding_length (3,072)
    int64_t n_vocab = 0;    ///< the length of tokenizer.ggml.tokens
    float eps = 1e-5f;      ///< attention.layer_norm_rms_epsilon

    // gated MLA, one latent row a token (head_count_kv 1)
    int64_t q_lora = 0;            ///< attention.q_lora_rank (1,024)
    int64_t kv_lora = 0;           ///< attention.kv_lora_rank (512): the latent, also the attention's value width
    int64_t k_head = 0;            ///< attention.key_length_mla (256): a query head before absorption, nope + rope
    int64_t v_head = 0;            ///< attention.value_length_mla (256): a head's output after v_b
    int64_t n_rot = 0;             ///< rope.dimension_count (64), in consecutive pairs (ROPE_TYPE_NORM)
    std::vector<int64_t> n_head;   ///< attention.head_count, per layer of block_count (sparse 32, window 64)
    std::vector<uint8_t> swa;      ///< attention.sliding_window_pattern, per layer of block_count
    int64_t n_swa = 0;             ///< attention.sliding_window (512): a window layer's cells, its own included
    double rope_base = 0;          ///< rope.freq_base (1e7): the sparse layers'
    double rope_base_swa = 0;      ///< rope.freq_base_swa (1e4): the window layers'
    /// rope.dimension_sections: the M-RoPE sections of a picture's and a video frame's cells (t, h, w), the pairs
    /// interleaved; where the file names none (AngelSlim's), the checkpoint's mrope_section, as vLLM defaults it
    int64_t mrope[3] = {12, 10, 10};

    // the sparse layers' indexer
    int64_t idx_heads = 0;   ///< attention.indexer.head_count (16)
    int64_t idx_dim = 0;     ///< attention.indexer.key_length (128): rope on its last n_rot values
    int64_t idx_top_k = 0;   ///< attention.indexer.top_k (2,048): cells a query attends at most
    int64_t idx_pool = 0;    ///< attention.indexer.kpool (4): cells a pooled key covers
    bool idx_tail = false;   ///< attention.indexer.kpool_select_tail: the query's own group is always attended
    /// the groups the indexer picks for a query, its own group beside them
    int64_t idx_reach() const { return idx_top_k / idx_pool - 1; }
    std::vector<uint8_t> idx;   ///< attention.indexer.types, per trunk layer (the MTP block always has one)

    // iHC
    int64_t hc = 0;     ///< hyper_connection.count (4 streams)
    float hc_eps = 0;   ///< hyper_connection.epsilon
    float hc_mag = 0;   ///< hyper_connection.magnitude (the post weights' scale)

    // FFN
    int64_t n_dense = 0;               ///< leading_dense_block_count (1)
    int64_t n_ff = 0;                  ///< feed_forward_length (13,824): the dense FFN's
    int64_t n_expert = 0;              ///< expert_count (512)
    int64_t top_k = 0;                 ///< expert_used_count (16)
    int64_t n_ff_exp = 0;              ///< expert_feed_forward_length (1,536): an
                                       ///< expert's hidden width, the shared expert's too
    int64_t n_latent = 0;              ///< expert_latent_length (1,536): the routed experts' input and output width
    int64_t n_shared = 0;              ///< expert_shared_count (1)
    float w_scale = 1;                 ///< expert_weights_scale (3.998)
    bool w_norm = false;               ///< expert_weights_norm
    std::vector<float> swiglu_limit;   ///< swiglu_clamp_exp per layer of block_count (10): the routed experts' only

    // Engram
    std::vector<int64_t> eng_layers;   ///< ple.layers (1, 11, 21, 31): the trunk layers its rows join, before attention
    static constexpr int64_t kMaxNgram = 8;
    int64_t ngram = 0;                 ///< ple.ngram_size (3): the token and two predecessors
    int64_t heads_per_ngram = 0;       ///< ple.heads_per_ngram (8)
    int64_t eng_dim = 0;               ///< embedding_length_per_layer_input (96): a row's values
    std::vector<uint64_t> eng_mult;    ///< ple.layer_multipliers [module][ngram]
    std::vector<uint64_t> eng_off;     ///< ple.head_offsets [module][head]: a head's first row in the table
    std::vector<uint64_t> eng_prime;   ///< ple.head_vocab_sizes [module][head]: its rows (the hash's modulus)
    int64_t eng_pad = 0;               ///< engram.pad_token_id (a missing predecessor)
    std::vector<int32_t> eng_map;      ///< engram.token_map [n_vocab]: the hash's compressed token ids
    uint64_t eng_rows = 0;             ///< the table's rows: the last head's end

    int64_t eng_heads() const { return (ngram - 1) * heads_per_ngram; }   ///< a module's rows a token (16)
    int64_t nope() const { return k_head - n_rot; }                       ///< 192
    int64_t kv_row() const { return kv_lora + n_rot; }                    ///< 576: a cached latent row
    bool has_indexer(int64_t l) const { return l >= n_layers || idx[(size_t) l]; }
    /// Layer l's Engram module, or -1
    int engram_index(int64_t l) const {
        for (size_t e = 0; e < eng_layers.size(); ++e)
            if (eng_layers[e] == l) return (int) e;
        return -1;
    }
    double base(int64_t l) const { return swa[(size_t) l] ? rope_base_swa : rope_base; }
};

/// The vocabulary's token for a picture's cells, by its prefix (GgufFile::find_string)
inline constexpr char kImagePadToken[] = "<\xEF\xBD\x9Chy_image\xE2\x96\x81pad";
inline constexpr char kVideoPadToken[] = "<\xEF\xBD\x9Chy_video\xE2\x96\x81pad";

/// The Engram table's tensor
inline constexpr char kEngramTensor[] = "per_layer_token_embd.weight";

/// The header's numbers into `g`, and those that only the checks read
struct HeaderNumbers {
    int64_t block_count = 0, gating = 0;   // expert_gating_func
};
inline HeaderNumbers read_numbers(MetaNumbers& M, Geometry& g) {
    HeaderNumbers n;
    M.i64("block_count", n.block_count);
    M.i64("nextn_predict_layers", g.n_mtp, false);
    M.i64("embedding_length", g.n_embd);
    M.real("attention.layer_norm_rms_epsilon", g.eps);
    M.i64("attention.q_lora_rank", g.q_lora);
    M.i64("attention.kv_lora_rank", g.kv_lora);
    M.i64("attention.key_length_mla", g.k_head);
    M.i64("attention.value_length_mla", g.v_head);
    M.i64("rope.dimension_count", g.n_rot);
    M.i64("attention.sliding_window", g.n_swa);
    M.real("rope.freq_base", g.rope_base);
    M.real("rope.freq_base_swa", g.rope_base_swa);
    M.i64("attention.indexer.head_count", g.idx_heads);
    M.i64("attention.indexer.key_length", g.idx_dim);
    M.i64("attention.indexer.top_k", g.idx_top_k);
    M.i64("attention.indexer.kpool", g.idx_pool);
    if (const MetaValue* v = M.num("attention.indexer.kpool_select_tail", false)) g.idx_tail = v->u != 0;
    M.i64("hyper_connection.count", g.hc);
    M.real("hyper_connection.epsilon", g.hc_eps);
    M.real("hyper_connection.magnitude", g.hc_mag);
    M.i64("leading_dense_block_count", g.n_dense);
    M.i64("feed_forward_length", g.n_ff);
    M.i64("expert_count", g.n_expert);
    M.i64("expert_used_count", g.top_k);
    M.i64("expert_feed_forward_length", g.n_ff_exp);
    M.i64("expert_latent_length", g.n_latent);
    M.i64("expert_shared_count", g.n_shared);
    M.real("expert_weights_scale", g.w_scale);
    if (const MetaValue* v = M.num("expert_weights_norm", true)) g.w_norm = v->u != 0;
    M.i64("expert_gating_func", n.gating);
    M.i64("ple.ngram_size", g.ngram);
    M.i64("ple.heads_per_ngram", g.heads_per_ngram);
    M.i64("embedding_length_per_layer_input", g.eng_dim);
    M.i64("engram.pad_token_id", g.eng_pad);
    return n;
}

/// The header's lists as the file has them: a value a layer, Engram's layers and token map
struct HeaderLists {
    std::vector<uint64_t> heads, swa, idx, layers, map;
    std::vector<double> limits;
};
/// ... read, Engram's multipliers, offsets, primes and the M-RoPE sections into `g`; M.err: the first problem
inline HeaderLists read_lists(MetaNumbers& M, Geometry& g) {
    HeaderLists h;
    const auto no = [&](const std::string& what) {
        if (M.err.empty()) M.err = M.prefix + what;
    };
    const std::pair<const char*, std::vector<uint64_t>*> lists[] = {
        {"attention.head_count", &h.heads},     {"attention.sliding_window_pattern", &h.swa},
        {"attention.indexer.types", &h.idx},    {"ple.layers", &h.layers},
        {"ple.layer_multipliers", &g.eng_mult}, {"ple.head_offsets", &g.eng_off},
        {"ple.head_vocab_sizes", &g.eng_prime}, {"engram.token_map", &h.map}};
    for (const auto& [k, out] : lists)
        if (!M.f.numbers(M.prefix + k, out)) no(std::string(k) + ": not an array of numbers");
    if (!M.f.numbers(M.prefix + "swiglu_clamp_exp", nullptr, &h.limits)) no("swiglu_clamp_exp: not an array");
    constexpr const char* kSections = "rope.dimension_sections";
    if (std::vector<uint64_t> sec; M.f.get(M.prefix + kSections) != nullptr) {
        if (!M.f.numbers(M.prefix + kSections, &sec) || sec.size() < 3)
            no(std::string(kSections) + ": not three numbers or more");
        else
            for (int k = 0; k < 3; ++k) g.mrope[k] = (int64_t) sec[(size_t) k];
    }
    return h;
}

/// The layers' heads, windows, indexers and limits from the lists into `g`: "" or what is wrong with them
inline std::string read_layers(const HeaderLists& h, size_t blocks, Geometry& g) {
    if (h.heads.size() != blocks || h.swa.size() != blocks || h.limits.size() != blocks)
        return "attention.head_count, sliding_window_pattern and swiglu_clamp_exp need block_count values";
    if (h.idx.size() != (size_t) g.n_layers) return "attention.indexer.types needs a value per trunk layer";
    for (size_t l = 0; l < blocks; ++l) {
        g.n_head.push_back((int64_t) h.heads[l]);
        g.swa.push_back(h.swa[l] ? 1 : 0);
        g.swiglu_limit.push_back((float) h.limits[l]);
    }
    for (const uint64_t v : h.idx) g.idx.push_back(v ? 1 : 0);
    if (g.n_mtp && g.swa.back()) return "the MTP block is a window layer";
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (g.idx[(size_t) l] && g.swa[(size_t) l])
            return "layer " + std::to_string(l) + ": a window layer with an indexer";
    for (const int64_t n : g.n_head)
        if (n <= 0) return "a layer of no heads";
    return {};
}

/// Whether the attention's, the indexer's and the FFNs' sizes are ones the kernels run
inline bool attention_runs(const Geometry& g) {
    return g.n_embd > 0 && g.q_lora > 0 && g.kv_lora > 0 && g.n_rot > 0 && g.k_head > g.n_rot && g.v_head > 0 &&
           g.n_swa > 0;
}
inline bool indexer_runs(const Geometry& g) {
    return g.idx_heads > 0 && g.idx_dim > g.n_rot && g.idx_pool >= 2 && g.idx_top_k % g.idx_pool == 0 &&
           (!g.idx_tail || g.idx_top_k / g.idx_pool >= 2);
}
inline bool ffn_runs(const Geometry& g) {
    return g.hc > 0 && g.n_dense >= 0 && g.n_ff > 0 && g.n_expert > 0 && g.top_k > 0 && g.top_k <= g.n_expert &&
           g.n_ff_exp > 0 && g.n_latent > 0 && g.n_shared == 1 && g.n_vocab > 0;
}

/// Engram's modules from the lists into `g`, their multipliers [module][ngram], offsets and primes [module][head]
/// checked: "" or what is wrong with them
inline std::string read_engram(const HeaderLists& h, Geometry& g) {
    const size_t n_e = h.layers.size(), n_h = (size_t) g.eng_heads();
    if (n_e == 0 || g.ngram < 2 || g.ngram > Geometry::kMaxNgram || g.heads_per_ngram <= 0 || g.eng_dim <= 0 ||
        g.eng_mult.size() != n_e * (size_t) g.ngram || g.eng_off.size() != n_e * n_h ||
        g.eng_prime.size() != n_e * n_h || h.map.size() != (size_t) g.n_vocab || g.eng_pad < 0 ||
        g.eng_pad >= (int64_t) h.map.size())
        return "the Engram metadata is inconsistent";
    for (size_t e = 0; e < n_e; ++e) {
        if ((int64_t) h.layers[e] >= g.n_layers || (e > 0 && h.layers[e] <= h.layers[e - 1]))
            return "an Engram layer out of range or out of order";
        g.eng_layers.push_back((int64_t) h.layers[e]);
    }
    for (size_t c = 0; c < g.eng_off.size(); ++c) {
        if (g.eng_prime[c] < 2 || g.eng_off[c] + g.eng_prime[c] > (uint64_t) INT32_MAX)
            return "an Engram head's rows out of range";
        g.eng_rows = std::max(g.eng_rows, g.eng_off[c] + g.eng_prime[c]);
    }
    for (const uint64_t v : h.map) g.eng_map.push_back((int32_t) v);
    return {};
}

/// Fills `g` from the metadata shard; "" or the first problem.
inline std::string read_geometry(const GgufFile& f, Geometry& g) {
    if (std::string e = check_architecture_hy4(f); !e.empty()) return e;
    g = Geometry{};
    MetaNumbers M{f, "hy_v4_flash.", {}};
    const HeaderNumbers n = read_numbers(M, g);
    if (!M.err.empty()) return M.err;
    const HeaderLists lists = read_lists(M, g);
    if (!M.err.empty()) return M.err;
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens"); v && v->type == MetaType::ARRAY)
        g.n_vocab = (int64_t) v->count;

    const auto bad = [&](const std::string& what) { return f.path() + ": " + what; };
    g.n_layers = n.block_count - g.n_mtp;
    if (g.n_layers <= 0 || g.n_mtp < 0 || g.n_mtp > 1) return bad("block_count / nextn_predict_layers out of range");
    if (const std::string e = read_layers(lists, (size_t) n.block_count, g); !e.empty()) return bad(e);
    if (f.get(M.prefix + "attention.head_count_kv")->u != 1) return bad("attention.head_count_kv is not 1 (MLA)");
    if (!attention_runs(g) || !indexer_runs(g) || !ffn_runs(g)) return bad("a geometry key is zero or out of range");
    if (n.gating != 2) return bad("expert_gating_func is not 2 (sigmoid)");
    if (const std::string e = read_engram(lists, g); !e.empty()) return bad(e);
    return {};
}

using lamina::TensorWant;

/// Every tensor of block l (a trunk layer, or the MTP block at
/// l >= n_layers): GGUF names (blk.N.<suffix>), GGUF shapes.
inline std::vector<TensorWant> layer_tensors(const Geometry& g, int64_t l) {
    const int64_t N = g.n_embd, H = g.n_head[(size_t) l], hc = g.hc;
    const bool mtp = l >= g.n_layers;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    add("attn_norm.weight", {N});
    add("attn_sinks.weight", {H});
    add("attn_q_a.weight", {N, g.q_lora});
    add("attn_q_a_norm.weight", {g.q_lora});
    add("attn_q_b.weight", {g.q_lora, H * g.k_head});
    add("attn_kv_a_mqa.weight", {N, g.kv_row()});
    add("attn_kv_a_norm.weight", {g.kv_lora});
    add("attn_k_b.weight", {g.nope(), g.kv_lora, H});
    add("attn_v_b.weight", {g.kv_lora, g.v_head, H});
    add("attn_output.weight", {H * g.v_head, N});
    add("attn_gate.weight", {N, H * g.v_head});
    add("post_attention_norm.weight", {N});
    add("ffn_norm.weight", {N});
    add("post_ffw_norm.weight", {N});
    if (!mtp) {
        add("hc_attn_fn.weight", {hc * N, 2 * hc});
        add("hc_attn_base.weight", {2 * hc});
        add("hc_attn_scale.weight", {2});
        add("hc_ffn_fn.weight", {hc * N, 2 * hc});
        add("hc_ffn_base.weight", {2 * hc});
        add("hc_ffn_scale.weight", {2});
    } else {
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.shared_head_norm.weight", {N});
    }
    if (g.has_indexer(l)) {
        add("indexer.attn_k.weight", {N, g.idx_dim});
        add("indexer.k_norm.weight", {g.idx_dim});
        add("indexer_compressor_value.weight", {g.idx_dim, g.idx_dim});
        add("indexer_compressor_gate.weight", {g.idx_dim, g.idx_dim});
        add("indexer_compressor_ape.weight", {g.idx_dim, g.idx_pool});
        add("indexer_compressor_norm.weight", {g.idx_dim});
        add("indexer.attn_q_b.weight", {g.q_lora, g.idx_dim * g.idx_heads});
        add("indexer.proj.weight", {N, g.idx_heads});
    }
    if (!mtp && g.engram_index(l) >= 0) {
        add("engram_kv.weight", {g.eng_heads() * g.eng_dim, N * (hc + 1)});
        add("engram_kv_b.weight", {N, hc + 1});
        add("engram_gate.weight", {N, hc});
        add("engram_lookup_norm.weight", {g.eng_dim, g.eng_heads()});
        add("engram_pre_gamma.weight", {N});
        add("engram_hc_scale.weight", {N, hc});
    }
    if (!mtp && l < g.n_dense) {
        add("ffn_gate.weight", {N, g.n_ff});
        add("ffn_up.weight", {N, g.n_ff});
        add("ffn_down.weight", {g.n_ff, N});
    } else {
        const int64_t L = g.n_latent, F = g.n_ff_exp, E = g.n_expert;
        add("ffn_gate_inp.weight", {N, E});
        add("exp_probs_b.bias", {E});
        add("ffn_routed_down.weight", {N, L});
        add("ffn_routed_up.weight", {L, N});
        add("ffn_gate_exps.weight", {L, F, E});
        add("ffn_up_exps.weight", {L, F, E});
        add("ffn_down_exps.weight", {F, L, E});
        add("ffn_gate_shexp.weight", {N, F * g.n_shared});
        add("ffn_up_shexp.weight", {N, F * g.n_shared});
        add("ffn_down_shexp.weight", {F * g.n_shared, N});
    }
    return t;
}

inline std::vector<TensorWant> global_tensors(const Geometry& g) {
    return {{"token_embd.weight", {g.n_embd, g.n_vocab}},
            {"output_norm.weight", {g.n_embd}},
            {"output.weight", {g.n_embd, g.n_vocab}},
            {"output_hc_fn.weight", {g.hc * g.n_embd, g.hc}},
            {"output_hc_base.weight", {g.hc}},
            {"output_hc_scale.weight", {1}},
            {kEngramTensor, {g.eng_dim, (int64_t) g.eng_rows}}};
}

/// Every table entry present with its shape, inside its file, of a type with a known block size, and no tensor the
/// table does not name; `checked` counts them.  `table_apart`: the Engram table may be another file's (--ple-gguf).
inline std::string check_layout(const GgufModel& m, const Geometry& g, bool table_apart = false,
                                size_t* checked = nullptr) {
    std::vector<TensorWant> want = global_tensors(g);
    for (TensorWant& w : want) w.optional = table_apart && w.name == kEngramTensor;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp; ++l)
        for (TensorWant& w : layer_tensors(g, l)) want.push_back({block_name(l, w.name), w.shape});
    return check_tensor_table(m, want, "Hy4-flash's layout", true, checked);
}

}   // namespace lamina::hy4
