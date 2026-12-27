// src/hy4/hy4_dfly_file.cpp - DFly's settings: the config.json beside its safetensors shard
#include "hy4_dfly_file.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <exception>
#include <filesystem>

namespace lamina::hy4 {

namespace {
using nlohmann::json;

/// The first of `j`'s settings this path does not run, "" where it runs them all
std::string unsupported(const json& j, const DFlyConfig& c) {
    const json index = j.value("dfly_target_index_layer", json());
    if ((index.is_number() && c.kv_layers != std::vector<int>(c.kv_layers.size(), index.get<int>())) ||
        (index.is_array() && c.kv_layers != index.get<std::vector<int>>()))
        return "DFly's index layers differ from its K/V layers";
    if (const json window = j.value("dfly_context_local_window", json()); !window.is_null() && window.get<int>() != 0)
        return "DFly's local window (dfly_context_local_window)";
    if (j.value("dfly_mlp_type", "dense") != std::string("dense")) return "DFly layers with experts (dfly_mlp_type)";
    if (!j.value("dfly_attn_causal", true)) return "a DFly block that attends its later rows (dfly_attn_causal)";
    if (j.value("dfly_enable_ihc", false)) return "DFly layers with hyper-connections (dfly_enable_ihc)";
    if (j.value("dfly_has_own_lm_head", false)) return "a head of DFly's (dfly_has_own_lm_head)";
    if (c.logit_correction == j.value("dfly_enable_hidden_correction", !c.logit_correction))
        return "DFly without one correction, of the logits or of the state";
    return {};
}
}   // namespace

bool read_dfly_config(const std::string& dir, DFlyConfig& c, std::string& err) {
    const std::filesystem::path p = std::filesystem::path(dir) / "config.json";
    std::ifstream in(p);
    if (!in) {
        err = p.string() + " is missing: the checkpoint's config.json goes beside its DFly shard";
        return false;
    }
    const json j = json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object() || !j.contains("dfly_target_kv_layers")) {
        err = p.string() + ": no dfly_target_kv_layers (not Hy4-flash's config with DFly)";
        return false;
    }
    try {
        c.kv_layers = j.at("dfly_target_kv_layers").get<std::vector<int>>();
        c.mask = j.at("dfly_mask_token_id").get<int32_t>();
        c.max_drafts = j.contains("dfly_block_size")
                           ? j.at("dfly_block_size").get<int>() - 1
                           : j.at("speculative_config").at("num_speculative_tokens").get<int>();
        c.first_row = j.value("dfly_sample_from_anchor", false) ? 0 : 1;
        c.top_k = j.at("dfly_target_index_topk").get<int>();
        c.logit_correction = j.value("dfly_enable_logit_correction", false);
        const std::string fusion = j.value("dfly_mtp_fusion", "slot0");
        c.fused_rows = fusion == "fuse012" ? 3 : 1;
        std::string no = fusion != "slot0" && fusion != "fuse012" ? "DFly's fusion " + fusion : unsupported(j, c);
        if (!no.empty()) {
            err = p.string() + ": this path does not run " + no;
            return false;
        }
        if (j.value("dfly_num_hidden_layers", 0) != (int) c.kv_layers.size()) {
            err = p.string() + ": dfly_num_hidden_layers is not one a K/V layer";
            return false;
        }
    } catch (const std::exception& e) {
        err = p.string() + ": " + e.what();
        return false;
    }
    return true;
}

std::string dfly_shape_problem(const std::string& name, const std::vector<int64_t>& shape,
                               const std::vector<int64_t>& wanted, int64_t most) {
    constexpr int64_t kBlock = 32;   // (a hidden row is quantized in blocks)
    bool fits = shape.size() == wanted.size();
    std::string is, needs;
    for (const int64_t d : shape) is += (is.empty() ? "" : ", ") + std::to_string(d);
    for (size_t i = 0; i < wanted.size(); ++i) {
        const bool chosen = wanted[i] == kFileWidth;
        needs +=
            (i ? ", " : "") + (chosen ? "a multiple of " + std::to_string(kBlock) + " up to " + std::to_string(most)
                                      : std::to_string(wanted[i]));
        if (!fits) continue;
        fits = chosen ? shape[i] > 0 && shape[i] <= most && shape[i] % kBlock == 0 : shape[i] == wanted[i];
    }
    return fits ? "" : "DFly: " + name + " is [" + is + "], and this model takes [" + needs + "]";
}

}   // namespace lamina::hy4
