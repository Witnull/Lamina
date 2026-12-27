// tests/core/hy4_dfly_file_test.cpp - DFly's settings from the config.json beside its shard (hy4/hy4_dfly_file.hpp),
// CPU only: Hy4-flash's (DFly2: the block's second row gives the first draft, the state corrected) and Hy4.1-flash's
// (DFly2.1: the first row does, three rows fused, the logits corrected) read as their checkpoints have them, and what
// the path does not run refused, naming it; a tensor of another model's sizes refused too.
#include "hy4/hy4_dfly_file.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using lamina::hy4::DFlyConfig;
using nlohmann::json;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// What both checkpoints say alike
json common() {
    return {{"dfly_target_kv_layers", {25, 29, 33, 37, 41}},
            {"dfly_target_index_layer", {25, 29, 33, 37, 41}},
            {"dfly_num_hidden_layers", 5},
            {"dfly_mask_token_id", 120009},
            {"dfly_target_index_topk", 2048},
            {"dfly_context_local_window", nullptr}};
}
json dfly2() {
    json j = common();
    j["dfly_mtp_fusion"] = "slot0";
    j["dfly_enable_hidden_correction"] = true;
    j["speculative_config"] = {{"num_speculative_tokens", 5}};
    return j;
}
json dfly21() {
    json j = common();
    j["dfly_mtp_fusion"] = "fuse012";
    j["dfly_block_size"] = 8;
    j["dfly_sample_from_anchor"] = true;
    j["dfly_enable_hidden_correction"] = false;
    j["dfly_enable_logit_correction"] = true;
    j["dfly_attn_causal"] = true;
    j["dfly_mlp_type"] = "dense";
    j["dfly_has_own_lm_head"] = false;
    return j;
}

/// read_dfly_config of `j` in `dir`: the settings into `c`, the refusal ("" where it reads them)
std::string read(const fs::path& dir, const json& j, DFlyConfig& c) {
    std::ofstream(dir / "config.json") << j;
    c = {};
    std::string err;
    const bool ok = lamina::hy4::read_dfly_config(dir.string(), c, err);
    check(ok == err.empty(), "a refusal has its reason");
    return err;
}
}   // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() /
        ("lamina-hy4-dfly-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    DFlyConfig c;
    std::string err;
    check(!lamina::hy4::read_dfly_config(dir.string(), c, err) && err.find("is missing") != std::string::npos,
          "no config.json: refused");

    check(read(dir, dfly2(), c).empty() && c.max_drafts == 5 && c.width() == 6 && c.first_row == 1 &&
              c.fused_rows == 1 && !c.logit_correction && c.mask == 120009 && c.top_k == 2048 &&
              c.kv_layers.size() == 5,
          "DFly2's settings");
    json sized = dfly2();
    sized.erase("speculative_config");
    sized["dfly_block_size"] = 6;
    check(read(dir, sized, c).empty() && c.max_drafts == 5 && c.width() == 6, "DFly2's drafts by its block's size");
    check(read(dir, dfly21(), c).empty() && c.max_drafts == 7 && c.width() == 7 && c.first_row == 0 &&
              c.fused_rows == 3 && c.logit_correction,
          "DFly2.1's settings");

    const struct {
        const char* key;
        json value;
        const char* names;   // in the refusal
    } cases[] = {{"dfly_mtp_fusion", "fuse01", "fuse01"},
                 {"dfly_target_index_layer", 41, "index layers"},
                 {"dfly_context_local_window", 128, "local window"},
                 {"dfly_mlp_type", "moe", "dfly_mlp_type"},
                 {"dfly_attn_causal", false, "dfly_attn_causal"},
                 {"dfly_enable_ihc", true, "dfly_enable_ihc"},
                 {"dfly_has_own_lm_head", true, "dfly_has_own_lm_head"},
                 {"dfly_enable_hidden_correction", true, "one correction"},
                 {"dfly_enable_logit_correction", false, "one correction"},
                 {"dfly_num_hidden_layers", 4, "dfly_num_hidden_layers"},
                 {"dfly_mask_token_id", "x", "config.json"}};
    for (const auto& k : cases) {
        json j = dfly21();
        j[k.key] = k.value;
        const std::string e = read(dir, j, c);
        check(e.find(k.names) != std::string::npos,
              std::string(k.key) + " " + k.value.dump() + ": refused (" + e + ")");
    }
    const auto problem = [](const std::vector<int64_t>& shape, const std::vector<int64_t>& wanted) {
        return lamina::hy4::dfly_shape_problem("t", shape, wanted, 9216);
    };
    using lamina::hy4::kFileWidth;
    check(problem({3072}, {3072}).empty() && problem({8192, 3072}, {8192, 3072}).empty(), "the trunk's sizes: taken");
    check(problem({3072, 8192}, {8192, 3072}).find("[3072, 8192]") != std::string::npos,
          "another shape: refused, named");
    check(!problem({3072}, {3072, 1}).empty() && !problem({}, {3072}).empty(), "other dimensions: refused");
    check(problem({9216, 3072}, {kFileWidth, 3072}).empty() && problem({128, 3072}, {kFileWidth, 3072}).empty(),
          "an FFN's width is the file's");
    check(!problem({9248, 3072}, {kFileWidth, 3072}).empty() && !problem({100, 3072}, {kFileWidth, 3072}).empty() &&
              !problem({0, 3072}, {kFileWidth, 3072}).empty(),
          "a width the buffers do not hold, or not in whole blocks: refused");
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
