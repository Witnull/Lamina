// tests/core/qwen35_file_check_test.cpp - the qwen35 path's file check (qwen35_file_problem: the engine's load and
// lamina check) on small dense and MoE models with their MTP block, no model file and no GPU: the types of matrices and
// of routed experts the path's products take (a quant's blocks, BF16, F16 and F32, mixed as unsloth's UD-Q8_K_XL mixes
// them) and those they refuse.
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/model_check.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace core = lamina::core;
using lamina::GgmlType;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path =
        fs::temp_directory_path() / ("lamina-qwen35-file-check-test-" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempDir() { fs::create_directories(path); }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// Four layers (three recurrent, one of attention) and the MTP block, at the kernels' head and state widths
std::vector<fixture::Kv> metadata(uint64_t ff, bool moe) {
    using namespace fixture;
    const std::string arch = moe ? "qwen35moe" : "qwen35", p = arch + ".";
    std::vector<Kv> kv = {str("general.architecture", arch),      u32(p + "block_count", 5),
                          u32(p + "nextn_predict_layers", 1),     u32(p + "embedding_length", 256),
                          u32(p + "feed_forward_length", ff),     u32(p + "attention.head_count", 2),
                          u32(p + "attention.head_count_kv", 1),  u32(p + "attention.key_length", 256),
                          u32(p + "attention.value_length", 256), u32(p + "ssm.conv_kernel", 4),
                          u32(p + "ssm.state_size", 128),         u32(p + "ssm.group_count", 2),
                          u32(p + "ssm.time_step_rank", 2),       u32(p + "ssm.inner_size", 256),
                          u32(p + "full_attention_interval", 4)};
    if (moe)
        for (const auto& [key, value] : {std::pair<const char*, uint64_t>{"expert_count", 256},
                                         {"expert_used_count", 8},
                                         {"expert_feed_forward_length", ff},
                                         {"expert_shared_feed_forward_length", ff}})
            kv.push_back(u32(p + key, value));
    kv.push_back(str_array("tokenizer.ggml.tokens", {"a", "b", "c", "d"}));
    return kv;
}

/// The check's answer on a file whose matrix `name` is of the type `type_of` gives it (the norms and the recurrence's
/// small tensors F32)
std::string problem(const fs::path& dir, const std::function<uint32_t(const std::string&)>& type_of, uint64_t ff = 64,
                    bool moe = false) {
    const fs::path file = dir / "model.gguf";
    fixture::write(file, metadata(ff, moe), {});
    core::ModelGeometry g;
    std::string err;
    if (!core::geometry_from_gguf(lamina::GgufFile(file.string()), g, err)) return err;
    std::vector<lamina::TensorWant> want = core::global_tensors(g);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (lamina::TensorWant& w : core::layer_tensors(g, l)) {
            w.name = "blk." + std::to_string(l) + "." + w.name;
            want.push_back(std::move(w));
        }
    std::vector<fixture::Tensor> ts;
    for (const lamina::TensorWant& w : want) {
        const bool matrix = w.shape.size() >= 2 && w.name.find(".ssm_alpha") == std::string::npos &&
                            w.name.find(".ssm_beta") == std::string::npos &&
                            w.name.find(".ssm_conv1d") == std::string::npos;
        ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()),
                      matrix ? type_of(w.name) : (uint32_t) GgmlType::F32, 1});
    }
    fixture::write(file, metadata(ff, moe), ts);
    try {
        return core::qwen35_file_problem(lamina::GgufModel::open(file.string()));
    } catch (const std::exception& e) {   // (as the engine's load says it)
        return e.what();
    }
}

}   // namespace

int main() {
    const TempDir dir;
    const auto all = [](uint32_t type) { return [type](const std::string&) { return type; }; };
    const auto one = [](const char* part, uint32_t type) {
        return [part, type](const std::string& name) {
            return name.find(part) != std::string::npos ? type : (uint32_t) GgmlType::Q8_0;
        };
    };
    const auto passes = [&](const std::string& what, const std::string& why) {
        check(why.empty(), what + (why.empty() ? " passes" : ": " + why));
    };
    passes("every matrix in Q8_0", problem(dir.path, all(GgmlType::Q8_0)));
    passes("every matrix in BF16", problem(dir.path, all(GgmlType::BF16)));
    passes("the attention's inputs, eh_proj and the head in BF16", problem(dir.path, [](const std::string& name) {
               for (const char* part : {".attn_q.", ".attn_k.", ".attn_v.", ".nextn.eh_proj", "output.weight"})
                   if (name.find(part) != std::string::npos && name.find("attn_output") == std::string::npos)
                       return (uint32_t) GgmlType::BF16;
               return (uint32_t) GgmlType::Q8_0;
           }));
    passes("a matrix in F16", problem(dir.path, one("blk.1.ffn_up.", GgmlType::F16)));
    passes("a matrix in F32", problem(dir.path, one("blk.1.ffn_up.", GgmlType::F32)));

    const auto refused = [&](const std::string& why, const std::string& name, const std::string& reason) {
        check(why.find(name) != std::string::npos && why.find(reason) != std::string::npos, "refused: " + why);
    };
    refused(problem(dir.path, one("blk.2.ssm_out.", GgmlType::F8_E4M3)), "blk.2.ssm_out.weight", "do not take");
    refused(problem(dir.path, one(".ffn_down.", GgmlType::BF16), 65), "ffn_down.weight", "an odd number");

    // the routed experts' gate and up rows, and their down rows (the other matrices in Q8_0)
    const auto experts = [&](uint32_t gate_up, uint32_t down) {
        const auto type_of = [=](const std::string& name) {
            if (name.find("_exps.") == std::string::npos) return (uint32_t) GgmlType::Q8_0;
            return name.find("ffn_down") != std::string::npos ? down : gate_up;
        };
        return problem(dir.path, type_of, 32, true);
    };
    passes("experts in Q8_0", experts(GgmlType::Q8_0, GgmlType::Q8_0));
    passes("experts in MXFP4, their down rows in Q8_0", experts(GgmlType::MXFP4, GgmlType::Q8_0));
    passes("experts in BF16", experts(GgmlType::BF16, GgmlType::BF16));
    passes("experts in Q8_0, their down rows in BF16", experts(GgmlType::Q8_0, GgmlType::BF16));
    refused(experts(GgmlType::BF16, GgmlType::Q8_0), "blk.0.experts are BF16/Q8_0", "do not take");
    refused(experts(GgmlType::NVFP4, GgmlType::Q8_0), "blk.0.experts are NVFP4/Q8_0", "do not take");
    refused(experts(GgmlType::MXFP4, GgmlType::BF16), "blk.0.experts are MXFP4/BF16", "do not take");
    refused(experts(GgmlType::NVFP4, GgmlType::BF16), "blk.0.experts are NVFP4/BF16", "do not take");
    std::printf(g_fail == 0 ? "ALL PASSED\n" : "%d FAILED\n", g_fail);
    return g_fail != 0;
}
