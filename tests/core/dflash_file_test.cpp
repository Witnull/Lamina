// The trunk's rows a DFlash2 drafter's file names (core/dflash.hpp), CPU only: the attention's input, by either
// converter's key or by none, is taken, and any other refused by name.  The files hold metadata alone, so a file whose
// rows are taken is refused later, for a tensor it lacks.
#include "../check.hpp"
#include "gguf_fixture.hpp"
#include "lamina/core/dflash.hpp"
#include "lamina/core/geometry.hpp"

#include <chrono>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using lamina::core::ModelGeometry;

namespace {
/// A drafter's metadata for a trunk of geometry `g`, and `more`
std::vector<fixture::Kv> drafter(const ModelGeometry& g, const std::vector<fixture::Kv>& more) {
    using namespace fixture;
    std::vector<Kv> kv = {str("general.architecture", "dflash"),
                          u32("dflash.block_count", 5),
                          u32("dflash.embedding_length", (uint64_t) g.n_embd),
                          u32("dflash.feed_forward_length", 4096),
                          u32("dflash.attention.head_count", 16),
                          u32("dflash.attention.head_count_kv", 8),
                          u32("dflash.attention.key_length", 128),
                          u32("dflash.attention.value_length", 128),
                          u32("dflash.rope.dimension_count", 128),
                          f32("dflash.rope.freq_base", 1e6f),
                          f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f),
                          u32("dflash.block_size", 8),
                          u32("dflash.conv_kernel_size", 4),
                          u32("dflash.conv_group_size", 8),
                          u32("dflash.selector_rank", 256),
                          u32("dflash.selector_top_k", 16),
                          u32("dflash.attention.sliding_window", 2048),
                          u32("dflash.attention.causal", 1),
                          u32s("dflash.target_layers", {20, 24, 28}),
                          u32("tokenizer.ggml.mask_token_id", 7)};
    kv.insert(kv.end(), more.begin(), more.end());
    return kv;
}

/// Why a drafter with the metadata `more` is refused
std::string refusal(const fs::path& dir, const std::vector<fixture::Kv>& more) {
    const ModelGeometry g;
    const fs::path file = dir / "drafter.gguf";
    fixture::write(file, drafter(g, more), {{"selector_hidden.weight", {8}}});
    lamina::core::DFlashDrafter d;
    std::string err;
    check(!d.load(file.string(), g, 6, 8, err), "a file without its tensors is refused");
    return err;
}
}   // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() /
        ("lamina-dflash-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const struct {
        const char *key, *rows;
        bool taken;
    } cases[] = {{"dflash.target_feature_tap", "attn_input", true},
                 {"dflash.target_feature_tap", "layer_input", false},
                 {"dflash.target.feature_source", "attn_mix", true},
                 {"dflash.target.feature_source", "hc_mean", false}};
    const std::string later = "has no fc.weight";
    check(refusal(dir, {}).find(later) != std::string::npos, "a file that names no rows is taken");
    for (const auto& c : cases) {
        const std::string why = refusal(dir, {fixture::str(c.key, c.rows)});
        const bool named = why.find(c.key) != std::string::npos && why.find(c.rows) != std::string::npos;
        check(c.taken ? why.find(later) != std::string::npos : named, std::string(c.key) + " " + c.rows + ": " + why);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    return finish();
}
