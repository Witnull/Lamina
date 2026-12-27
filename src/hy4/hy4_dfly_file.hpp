// src/hy4/hy4_dfly_file.hpp - DFly's file: the last safetensors shard of a Hy4-flash (DFly2) or Hy4.1-flash (DFly2.1)
// checkpoint, model.dfly_layers.*, and the config.json beside it.  Host code apart from the engine's CUDA file (the
// JSON library stays out of nvcc).
#pragma once

#include "lamina/core/safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::hy4 {

/// DFly's settings from the checkpoint's config.json.  Its query block is the bonus token and masks after it.
struct DFlyConfig {
    std::vector<int> kv_layers;   ///< dfly_target_kv_layers: the trunk layer whose K/V and index picks each layer reads
    int32_t mask = -1;            ///< dfly_mask_token_id
    int max_drafts = 0;           ///< dfly_block_size - 1, or speculative_config.num_speculative_tokens
    int first_row = 1;            ///< the block's row that gives the first draft: 0 with dfly_sample_from_anchor
    int fused_rows = 1;           ///< the rows the trunk's state is fused into: dfly_mtp_fusion slot0, fuse012
    bool logit_correction = false;   ///< a draft's logits corrected by the token before it (DFly2.1), else its state
    int top_k = 0;                   ///< dfly_target_index_topk

    int width() const { return max_drafts + first_row; }   ///< the block's rows
};
/// The config.json in `dir`; false (and `err`) without its DFly keys or with settings this path does not run
bool read_dfly_config(const std::string& dir, DFlyConfig& c, std::string& err);

/// A wanted dimension the file chooses: an FFN's or a correction's width, whole blocks of 32 values up to `most`
inline constexpr int64_t kFileWidth = -1;
/// What is wrong with tensor `name`'s shape beside the one this model's sizes make it, "" when nothing is
std::string dfly_shape_problem(const std::string& name, const std::vector<int64_t>& shape,
                               const std::vector<int64_t>& wanted, int64_t most);

}   // namespace lamina::hy4
