// include/lamina/hy4/kernel_limits.hpp - what Hy4-flash's kernels take of a model's geometry (the sizes they are
// built for: kernel_sizes.hpp): the engine's load and lamina check refuse a model past them alike.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/hy4/kernel_sizes.hpp"

#include <algorithm>
#include <string>

namespace lamina::hy4 {

/// "" or the first limit of the kernels that `g` passes
inline std::string kernel_limits(const Geometry& g) {
    namespace k = sizes;
    using std::to_string;
    auto no = [](const std::string& what, const std::string& takes) {
        return "Hy4-flash's path does not run " + what + " (its kernels take " + takes + ")";
    };
    if (g.kv_lora != k::kLatent) return no("a latent of " + to_string(g.kv_lora) + " values", to_string(k::kLatent));
    if (g.n_rot != k::kRot) return no(to_string(g.n_rot) + " rotated values a head", to_string(k::kRot));
    if (g.k_head != k::kHead) return no("query heads of " + to_string(g.k_head) + " values", to_string(k::kHead));
    if (g.idx_heads != k::kIdxHeads || g.idx_dim != k::kIdxDim)
        return no("an indexer of " + to_string(g.idx_heads) + " heads of " + to_string(g.idx_dim) + " values",
                  to_string(k::kIdxHeads) + " of " + to_string(k::kIdxDim));
    if (g.idx_pool != k::kIdxPool || !g.idx_tail)
        return no("an indexer over " + to_string(g.idx_pool) + " cells a key" +
                      (g.idx_tail ? "" : " without the query's own"),
                  to_string(k::kIdxPool) + ", the query's own always attended");
    for (int64_t h : g.n_head)
        if (h % k::kHeadGroup != 0)
            return no("a layer of " + to_string(h) + " heads", "whole groups of " + to_string(k::kHeadGroup));
    if (std::max(g.n_embd, g.q_lora) > k::kEmbdMax || g.n_embd % kQ8Values != 0 || g.q_lora % kQ8Values != 0)
        return no("a hidden width of " + to_string(g.n_embd) + " with a query latent of " + to_string(g.q_lora),
                  "whole " + to_string(kQ8Values) + "s of values, at most " + to_string(k::kEmbdMax));
    if (g.hc > k::kHcMax) return no(to_string(g.hc) + " hyper-connection streams", "at most " + to_string(k::kHcMax));
    if (g.n_expert > k::kExpertMax || g.top_k > k::kPicksMax)
        return no(to_string(g.n_expert) + " experts a layer, " + to_string(g.top_k) + " a token",
                  "at most " + to_string(k::kExpertMax) + ", " + to_string(k::kPicksMax));
    if (g.eng_dim > k::kEngramDimMax)
        return no("Engram rows of " + to_string(g.eng_dim) + " values", "at most " + to_string(k::kEngramDimMax));
    return {};
}

/// The routed experts' formats as the path holds them: the file's, but Q8_0 for BF16 matrices and for a gate and an up
/// of two types (the kernels read both in one), which are converted as they are read.
struct ExpertTypes {
    int gate_up, down;
};
inline ExpertTypes expert_types(uint32_t gate, uint32_t up, uint32_t down) {
    const auto held = [](uint32_t t) { return t == GgmlType::BF16 ? (int) GgmlType::Q8_0 : (int) t; };
    return {gate == up ? held(gate) : (int) GgmlType::Q8_0, held(down)};
}
/// A layer's routed experts' bytes in RAM, in those formats
inline uint64_t held_expert_bytes(const TensorInfo& gate, const TensorInfo& up, const TensorInfo& down) {
    const ExpertTypes et = expert_types(gate.type, up.type, down.type);
    const auto bytes = [](const TensorInfo& t, int held) {
        int elems = 0, block = 0;
        if (!block_geometry((uint32_t) held, elems, block)) return tensor_payload_bytes(t);
        return (uint64_t) t.elements() / (uint64_t) elems * (uint64_t) block;
    };
    return bytes(gate, et.gate_up) + bytes(up, et.gate_up) + bytes(down, et.down);
}

}   // namespace lamina::hy4
