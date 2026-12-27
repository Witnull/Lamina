// src/hy4/hy4_model.hpp - Hy4-flash's model as the engine path holds it (Model): each layer's weights on the main
// GPU (Q8_0 matrices, F32 vectors), its routed experts' blobs in host memory and the GPUs' slots of them, its
// caches; the MTP block and DFly's layers.  hy4_load.cpp reads it from the files.
#pragma once

#include "hy4_types.hpp"

#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/hy4/engram_table.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::hy4 {

namespace K = lamina::kernels;
namespace C = lamina::kernels::cpu;

constexpr int kMaxT = K::kMmvqMaxCols;   // rows a forward takes at most

// ------------------------------------------------------------------------------------------------ the model
using lamina::core::Mat;

/// A GPU's slots of one MoE layer
struct SlotSet {
    uint8_t* slots = nullptr;   // n blobs, the layer's stride apart (device)
    int n = 0;
    std::vector<int32_t> slot_of;                 // [n_expert]: its slot or -1 (host)
    std::vector<int32_t> slot_expert;             // [n]: its expert, kEmptySlot or kPendingSlot (slot_moves.hpp)
    int32_t* slot_of_d = nullptr;                 // slot_of on that GPU
    std::shared_ptr<lamina::core::VmmRange> vm;   // the slots' range where their chunks can be lent
                                                  // (Engine::lend_chunks)
};

/// What a conversation keeps of a layer (Engine::Session)
struct LayerCells {
    uint8_t* kv = nullptr;   // latent rows: the context's cells (sparse) or the window's ring
    // the K/V grown with the context (Engine::ensure): the sparse layer's cells and pooled keys
    std::shared_ptr<lamina::core::VmmRange> kv_vm, pooled_vm;
    float* pooled = nullptr;   // the indexer's pooled keys [ctx / pool][idx_dim]
    float* tail = nullptr;     // the indexer's last kTail cells' value and gate rows [kTail][2][idx_dim]
};

struct Layer : LayerCells {   // (the selected session's cells)
    int il = 0;               // its layer (a DFly layer: the trunk layer it reads)
    bool mtp = false, swa = false, has_idx = false, dense = false;
    int eng = -1;   // its Engram module, or -1
    int H = 0;
    float theta = 0;   // rope theta_scale = base^(-2 / n_rot)
    // its weights on the GPU, one span of Model::weights (null: apart), so a copy of the span is the layer on another
    // GPU
    const uint8_t *weights0 = nullptr, *weights1 = nullptr;
    const float *attn_norm = nullptr, *sinks = nullptr, *q_a_norm = nullptr, *kv_a_norm = nullptr, *post_attn = nullptr,
                *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat q_a, q_b, kv_a, k_b, v_b, wo, gate;
    const float *hca_fn = nullptr, *hca_base = nullptr, *hca_scale = nullptr;
    const float *hcf_fn = nullptr, *hcf_base = nullptr, *hcf_scale = nullptr;
    // a DFly layer's cells (Engine::dfly_draft's: the trunk layer's picks and the block), ld apart
    const int32_t *ext_cells = nullptr, *ext_n = nullptr;
    int ext_ld = 0;
    // the indexer
    Mat iq_b, ik, icv, icg;
    const float *ik_norm = nullptr, *ape = nullptr, *ipool_norm = nullptr, *iproj = nullptr;
    // Engram
    Mat e_kv;
    const float *e_kv_b = nullptr, *e_gate = nullptr, *e_lnorm = nullptr, *e_gamma = nullptr, *e_hcs = nullptr;
    // the dense FFN (layer 0)
    Mat f_gate, f_up, f_down;
    // the latent MoE
    const float *router = nullptr, *bias = nullptr;
    Mat r_down, r_up, s_gate, s_up, s_down;
    C::NativeFmt fmt;
    // the routed experts' blobs in host memory, `stride` bytes each: expert e's at blob[e], in pinned memory or not; a
    // layer's blobs in two blocks (its hottest experts by the start profile pageable, the rest pinned, as the pin
    // budget allows)
    std::vector<uint8_t*> blob;
    std::vector<char> blob_pinned;
    size_t stride = 0;
    // the experts in VRAM: each GPU's slots (Engine::gpus: [0] the main GPU, then the expert tiers)
    K::NativeExpertLayout gl;   // the GPUs' view of a blob
    std::vector<SlotSet> held;
    std::vector<float> use;     // routing counts, halved at each rebalance
    std::vector<char> moving;   // [n_expert]: a copy into some GPU's slot in flight (Engine::issue)
    std::vector<float> total;   // the run's routing counts (the learned profile's)
    std::vector<float> start;   // the start profile's shares (empty: none)
    int64_t kv_cells = 0;       // LayerCells::kv's
    bool kv_q8 = false;         // its rows in q8_0 (--kv q8_0: the sparse layers'), else halves
    /// The GPU whose slots hold expert e (one at most does), -1: none
    int holder(int32_t e) const {
        for (size_t gi = 0; gi < held.size(); ++gi)
            if (held[gi].n > 0 && held[gi].slot_of[(size_t) e] >= 0) return (int) gi;
        return -1;
    }
    size_t kv_row() const { return kv_q8 ? (size_t) hy4k::kKvQ8Row : (size_t) hy4k::kKvRow * sizeof(__half); }
};

struct Model {
    /// its weights on each GPU (the dense ones, the drafter's) in one range: the first member, the last to go
    lamina::core::WeightArena weights;
    lamina::hy4::Geometry g;
    std::vector<Layer> layers;   // the trunk
    // the MTP block (blk.<n_layers>, --no-mtp: not loaded): a sparse layer on one stream after eh_proj
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    // DFly2 or DFly2.1 (--drafter FILE; the MTP block is then not loaded): layers as the trunk's sparse ones with dense
    // FFNs, each on the K/V and the index picks of its trunk layer (target); the block's first rows fused with the
    // trunk's state, each draft corrected by the token before it
    struct DFly {
        bool on = false;
        std::vector<Layer> layers;
        std::vector<int> target;
        Mat eh_proj;
        const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr;
        std::vector<const float*> fgates;   // the fused rows' gates
        // the correction down(silu(gate) * up([norm(state) | norm(embedding)])): added to a draft's state, or (c_out,
        // DFly2.1's) its values times the slot's scale through c_out [n_vocab][c_down's rows] added to its logits
        Mat c_gate, c_up, c_down;
        const float *c_hnorm = nullptr, *c_enorm = nullptr;
        const uint16_t* c_out = nullptr;   // BF16
        std::vector<float> c_scale;        // [max_drafts]
        int32_t mask = -1;
        int width = 0;       // the block's rows: the bonus token and width - 1 masks
        int first_row = 1;   // the row that gives the first draft
        int max_drafts() const { return width - first_row; }
    } dfly;
    /// The most heads a layer has, the MTP block's among them (DFly's have their trunk layers')
    size_t max_heads() const {
        int most = has_mtp ? mtp.H : 0;
        for (const Layer& l : layers) most = std::max(most, l.H);
        return (size_t) most;
    }
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
    const float *out_norm = nullptr, *ohc_fn = nullptr, *ohc_base = nullptr, *ohc_scale = nullptr;
    const uint16_t* head = nullptr;   // BF16 [n_vocab][n_embd]
    EngramTable table;
    double arena_gib = 0;
    size_t pinned = 0;        // the arena's bytes in pinned memory
    int32_t eos = -1;         // tokenizer.ggml.eos_token_id: the end of an answer
    int32_t video_pad = -1;   // <｜hy_video▁pad｜>: a video frame's cells, as a picture's
    int32_t image_pad = -1;   // <｜hy_image▁pad｜>: a picture's cells in a
                              // prompt (the template writes one, the server n)
    // a message: <｜hy_start｜>, its role, <｜hy_middle｜>, its text, <｜hy_end｜> (-1: not in the vocabulary)
    int32_t turn_start = -1, turn_middle = -1, turn_end = -1;
};

/// The model's file at `path` (its Engram table in `table_file` where one is named) into `m`, the dense tensors on the
/// current GPU and the routed experts in host memory (read on `threads` threads, through the file cache or past it;
/// pinned up to `pin_gib`, the start profile's hottest experts pageable where the budget leaves some out: the first of
/// `profiles` that is this model's); `want_mtp`: the MTP block too.  False, with the reason in `err`.
bool load(const std::string& path, const std::string& table_file, Model& m, int threads, double pin_gib, bool want_mtp,
          bool file_cache, const std::vector<std::string>& profiles, bool serving, std::string& err);

/// DFly from the checkpoint's model.dfly_layers (the safetensors file at `path`, its config.json beside it): its
/// layers as the trunk's sparse layers (MLA with the gate, the sinks and the post-projection norm; kv_b split per
/// head into k_b, each head's transposed, and v_b, as llama.cpp's converter splits the trunk's) with dense FFNs, each
/// reading the K/V and the index picks of its trunk layer; the fusion of the block's first rows, the correction by the
/// token before a draft, the final norm.  Matrices made Q8_0 as the MTP block's.
bool load_dfly(const std::string& path, Model& m, std::string& err);

/// An HY4P profile: the magic, the layers, the experts a layer (int32 each), then each MoE layer's experts' shares
inline constexpr int32_t kHy4pMagic = 0x50345948;
/// An HY4P profile's shares: each MoE layer's (n_dense .. n_layers - 1) for its experts, as the file has them (`path`
/// kBuiltinExpertProfile: the one of this shape built into the programs, data/expert-profiles); false where the file
/// is missing, is of another model's shape or ends short
bool read_hy4p(const std::string& path, int64_t n_layers, int64_t n_dense, int64_t n_expert,
               std::vector<std::vector<float>>& shares);

}   // namespace lamina::hy4
