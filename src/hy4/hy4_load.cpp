// src/hy4/hy4_load.cpp - Hy4-flash's model read from its files (hy4_model.hpp): the dense matrices on the GPU as Q8_0
// (made so from other types here), the routed experts as native blobs in host memory read in large pieces on several
// threads and pinned within a budget, the start profile's order; DFly's layers from the checkpoint's safetensors
// file.
#include "hy4_dfly_file.hpp"
#include "hy4_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/safetensors.hpp"
#include "lamina/embedded.hpp"
#include "lamina/hy4/engram_table.hpp"
#include "lamina/hy4/kernel_limits.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/whole_file.hpp"
#include "lamina/platform/workers.hpp"
#include "lamina/program/serve_io.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lamina::hy4 {

using lamina::GgmlType;
using lamina::kGiB;
using lamina::kQ8_0Bytes;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;

#define CK(x) LAMINA_CK(x)
using lamina::kWeightPad;   // zero bytes after each dense weight
using lamina::core::Fatal;
using lamina::core::heap_new;
using lamina::core::hmalloc;
using lamina::core::soft;

namespace {

constexpr size_t kHy4pHeader = 3 * sizeof(int32_t);   // the magic, the layers, the experts a layer

/// The header's shape is this model's
bool hy4p_shape(std::string_view b, int64_t n_layers, int64_t n_expert) {
    int32_t hdr[3] = {};
    if (b.size() < kHy4pHeader) return false;
    std::memcpy(hdr, b.data(), kHy4pHeader);
    return hdr[0] == kHy4pMagic && hdr[1] == (int32_t) n_layers && hdr[2] == (int32_t) n_expert;
}

}   // namespace

bool read_hy4p(const std::string& path, int64_t n_layers, int64_t n_dense, int64_t n_expert,
               std::vector<std::vector<float>>& shares) {
    shares.clear();
    if (path.empty()) return false;
    std::string file;
    std::string_view b;
    if (path == lamina::core::kBuiltinExpertProfile) {
        for (const lamina::EmbeddedFile& f : lamina::profile_file_all())
            if (hy4p_shape(f.data, n_layers, n_expert)) b = f.data;
    } else if (lamina::platform::read_whole_file(path, file)) {
        b = file;
    }
    const size_t row = (size_t) n_expert * sizeof(float);
    if (!hy4p_shape(b, n_layers, n_expert) || b.size() < kHy4pHeader + (size_t) (n_layers - n_dense) * row)
        return false;
    for (int64_t l = n_dense; l < n_layers; ++l) {
        std::vector<float> sh((size_t) n_expert);
        std::memcpy(sh.data(), b.data() + kHy4pHeader + (size_t) (l - n_dense) * row, row);
        shares.push_back(std::move(sh));
    }
    return true;
}

namespace {

using lamina::core::q8_0_mat;

/// `f` on the device in BF16
const uint16_t* bf16_copy(lamina::core::WeightArena& arena, const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    std::transform(f.begin(), f.end(), h.begin(), lamina::kernels::bf16_from_f32);
    return reinterpret_cast<const uint16_t*>(arena.copy(h.data(), h.size() * sizeof(uint16_t), kWeightPad));
}

struct Loader : lamina::core::GgufLoader {   // (the shared loader; this path's matrices made Q8_0)
    using GgufLoader::GgufLoader;
    /// the matrices' bytes still to send to their places (upload_parallel's, before the read-ahead goes)
    std::vector<lamina::core::Upload> jobs;
    /// a tensor's values as floats, of any type hy4_file_problem takes (llama.cpp's quantizer quantizes some of the
    /// tensors this path reads as floats)
    std::vector<float> values(const std::string& name) const {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* src = host(name, &t);
        std::vector<float> f((size_t) t->elements());
        if (!lamina::core::read_floats(t->type, src, f.size(), f.data())) {
            std::fprintf(stderr, "lamina: %s is %s, which has no dequantizer here\n", name.c_str(), t->type_name());
            throw Fatal{1};
        }
        return f;
    }
    const float* f32(const std::string& name) const { return arena.floats(values(name)); }
    /// a matrix [n_in, n_out...] as Q8_0 rows on the device: Q8_0 as it is, another type quantized here (ggml's Q8_0;
    /// the MTP block's matrices are BF16)
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = find(name);
        if (t->type != GgmlType::Q8_0) return q8_0_mat(arena, values(name).data(), (int64_t) t->rows(), t->shape[0]);
        Mat m = lamina::core::mat_shape(*t);
        m.d = device_room(name, jobs);
        return m;
    }
    /// the head's matrix in BF16
    const uint16_t* head(const std::string& name) {
        if (find(name)->type == GgmlType::BF16) return reinterpret_cast<const uint16_t*>(device_room(name, jobs));
        return bf16_copy(arena, values(name));
    }
};

/// The start profile's order of each MoE layer's experts (the learned one first, as load_profile takes them): the most
/// used first; empty when there is none of this model's shape
std::vector<std::vector<int32_t>> profile_order(const std::vector<std::string>& paths, int64_t n_layers,
                                                int64_t n_dense, int64_t n_expert) {
    std::vector<std::vector<float>> shares;
    for (const std::string& path : paths) {
        if (!read_hy4p(path, n_layers, n_dense, n_expert, shares)) continue;
        std::vector<std::vector<int32_t>> out;
        for (const std::vector<float>& sh : shares) {
            std::vector<int32_t> order((size_t) n_expert);
            for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = (int32_t) e;
            std::stable_sort(order.begin(), order.end(),
                             [&](int32_t a, int32_t b) { return sh[(size_t) a] > sh[(size_t) b]; });
            out.push_back(std::move(order));
        }
        return out;
    }
    return {};
}

/// The trunk's tensors outside its layers.  Types as hy4_file_problem took them
void read_ends(Loader& L, Model& m) {
    const lamina::TensorInfo* te = nullptr;
    m.embd = L.device_room("token_embd.weight", L.jobs, &te);
    m.embd_type = (int) te->type;
    m.embd_row = (size_t) (lamina::tensor_payload_bytes(*te) / te->shape[1]);
    m.out_norm = L.f32("output_norm.weight");
    m.ohc_fn = L.f32("output_hc_fn.weight");
    m.ohc_base = L.f32("output_hc_base.weight");
    m.ohc_scale = L.f32("output_hc_scale.weight");
    m.head = L.head("output.weight");
}

/// Layer l's dense tensors; past the last layer the MTP block's: one stream, no Engram, its own head norms.  Every
/// layer is sliding-window or indexed
void read_layer(Loader& L, Model& m, int64_t l) {
    const auto& g = m.g;
    const bool mtp = l >= g.n_layers;
    Layer& y = mtp ? m.mtp : m.layers[(size_t) l];
    const std::string p = block_prefix(l);
    y.il = (int) l;
    y.weights0 = m.weights.next();
    y.swa = g.swa[(size_t) l];
    y.has_idx = g.has_indexer(l);
    y.mtp = mtp;
    y.dense = !mtp && l < g.n_dense;
    y.eng = mtp ? -1 : g.engram_index(l);
    y.H = (int) g.n_head[(size_t) l];
    y.theta = powf((float) g.base(l), -2.0f / (float) g.n_rot);
    y.attn_norm = L.f32(p + "attn_norm.weight");
    y.sinks = L.f32(p + "attn_sinks.weight");
    y.q_a = L.mat(p + "attn_q_a.weight");
    y.q_a_norm = L.f32(p + "attn_q_a_norm.weight");
    y.q_b = L.mat(p + "attn_q_b.weight");
    y.kv_a = L.mat(p + "attn_kv_a_mqa.weight");
    y.kv_a_norm = L.f32(p + "attn_kv_a_norm.weight");
    y.k_b = L.mat(p + "attn_k_b.weight");
    y.v_b = L.mat(p + "attn_v_b.weight");
    y.wo = L.mat(p + "attn_output.weight");
    y.gate = L.mat(p + "attn_gate.weight");
    y.post_attn = L.f32(p + "post_attention_norm.weight");
    y.ffn_norm = L.f32(p + "ffn_norm.weight");
    y.post_ffw = L.f32(p + "post_ffw_norm.weight");
    if (mtp) {
        m.eh_proj = L.mat(p + "nextn.eh_proj.weight");
        m.mtp_enorm = L.f32(p + "nextn.enorm.weight");
        m.mtp_hnorm = L.f32(p + "nextn.hnorm.weight");
        m.mtp_shnorm = L.f32(p + "nextn.shared_head_norm.weight");
    } else {
        y.hca_fn = L.f32(p + "hc_attn_fn.weight");
        y.hca_base = L.f32(p + "hc_attn_base.weight");
        y.hca_scale = L.f32(p + "hc_attn_scale.weight");
        y.hcf_fn = L.f32(p + "hc_ffn_fn.weight");
        y.hcf_base = L.f32(p + "hc_ffn_base.weight");
        y.hcf_scale = L.f32(p + "hc_ffn_scale.weight");
    }
    if (y.has_idx) {
        y.iq_b = L.mat(p + "indexer.attn_q_b.weight");
        y.ik = L.mat(p + "indexer.attn_k.weight");
        y.ik_norm = L.f32(p + "indexer.k_norm.weight");
        y.icv = L.mat(p + "indexer_compressor_value.weight");
        y.icg = L.mat(p + "indexer_compressor_gate.weight");
        y.ape = L.f32(p + "indexer_compressor_ape.weight");
        y.ipool_norm = L.f32(p + "indexer_compressor_norm.weight");
        y.iproj = L.f32(p + "indexer.proj.weight");
    }
    if (y.eng >= 0) {
        y.e_kv = L.mat(p + "engram_kv.weight");
        y.e_kv_b = L.f32(p + "engram_kv_b.weight");
        y.e_gate = L.f32(p + "engram_gate.weight");
        y.e_lnorm = L.f32(p + "engram_lookup_norm.weight");
        y.e_gamma = L.f32(p + "engram_pre_gamma.weight");
        y.e_hcs = L.f32(p + "engram_hc_scale.weight");
    }
    if (y.dense) {
        y.f_gate = L.mat(p + "ffn_gate.weight");
        y.f_up = L.mat(p + "ffn_up.weight");
        y.f_down = L.mat(p + "ffn_down.weight");
    } else {
        y.router = L.f32(p + "ffn_gate_inp.weight");
        y.bias = L.f32(p + "exp_probs_b.bias");
        y.r_down = L.mat(p + "ffn_routed_down.weight");
        y.r_up = L.mat(p + "ffn_routed_up.weight");
        y.s_gate = L.mat(p + "ffn_gate_shexp.weight");
        y.s_up = L.mat(p + "ffn_up_shexp.weight");
        y.s_down = L.mat(p + "ffn_down_shexp.weight");
    }
    y.weights1 = m.weights.next();
}

/// The dense weights on the GPU: all but the routed experts, the Engram table and the MTP block when it is not loaded
bool load_dense(const lamina::GgufModel& gm, Model& m, bool want_mtp, bool file_cache, int threads, std::string& err) {
    const auto& g = m.g;
    Loader L(gm, m.weights);
    m.has_mtp = want_mtp && g.n_mtp > 0;
    const std::string mtp = block_prefix(g.n_layers);
    const auto dense = [&](const std::string& n) {
        return n.find("_exps.") == std::string::npos && n != kEngramTensor && (m.has_mtp || n.rfind(mtp, 0) != 0);
    };
    if (!L.read_ahead(dense, threads, !file_cache, err)) return false;
    read_ends(L, m);
    m.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) read_layer(L, m, l);
    if (!lamina::core::upload_parallel(L.jobs, "Hy4-flash's dense weights", err)) return false;
    CK(cudaDeviceSynchronize());
    L.drop_ahead();
    return true;
}

/// The routed experts into host memory as native blobs [gate rows | up rows | down rows], read from the file in large
/// pieces by several threads (a copy out of the mapping faults its pages in a few at a time; through the OS file
/// cache, which reads ahead, or past it), each layer's blocks allocated on a thread of their own as the reads come to
/// them; the matrices held in another type than the file's (expert_types) made Q8_0 from the mapping after.
///
/// Pinned while the budget allows: the GPUs copy from it at their links' full rate, the host not waiting.  With a start
/// profile each layer keeps its `hot` most used experts (the GPUs' at the start, rarely streamed to a GPU) in a
/// pageable block, as many in every layer as the budget leaves out, and the rest pinned, so what a prompt streams is
/// pinned in every layer; without one, whole layers pinned until the next would pass the budget
class ExpertLoad {
public:
    ExpertLoad(const lamina::GgufModel& gm, Model& m, double pin_gib) : gm(gm), m(m), budget(pin_gib * kGiB) {}

    /// The layers' matrices and formats; false: the message
    bool list(std::string& err);
    /// The RAM they take, weighed before any is taken; false: too much
    bool fits_ram(bool serving, std::string& err) const;
    /// ... and their blocks, filled
    bool read(const std::vector<std::string>& profiles, int threads, bool file_cache, std::string& err);

    int64_t hot = 0;           ///< a layer's most used experts kept pageable
    uint64_t read_bytes = 0;   ///< read from the file
    double read_s = 0, alloc_s = 0;

private:
    struct Part {   ///< one of a layer's three matrices: every expert's `rows` rows of `cols` values
        uint32_t type = 0;
        const uint8_t* host = nullptr;
        size_t bytes = 0;   ///< an expert's
        std::string path;   ///< its shard and its place there
        uint64_t at = 0;
        size_t to = 0;   ///< its place in a blob
        int64_t rows = 0, cols = 0;
        bool converted = false;
    };
    struct Block {   ///< a layer's experts
        Layer* y = nullptr;
        Part part[3];              ///< gate, up, down
        uint8_t* base = nullptr;   ///< expert 0's blob, once the block is made (null: out of memory)
    };

    Part part_of(const lamina::core::GgufLoader& L, const std::string& name, int64_t rows, int64_t cols) const;
    void choose_hot(const std::vector<std::string>& profiles);
    void make_blocks(int dev);
    bool make_block(size_t i, unsigned flags);
    uint8_t* pin(size_t bytes, unsigned flags);
    void convert(int threads);

    const lamina::GgufModel& gm;
    Model& m;
    const double budget;   ///< pinned bytes at most
    size_t total = 0;
    std::vector<Block> src;
    std::vector<std::vector<int32_t>> order;   ///< the start profile's (profile_order)
    lamina::platform::MadeGate made;           ///< the blocks made so far, which the read waits for
};

ExpertLoad::Part ExpertLoad::part_of(const lamina::core::GgufLoader& L, const std::string& name, int64_t rows,
                                     int64_t cols) const {
    size_t s = 0;
    const lamina::TensorInfo* t = L.find(name, &s);
    Part p;
    p.type = t->type;
    p.host = L.host(name);
    p.bytes = (size_t) (lamina::tensor_payload_bytes(*t) / (uint64_t) m.g.n_expert);
    p.path = gm.shard(s).path();
    p.at = gm.shard(s).data_start() + t->offset;
    p.rows = rows;
    p.cols = cols;
    return p;
}

bool ExpertLoad::list(std::string& err) {
    const auto& g = m.g;
    const lamina::core::GgufLoader L(gm, m.weights);
    std::vector<Layer*> layers;
    for (Layer& y : m.layers) layers.push_back(&y);
    if (m.has_mtp) layers.push_back(&m.mtp);
    for (Layer* const yp : layers) {
        Layer& y = *yp;
        if (y.dense) continue;
        const std::string p = block_prefix(y.il);
        Block s{&y,
                {part_of(L, p + "ffn_gate_exps.weight", g.n_ff_exp, g.n_latent),
                 part_of(L, p + "ffn_up_exps.weight", g.n_ff_exp, g.n_latent),
                 part_of(L, p + "ffn_down_exps.weight", g.n_latent, g.n_ff_exp)}};
        const lamina::hy4::ExpertTypes et = lamina::hy4::expert_types(s.part[0].type, s.part[1].type, s.part[2].type);
        const int gt = et.gate_up, dt = et.down;
        if (!C::native_fmt(gt, dt, g.n_latent, g.n_ff_exp, y.fmt, err)) {
            err = p + "routed experts: " + err;
            return false;
        }
        y.fmt.swiglu_limit = g.swiglu_limit[(size_t) y.il];
        s.part[1].to = y.fmt.up_off;
        s.part[2].to = y.fmt.down_off;
        for (int k = 0; k < 3; ++k) s.part[k].converted = (int) s.part[k].type != (k < 2 ? gt : dt);
        y.stride = lamina::core::expert_stride(gt, dt, y.fmt.bytes, 64);   // (MMQ reads expert e at e * stride)
        y.blob.assign((size_t) g.n_expert, nullptr);
        y.blob_pinned.assign((size_t) g.n_expert, 0);
        total += y.stride * (size_t) g.n_expert;
        src.push_back(s);
    }
    m.arena_gib = (double) total / kGiB;
    return true;
}

bool ExpertLoad::fits_ram(bool serving, std::string& err) const {
    const lamina::platform::RamFit ram = lamina::platform::ram_fit(total);
    const std::string what = "the routed experts (in RAM, every one)";
    if (ram.total > 0)
        std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                     (double) total / kGiB, (double) ram.available / kGiB, (double) ram.total / kGiB);
    if (ram.too_much()) {
        err = ram.say(what, "a smaller quant of the model takes less");
        return false;
    }
    if (ram.tight())
        lamina::program::serve_warn(serving,
                                    ram.say(what, "close other programs, or use a smaller quant of the model"));
    return true;
}

void ExpertLoad::choose_hot(const std::vector<std::string>& profiles) {
    const auto& g = m.g;
    order = profile_order(profiles, g.n_layers, g.n_dense, g.n_expert);
    size_t trunk = 0, per_expert = 0, n_moe = 0;
    for (const Block& s : src)
        if (!s.y->mtp) {
            trunk += s.y->stride * (size_t) g.n_expert;
            per_expert += s.y->stride;
            ++n_moe;
        }
    if (!order.empty() && order.size() == n_moe && (double) trunk > budget && per_expert > 0 &&
        std::getenv("LAMINA_HY4_ARENA_LAYERS") == nullptr)
        hot = std::min<int64_t>(g.n_expert, (int64_t) (((double) trunk - budget) / (double) per_expert) + 1);
}

/// Pinned memory within the budget, else null
uint8_t* ExpertLoad::pin(size_t bytes, unsigned flags) {
    void* h = nullptr;
    if (bytes == 0 || (double) (m.pinned + bytes) > budget || !soft(hmalloc(&h, bytes, flags))) return nullptr;
    m.pinned += bytes;
    return (uint8_t*) h;
}

/// Block i's memory and its experts' places in it: the hot ones (the profile's first `hot` of this layer; none for the
/// MTP block) and the cold ones; false: out of memory
bool ExpertLoad::make_block(size_t i, unsigned flags) {
    Layer& y = *src[i].y;
    const size_t n = (size_t) m.g.n_expert, st = y.stride, li = (size_t) (y.il - m.g.n_dense);
    std::vector<char> is_hot(n, 0);
    const size_t n_hot = !y.mtp && li < order.size() ? (size_t) hot : 0, n_cold = n - n_hot;
    for (size_t k = 0; k < n_hot; ++k) is_hot[(size_t) order[li][k]] = 1;
    uint8_t* cold = pin(n_cold * st, flags);
    const bool cold_pinned = cold != nullptr;
    // a hot block pinned only while the later layers' cold blocks still fit the budget
    size_t later_cold = 0;
    for (size_t j = i + 1; j < src.size(); ++j)
        later_cold += src[j].y->stride * (n - (size_t) (src[j].y->mtp ? 0 : hot));
    uint8_t* warm =
        n_hot > 0 && (double) (m.pinned + n_hot * st + later_cold) <= budget ? pin(n_hot * st, flags) : nullptr;
    const bool hot_pinned = warm != nullptr;
    if (!cold) cold = (uint8_t*) heap_new(std::max<size_t>(n_cold * st, 64));
    if (n_hot > 0 && !warm) warm = (uint8_t*) heap_new(n_hot * st);
    if (cold == nullptr || (n_hot > 0 && warm == nullptr)) return false;
    size_t ic = 0, ih = 0;
    for (size_t e = 0; e < n; ++e) {
        y.blob[e] = is_hot[e] ? warm + (ih++) * st : cold + (ic++) * st;
        y.blob_pinned[e] = (char) (is_hot[e] ? hot_pinned : cold_pinned);
    }
    src[i].base = y.blob[0];
    return true;
}

/// Every layer's block, in order
void ExpertLoad::make_blocks(int dev) {
    const auto t0 = Clock::now();
    // (mapped on a GPU that shares the system's memory: its kernels read the experts there, Engine::place_slots)
    const unsigned flags = cudaHostAllocPortable | (lamina::core::gpu_shares_memory(dev) ? cudaHostAllocMapped : 0u);
    for (size_t i = 0; i < src.size(); ++i) {
        const bool ok = make_block(i, flags);
        made.made(i + 1);
        if (!ok) break;
    }
    alloc_s = ms_since(t0) / 1000.0;
    made.stop();
}

/// The matrices of another type, through float into Q8_0 rows
void ExpertLoad::convert(int threads) {
    const size_t n = (size_t) m.g.n_expert;
    std::vector<std::pair<const Layer*, const Part*>> parts;
    for (const Block& s : src)
        for (const Part& p : s.part)
            if (p.converted) parts.emplace_back(s.y, &p);
    const size_t jobs = parts.size() * n;
    if (jobs == 0) return;
    std::atomic<size_t> next{0};
    lamina::platform::run_workers((size_t) std::max(1, threads), [&] {
        for (size_t j; (j = next.fetch_add(1)) < jobs;) {
            const auto& [y, p] = parts[j / n];
            const size_t e = j % n;
            lamina::core::q8_0_rows(p->type, p->host + e * p->bytes, p->rows, p->cols, y->blob[e] + p->to);
        }
    });
}

bool ExpertLoad::read(const std::vector<std::string>& profiles, int threads, bool file_cache, std::string& err) {
    choose_hot(profiles);
    int dev = 0;
    CK(cudaGetDevice(&dev));
    lamina::platform::JoiningThread alloc;
    if (std::getenv("LAMINA_HY4_LOAD_SERIAL") != nullptr) {
        make_blocks(dev);
    } else {
        alloc.start([&] {
            try {
                (void) cudaSetDevice(dev);   // no context made on another GPU for this thread
                make_blocks(dev);
            } catch (...) {
                made.stop();   // the read's waits for a block end; join() throws it
                throw;
            }
        });
    }
    const auto base = [&](int i) -> uint8_t* { return made.wait((size_t) i) ? src[(size_t) i].base : nullptr; };
    std::vector<lamina::platform::SliceRun> runs;
    for (size_t i = 0; i < src.size(); ++i) {
        const Block& s = src[i];
        for (const Part& p : s.part) {
            if (p.converted) continue;
            // (the blobs' places: filled by the allocation before base(i) returns)
            runs.push_back({p.path, p.at, p.bytes, p.to, s.y->stride, m.g.n_expert, (int) i, s.y->blob.data()});
            read_bytes += (uint64_t) p.bytes * (uint64_t) m.g.n_expert;
        }
    }
    const bool ok = lamina::platform::read_slices(
        runs, std::max(1, threads), !file_cache,
        file_cache ? lamina::platform::kCachedPiece : lamina::platform::kUncachedPiece, base, err, &read_s);
    for (size_t i = 0; i < src.size(); ++i) base((int) i);   // every block made (or the allocation's end)
    alloc.join();
    if (!ok) return false;
    for (const Block& s : src)
        if (s.base == nullptr) {
            err = "out of host memory for the routed experts";
            return false;
        }
    convert(threads);
    return true;
}

}   // namespace

bool load(const std::string& path, const std::string& table_file, Model& m, int threads, double pin_gib, bool want_mtp,
          bool file_cache, const std::vector<std::string>& profiles, bool serving, std::string& err) {
    const auto t0 = Clock::now();
    const lamina::GgufModel gm(lamina::gguf_split_paths(path, !table_file.empty()));
    // what the file must hold for this path, before anything is read (lamina check says the same of it)
    lamina::core::FileCheckOptions fo;
    fo.mtp = want_mtp;
    fo.ple_gguf = table_file;
    err = lamina::core::hy4_file_problem(gm, fo);
    if (err.empty()) err = lamina::hy4::read_geometry(gm.meta(), m.g);
    if (err.empty()) err = lamina::hy4::find_engram_table(gm, table_file, m.g, m.table);
    if (!err.empty()) return false;
    m.eos = gm.meta().eos_id();
    const auto token = [&](const char* text) { return (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", text); };
    m.image_pad = token(lamina::hy4::kImagePadToken);
    m.video_pad = token(lamina::hy4::kVideoPadToken);
    m.turn_start = token("<\xEF\xBD\x9Chy_start");
    m.turn_middle = token("<\xEF\xBD\x9Chy_middle");
    m.turn_end = token("<\xEF\xBD\x9Chy_end");
    if (!load_dense(gm, m, want_mtp, file_cache, threads, err)) return false;
    const double dense_s = ms_since(t0) / 1000.0;
    ExpertLoad x(gm, m, pin_gib);
    if (!x.list(err) || !x.fits_ram(serving, err) || !x.read(profiles, threads, file_cache, err)) return false;
    std::fprintf(stderr,
                 "lamina: Hy4-flash: %lld layers%s, dense weights on the GPU in %.1f s, the routed experts "
                 "(%.1f GiB, %.1f of it pinned%s) in host memory in %.1f s (read %s the file cache at %.1f GiB/s; "
                 "the blocks made in %.1f s beside)\n",
                 (long long) m.g.n_layers, m.has_mtp ? " and the MTP block" : "", dense_s, m.arena_gib,
                 (double) m.pinned / kGiB,
                 x.hot > 0 ? (", each layer's " + std::to_string(x.hot) + " most used experts pageable").c_str() : "",
                 ms_since(t0) / 1000.0 - dense_s, file_cache ? "through" : "past",
                 x.read_s > 0 ? (double) x.read_bytes / x.read_s / kGiB : 0.0, x.alloc_s);
    return true;
}

// ------------------------------------------------------------------------------------------------ DFly
bool load_dfly(const std::string& path, Model& m, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    lamina::hy4::DFlyConfig c;
    lamina::SafeTensors st;
    if (!lamina::hy4::read_dfly_config(std::filesystem::path(path).parent_path().string(), c, err) ||
        !st.open(path, err))
        return false;
    if (c.top_k != g.idx_top_k || c.max_drafts < 1 || c.max_drafts >= kMaxT || c.mask < 0 || c.mask >= g.n_vocab) {
        err = "DFly: its top-k " + std::to_string(c.top_k) + " (the trunk's " + std::to_string(g.idx_top_k) +
              "), its " + std::to_string(c.max_drafts) + " drafts or its mask token " + std::to_string(c.mask) +
              " does not fit this model";
        return false;
    }
    Model::DFly& d = m.dfly;
    d.target = c.kv_layers;
    d.mask = c.mask;
    d.width = c.width();
    d.first_row = c.first_row;
    const std::string P = "model.dfly_layers.";
    std::vector<float> v;
    std::vector<int64_t> sh;
    // each tensor checked against the trunk's sizes: the forwards' buffers have those
    const int64_t N = g.n_embd, hidden = std::max(g.n_ff, g.n_ff_exp), any = lamina::hy4::kFileWidth;
    auto read = [&](const std::string& name, const std::vector<int64_t>& shape, int64_t most) {
        if (!st.read(P + name, v, sh)) throw std::runtime_error("DFly: " + name + " is missing, or not BF16 or F32");
        if (const std::string no = lamina::hy4::dfly_shape_problem(name, sh, shape, most); !no.empty())
            throw std::runtime_error(no);
    };
    auto vec = [&](const std::string& name, int64_t n) -> const float* {
        read(name, {n}, 0);
        return m.weights.floats(v);
    };
    auto mat = [&](const std::string& name, int64_t out, int64_t in, int64_t most = 0) -> Mat {
        read(name, {out, in}, most);
        return q8_0_mat(m.weights, v.data(), sh[0], sh[1]);
    };
    try {
        d.layers.resize(d.target.size());
        for (size_t i = 0; i < d.target.size(); ++i) {
            const int t = d.target[i];
            if (t < 0 || t >= g.n_layers || g.swa[(size_t) t] || !g.has_indexer(t)) {
                err = "DFly: its target layer " + std::to_string(t) + " is not a sparse layer with an indexer";
                return false;
            }
            Layer& y = d.layers[i];
            const Layer& tl = m.layers[(size_t) t];
            const std::string p = std::to_string(i) + ".";
            y.il = t;   // the trunk layer it reads
            y.H = tl.H;
            y.theta = tl.theta;
            const int64_t H = y.H, nope = g.nope(), vh = g.v_head, lat = hy4k::kLatent;
            y.attn_norm = vec(p + "input_layernorm.weight", N);
            y.ffn_norm = vec(p + "post_attention_layernorm.weight", N);
            y.q_a = mat(p + "self_attn.q_a_proj.weight", g.q_lora, N);
            y.q_a_norm = vec(p + "self_attn.q_a_layernorm.weight", g.q_lora);
            y.q_b = mat(p + "self_attn.q_b_proj.weight", H * g.k_head, g.q_lora);
            y.kv_a = mat(p + "self_attn.kv_a_proj_with_mqa.weight", g.kv_row(), N);
            y.kv_a_norm = vec(p + "self_attn.kv_a_layernorm.weight", lat);
            y.wo = mat(p + "self_attn.o_proj.weight", N, H * vh);
            y.gate = mat(p + "self_attn.linear_gate.weight", H * vh, N);
            y.sinks = vec(p + "self_attn.learnable_sink_param", H);
            y.post_attn = vec(p + "self_attn.post_proj_norm.weight", N);
            y.f_gate = mat(p + "mlp.gate_proj.weight", any, N, hidden);
            y.f_up = mat(p + "mlp.up_proj.weight", y.f_gate.n_out, N);
            y.f_down = mat(p + "mlp.down_proj.weight", N, y.f_gate.n_out);
            // kv_b [H (nope + v), latent] -> k_b [H][latent][nope] (each head's block transposed), v_b [H][v][latent]
            read(p + "self_attn.kv_b_proj.weight", {H * (nope + vh), lat}, 0);
            std::vector<float> kb((size_t) (H * lat * nope)), vb((size_t) (H * vh * lat));
            for (int64_t h = 0; h < H; ++h) {
                const float* blk = v.data() + (size_t) (h * (nope + vh) * lat);
                for (int64_t j = 0; j < lat; ++j)
                    for (int64_t k = 0; k < nope; ++k)
                        kb[(size_t) ((h * lat + j) * nope + k)] = blk[(size_t) (k * lat + j)];
                std::memcpy(vb.data() + (size_t) (h * vh * lat), blk + (size_t) (nope * lat), (size_t) (vh * lat) * 4);
            }
            y.k_b = q8_0_mat(m.weights, kb.data(), H * lat, nope);
            y.v_b = q8_0_mat(m.weights, vb.data(), H * vh, lat);
        }
        d.eh_proj = mat("mtp_fusion.eh_proj.weight", N, 2 * N);
        d.enorm = vec("mtp_fusion.enorm.weight", N);
        d.hnorm = vec("mtp_fusion.hnorm.weight", N);
        for (int r = 0; r < c.fused_rows; ++r)
            d.fgates.push_back(vec("mtp_fusion.gate" + (r ? std::to_string(r) : ""), N));
        const std::string corr = c.logit_correction ? "logit_correction." : "hidden_correction.";
        d.c_gate = mat(corr + "gate_proj.weight", any, 2 * N, hidden);
        d.c_up = mat(corr + "up_proj.weight", d.c_gate.n_out, 2 * N);
        // (the state's own width, or the logits' correction's before out_proj)
        d.c_down = mat(corr + "down_proj.weight", c.logit_correction ? any : N, d.c_gate.n_out, N);
        d.c_hnorm = vec(corr + "hidden_norm.weight", N);
        d.c_enorm = vec(corr + "embed_norm.weight", N);
        if (c.logit_correction) {
            read(corr + "out_proj.weight", {g.n_vocab, d.c_down.n_out}, 0);
            d.c_out = bf16_copy(m.weights, v);
            if (!st.read(P + corr + "slot_scale", v, sh) || (int64_t) v.size() < c.max_drafts) {
                err = "DFly: its correction has fewer than " + std::to_string(c.max_drafts) + " drafts' scales";
                return false;
            }
            d.c_scale = v;
        }
        d.norm = vec("final_norm.weight", N);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaDeviceSynchronize());
    d.on = true;
    std::fprintf(stderr,
                 "lamina: %s: %zu layers on the trunk's layers %d .. %d, its FFN %d, up to %d drafts, in %.1f s\n",
                 c.logit_correction ? "DFly2.1" : "DFly2", d.layers.size(), d.target.front(), d.target.back(),
                 d.layers[0].f_gate.n_out, d.max_drafts(), ms_since(t0) / 1000.0);
    return true;
}

}   // namespace lamina::hy4
