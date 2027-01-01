// src/inkling2/inkling2_load.cpp - Inkling 2's model read from its file (inkling2_model.hpp): the dense weights on
// their card in their GGUF blocks, the experts as native blobs in slots on the card or in RAM by the ranking, a layer
// split's card; the drafter (DSpark) from a dspark GGUF or the checkpoint's mtp.safetensors; the sizes the engine
// shares.
#include "inkling2_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/ggml_floats.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/safetensors.hpp"
#include "lamina/core/state_ring.hpp"
#include "lamina/inkling2/kernel_limits.hpp"
#include "lamina/inkling2/load_fit.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/slice_read.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace lamina::inkling2 {

namespace MMQ = lamina::prefill::mmq;
using lamina::GgmlType;
using lamina::kGiB;
using lamina::core::ms_since;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)
using lamina::core::dalloc;
using lamina::core::Fatal;
using lamina::core::hmalloc;
using lamina::core::OnDevice;
using lamina::core::soft;

int64_t ring_cells(const Geometry& g) { return lamina::core::ring_cells(g.n_swa, kMaxT, 0, kRingSub); }

uint64_t mark_bytes(const Geometry& g, bool q8) {
    return (uint64_t) kMarkRings * 2 * (uint64_t) ring_cells(g) * (uint64_t) g.cell_bytes(q8) +
           (uint64_t) kMaxMarks * (uint64_t) (g.n_conv - 1) * (uint64_t) g.conv_channels() * 4;
}

uint64_t beside_bytes(const Geometry& g, bool q8, int sessions, bool cache, bool prefill) {
    // (a prompt chunk's buffers at its fewest rows; a decode forward's, and the graphs)
    constexpr uint64_t kChunkFloor = 230ull << 20, kDecodeBytes = 96ull << 20;
    const uint64_t ring =
        (uint64_t) (g.n_visits() - g.n_full_visits()) * 2 * (uint64_t) g.cell_bytes(q8) * (uint64_t) ring_cells(g);
    return (uint64_t) sessions * ring + (cache ? ring + mark_bytes(g, q8) : 0) + (prefill ? kChunkFloor : 0) +
           kDecodeBytes;
}

ArenaPages::~ArenaPages() {
    for (uint8_t* p : pieces) (void) cudaHostUnregister(p);
    (void) cudaGetLastError();
    if (locked > 0) lamina::platform::unlock_resident(base + pinned, locked);
    if (base != nullptr) lamina::platform::release_pageable(base, bytes);
}

bool ArenaPages::make(const std::vector<uint64_t>& layer_bytes, uint64_t pin_most) {
    uint64_t n = 0;
    for (const uint64_t b : layer_bytes) n += b;
    base = (uint8_t*) lamina::platform::reserve_pageable(n);
    if (base == nullptr) return false;
    bytes = n;
    if (!lamina::platform::keep_from_children(base, n))   // (fork() would copy registered pages at once)
        lamina::platform::notice("madvise(MADV_DONTFORK) refused for the experts' RAM: a program started after the "
                                 "load (nvidia-smi, an MCP server) takes a copy of it");
    constexpr uint64_t kPiece = 256ull << 20;
    bool hit_limit = false;
    for (size_t l = 0; l < layer_bytes.size();) {
        uint64_t len = 0;   // whole layers, kPiece or more
        while (l < layer_bytes.size() && (len < kPiece || layer_bytes[l] == 0)) len += layer_bytes[l++];
        if (len == 0) break;
        if (pinned + len > pin_most ||
            cudaHostRegister(base + pinned, (size_t) len, cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            hit_limit = pinned + len <= pin_most;
            break;
        }
        pieces.push_back(base + pinned);
        pinned += len;
    }
    if (hit_limit && !pieces.empty()) {
        // Leave one piece (~256+ MiB) under the driver's pinned ceiling so Engine::init's cudaHostAlloc buffers fit.
        uint8_t* const last = pieces.back();
        pieces.pop_back();
        (void) cudaHostUnregister(last);
        (void) cudaGetLastError();
        pinned = (uint64_t) (last - base);
    }
    if (pinned < n) {
        const lamina::platform::LockResult lr = lamina::platform::lock_resident(base + pinned, n - pinned);
        lamina::platform::say_not_locked(lr, n - pinned, "the experts past those the driver pinned");
        locked = lr.locked_bytes;
    }
    return true;
}

int64_t slot_chunks(const Layer& L, int n) {
    const uint64_t G = lamina::core::vmm_granularity();
    return n > 0 ? (int64_t) (((uint64_t) n * L.stride + kWeightPad + G - 1) / G) : 0;
}

namespace {

struct Loader : lamina::core::GgufLoader {   // (the shared loader; this path's matrices in their GGUF blocks)
    using GgufLoader::GgufLoader;
    /// a matrix [n_in, n_out] in its GGUF blocks on the device: a format native_mmvq or iq_mmvq reads, or BF16
    Mat mat(const std::string& name) {
        const lamina::TensorInfo* t = find(name);
        Mat m = lamina::core::mat_shape(*t);
        if (const std::string e = lamina::inkling2::matrix_problem(name, *t); !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            throw Fatal{1};
        }
        m.d = device_bytes(name);
        return m;
    }
    /// a tensor's values as floats, whatever its format (core/ggml_floats.hpp: ggml's dequantizers)
    std::vector<float> floats(const std::string& name) {
        const lamina::TensorInfo* t = nullptr;
        const uint8_t* src = host(name, &t);
        std::vector<float> h((size_t) t->elements());
        if (!lamina::core::read_floats(t->type, src, h.size(), h.data())) {
            std::fprintf(stderr, "lamina: %s is %s, which has no dequantizer here\n", name.c_str(), t->type_name());
            throw Fatal{1};
        }
        return h;
    }
    const float* f32(const std::string& name) { return arena.floats(floats(name)); }
};

double gib(uint64_t bytes) { return (double) bytes / kGiB; }

uint64_t free_vram() {
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    return fr;
}

/// One load of a model's file: the file's sizes first, then where the weights go, then the weights
class ModelLoad {
public:
    ModelLoad(const std::string& path, Model& model, const LoadOpts& opts, std::string& error)
        : o(opts), m(model), err(error), gm(lamina::GgufModel::open(path)), L(gm, model.weights) {}

    bool run() {
        const auto t0 = Clock::now();
        // (what the file must hold for this path: lamina check says the same of it)
        if (err = lamina::core::inkling2_file_problem(gm); !err.empty()) return false;
        if (err = lamina::inkling2::read_geometry(gm.meta(), m.g); !err.empty()) return false;
        read_tokens();
        m.layers.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) layout_experts(l);
        if (!asked_split()) return false;
        size_parts();
        if (!place_weights() || !read_dense() || !read_experts()) return false;
        say_loaded(ms_since(t0) / 1000.0);
        return true;
    }

private:
    static constexpr double kFewExperts = 0.8;   // under this share of the experts on this card, a split is tried

    const LoadOpts& o;
    Model& m;
    std::string& err;
    const Geometry& g = m.g;
    const lamina::GgufModel gm;
    Loader L;
    LoadFit fit;
    uint64_t stage_max = 0;           // the largest layer's experts
    std::vector<int> fixed;           // [layers]: those of its experts that VRAM alone holds
    std::string ranking;              // what the ranking is, for the log
    lamina::core::HostAlloc pinned;   // a layer's experts as they are read: pinned, or not where that is refused
    std::unique_ptr<uint8_t[]> paged;
    uint8_t* stage = nullptr;

    static bool dense_name(const std::string& n) {
        return n.find("_exps.weight") == std::string::npos && n != "token_embd.weight";
    }
    bool fail(const char* form, ...) LAMINA_PRINTF_LIKE(2, 3) {   // `err` in printf's form
        char b[640];
        va_list ap;
        va_start(ap, form);
        std::vsnprintf(b, sizeof b, form, ap);
        va_end(ap);
        err = b;
        return false;
    }
    bool read(const std::vector<lamina::platform::SliceRun>& runs, uint8_t* to) {
        // (the reader's pieces: platform::kCachedPiece through the OS file cache)
        const uint64_t piece = o.file_cache ? lamina::platform::kCachedPiece : lamina::platform::kUncachedPiece;
        return lamina::platform::read_slices(runs, o.threads, !o.file_cache, piece, [to](int) { return to; }, err);
    }

    // ---- the file's sizes

    void read_tokens() {
        m.eos = gm.meta().eos_id();
        if (const lamina::MetaValue* v = gm.meta().get(g.arch + ".context_length"); v && v->is_num() && v->u > 0)
            m.trained_ctx = (int64_t) v->u;
        const char* const starts[4] = {"<|message_user|>", "<|message_model|>", "<|message_system|>",
                                       "<|message_tool|>"};
        const auto token = [&](const char* text) {
            return (int32_t) gm.meta().find_string("tokenizer.ggml.tokens", text);
        };
        for (int i = 0; i < 4; ++i) m.msg_start[i] = token(starts[i]);
        m.end_message = token("<|end_message|>");
        m.image_pad = (int32_t) lamina::inkling2::image_pad_token(gm.meta());
    }

    /// How far a prompt chunk's MMQ reads past the last row of a down matrix (its steps of 256 values against rows of
    /// n_ff, meeting zero activations).  How far is the card's (FP4 rows on an RTX 50: steps of 512 values): the most
    /// of the cards that may run the layer, this one and a split's.
    size_t overread(int type) const {
        if (!MMQ::built() || !MMQ::supported(type)) return 0;
        size_t over = MMQ::tab_overread(type, g.n_ff);
        std::vector<int> devs{o.sat_dev};
        for (const SplitCard& c : o.split_cands) devs.push_back(c.dev);
        for (const int dev : devs)
            if (dev >= 0) {
                const OnDevice dv(dev);
                over = std::max(over, MMQ::tab_overread(type, g.n_ff));
            }
        return over;
    }

    /// Layer l's experts as blobs: each one's matrices, zeros for as far as MMQ reads past them, then its scales.  MMQ
    /// walks from one expert's matrix to the next in the format's blocks: a blob apart is whole blocks of both formats.
    void layout_experts(int64_t l) {
        Layer& y = m.layers[(size_t) l];
        const std::string p = block_prefix(l);
        const int gu = (int) gm.find(p + "ffn_gate_up_exps.weight")->type,
                  d = (int) gm.find(p + "ffn_down_exps.weight")->type;
        // (a format the expert kernels read at this geometry, n_expert blobs of the layout's rows:
        // inkling2_file_problem)
        y.gl = K::native_expert_layout(gu, d, g.n_embd, g.n_ff);
        y.gl.act = K::ExpertAct::inkling;
        y.gl.act_beta = g.situ_beta;
        y.gl.act_lbeta = g.situ_lbeta;
        const bool scaled = gm.find(p + "ffn_gate_up_exps.scale") || gm.find(p + "ffn_down_exps.scale");
        const size_t over = overread(d);
        y.gl.scale_off = scaled ? (y.gl.bytes + over + 7) / 8 * 8 : 0;
        y.gl.x_il = K::native_expert_il(y.gl);   // (a decode forward's image of the MoE's input follows it)
        y.stride = lamina::core::expert_stride(gu, d, scaled ? y.gl.scale_off + 8 : y.gl.bytes + over, 8);
        stage_max = std::max<uint64_t>(stage_max, (uint64_t) g.n_expert * y.stride);
    }

    /// --layer-split's layers in m, or why they cannot be
    bool asked_split() {
        const int64_t loop_n = g.n_pass * g.core();   // (the loop's applications: none where the layers run once)
        if (o.sat_back > 0 && loop_n == 0)
            std::fprintf(stderr, "lamina: --layer-split-back: this model's layers run once a token: left out\n");
        m.sat_back = std::min<int64_t>(o.sat_back, std::max<int64_t>(0, loop_n - 1));
        if (o.sat_dev < 0) return true;
        const bool whole = o.sat_lo <= g.loop_start && o.sat_hi >= g.loop_end - 1;
        const bool none = o.sat_hi < g.loop_start || o.sat_lo >= g.loop_end;
        if (o.sat_lo < 1 || o.sat_hi > g.n_layers - 2 || o.sat_lo > o.sat_hi || (g.n_pass > 1 && !whole && !none)) {
            err = "--layer-split: layers A-B among 1 .. " + std::to_string(g.n_layers - 2) +
                  ", with the looped layers " + std::to_string(g.loop_start) + "-" + std::to_string(g.loop_end - 1) +
                  " all among them or none";
            return false;
        }
        if (m.sat_back > 0 && o.sat_hi != g.loop_end - 1) {
            err =
                "--layer-split-back: a split whose layers end with the loop's last, " + std::to_string(g.loop_end - 1);
            return false;
        }
        m.sat_dev = o.sat_dev;
        m.sat_lo = o.sat_lo;
        m.sat_hi = o.sat_hi;
        m.sat_reserve = o.sat_reserve;
        return true;
    }

    // ---- where the weights go

    template <class In> uint64_t layer_weights(In in) const {   // the weights of the layers `in` takes
        uint64_t n = 0;
        for (size_t s = 0; s < gm.size(); ++s)
            for (const lamina::TensorInfo& t : gm.shard(s).tensors())
                if (const int64_t l = block_layer(t.name); l >= 0 && dense_name(t.name) && in(l))
                    n += lamina::tensor_payload_bytes(t) + kWeightPad;
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (in(l)) n += (uint64_t) g.n_expert * m.layers[(size_t) l].stride + kWeightPad;
        return n;
    }
    /// `fit` with m's split
    void size_split() {
        fit.sat = layer_weights([&](int64_t l) { return m.on_sat(l); });
        fit.twin = layer_weights([&](int64_t l) { return m.twin_layer(l); });
        fit.per_sat = (uint64_t) m.sat_full_visits() * 2 * (uint64_t) g.cell_bytes(o.q8);
    }
    void size_parts() {
        for (size_t s = 0; s < gm.size(); ++s)
            for (const lamina::TensorInfo& t : gm.shard(s).tensors())
                if (dense_name(t.name)) fit.dense += lamina::tensor_payload_bytes(t) + kWeightPad;
        for (const Layer& y : m.layers) fit.experts += (uint64_t) g.n_expert * y.stride + kWeightPad;
        fit.per_pos = (uint64_t) g.n_full_visits() * 2 * (uint64_t) g.cell_bytes(o.q8);
        fit.beside = beside_bytes(g, o.q8, o.sessions, o.cache, o.prefill > 0);
        fit.reserve = o.reserve;
        fit.sat_reserve = o.sat_reserve;
        size_split();
    }

    int64_t least_cells(bool more_cards) const {   // the fewest a card holds: with cards after it a few units
        return more_cards ? 4 * kGrow : o.max_ctx > 0 ? std::min(o.max_ctx, kContextFloor) : kContextFloor;
    }

    /// The experts' place.  A card that holds the dense weights, every expert and what a context takes beside them -
    /// its cells (the floor's; those of the context asked for where this card alone holds it), the window rings, the
    /// rows of the decode and of a chunk at its fewest - has them all, each in its own slot; or two cards do, the
    /// layers divided.  Else they are in RAM and the card has the ranking's first.
    bool place_weights() {
        fixed.assign((size_t) g.n_layers, 0);
        m.expert_cap = o.expert_vram;
        const uint64_t free = free_vram();
        if (m.sat_dev >= 0) return split_held(free);
        const int64_t least = least_cells(o.cell_cards);
        const int64_t cells = o.max_ctx > 0 && !o.cell_cards ? std::min(o.max_ctx, m.trained_ctx) : least;
        const bool every = o.expert_vram == 0 || o.expert_vram >= fit.experts;
        if ((every && fit.first_holds(free, cells)) || split_loop(free, cells)) return true;
        if (!lamina::core::vmm_available())
            return fail("the model's %.2f GiB of dense weights and %.2f GiB of experts, with the cells of "
                        "%lld tokens and the %.1f GiB left free, pass this GPU's %.2f GiB of free VRAM, and experts in "
                        "RAM need CUDA's virtual memory, which this driver does not have",
                        gib(fit.dense), gib(fit.experts), (long long) cells, gib(fit.reserve), gib(free));
        return rank_experts() && divide_experts(free, least) && make_arena();
    }

    /// Whether each card of the split asked for holds its layers and its share of the fewest cells (the context is
    /// theirs together - the fuller one takes the other's older cells - and that of the cards after them)
    bool split_held(uint64_t free) {
        if (o.expert_vram > 0 && o.expert_vram < fit.experts)
            return fail("--layer-split keeps every expert on the cards: --expert-cache under their %.2f "
                        "GiB does not go with it",
                        gib(fit.experts));
        const int64_t cells = least_cells(o.more_cards);
        const char* const form = "--layer-split: %s holds its layers with the cells of %lld tokens (%.2f GiB of "
                                 "weights, %.2f GiB of VRAM free)";
        if (!fit.first_holds(free, cells))
            return fail(form, "the first card no more", (long long) cells,
                        gib(fit.dense + fit.experts - fit.sat + fit.twin), gib(free));
        const uint64_t second = free_on(m.sat_dev);
        if (!fit.second_holds(second, cells))
            return fail(form, "the split's card no more", (long long) cells, gib(fit.sat), gib(second));
        return true;
    }
    static uint64_t free_on(int dev) {
        const OnDevice dv(dev);
        return free_vram();
    }

    /// The layers over two cards before experts in RAM: where this card would keep few of the experts beside `cells`
    /// cells, the looped layers go to the first of the cards that may take them with which both hold their shares, and
    /// between them (or with the cards after them) the cells of a context that was asked for.
    bool split_loop(uint64_t free, int64_t cells) {
        // (the first and the last layer are this card's)
        const bool may = g.n_pass > 1 && g.loop_start >= 1 && g.loop_end <= g.n_layers - 1 && o.expert_vram == 0;
        const double share = fit.experts_share(free, cells);
        if (!may || share >= kFewExperts) return false;
        for (const SplitCard& c : o.split_cands) {
            m.sat_dev = c.dev;
            m.sat_lo = (int) g.loop_start;
            m.sat_hi = (int) g.loop_end - 1;
            size_split();
            fit.sat_reserve = m.sat_reserve = c.reserve;
            if (!pair_holds(free)) continue;
            std::fprintf(stderr,
                         "lamina: this GPU would keep %.0f%% of the experts beside the cells of %lld tokens: the "
                         "looped layers run on GPU %d instead (a card's layers=A-B sets a split, --layer-split 0 keeps "
                         "the experts in RAM)\n",
                         100.0 * share, (long long) cells, m.sat_dev);
            return true;
        }
        m.sat_dev = -1;
        size_split();
        return false;
    }
    bool pair_holds(uint64_t free) const {
        const int64_t cells = least_cells(o.more_cards);
        if (!fit.first_holds(free, cells)) return false;
        const uint64_t second = free_on(m.sat_dev);
        if (!fit.second_holds(second, cells)) return false;
        if (o.max_ctx <= 0 || o.more_cards) return true;
        // (what the two have free past their layers, a chunk's growth apart)
        const uint64_t growth = o.prefill > 0 ? 3ull << 30 : 512ull << 20;
        return fit.joint(free, second) >= (uint64_t) std::min(o.max_ctx, m.trained_ctx) * fit.per_pos + growth;
    }

    /// Every (layer, expert) by its use: the profile's, the pairs it leaves out after it in their order; the experts
    /// of a layer the CPU has no kernels for first of all (VRAM alone holds them)
    bool rank_experts() {
        if (!read_ranking()) return false;
        const int64_t E = g.n_expert;
        std::vector<char> seen((size_t) (g.n_layers * E), 0), on_cpu((size_t) g.n_layers, 1);
        std::vector<std::pair<int32_t, int32_t>> r;
        const auto add = [&](int64_t l, int64_t e) {
            if (std::exchange(seen[(size_t) (l * E + e)], (char) 1) == 0) r.emplace_back((int32_t) l, (int32_t) e);
        };
        for (const auto& [l, e] : m.ranked)
            if (l >= 0 && l < g.n_layers && e >= 0 && e < E) add(l, e);
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < g.n_layers; ++l) add(l, e);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            Layer& y = m.layers[(size_t) l];
            std::string why;
            if (!C::native_fmt(y.gl.gu_type, y.gl.d_type, g.n_embd, g.n_ff, y.fmt, why)) {
                std::fprintf(stderr, "lamina: layer %lld's experts stay in VRAM (%s)\n", (long long) l, why.c_str());
                on_cpu[(size_t) l] = 0;
                m.n_fixed += E;
            }
            y.fmt.act = K::ExpertAct::inkling;
            y.fmt.act_beta = g.situ_beta;
            y.fmt.act_lbeta = g.situ_lbeta;
            y.fmt.scale_off = y.gl.scale_off;
        }
        std::stable_partition(r.begin(), r.end(), [&](const auto& le) { return !on_cpu[(size_t) le.first]; });
        m.ranked = std::move(r);
        return true;
    }
    bool read_ranking() {
        m.ranking_given = !o.profile.empty();
        ranking = m.ranking_given ? o.profile : "the built-in ranking";
        int64_t slots = 0;
        std::string why;
        if (lamina::core::read_expert_profile(m.ranking_given ? o.profile : lamina::core::kBuiltinExpertProfile,
                                              g.n_layers, g.n_expert, m.ranked, slots, why))
            return true;
        if (m.ranking_given) {
            err = why;
            return false;
        }
        std::fprintf(stderr,
                     "lamina: no ranking of this model's experts is built in (%s): they are placed in "
                     "their layers' order (--expert-profile FILE names a ranking)\n",
                     why.c_str());
        m.ranked.clear();
        ranking = "no ranking";
        return true;
    }

    /// The experts RAM holds, from the ranking's end: as many as it has room for above what it leaves free and what
    /// the load takes beside them - the embedding table, and the dense tensors' read-ahead, then the experts' stage
    /// (the one gone before the other comes).  The others are VRAM's alone (`fixed`).
    bool divide_experts(uint64_t free, int64_t cells) {
        uint64_t avail = 0;
        const bool known = lamina::platform::available_ram(avail);
        const uint64_t load_ram =
            lamina::tensor_payload_bytes(*gm.find("token_embd.weight")) + std::max(fit.dense, stage_max);
        const uint64_t taken = o.ram_reserve + load_ram;
        const uint64_t ram = !known ? UINT64_MAX : avail > taken ? avail - taken : 0;
        int64_t n = (int64_t) m.ranked.size();
        for (; n > m.n_fixed; --n) {
            const uint64_t b = m.layers[(size_t) m.ranked[(size_t) (n - 1)].first].stride;
            if (m.arena_bytes + b > ram) break;
            m.arena_bytes += b;
        }
        m.n_fixed = n;
        for (int64_t r = 0; r < n; ++r) ++fixed[(size_t) m.ranked[(size_t) r].first];
        uint64_t vram = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            vram += (uint64_t) slot_chunks(m.layers[(size_t) l], fixed[(size_t) l]) * lamina::core::vmm_granularity();
        if (fit.dense + vram + (uint64_t) cells * fit.per_pos + fit.beside + fit.reserve <= free &&
            (o.expert_vram == 0 || vram <= o.expert_vram))
            return true;
        return fail("the model's %.2f GiB of experts fit neither this GPU nor the RAM: beside the %.2f "
                    "GiB of dense weights, the cells of %lld tokens and the %.1f GiB left free the GPU's %.2f GiB of "
                    "free VRAM%s hold under the %.2f GiB of them that the RAM has no room for (%.1f GiB available, "
                    "%.1f GiB of it left free: --ram-reserve-mib, %.1f GiB for the load's other buffers).  A smaller "
                    "quant of the model fits",
                    gib(fit.experts), gib(fit.dense), (long long) cells, gib(fit.reserve), gib(free),
                    o.expert_vram > 0 ? " (and --expert-cache)" : "", gib(vram), gib(avail), gib(o.ram_reserve),
                    gib(load_ram));
    }

    /// The RAM of the experts there: pinned in one piece, else in pieces as far as the driver allows (a pageable
    /// piece's uploads wait for the GPU).  LAMINA_INK_ARENA_PIN_MIB (tests): the pieces at once, at most that many MiB
    /// pinned.
    bool make_arena() {
        m.in_ram = true;
        if (m.arena_bytes == 0) return true;
        const char* const most = std::getenv("LAMINA_INK_ARENA_PIN_MIB");
        if (most == nullptr && soft(hmalloc(&m.arena, m.arena_bytes, cudaHostAllocPortable))) return true;
        std::vector<uint64_t> layer_bytes((size_t) g.n_layers);   // (the fill's order: ranked_slots)
        for (int64_t l = 0; l < g.n_layers; ++l)
            layer_bytes[(size_t) l] = (uint64_t) (g.n_expert - fixed[(size_t) l]) * m.layers[(size_t) l].stride;
        m.arena_pages = std::make_unique<ArenaPages>();
        if (!m.arena_pages->make(layer_bytes,
                                 most != nullptr ? (uint64_t) std::max(0LL, std::atoll(most)) << 20 : UINT64_MAX)) {
            err = "no memory for the experts in RAM";
            return false;
        }
        m.arena = m.arena_pages->base;
        return true;
    }

    // ---- the weights

    bool read_dense() {
        if (!L.read_ahead(dense_name, o.threads, !o.file_cache, err) || !read_embedding()) return false;
        m.out_norm = L.f32("output_norm.weight");
        m.out_query = L.f32("output_res_query.weight");
        m.head = L.mat("output.weight");
        m.head.n_out = (int) g.n_vocab;   // the padded rows are not computed
        // (a looped layer's second copy, on this card, where it runs some of the layer's visits: --layer-split-back)
        if (m.sat_dev >= 0 && m.sat_back > 0) m.twin.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (m.twin_layer(l)) dense_layer(m.twin[(size_t) l], l);
            const OnDevice dv(m.on_sat(l) ? m.sat_dev : -1);
            dense_layer(m.layers[(size_t) l], l);
        }
        L.drop_ahead();   // (its copies to the cards were synchronous)
        return true;
    }
    /// The embedding table: host memory, its rows dequantized as tokens come
    bool read_embedding() {
        size_t s = 0;
        const lamina::TensorInfo* te = L.find("token_embd.weight", &s);
        const uint64_t n = lamina::tensor_payload_bytes(*te);   // (a type ggml dequantizes: inkling2_file_problem)
        m.embd_type = (int) te->type;
        m.embd_row = (size_t) (n / (uint64_t) g.n_vocab_padded);
        m.embd.reset(new (std::nothrow) uint8_t[n]);
        if (!m.embd) {
            err = "no memory for the embedding table";
            return false;
        }
        if (!read({{gm.shard(s).path(), gm.shard(s).data_start() + te->offset, n, 0, n, 1, 0}}, m.embd.get()))
            return false;
        m.tok_norm = L.floats("token_embd_norm.weight");
        return true;
    }
    /// Layer l's dense weights as y's, on the current card
    void dense_layer(Layer& y, int64_t l) {
        const std::string p = block_prefix(l);
        y.il = (int) l;
        y.full = g.full(l);
        y.looped = g.looped(l);
        y.first = l % g.res_block == 0;
        y.nq = l == 0 ? 0 : y.full ? 3 : 1;
        y.ext = (int) (y.full ? g.rel_extent : g.n_swa);
        y.wq = L.mat(p + "attn_q.weight");
        y.wk = L.mat(p + "attn_k.weight");
        y.wv = L.mat(p + "attn_v.weight");
        y.wrel = L.mat(p + "attn_rel.weight");
        y.wgate = L.mat(p + "attn_gate.weight");
        y.wo = L.mat(p + "attn_output.weight");
        y.sink = L.f32(p + "attn_sink_proj.weight");
        y.q_scale = L.f32(p + "attn_q_clip.weight");
        y.rel_scale = L.f32(p + "attn_rel_clip.weight");
        y.rel_table = L.f32(p + "attn_rel_bias.weight");
        y.k_conv = L.f32(p + "attn_k_conv.weight");
        y.v_conv = L.f32(p + "attn_v_conv.weight");
        y.a_conv = L.f32(p + "attn_post_conv.weight");
        y.f_conv = L.f32(p + "ffn_post_conv.weight");
        if (y.full) {
            y.norm[0] = L.f32(p + "attn_q_inp_norm.weight");
            y.norm[1] = L.f32(p + "attn_k_inp_norm.weight");
            y.norm[2] = L.f32(p + "attn_v_inp_norm.weight");
            y.k_dyn = L.f32(p + "attn_k_conv_proj.weight");
            y.v_dyn = L.f32(p + "attn_v_conv_proj.weight");
        } else {
            y.norm[0] = y.norm[1] = y.norm[2] = L.f32(p + "attn_norm.weight");
        }
        if (l > 0) y.attn_query = L.f32(p + "attn_res_query.weight");
        y.ffn_query = L.f32(p + "ffn_res_query.weight");
        y.ffn_norm = L.f32(p + "ffn_norm.weight");
        y.router = L.f32(p + "ffn_gate_inp.weight");
        if (L.has(p + "exp_probs_b.bias")) y.route_bias = L.f32(p + "exp_probs_b.bias");
        if (y.looped) loop_messages(y, l);
    }
    void loop_messages(Layer& y, int64_t l) {
        const size_t N = (size_t) g.n_embd;
        std::vector<float> q((size_t) lamina::inkling2::kCtrlCount * N);
        for (int c = 0; c < lamina::inkling2::kCtrlCount; ++c) {
            const auto [name, idx] = lamina::inkling2::msg_query_at(g, l, c);
            const std::vector<float> all = L.floats(name);
            std::memcpy(q.data() + (size_t) c * N, all.data() + (size_t) idx * N, N * 4);
            y.cD[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "down"));
            y.cG[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "gain"));
            y.cF[c] = L.f32(lamina::inkling2::ctrl_name(g, l, c, "forget"));
        }
        y.msg_query = m.weights.floats(q);
    }

    /// The experts, a layer at a time through the stage: every one in a slot of its layer, or by the ranking in the
    /// slots VRAM alone holds and in RAM
    bool read_experts() {
        if (pinned.alloc(stage_max, m.sat_dev >= 0 ? cudaHostAllocPortable : cudaHostAllocDefault)) {
            stage = pinned.as<uint8_t>();
        } else {
            paged.reset(new (std::nothrow) uint8_t[stage_max]);
            stage = paged.get();
        }
        if (stage == nullptr) {
            err = "no memory to stage a layer's experts";
            return false;
        }
        std::vector<std::vector<int32_t>> by_rank((size_t) g.n_layers);   // (a layer's, in the ranking's order)
        for (const auto& [l, e] : m.ranked) by_rank[(size_t) l].push_back(e);
        uint8_t* ram = m.arena;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            Layer& y = m.layers[(size_t) l];
            std::vector<float> gu, d;
            if (!stage_layer(y, l, gu, d)) return false;
            if (m.twin_layer(l)) {   // (its copy on this card: a split has no experts in RAM)
                Layer& t = m.twin[(size_t) l];
                t.gl = y.gl;
                t.stride = y.stride;
                every_slot(t, gu, d);
            }
            const OnDevice dv(m.on_sat(l) ? m.sat_dev : -1);
            if (!m.in_ram) every_slot(y, gu, d);
            else if (!ranked_slots(y, fixed[(size_t) l], std::move(by_rank[(size_t) l]), gu, d, ram)) return false;
        }
        return true;
    }
    /// Layer l's blobs in the stage, and the scales of its experts' matrices where the layout has them (gu, d)
    bool stage_layer(const Layer& y, int64_t l, std::vector<float>& gu, std::vector<float>& d) {
        const std::string p = block_prefix(l);
        const int64_t E = g.n_expert;
        const auto run = [&](const char* name, size_t bytes, size_t at) {
            size_t s = 0;
            const lamina::TensorInfo* t = L.find(p + name, &s);
            return lamina::platform::SliceRun{
                gm.shard(s).path(), gm.shard(s).data_start() + t->offset, bytes, at, y.stride, E, 0};
        };
        if (!read({run("ffn_gate_up_exps.weight", y.gl.down_off, 0),
                   run("ffn_down_exps.weight", y.gl.bytes - y.gl.down_off, y.gl.down_off)},
                  stage))
            return false;
        // the bytes between one blob and the next: zeros (a prompt chunk's kernels read past a matrix's last row,
        // against zero activations: what they read there must be finite in the row's format)
        for (int64_t e = 0; e < E; ++e)
            std::memset(stage + (size_t) e * y.stride + y.gl.bytes, 0, y.stride - y.gl.bytes);
        if (y.gl.scale_off == 0) return true;
        const auto scales = [&](const char* name) {
            return L.has(p + name) ? L.floats(p + name) : std::vector<float>((size_t) E, 1.0f);
        };
        gu = scales("ffn_gate_up_exps.scale");
        d = scales("ffn_down_exps.scale");
        for (int64_t e = 0; e < E; ++e) {
            const float two[2] = {gu[(size_t) e], d[(size_t) e]};
            std::memcpy(stage + (size_t) e * y.stride + y.gl.scale_off, two, sizeof two);
        }
        return true;
    }
    /// x's scales and its experts' slots on the current card
    void place_slots(Layer& x, const std::vector<float>& gu, const std::vector<float>& d,
                     const std::vector<int32_t>& slot_of) {
        if (x.gl.scale_off != 0) {
            x.gu_scale = m.weights.floats(gu);
            x.d_scale = m.weights.floats(d);
        }
        x.slot_of = dalloc<int32_t>(slot_of.size());
        CK(cudaMemcpy(x.slot_of, slot_of.data(), slot_of.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    /// The stage's experts all on the current card, each in its own number's slot
    void every_slot(Layer& x, const std::vector<float>& gu, const std::vector<float>& d) {
        const size_t E = (size_t) g.n_expert;
        x.n_slots = (int) E;
        x.order.resize(E);
        std::iota(x.order.begin(), x.order.end(), 0);
        x.slot_at = x.order;
        place_slots(x, gu, d, x.order);
        x.slots = m.weights.take(E * x.stride + kWeightPad);
        CK(cudaMemcpy(x.slots, stage, E * x.stride, cudaMemcpyHostToDevice));
        CK(cudaMemset(x.slots + E * x.stride, 0, kWeightPad));
    }
    /// The stage's experts in the ranking's `order`: the first n in slots, the others' blobs at `ram`, moved past them
    bool ranked_slots(Layer& y, int n, std::vector<int32_t> order, const std::vector<float>& gu,
                      const std::vector<float>& d, uint8_t*& ram) {
        const int64_t E = g.n_expert;
        y.order = std::move(order);
        y.slot_at.assign((size_t) E, 0);
        std::vector<int32_t> slot_of((size_t) E, -1);
        for (int64_t k = 0; k < E; ++k) {
            const size_t e = (size_t) y.order[(size_t) k];
            y.slot_at[e] = (int32_t) k;
            if (k < n) slot_of[e] = (int32_t) k;
        }
        place_slots(y, gu, d, slot_of);
        y.n_slots = n;
        y.slot_vm = std::make_unique<lamina::core::VmmRange>();
        const int64_t nc = slot_chunks(y, n);
        if (!y.slot_vm->reserve((uint64_t) E * y.stride + kWeightPad) ||
            !y.slot_vm->map_range(0, nc, [] { return (lamina::core::VmmChunk) 0; })) {
            err = "no VRAM for the experts that RAM has no room for";
            return false;
        }
        y.slots = y.slot_vm->base();
        // the slots' copies queued as one submission from the stage while the others' blobs go to RAM; the stage
        // takes the next layer's experts once they landed
        std::vector<void*> to;
        std::vector<const void*> from;
        for (int64_t k = 0; k < n; ++k) {
            to.push_back(y.slots + (size_t) k * y.stride);
            from.push_back(stage + (size_t) y.order[(size_t) k] * y.stride);
        }
        const std::vector<size_t> sizes(to.size(), y.stride);
        lamina::core::Stream cs;
        if (!to.empty()) {
            if (!cs.create(cudaStreamNonBlocking)) CK(cs.refusal());
            if (!lamina::core::copy_runs(to.data(), from.data(), sizes.data(), to.size(), pinned.get() != nullptr,
                                         cs.get()))
                CK(cudaGetLastError());
        }
        y.blob_h.assign((size_t) E, nullptr);
        for (int64_t k = n; k < E; ++k, ram += y.stride) {
            const size_t e = (size_t) y.order[(size_t) k];
            std::memcpy(ram, stage + e * y.stride, y.stride);
            y.blob_h[e] = ram;
        }
        if (!to.empty()) CK(cudaStreamSynchronize(cs.get()));
        if (nc > 0)
            CK(cudaMemset(y.slots + (size_t) n * y.stride, 0,
                          (size_t) nc * lamina::core::vmm_granularity() - (size_t) n * y.stride));
        return true;
    }

    // ---- the log

    std::string where() const {
        char b[320];
        if (!m.in_ram) {
            std::snprintf(b, sizeof b, "%.2f GiB of dense weights and %.2f GiB of experts on the GPU", gib(fit.dense),
                          gib(fit.experts));
            return b;
        }
        std::string pages;   // (the arena in pieces: how much the driver pinned)
        if (m.arena_pages) {
            std::snprintf(b, sizeof b, ", %.2f GiB of it pinned in pieces", gib(m.arena_pages->pinned));
            pages = m.arena_pages->pinned > 0 ? b : ", not pinned";
        }
        const std::string alone =
            m.n_fixed > 0 ? ", the " + std::to_string(m.n_fixed) + " that RAM has no room for on the GPU alone" : "";
        std::snprintf(b, sizeof b, "%.2f GiB of dense weights on the GPU, %.2f GiB of experts in RAM%s%s (%s)",
                      gib(fit.dense), gib(m.arena_bytes), pages.c_str(), alone.c_str(), ranking.c_str());
        return b;
    }
    void say_loaded(double load_s) const {
        const long long first = (long long) g.loop_start, last = (long long) g.loop_end - 1;
        char loop[96] = "";
        if (g.n_pass > 1)
            std::snprintf(loop, sizeof loop, " (layers %lld-%lld %lld times)", first, last, (long long) g.n_pass);
        std::fprintf(stderr,
                     "lamina: Inkling 2 (%s): %lld layers, %lld applications a token%s, %lld experts a layer; %s, "
                     "loaded in %.1f s\n",
                     g.arch.c_str(), (long long) g.n_layers, (long long) g.n_visits(), loop, (long long) g.n_expert,
                     where().c_str(), load_s);
        if (m.sat_dev < 0) {
            if (m.sat_back > 0) std::fprintf(stderr, "lamina: --layer-split-back: no layer split: left out\n");
        } else if (m.sat_back == 0) {
            std::fprintf(stderr, "lamina: layers %d-%d on GPU %d: %.2f GiB of the weights\n", m.sat_lo, m.sat_hi,
                         m.sat_dev, gib(fit.sat));
        } else {
            std::fprintf(stderr,
                         "lamina: layers %d-%d on GPU %d: %.2f GiB of the weights; the loop's last %lld of its %lld "
                         "applications run on this GPU, with the weights of layers %lld-%lld a second time (%.2f "
                         "GiB)\n",
                         m.sat_lo, m.sat_hi, m.sat_dev, gib(fit.sat), (long long) m.sat_back,
                         (long long) (g.n_pass * g.core()),
                         m.sat_back >= g.core() ? first : (long long) (g.loop_end - m.sat_back), last, gib(fit.twin));
        }
    }
};

}   // namespace

bool load(const std::string& path, Model& m, const LoadOpts& o, std::string& err) {
    return ModelLoad(path, m, o, err).run();
}

namespace {

/// A drafter file's tensors by the names of the dspark GGUFs (unsloth's first layout's where the layouts differ): read
/// from such a GGUF, or from the checkpoint's mtp.safetensors by its own names (lamina/inkling2/geometry.hpp), its
/// matrices made Q8_0 as the GGUF files have them (the same bytes) and its floats the same values
struct SparkFile {
    Loader* L = nullptr;                          // a GGUF's
    lamina::SafeTensors* st = nullptr;            // else the checkpoint's file
    lamina::core::WeightArena* arena = nullptr;   // where its tensors go on the GPU (the drafter's)
    [[noreturn]] static void missing(const std::string& name) {
        std::fprintf(stderr, "lamina: missing %s\n", name.c_str());
        throw Fatal{1};
    }
    const lamina::SafeTensors::Tensor* mtp(const std::string& name) const {
        const std::string n = lamina::inkling2::mtp_tensor_name(name);
        return n.empty() ? nullptr : st->find(n);
    }
    bool has(const std::string& name) const { return L ? L->has(name) : mtp(name) != nullptr; }
    /// its shape, the innermost dimension first (the GGUF's order); empty where it has no such tensor
    std::vector<int64_t> shape(const std::string& name) const {
        if (L) {
            const lamina::TensorInfo* t = L->gm.find(name);
            return t ? std::vector<int64_t>(t->shape.begin(), t->shape.end()) : std::vector<int64_t>();
        }
        const lamina::SafeTensors::Tensor* t = mtp(name);
        return t ? std::vector<int64_t>(t->shape.rbegin(), t->shape.rend()) : std::vector<int64_t>();
    }
    std::vector<float> floats(const std::string& name) {
        if (L) return L->floats(name);
        std::vector<float> v;
        std::vector<int64_t> sh;
        if (!st->read(lamina::inkling2::mtp_tensor_name(name), v, sh)) missing(name);
        return v;
    }
    const float* f32(const std::string& name) { return arena->floats(floats(name)); }
    Mat mat(const std::string& name) {
        if (L) return L->mat(name);
        const std::vector<int64_t> sh = shape(name);
        if (sh.size() != 2 || sh[0] % 32 != 0) {
            std::fprintf(stderr, "lamina: %s is not a matrix of rows the Q8_0 blocks take\n", name.c_str());
            throw Fatal{1};
        }
        const std::vector<float> w = floats(name);
        return lamina::core::q8_0_mat(*arena, w.data(), sh[1], sh[0]);   // (~260M values for the three layers)
    }
    /// a bfloat16 tensor's bytes on the device; nullptr where it is of another type
    uint16_t* bf16(const std::string& name) {
        if (L) {
            const lamina::TensorInfo* t = nullptr;
            const uint8_t* src = L->host(name, &t);
            if (t->type != GgmlType::BF16) return nullptr;
            return reinterpret_cast<uint16_t*>(arena->copy(src, (size_t) t->elements() * 2));
        }
        const lamina::SafeTensors::Tensor* t = mtp(name);
        std::vector<uint8_t> b;
        if (t == nullptr || !st->bytes(lamina::inkling2::mtp_tensor_name(name), b)) missing(name);
        if (t->dtype != "BF16") return nullptr;
        return reinterpret_cast<uint16_t*>(arena->copy(b.data(), b.size()));
    }
};

/// A drafter's load: its sizes from either form of file, held against the kernels' and the target's, then its weights
class SparkLoad {
public:
    SparkLoad(const std::string& path, const Model& m, Spark& s, std::string& err)
        : path(path), g(m.g), s(s), err(err), mtp(lamina::inkling2::mtp_file(path)) {}

    bool run() {
        if (!(mtp ? sizes_of_checkpoint() : sizes_of_gguf())) return false;
        L = {loader.get(), mtp ? &st : nullptr, &s.weights};
        if (!fits_kernels() || !take_taps() || !read_mix() || !read_head()) return false;
        s.layers.resize((size_t) s.n_layer);
        for (int i = 0; i < s.n_layer; ++i)
            if (!read_layer(i)) return false;
        return wrong.empty() || no(wrong + " of another length");
    }

private:
    bool no(const std::string& what) {
        err = "the drafter " + path + ": " + what;
        return false;
    }
    /// The settings the checkpoint's config.json has; the sizes its tensors' shapes say
    bool sizes_of_checkpoint();
    bool sizes_of_gguf();
    bool fits_kernels();
    bool take_taps();
    bool read_mix();
    bool read_head();
    bool read_layer(int i);
    /// A vector of n floats on the device; null, and `wrong` its name, where the file's has another length
    const float* vec(const std::string& name, size_t n) {
        const std::vector<float> h = L.floats(name);
        if (h.size() != n && wrong.empty()) wrong = name;
        return h.size() == n ? s.weights.floats(h) : nullptr;
    }

    const std::string& path;
    const Geometry& g;
    Spark& s;
    std::string& err;
    const bool mtp;   ///< the checkpoint's mtp.safetensors, else a GGUF
    std::unique_ptr<lamina::GgufModel> gm;
    std::unique_ptr<Loader> loader;
    lamina::SafeTensors st;
    SparkFile L{};
    bool folded = false;             ///< mainline llama.cpp's layout
    int Vp = 0;                      ///< the Markov table's vocabulary
    std::vector<uint64_t> tl, pat;   ///< the target's states it reads; its layers with a window
    std::string wrong;               ///< the first vector of another length
};

bool SparkLoad::sizes_of_checkpoint() {
    if (!st.open(path, err)) return false;
    const SparkFile F{nullptr, &st};
    const lamina::inkling2::MtpSettings& c = lamina::inkling2::mtp_settings();
    while (F.has(block_name(s.n_layer, "attn_q.weight"))) ++s.n_layer;
    const std::vector<int64_t> q = F.shape("blk.0.attn_q.weight"), k = F.shape("blk.0.attn_k.weight"),
                               qn = F.shape("blk.0.attn_q_norm.weight"), gt = F.shape("blk.0.ffn_gate.weight"),
                               w1 = F.shape("markov_w1.weight");
    if (q.size() != 2 || k.size() != 2 || qn.size() != 1 || gt.size() != 2 || w1.size() != 2)
        return no("not the model's own DSpark in the checkpoint's form (its tensors are not there)");
    s.N = (int) q[0];
    s.D = (int) qn[0];
    s.H = s.D > 0 ? (int) (q[1] / s.D) : 0;
    s.HK = s.D > 0 ? (int) (k[1] / s.D) : 0;
    s.F = (int) gt[1];
    s.R = (int) w1[0];
    Vp = (int) w1[1];
    s.V = (int) g.n_vocab;
    s.block = (int) c.block;
    s.n_swa = (int) c.window;
    s.eps = c.eps;
    s.cap = g.softcap;
    s.rope_base = c.rope_base;
    tl = c.taps;
    pat = c.pattern;
    if (s.D != c.D || s.HK != c.HK || (int) pat.size() != s.n_layer)
        return no("heads or layers other than the checkpoint's settings say (Inkling 2 Mini's own DSpark)");
    return true;
}

bool SparkLoad::sizes_of_gguf() {
    gm = std::make_unique<lamina::GgufModel>(lamina::gguf_split_paths(path));
    const auto& f = gm->meta();
    if (const lamina::MetaValue* a = f.get("general.architecture"); a == nullptr || a->s != "dflash") {
        err = path + " is not a block drafter (general.architecture dflash, or the checkpoint's mtp.safetensors)";
        return false;
    }
    folded = lamina::inkling2::drafter_folded(f);
    auto num = [&](const char* k, double def) {
        const lamina::MetaValue* v = f.get(std::string("dflash.") + k);
        return v && v->is_num() ? v->num() : def;
    };
    s.n_layer = (int) num("block_count", 0);
    s.N = (int) num("embedding_length", 0);
    s.F = (int) num("feed_forward_length", 0);
    s.H = (int) num("attention.head_count", 0);
    s.HK = (int) num("attention.head_count_kv", 0);
    s.D = (int) num("attention.key_length", 0);
    s.R = (int) num("dspark.markov_rank", 0);
    s.block = (int) num("block_size", 0);
    s.n_swa = (int) lamina::inkling2::drafter_window(f);
    s.V = (int) num("vocab_size_unpadded", 0);
    s.eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    s.cap = (float) num("final_logit_softcapping", 0);
    s.rope_base = num("rope.freq_base", 10000.0);
    Vp = (int) num("vocab_size", 0);
    // (a file without the rank and the vocabulary's keys: markov_w1 [rank, its vocabulary] says them)
    if (const lamina::TensorInfo* t = gm->find("markov_w1.weight"); t != nullptr && t->shape.size() == 2) {
        if (s.R == 0) s.R = (int) t->shape[0];
        if (Vp == 0) Vp = (int) t->shape[1];
        if (s.V == 0) s.V = Vp;
    }
    f.numbers("dflash.target_layers", &tl);
    f.numbers("dflash.attention.sliding_window_pattern", &pat);
    for (const char* k : {"dflash.attention.causal", "dflash.sample_from_anchor"})
        if (const lamina::MetaValue* v = f.get(k); v && v->u != 0) return no(std::string(k) + " set");
    loader.reset(new Loader(*gm, s.weights));
    return true;
}

bool SparkLoad::fits_kernels() {
    if (s.R != ik::kMarkovRank || !L.has("markov_w1.weight"))
        return no("no Markov head of rank 256 (the model's own DSpark has one)");
    if (s.block != kMaxT)
        return no("a block of " + std::to_string(s.block) + " rows, where the kernels take " + std::to_string(kMaxT));
    if (s.N != g.n_embd || s.V != g.n_vocab || Vp < s.V)
        return no("another model's (its rows or its vocabulary are not this model's)");
    if (s.D != ik::kHeadDim || s.HK <= 0 || s.H % s.HK != 0 || s.H / s.HK > ik::kQH || s.H * s.D % 256 != 0)
        return no("heads the kernels do not take");
    if (s.n_layer < 1 || s.n_layer > 3 || (int) pat.size() != s.n_layer || s.n_swa <= 0 || s.F % 32 != 0 ||
        !(s.cap > 0))
        return no("layers the kernels do not take");
    return true;
}

/// The target's states it reads, in order
bool SparkLoad::take_taps() {
    if (tl.size() < 2 || tl.size() > 4 || (int64_t) tl.back() != g.n_visits())
        return no("states of the target this path does not tap");
    for (size_t i = 0; i < tl.size(); ++i) {
        if (i > 0 && tl[i] <= tl[i - 1]) return no("states of the target out of order");
        s.taps.push_back((int) tl[i]);
    }
    return true;
}

/// The mix of the target's states, a row a layer, then the head's
bool SparkLoad::read_mix() {
    const size_t nt = s.taps.size();
    s.fuse.resize(nt * (size_t) (s.n_layer + 1));
    if (folded) {   // each row of the mix (a layer's, then the head's) softmaxed, a tensor each
        for (int r = 0; r <= s.n_layer; ++r) {
            const std::vector<float> w =
                L.floats(r < s.n_layer ? block_name(r, "ctx_mix.weight") : "markov_ctx_mix.weight");
            if (w.size() != nt) return no("a mix of the target's states of another shape");
            std::copy(w.begin(), w.end(), s.fuse.begin() + (ptrdiff_t) ((size_t) r * nt));
        }
    } else {   // each row of the mix: the softmax of its weights
        const std::vector<float> w = L.floats("dspark_fuse.weight");
        if (w.size() != s.fuse.size()) return no("a mix of the target's states of another shape");
        for (int r = 0; r <= s.n_layer; ++r) {
            double mx = -1e30, sum = 0;
            for (size_t k = 0; k < nt; ++k) mx = std::max(mx, (double) w[(size_t) r * nt + k]);
            for (size_t k = 0; k < nt; ++k) sum += std::exp((double) w[(size_t) r * nt + k] - mx);
            for (size_t k = 0; k < nt; ++k)
                s.fuse[(size_t) r * nt + k] = (float) (std::exp((double) w[(size_t) r * nt + k] - mx) / sum);
        }
    }
    return true;
}

/// What stands outside its layers: the mask rows, the norms, the head
bool SparkLoad::read_head() {
    s.out_norm = vec("output_norm.weight", (size_t) s.N);
    {   // a masked row's input: one row for all, or a row each [block - 1][N]
        const std::vector<float> w = L.floats("mask_embd.weight");
        if (w.size() != (size_t) s.N && w.size() != (size_t) s.N * (size_t) (s.block - 1))
            return no("a mask embedding of another shape");
        s.mask_rows = (int) (w.size() / (size_t) s.N);
        s.mask = s.weights.floats(w);
    }
    s.rnn_norm = vec(folded ? "markov_ctx_norm.weight" : "dspark_norm.weight", (size_t) s.N);
    s.joint_b = vec("joint_proj.bias", (size_t) 3 * s.R);
    {
        const std::vector<int64_t> t = L.shape("joint_proj.weight");
        if (t.size() != 2 || t[0] != 2 * s.R + 2 * s.N || t[1] != 3 * s.R)
            return no("a head projection of another shape");
        s.joint_w = L.f32("joint_proj.weight");
    }
    if (folded) {   // the head's product as the file folds it: markov_w2 [R -> V], its bias [V]
        const std::vector<int64_t> t = L.shape("markov_w2.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != s.V) return no("a folded head of another shape");
        s.w2 = L.floats("markov_w2.weight");
        s.w2_bias = L.floats("markov_w2.bias");
        if (s.w2_bias.size() != (size_t) s.V) return no("a folded head's bias of another length");
    } else {   // hidden_out [R -> N] by columns, its bias after them
        const std::vector<int64_t> t = L.shape("dspark_hidden_out.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != s.N) return no("a head output of another shape");
        const std::vector<float> w = L.floats("dspark_hidden_out.weight"), b = L.floats("dspark_hidden_out.bias");
        if (b.size() != (size_t) s.N) return no("a head output's bias of another length");
        s.hidden_cols.resize((size_t) (s.R + 1) * s.N);
        for (int o = 0; o < s.N; ++o) {
            for (int r = 0; r < s.R; ++r) s.hidden_cols[(size_t) r * s.N + o] = w[(size_t) o * s.R + r];
            s.hidden_cols[(size_t) s.R * s.N + o] = b[(size_t) o];
        }
    }
    {
        const std::vector<int64_t> t = L.shape("markov_w1.weight");
        if (t.size() != 2 || t[0] != s.R || t[1] != Vp || (s.w1 = L.bf16("markov_w1.weight")) == nullptr)
            return no("a Markov table that is not [rank, vocabulary] bfloat16");
    }
    return true;
}

bool SparkLoad::read_layer(int i) {
    SparkLayer& y = s.layers[(size_t) i];
    const std::string b = block_prefix(i);
    y.window = pat[(size_t) i] != 0;
    y.wq = L.mat(b + "attn_q.weight");
    y.wk = L.mat(b + "attn_k.weight");
    y.wv = L.mat(b + "attn_v.weight");
    y.wo = L.mat(b + "attn_output.weight");
    y.wk_ctx = L.mat(b + "attn_k_ctx.weight");
    y.wv_ctx = L.mat(b + "attn_v_ctx.weight");
    y.gate = L.mat(b + "ffn_gate.weight");
    y.up = L.mat(b + "ffn_up.weight");
    y.down = L.mat(b + "ffn_down.weight");
    const int Q = s.H * s.D, KV = s.HK * s.D;
    for (const Mat* W : {&y.wq, &y.wk, &y.wv, &y.wk_ctx, &y.wv_ctx, &y.gate, &y.up})
        if (W->n_in != s.N) return no("a layer's matrices of another shape");
    if (y.wq.n_out != Q || y.wk.n_out != KV || y.wv.n_out != KV || y.wo.n_in != Q || y.wo.n_out != s.N ||
        y.wk_ctx.n_out != KV || y.wv_ctx.n_out != KV || y.gate.n_out != s.F || y.up.n_out != s.F ||
        y.down.n_in != s.F || y.down.n_out != s.N)
        return no("a layer's matrices of another shape");
    for (const Mat* W : {&y.wk_ctx, &y.wv_ctx})
        if (W->type != GgmlType::BF16 && !(MMQ::built() && MMQ::dense_fits(W->type, W->n_out)))
            return no("context projections in a format a prompt chunk's kernels do not read");
    y.attn_norm = vec(b + "attn_norm.weight", (size_t) s.N);
    y.ffn_norm = vec(b + "ffn_norm.weight", (size_t) s.N);
    y.ctx_norm = vec(b + (folded ? "ctx_norm.weight" : "dflare_norm.weight"), (size_t) s.N);
    y.q_norm = vec(b + "attn_q_norm.weight", (size_t) s.D);
    y.k_norm = vec(b + "attn_k_norm.weight", (size_t) s.D);
    y.k_ctx_norm = vec(b + "attn_k_ctx_norm.weight", (size_t) s.D);
    return true;
}

}   // namespace

bool load_spark(const std::string& path, const Model& m, Spark& s, std::string& err) {
    const auto t0 = Clock::now();
    const uint64_t before = free_vram();
    if (!SparkLoad(path, m, s, err).run()) return false;
    s.gib = gib(before - free_vram());
    s.load_s = ms_since(t0) / 1000.0;
    return true;
}

}   // namespace lamina::inkling2
