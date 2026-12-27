// src/qwen35/q36_engine.hpp - lamina-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe) and
// Qwen3.8-27B (qwen35: the same layers with a dense FFN in place of the experts).  A driver of its own beside
// Flash-Next's (generate/verify/prefill stay untouched, so Flash-Next's outputs cannot move), built from Lamina's
// kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, causal; a prompt chunk as FP16 GEMMs, a
//     decode window as flash-decoding over 256-cell chunks (a KV head's query heads and the window's rows read each
//     K / V tile once) with a log-sum-exp merge;
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (lamina's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS or --tokens-file F
// [--n N] [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
// The engine's class: q36_engine.cpp holds its host methods, q36_engine.cu the ones that launch kernels (it alone
// includes the kernel headers); the model and its loading: q36_model.hpp, q36_load.cpp; the protocol and the
// command line: q36_serve.cpp.
#pragma once

#include "q36_model.hpp"
#include "q36_types.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/draft_head.hpp"
#include "lamina/core/draft_tail.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/graph_branches.hpp"
#include "lamina/core/kv_spans.hpp"
#include "lamina/core/last_used.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/pass_hand.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/ram_experts.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/session_rows.hpp"
#include "lamina/core/token_stage.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/gemm.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/prefill/products.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/qwen35/engine.hpp"
#include "lamina/spec/draft_vocab.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace lamina::qwen35 {

namespace K = lamina::kernels;
namespace MMQ = lamina::prefill::mmq;
namespace proto = lamina::program::proto;
using lamina::GgmlType;
using lamina::kGiB;
using lamina::kMiB;
using lamina::kQ8_1Bytes;

#define CK(x) LAMINA_CK(x)
using lamina::core::dfree;
using lamina::core::dmalloc;
using lamina::core::dzero;
using lamina::core::event_new;
using lamina::core::Fatal;
using lamina::core::heap_new;
using lamina::core::hmalloc;
using lamina::core::soft;
using lamina::core::stream_new;

using Clock = std::chrono::steady_clock;
using lamina::core::ms_since;

// ------------------------------------------------------------------------------------------------ the engine

using lamina::program::ImageCells;

struct Engine {
    using SessionRows = lamina::core::SessionRows;
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    /// Cells holding a processed token: the current session's
    int64_t& pos() { return now().pos; }
    int64_t pos() const { return now().pos; }
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *sg, *su, *shh,
        *sy, *sgate, *ewts, *logits;
    float* eparts = nullptr;   // [tmax][top_k][N] the routed experts' rows
    float* hmain = nullptr;    // [tmax][N] the main model's final normed hidden of each row: the last stage's
    void *q8, *xq;
    void* escr = nullptr;   // the routed experts' scratch (native_expert_grouped)
    // a window's q8_1 rows of xq and q8 interleaved (native_mmvq_il, 2-8 rows), each flag whether its copy is the
    // buffer's rows; il_mode (LAMINA_Q36_IL): 0 native_mmvq, 1 the interleaved kernels (bitwise native_mmvq), 2 and
    // the tensor-core ones where their table takes the matrix (to float rounding); il_quant: quant() writes the copy
    // with the rows (the model has K-quant projections, which take it from 2 or 3 rows), else it is made on first use
    void *xq_il = nullptr, *q8_il = nullptr;
    bool xq_il_ok = false, q8_il_ok = false, il_quant = false;
    const int il_mode = !std::getenv("LAMINA_Q36_IL")                          ? 2
                        : std::string(std::getenv("LAMINA_Q36_IL")) == "exact" ? 1
                        : std::atoi(std::getenv("LAMINA_Q36_IL"))              ? 2
                                                                               : 0;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    /// hpin's words: a step's token and position, its pick, the most rows an expert of a chunk has, the rotary offset
    enum Pinned { kPinToken, kPinPos, kPinPick, kPinMaxRows, kPinDelta, kPinWords };
    int32_t* hpin = nullptr;   // pinned staging
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // the decode attention's partials: att_rows query rows x n_chunk chunks
    // the prompt attention's parts (q36a::parts_for): the blocks the device runs at once, and the scratch of their
    // outputs, a buffer the layer leaves free while its attention runs (the experts' rows, or the dense FFN's)
    int fa_slots = 0;
    float* fa_scratch = nullptr;
    size_t fa_scratch_n = 0;   // floats
    // a window's (T <= kVerify) GDN inputs of every row per layer, kept for the commit: parts of `win_block`, of
    // `win_floats`.  On a layer split's stages but the last the next window begins before that: `win_passes` has those
    // of each one under way (put_aside)
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    float *win_block = nullptr, *win_passes = nullptr;
    size_t win_floats = 0;
    lamina::program::HeadSampler sampler{kVerify};   // a sampled request's picks from the head's rows (the last
                                                     // stage's)
    // the MTP block (when loaded, on the last stage); mtp_h: [tmax][N] the hidden state before each of its rows
    float *mtp_cat = nullptr, *mtp_h = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    int32_t* hpick = nullptr;   // [kVerify] a step's drafts of its sessions, pinned, and their probabilities
    float* hprob = nullptr;
    // the captured graphs, each by what its kernels depend on (graph_of); a window's takes some 3 MiB of VRAM
    enum class Graph { step, window, commit, draft };
    static constexpr size_t kGraphs = 48;
    lamina::core::LastUsed<std::vector<int>, cudaGraphExec_t> graphs{kGraphs};
    cudaGraphExec_t& graph_of(Graph what, std::vector<int> shape);
    // ---- LoRA adapters (Model::loras): the pass's rows' scales on this stage's GPU, the A stage's partials and t
    int n_ad = 0;
    bool lora_live = false;                                      // a row of the pass uses an adapter
                                                                 // (the LoRA graphs, lora_site runs)
    float* d_lscale = nullptr;                                   // [kVerify][n_ad] each row's scale of each adapter
    std::vector<float> h_lscale;                                 // what d_lscale holds
    float *l_part = nullptr, *l_t = nullptr, *l_dab = nullptr;   // the A stage's partials, a
                                                                 // prompt GEMM's t, the GDN deltas
    std::vector<float> lora_default;                             // stage 0: a request's scales when it
                                                                 // names none (--lora's, --lora-scaled's)
    // ---- the prompt's products: the GEMMs and their scratch, the F32 projections' split-K partials, the MMQ
    // experts, a chunk's projection input; the graphs' switch
    lamina::prefill::Gemm gemm;
    lamina::kernels::GemmScratch gscratch;   // the prompt products' scratch (a K split's partial sums)
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;   // the partials of an F32 projection's K split: [parts][rows][outputs]
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int32_t* rrel = nullptr;   // a part's bounds (MMQ::Context::run_part)
    int64_t ident_rows = 0;    // ident's entries: a chunk's rows and what a launch reads past them
    void *mq_x = nullptr, *mq_hq = nullptr;
    // a prompt chunk's projection input (prep), converted on first use (apply): to q8_1 for MMQ (mq_dx, in the image
    // layout pq, MMQ::ds_layout; -1: not yet) or to the GEMMs' halves (x16, in the type p16: F16, BF16; -1: not yet)
    const float* px = nullptr;
    int pn = 0, pq = -1, p16 = -1;
    void* mq_dx = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    // a chunk's BF16 experts (experts_bf16): their rows' halves, the sorted entries' bounds on the host
    bool bf16_experts = false;
    uint16_t* ex16 = nullptr;
    int32_t* h_bounds = nullptr;
    __half* x16 = nullptr;   // (null: no product of the stage reads halves)
    bool use_graph = true;
    // ---- the layer split (--second-gpu): this stage runs layers [l0, l1) on GPU `dev`; nxt is the next stage (null:
    // this one ends the model - the head, the MTP block, the logits), lst the last; stage 0 drives them all
    int dev = 0;
    size_t l0 = 0, l1 = 0;
    /// This one's number
    int stage() const { return (int) (std::find(m->stage_end.begin(), m->stage_end.end(), l1) - m->stage_end.begin()); }
    Engine* nxt = nullptr;
    Engine* lst = this;
    bool split = false;
    cudaEvent_t ev_hand = nullptr;   // this stage's layers done: the next stage copies x
    // a later stage's two inputs of prompt chunks (pass_chunk): the stage before fills one while this one runs the
    // other; the stage before's ev_out: filled, this one's ev_free: copied into x (each recorded on its own GPU)
    float* x_in[2] = {nullptr, nullptr};
    cudaEvent_t ev_out[2] = {nullptr, nullptr}, ev_free[2] = {nullptr, nullptr};
    // A prompt's first chunk runs on the stages before the slowest one alone; where that one comes later, the first
    // chunks are small and grow, so it starts sooner and never waits: each chunk at most g times the one before (g: the
    // slowest stage's time over the slowest's before it, in steps of 1 / kRampSteps, so that starts whose times differ
    // a little read a prompt in the same chunks and write the same text), in whole tiles, up to tmax, from the smallest
    // chunk that grows by a tile (kRampFirst at least: a smaller first chunk was no faster).  ramp[i]: chunk i's rows
    // (past its end, and when empty: tmax) - plan_ramp, from the stages' times of the warm-up's second chunk (ev_tb,
    // ev_te: recorded while `timing`).
    static constexpr int kRampTile = 128;   // the prompt GEMMs' widest tile
    static constexpr int kRampFirst = 2 * kRampTile;
    static constexpr double kRampSteps = 4;
    std::vector<int> ramp;   // stage 0's
    cudaEvent_t ev_tb = nullptr, ev_te = nullptr;
    bool timing = false;                            // stage 0's
    void plan_ramp(const std::vector<float>& ms);   // from each stage's ms of one chunk
    void time_stages(std::vector<float>& ms);       // the last chunk's, where they are less than ms has
    void say_ramp(const std::vector<float>& ms) const;
    // ---- the conversation cache's checkpoints: the state's image and the marks inside a chunk
    // The conversation cache's checkpoints leave through an image of the recurrent state on this stage's GPU (`snap`,
    // state_bytes_own: each GDN layer's conv history and state, then hlast): written as a chunk passes row snap_row
    // (layer(): the state after the chunk's first snap_row rows) or from the state a chunk leaves (snap_state), then
    // copied to the cache's pinned buffer on a stream of its own (st_snap), behind the chunk and its hand-off to the
    // next stage, so neither the prompt's next chunk nor the first decode steps wait for the copy.  The image is free
    // again when that copy has landed (ev_landed).  A prompt's end has an image of its own (snap_end): its checkpoint
    // comes right behind the turn's, whose copy is then on its way.
    // A buffer of the cache's that is not pinned takes the images through `snap_via`, a pinned one of the engine's
    // (stage 0's, state_bytes; [1]: the prompt's end): a copy to pageable memory would wait for the stage's stream
    // on the host.  snap_flush copies it over once the request has answered (or before the next image needs it).
    uint8_t* snap = nullptr;
    uint8_t* snap_end = nullptr;
    uint8_t* snap_via[2] = {nullptr, nullptr};   // stage 0's
    uint8_t* snap_to[2] = {nullptr, nullptr};    // the cache's buffer snap_via's contents belong in (null: none waits)
    std::vector<size_t> snap_at;                 // per layer: where its part of the image starts (the GDN layers')
    int snap_row = 0;                            // the chunk being queued takes a checkpoint
                                                 // after this many of its rows (0: none)
    cudaStream_t st_snap = nullptr;
    cudaEvent_t ev_snap = nullptr, ev_landed = nullptr, ev_landed_end = nullptr;
    // The checkpoints inside a chunk after the image's (`marks`, rows ascending): layer() copies each GDN layer's part
    // of every one - its conv history and state as the chunk passes that row - into the next of kRingSlots device
    // buffers (`ring`), which goes out to the checkpoint's pinned buffer on st_snap: the state changes on right after,
    // and nothing waits for the copy to the host but that device buffer's next use.  Once the chunk is done, mark_tails
    // sends the rest of each one - hlast's part, the hidden state of the row before (the last stage's), and the image's
    // word that says it holds no output (0 from the allocation on) - through `tail`.  So a chunk takes kMaxMarks
    // more.  (The image takes the first, whose copy waits for the chunk's end: one checkpoint alone puts no copy to the
    // host between the layers.  A buffer's next use is a layer on.)
    static constexpr int kRingSlots = 2, kMaxMarks = 8;
    struct Mark {
        int row = 0;               // the state after the chunk's first `row` rows ...
        uint8_t* host = nullptr;   // ... into this pinned buffer of state_bytes() (`marks`: this stage's part of it)
        uint8_t* buf = nullptr;    // (`marks`: the buffer, the first stage's part)
    };
    std::vector<Mark> marks;                  // the chunk being queued's
    std::vector<const uint8_t*> marks_lost;   // the buffers of those a copy of whose parts could not be queued
    /// The checkpoint inside a chunk into `buf` lacks a part (a copy of one could not be queued): the caller keeps
    /// none
    bool mark_lost(const void* buf);
    uint8_t* ring = nullptr;
    uint8_t* tail = nullptr;   // kMaxMarks of tail_slot bytes: hlast's part, then the word
    size_t ring_slot = 0, tail_slot = 0;
    int ring_next = 0;
    bool ring_used[kRingSlots] = {}, tail_used = false;
    cudaEvent_t ev_ring_in = nullptr, ev_ring_free[kRingSlots] = {}, ev_tail_free = nullptr;
    // ---- a stage's GPU and positions, the rows a picture gives it
    void on() const;
    template <class F> void for_each(F f) {   // every stage on its GPU, then this one's GPU again
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            f(*e);
        }
        on();
    }
    void sync_all();
    /// every stage's position on its device (pos0)
    void put_pos(int64_t p);
    void advance(int64_t n);
    int mtp_d = 0;   // the MTP block's drafts a window (0: none)

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their windows' rows share passes (window).
    struct Sess {
        std::vector<float*> conv, S;   // a layer's (null: an attention layer's, another stage's)
        std::vector<__half*> kc, vc;   // an attention layer's, FP16 or q8_0 rows; the MTP block's at index n_layers
        float* hlast = nullptr;        // [N] the last processed position's normed hidden (zeros before the first)
        int64_t pos = 0;
        int32_t rdelta = 0;                      // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;               // the tokens whose state it holds (cell i = live[i])
        std::vector<ImageCells::Picture> imgs;   // the pictures among them
        std::vector<float> lora;                 // the adapters' scales its state was read with (its request's)
        uint64_t used = 0;                       // when it was last used (the LRU pick)
        // the MTP block has yet to read the drafts the last window kept: the tokens (stage 0's) and the main model's
        // hidden state before each (the last stage's, [kVerify][N]); then hlast's
        std::vector<int32_t> unread;
        float* seeds = nullptr;
        lamina::spec::DraftVocab vocab;   // the draft head's vocabulary for its text (stage 0's)
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    Sess& now() { return sess[(size_t) cur]; }   // the current session (select)
    const Sess& now() const { return sess[(size_t) cur]; }
    uint64_t use_clock = 0;
    // device tables for a window's rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr;
    __half **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    /// The words of a window's rows on the device, kVerify of each: a row's token, cell, session and rotary offset, and
    /// of each session's rows, which the GDN layers run in sequence, the session, the first one and their number
    enum RowWord { kToken, kCell, kSession, kDelta, kGroupSession, kGroupFirst, kGroupRows, kRowWords };
    int32_t *d_rows = nullptr, *d_kept = nullptr;      // (behind an unused word) a window's; those of the rows it keeps
    lamina::core::TokenStage rows_stage, kept_stage;   // their pinned staging
    static int32_t* words(int32_t* d, RowWord w) { return d + 1 + (size_t) w * kVerify; }
    std::vector<int> groups;   // the window under way: each session's rows (none: the forward
                               // is of the current session's consecutive cells)
    bool in_window() const { return !groups.empty(); }
    // pictures (--vision): a request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;             // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;     // set for a forward over prompt cells that need it, else null
    const ImageCells* img_now = nullptr;   // set for a forward with cells of a picture's, else null
    int32_t* d_delta = nullptr;            // device scalar: the current session's rotary offset (decode graphs read it)

    // ---- the layers whose experts do not all fit in VRAM: the others in RAM, computed by the CPU or brought over the
    // link (by layer index, the MTP block's at n_layers)
    lamina::core::RamExperts ram;
    /// Every main layer's experts are in VRAM (the MTP block's may not be)
    bool main_in_vram = true;

    void alloc_session(Sess& ss) const;

    /// `i` is the current session: a forward's state, cache and position are its
    void select(int i);
    void select_own(int i);
    void load_cur();
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta_own(int32_t d);

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false,
              bool snapshots = false);

    /// init's activations of a prompt chunk's rows (tmax), their q8_1 and FP16 images, the split-K partials
    void make_activations();

    /// init's MMQ: the prompt's experts on it where every layer's types and widths take it (use_mmq), its context
    void setup_mmq();

    /// init's GEMMs: their scratch for the widest product, their workspace
    void make_gemm();

    /// init's routed entries' grouping, the tokens and positions, the argmax's partials, the pinned words
    void make_grouping();

    /// init's attention: its kernels' shared memory, the decode's split-K partials
    void make_attention();

    /// init's windows' GDN inputs (one set, whichever sessions run, and one a window under way: win_passes)
    void make_window_gdn();

    /// init's MTP block's buffers
    void make_mtp();

    /// init's sessions (each one's caches and recurrent state, checked against the VRAM first), the adapters'
    /// rows, the windows' tables
    void make_sessions();

    /// init's image of a checkpoint for the conversation cache (the session's that reads a prompt), its ring and
    /// tails
    void make_snapshots();

    /// The recurrent state and the cache to a fresh sequence.
    void reset();
    void reset_own();

    /// y [T][n_out] = W x [T][n_in]
    void mm(const Mat& w, const float* xin, float* out, int T);
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// an FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T);
    /// ... a prompt chunk's split over its inputs so that about 128 blocks run: `n` parts of `width` inputs, a thread
    /// computing `rows` rows (4 for the 256-wide router, 1 for the narrow ones)
    struct KSplit {
        int n = 1, width = 0, rows = 1;
    };
    static KSplit split_inputs(int n_in, int n_out, int T);
    /// The most floats f32mm's partials take at a prompt chunk
    size_t split_floats() const;
    /// A prompt chunk's product of w runs on the tensor cores over halves (MMQ does not take it)
    bool on_gemm(const Mat& w) const;

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections on llama.cpp's MMQ where it has the weight
    /// type (int8 tensor cores, the activations rounded to q8_1, as llama.cpp's prompt path does: the Q8_0 matrices of
    /// unsloth's files), else as GEMMs (prefill::Gemm::native: the GGUF blocks dequantized to FP16, the activations
    /// FP16); a decode batch on the native MMVQ (q8_1 activations).  F16, BF16 and F32 matrices read the activations'
    /// floats in a batch and halves of their type in a chunk (prefill::float_window, float_chunk).
    static constexpr int kGemmT = 8;
    static_assert(kVerify <= kGemmT, "a window's rows are a decode batch");
    void prep(const float* xin, int n, int T, void* xq81);
    /// `xin`: a batch's floats, `xq81` their q8_1 image; a chunk's are prep's
    void apply(const Mat& w, const float* xin, const void* xq81, float* out, int T);
    void image16(bool bf16, int T);
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x; xq's and
    /// q8's with their interleaved copy for 2-8 rows where il_quant.
    void quant(const float* xin, int n, int T, void* xq81);
    bool* il_ok(const void* p) { return p == xq ? &xq_il_ok : p == q8 ? &q8_il_ok : nullptr; }
    void* il_buf(const void* p) { return p == xq ? xq_il : p == q8 ? q8_il : nullptr; }
    /// A kernel wrote new q8_1 rows into xq or q8: the interleaved copy is not theirs (mmq makes it when it is read).
    void il_stale(const void* p);
    /// Whether a window of T rows takes matrix `w` on native_mmvq_il: where that is the faster on the RTX 3090
    /// (mmvq_il_parity --bench27, Qwen3.8-27B's shapes): Q6_K from 2 rows, Q4_K / Q5_K / IQ4_XS from 3, Q8_0 from 4,
    /// another format where the call has kernels of its own.
    static bool il_pays(const Mat& w, int T);
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (tests/kernels/q36k_parity.cu)
    bool fast_k = std::getenv("LAMINA_Q36_OLD_KERNELS") == nullptr;
    /// the compiled shape whose GDN the model's is (core::gdn_shape): a prompt chunk's recurrence runs chunkwise on its
    /// kernel (prefill::gdn_scan); -1, a GDN of no compiled shape: column-split (k_gdn_seq_cols)
    int gdn_sh = -1;
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input
    // h is already quantized in xq (the end of the layer before), xq_post = the FFN's input h is (the mixer's end)
    bool xq_ready = false, xq_post = false;
    void prep_in(int T);
    /// The FFN's input h quantized in xq, unless the norm wrote it
    void prep_post(int T);
    void add_rms_post(const Layer& L, int T);
    /// The write `wr` into the residual, the control vector `cv` (null: none; then `wr` may be null: written before)
    /// and the norm `wn` into `hout` (null: none) for T rows; whether xq holds hout's image too (a window's, into h)
    bool row_end(const float* wr, const float* cv, const float* wn, float* hout, int T);
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in
    /// logits_r. `slot_of`: the experts' cells on the card (null: every expert in its own).  Returns false when the old
    /// kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld);
    /// It takes a batch of T rows: rows of 257 logits, the shared expert's gate last, are for it alone
    bool routes_grouped(int T) const;
    /// The entries `picks` of T rows grouped per expert (expert_groups.cuh: the rank or the serial form), the blobs at
    /// `blobs`; with `cell` those alone of the experts that have one there.
    void group_entries(const Layer& L, const uint8_t* blobs, const int32_t* cell, const int32_t* picks, int T);
    /// The routed experts of the rows [r0, r0 + T) grouped on the card, into eparts: but those the CPU computes
    void expert_rows(const Layer& L, int li, int r0, int T);
    /// ... of a prompt chunk's T rows on MMQ, into eparts by sorted entry (rinv: entry -> its row)
    void experts_mmq(const Layer& L, int li, int T);
    /// ... its products of a layer with BF16 down rows, the experts [first, first + n) with the first one's blob at
    /// `w`: `gu`'s on MMQ or, in BF16 too, on the tensor cores as down's are
    void experts_bf16(const Layer& L, const uint8_t* w, int first, int n, const MMQ::Product& gu,
                      const MMQ::Context::Act& act);
    /// The MoE block's end (k_moe_out) for T rows, with the layer's control vector `cv` (null: none).
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate_in, const float* wn, float* hout,
                 int sgs, const float* cv);
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* xq81, float* out, int T);
    /// Whether mmq reads the interleaved copy of T rows for `w`
    bool on_il(const Mat& w, const void* xq81, int T);
    /// That copy, where one of `ws` reads it: before their products run at once
    void il_ready(const void* xq81, std::initializer_list<const Mat*> ws, int T);
    struct Product {
        const Mat& w;
        float* out;
    };
    /// apply() for each of `ps` over one input, at once in a captured window
    void products(const float* xin, const void* xq81, int T, std::initializer_list<Product> ps);
    lamina::core::GraphBranches branches;   // a captured window's independent products

    // ---- LoRA adapters
    /// This stage's scales of the pass's rows, their sessions' (`of`); lora_live when a row uses an adapter.  Before
    /// the pass (a table that changed is an upload, not a graph's node).
    void lora_rows(const std::vector<SessionRows>& of);
    /// The current session's scales from here on, on every stage
    void set_scales(const std::vector<float>& scales);
    /// one product of a site: its pairs (null: none) and its output [T][ld] (its first n columns)
    struct LoraOut {
        const LoraMat* lm;
        float* y;
        int ld, n;
    };
    /// The adapters of a site - up to three products that read one input, x [T][ldx] of n_in (with u: SwiGLU(x, u), the
    /// down product's decode input) - added into the products' outputs, after them: a decode batch's launch pairs (the
    /// A stage, then the B stage), a prompt chunk's GEMMs.  `assign` (decode only): the outputs take the sum alone,
    /// zeros where no pair is (the GDN alpha / beta deltas).  `row`: the pass's row x's first one is (its scales).
    /// Nothing without an adapter in the pass.
    void lora_site(const float* xin, const float* u, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs,
                   bool assign = false, int row = 0);
    /// A prompt chunk's pairs as GEMMs (FP32 sums): t = A x per pair, then out += s B t; the scales of the table's
    /// first row (a prompt is one request's: every row holds them).
    void lora_gemms(const float* xin, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs);

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids).  A
    /// window's rows have their sessions' cells and leave the GDN states as they are (commit).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, const float* wn,
               float* hout);
    /// The GDN mixer of a layer without attention: the projections with their LoRA sites, the convolution and the
    /// delta rule's state step (a window's sessions each on its own state, read alone), the gated norm and the output
    /// product
    void mixer_gdn(const Layer& L, size_t li, int T);
    /// Its decay `al` and rate `be` of T rows, with their LoRA sites
    void gdn_rates(const Layer& L, int T, float* al, float* be);
    /// The attention of an attention layer: q, k and v with their LoRA sites, the rope and the cells' store, the
    /// scores over the cells (a prompt chunk's FP16 GEMMs, a decode window's flash-decoding), the output product
    void mixer_attention(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode);
    /// The routed experts and the shared expert after the mixer: the router (the shared expert's gate in its product
    /// where one takes both), the experts on MMQ for a prompt chunk or grouped on the device,
    /// the shared expert, then the combine with the residual add and the next norm (`wn`, `hout`)
    void ffn_moe(const Layer& L, size_t li, int T, const float* wn, float* hout);

    /// A qwen35 layer's dense FFN over h: x += down(silu(gate . h) * (up . h)), then h = rms(x) * wn (none: a stage's
    /// last layer hands x over).
    void dense_ffn(const Layer& L, int T, const float* wn, float* hout);
    /// sy = wd(silu(wg . h) * (wu . h)) of `width` hidden values, with its LoRA sites: the dense FFN, the shared expert
    void glu(const Mat& wg, const Mat& wu, const Mat& wd, int width, int T);

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).
    void forward(int T, int64_t p0, int heads, bool graph_mode);
    /// The main model over the current session's rows, on every stage (one stage: its forward): each stage's layers -
    /// in its decode step's graph when `graph` - then the residual x copied to the next stage's GPU.
    void pass(bool graph, int T, int64_t p0, int heads) {
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            e->lora_rows({{e->cur, 0, kVerify, 0}});
            auto body = [&] { e->forward(T, p0, heads, graph && e->use_graph); };
            if (graph) e->graph_run(e->graph_of(Graph::step, {e->cur}), e->main_layers(T), body);
            else body();
            if (e->nxt != nullptr) {
                CK(cudaEventRecord(e->ev_hand, e->st));
                e->nxt->on();
                CK(cudaStreamWaitEvent(e->nxt->st, e->ev_hand, 0));
                CK(cudaMemcpyPeerAsync(e->nxt->x, e->nxt->dev, e->x, e->dev, (size_t) T * m->g.n_embd * 4, e->nxt->st));
            }
        }
        on();
    }
    /// A prompt chunk over every stage, nothing waited for on the host: each stage's layers, then the residual into the
    /// next stage's input `slot` (chunks alternate the two), which that stage copies into x before its layers - so a
    /// stage runs the next chunk while the one after it runs this one.
    void pass_chunk(int T, int64_t p0, int heads, int slot);
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk, int row = 0);

    /// The draft head: the MTP block's pick over --draft-vocab's subset of the vocabulary (its head on the last stage)
    /// or, as each session's text has it (Sess::vocab), over the whole of it
    lamina::spec::DraftVocab vocab;
    lamina::core::DraftHead draft_head;   // the subset's rows through a 2-bit copy, on the last stage; not on:
    Mat dtail;                            // its product, with the special tokens' rows past vocab.n (d null: none)
    int32_t* draft_ids = nullptr;         // dtail's tokens
    /// The subset's head on the last stage: the 2-bit copy where the card holds it and no adapter changes the head,
    /// else the special tokens' rows gathered
    void draft_subset();
    bool draft_copy();
    // --spec-min-p: a draft whose probability under the draft head (p_draft, from head_draft) is below this ends the
    // step's drafts before it (0: every step makes --drafts-per-step drafts)
    float draft_min_p = 0.f;
    float* p_draft = nullptr;
    /// ... after the block's output of the pass's row `row` (hmtp), over the subset or the whole vocabulary (`wide`):
    /// the pick and its probability into place `to` of pick_m and p_draft
    void head_draft(int row, int to, bool wide);

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m; a window's rows
    /// theirs) and the seed hidden seeds[t] (the main model's normed hidden of the position before, or the block's own
    /// for a chained draft); hmtp gets each row's normed output.
    void forward_mtp(int T, int64_t p0, const float* seeds, bool graph_mode);

    /// The layers [first, end) that a graph runs over T rows: the host computes their experts in RAM (none: T 0)
    struct Served {
        int T = 0, first = 0, end = 0;
    };
    Served main_layers(int T) const { return {T, (int) l0, (int) l1}; }
    Served mtp_layer(int T) const {
        const int l = (int) m->layers.size();
        return {T, l, l + 1};
    }
    /// `body`'s work launched, as graph `gx` (captured at the first call), and the CPU's part of it
    template <class F> void graph_run(cudaGraphExec_t& gx, const Served& by_host, F body) {
        if (!use_graph) {
            body();
            return;
        }
        ram.window(0, by_host.T, [&] { lamina::core::graph_launch(st, gx, body); }, by_host.first, by_host.end);
    }

    // ---- pictures (--vision).  A request with pictures hands the engine the encoder's rows (in prompt order), the
    // <|image_pad|> cells they go to and the M-RoPE table of its prompt cells (ImageCells); the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the
    // pictures did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    const ImageCells* img = nullptr;   // the pictures of the prompt being read, stage 0's (null: none) ...
    int img_session = -1;              // ... whose it is: the other sessions' steps beside its read are text
    /// The current session's prompt has `ir`'s pictures (null: none), which stay until images_read()
    void set_images(const ImageCells* ir);
    /// The prompt is read: its text goes on without them
    void images_read();
    /// every stage's pictures for a forward over the current session's cells [c0, c0 + T): the table where they are the
    /// prompt's, the pictures where some of them are a picture's; and none after it
    void pictures(int64_t c0, int T);
    void pictures_off();

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done)
    /// runs after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    /// `plan` (the conversation cache's): asked once for the chunk that starts at each token, with the rows it may hold
    /// (tmax at most, or the split's ramp), it gives the chunk's rows (a chunk ends where a checkpoint is taken from
    /// its callback) and the checkpoints inside it (Chunk).
    struct Chunk {
        int T = 0;                 // its rows
        int snap = 0;              // > 0: the state after its first `snap` rows is a checkpoint ...
        uint8_t* host = nullptr;   // ... which goes into this buffer of state_bytes()
        bool pinned = true;        // (a pageable one: through the engine's pinned buffer)
        std::vector<Mark> marks;   // and those after it: rows ascending, 2 or more apart, under T; kMaxMarks at most
    };
    template <class F>
    int64_t process(const int32_t* toks, int64_t n, F on_chunk_,
                    const std::function<Chunk(int64_t, int)>* plan = nullptr) {
        return process_tokens(
            toks, n,
            [&](int64_t done) -> bool {   // a callback returning void never cancels
                if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                    on_chunk_(done);
                    return true;
                } else {
                    return on_chunk_(done);
                }
            },
            plan);
    }
    /// A layer split's stages work on a prompt's chunks at once (LAMINA_Q36_SERIAL_CHUNKS, A/B: in turn)
    bool overlaps() const;
    /// The prompt chunk just queued through the MTP block too (the last stage's): its T tokens
    void mtp_chunk(const int32_t* toks, int T);
    /// process() past its callback's adapter: on_chunk(done) false ends the read
    int64_t process_tokens(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk,
                           const std::function<Chunk(int64_t, int)>* plan);

    // ---- windows: the next token and the drafts after it of one session or several, whose rows share the pass
    /// `rows`, those of the sessions `of` (one after another, kVerify in all), through the model: every row's logits
    /// and hidden state, neither the positions nor the GDN states moved.  The last stage's GPU is current after it.
    void window(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of);
    /// ... on a layer split in two parts, so that each GPU works on another window meanwhile: every stage but the last,
    /// then that one, the windows ended in the order they began
    void window_ahead(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of);
    void window_end(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of);
    /// The rows `kept` of the window just run (or ended) are their session's text: its tokens and its position, at once
    void keep_rows(const std::vector<int32_t>& tokens, const SessionRows& kept);
    /// ... and the state of every session with such rows since the last commit
    void commit();
    /// The rows of one answer's window the experts in RAM leave (they move between windows): kVerify without any
    int window_room() const { return main_in_vram ? kVerify : std::min(kVerify, ram.until_move()); }

    /// A session's drafts after x, its next token: up to `most` of the MTP block's, a pick after another
    struct Chain {
        int session = 0;
        int32_t x = 0;
        int most = 0;
        std::vector<int32_t> drafts;
    };
    /// The chains' drafts, their steps in one forward of the block each, the sessions' `unread` tokens before the first
    void draft(std::vector<Chain>& chains);

    std::vector<SessionRows> kept;                 // keep_rows' since the last commit
    size_t windows_ahead = 0, windows_ended = 0;   // begun and ended in two parts so far
    lamina::core::PassHand hand;                   // the rows of the stage before into this one
    /// This stage's part of a window
    void window_part(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of);
    /// A window's words to `to` by `stage`
    void put_rows(int32_t* to, lamina::core::TokenStage& stage, const std::vector<int32_t>& rows,
                  const std::vector<SessionRows>& of);
    /// The forward under way is of `of`'s rows (none: the current session's)
    void begin_rows(const std::vector<SessionRows>& of);
    /// The window's GDN inputs of pass number `n` put aside, or back for the commit
    void put_aside(size_t n, bool back);
    /// The GDN states of the sessions of `rows` take those rows: the conv history and the recurrence run again over
    /// their inputs
    void commit_part(const std::vector<SessionRows>& rows);
    /// The hidden states of a kept window's rows for the MTP block's next ones (Sess::hlast, seeds), on the last stage
    void keep_hidden(const SessionRows& k);
    /// The block's forward of the drafts' next step on this stage, the picks and their probabilities in hpick and
    /// hprob; `heads`: which head each session's last row gets
    enum Head { kNone, kSubset, kWhole };
    void draft_step(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of,
                    const std::vector<int>& heads);
    /// draft() for chains whose first step fits a window
    void draft_together(Chain* chains, size_t n);

    // ---- the conversation cache's view of the current session (lamina/core/prompt_cache.hpp; stage 0 drives).  A
    // checkpoint is the recurrent state of each stage's layers and its hlast, stage after stage; a parked copy the
    // first cells of every attention layer's K and V (the MTP block's too), each KV head's cells back to back.  The
    // K / V cells are indexed by position, so the state of a checkpoint at `p` continues the sequence from there over
    // the cells it finds.  A copy that fails is said by its false (the cache drops what it was for): not fatal.
    /// The last stage's image ends with the engine's output at a prompt's end - the logits, the pick - and whether it
    /// holds one (two words): a checkpoint of a prompt's end serves the same prompt again with nothing to read.
    size_t out_bytes() const { return lst == this ? (size_t) m->g.n_vocab * 4 + 8 : 0; }
    uint64_t state_bytes_own() const;
    uint64_t state_bytes() const;
    bool state_copy_own(uint8_t* host, bool to_host);
    /// The current session's recurrent state into `host` (state_bytes), or from it (a prompt's end: with its output).
    bool state_copy(uint8_t* host, bool to_host);
    /// The ring's next device buffer, once its last copy to the host has landed (waited for on the stream).
    int ring_take();
    float* ring_part(int s) const { return reinterpret_cast<float*>(ring + (size_t) s * ring_slot); }
    /// The ring's device buffer `s`, its first `bytes`, to `host` (a part of the checkpoint `buf`'s) on the snapshot
    /// stream behind the stream's work.
    void ring_out(int s, uint8_t* host, size_t bytes, const uint8_t* buf);
    /// The chunk about to be queued takes a checkpoint after its first `r` rows (0: none; layer() writes every stage's
    /// image as the chunk passes that row).  An image whose copy of the checkpoint before is still on its way is
    /// waited for on the stage's stream, not on the host.
    void snap_rows(int r);
    /// And the checkpoints `ms` after it (Chunk::marks): layer() sends each GDN layer's part as the chunk passes their
    /// rows, mark_tails the rest once it is queued.
    void mark_rows(const std::vector<Mark>& ms);
    /// After a chunk with checkpoints inside it is queued: each one's hlast part (the last stage's: the hidden state of
    /// the row before) and the image's word that says it holds no output, through `tail` on the snapshot streams.
    void mark_tails();
    /// Every stage's image to `host`, the cache's buffer of state_bytes(): once the stage's stream has passed the work
    /// it holds now, on the stage's snapshot stream.  With `row` > 0 the images are a chunk's (snap_rows), and hlast's
    /// part is still to come: the hidden state of the row before, which the last stage has.  `end`: a prompt's end -
    /// the last stage's image takes the logits and the pick the read left.  A `host` that is not pinned gets the
    /// images through snap_via (snap_flush).
    bool snap_send(uint8_t* host, int row, bool pinned, bool end = false);
    /// A checkpoint of the state the queued work leaves (a chunk's end; `end`: the prompt's, with the engine's output):
    /// each stage's state into its image behind that work, then as snap_send.  Nothing is waited for: the stages go on
    /// with the prompt's next chunk, or the first decode step.
    bool snap_state(uint8_t* host, bool pinned, bool end = false);
    /// The images' copies have landed, a pageable buffer's contents are in it (before the cache reads, reuses or
    /// frees a buffer).
    void snap_wait();
    /// What snap_via holds for a pageable buffer goes there (after a request's answer; before the next image).
    void snap_flush();
    /// The current session holds `p` cells (after a state_copy from a checkpoint there).
    void set_cells(int64_t p);
    uint64_t kv_bytes(int64_t cells) const;
    /// The current session's first `cells` K / V cells between the GPUs and `host`, a copy of `held` >= cells cells.
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host);
    /// The current session's cells [lo, hi) between the GPUs and `host`, laid out as a copy of cells [lo, held)
    /// (kv_copy's for lo 0): each stage's attention layers, a layer's K then its V, a KV head's cells each.
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    /// The regions kv_range copies, in that order
    std::vector<lamina::core::KvSpan> kv_spans(int64_t lo, int64_t hi, int64_t held, uint8_t* host);
    /// Cells [lo, hi) of a copy of `held` cells (kv_copy's layout) into `out`, laid out as kv_range lays them out.
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    /// The current session's first `cells` K / V cells from session `src`'s, which keeps them: the start a
    /// conversation lends another one in a session of its own (the cells below a position do not change while the
    /// lender decodes on).
    bool kv_from(int src, int64_t cells);
    /// The GPU's code objects and the decode graph are made on first use, which the first request would wait for: a
    /// throw-away prompt of one chunk, a decode step and (with drafts) a speculative step at load make them; then the
    /// state, the cache position and the experts' places are as after load.
    void warmup();

    int greedy();
    /// The token after the state's last one by a request's chain `sp`, from the last stage's logits row 0: drawn at the
    /// position it takes, after `hist` (the text the state holds, its last token last); -1 for a non-finite row
    int sampled(const lamina::kernels::SamplerParams& sp, const std::vector<int32_t>& hist);
    void host_logits(std::vector<float>& out);
};

/// Where the routed experts go: --expert-vram (GiB; < 0: the free VRAM less a reserve), --expert-slots (that many a
/// layer in VRAM; 0: as many as fit), --serve (a warning that RAM is tight goes to the server's window too), and who
/// runs those in RAM
struct ExpertOptions {
    double vram_gib = -1.0;
    int slots = 0;
    bool serve = false;
    lamina::core::RamOptions ram;
};
/// The routed experts after the engine's buffers: all in VRAM when they fit, else the same number of each layer's there
/// and the others in pinned RAM (Engine::ram)
bool place_experts(Model& m, Engine& E, const ExpertOptions& o, std::string& err);

}   // namespace lamina::qwen35
