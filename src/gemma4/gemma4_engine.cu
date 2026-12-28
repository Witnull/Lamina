// src/gemma4/gemma4_engine.cu - the Gemma 4 engine's methods that launch kernels (gemma4_engine.hpp): the forward,
// its layers' parts (a window's and a prompt chunk's), the head, the drafter's step.
#include "gemma4_engine.hpp"

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/expert_exchange.hpp"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/fa_dec.cuh"
#include "lamina/kernels/fa_frag.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/fa_tile64.cuh"
#include "lamina/kernels/fast_math.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/route.cuh"
#include "lamina/kernels/session_ref.cuh"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/program/picture_rows.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace lamina::gemma4 {
namespace {
#include "gemma4_fa.cuh"
#include "gemma4_kernels.cuh"

using g4k::kRowThreads;
using g4k::kThreads;

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

g4k::Cells cells_of(const LayerCells& c) { return {c.k, c.v, c.cap, c.ring, c.q8}; }
/// The cells of a shared pass's rows whose session is *of, by those of session `s`
g4k::SharedCells cells_of(const LayerCells& c, int s, const int32_t* of) {
    return {K::session_ref(c.k, c.stride, s, of), K::session_ref(c.v, c.stride, s, of), c.cap, c.ring, c.q8};
}
g4fa::DecCells dec_cells(const g4k::Cells& c, const int32_t* pos0, int window) {
    return {{c.k, c.v, c.cap, c.ring}, pos0, window};
}
g4fa::SharedDecCells dec_cells(const g4k::SharedCells& c, const int32_t* pos0, int window) {
    return {{{nullptr, nullptr, c.cap, c.ring}, pos0, window}, c.k, c.v};
}

/// f(std::integral_constant<int, HD>) at a layer's head width HD (kernel_limits refuses others)
template <class F> void at_width(int hd, F&& f) {
    if (hd == sizes::kHeadWide) f(std::integral_constant<int, sizes::kHeadWide>{});
    else f(std::integral_constant<int, sizes::kHeadNarrow>{});
}

static_assert(sizes::kWindowPicks == K::kGroupRankEntries, "a window's picks: group_rank's block");

/// The (row, head) pairs a decode attention block takes: 16 warps at most, and the shared memory the device gives (its
/// opt-in set with them), once a device
template <int HD, class Cells> int attn_pairs() {
    static K::PerDevice<int> of_device;
    return of_device.get("Gemma 4's decode attention", [](int dev) {
        int most = 0;
        CK(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        const int fit = (int) (((size_t) most - g4k::attn_smem<HD>(0)) / (HD * sizeof(float)));
        const int pairs = std::max(1, std::min(g4k::kDecMaxWarps, fit));
        CK(cudaFuncSetAttribute(g4k::k_attn_dec<HD, Cells>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) g4k::attn_smem<HD>(pairs)));
        return pairs;
    });
}

namespace fa_dec = K::fa_dec;

/// A decode attention on the tensor cores (lamina/kernels/fa_dec.cuh), MT m-tiles a block, Q8: the cells in q8_0 rows:
/// its dynamic shared memory allowed on the first launch
template <int HD, int MT, bool Q8, class DecCells>
void dec_launch(const float* q, const DecCells& cells, int T, int H, int HKV, int chunk, int n_chunk, float* pacc,
                float* pm, float* pl, cudaStream_t st) {
    static K::SmemOnce smem;
    constexpr size_t bytes = fa_dec::smem_bytes<HD, MT, Q8>();
    constexpr int R = fa_dec::rows<MT>();
    smem(fa_dec::k_fa_dec<HD, MT, Q8, DecCells>, (int) bytes, "Gemma 4's decode attention");
    const int rows = T * (H / HKV);
    const dim3 grid((unsigned) n_chunk, (unsigned) HKV, (unsigned) ((rows + R - 1) / R));
    // (the q norm scales: the scores as they are)
    fa_dec::k_fa_dec<HD, MT, Q8, DecCells>
        <<<grid, fa_dec::threads<HD, MT>(), bytes, st>>>(q, cells, T, H, R, 1.f, chunk, n_chunk, pacc, pm, pl);
}

/// A decode or verify forward's attention of a layer, its chunks' partials merged into out, by its heads' width.  The
/// 512-wide heads (the full layers': 8 or 16 query heads a KV head over the whole context) on the tensor cores in
/// chunks of kChunkCells, the rows in m-tiles (one, two or four a block as the rows need: four sooner than two blocks
/// of two); the 256-wide (the window layers': 2 query heads a KV head over the window) a warp a row's head
/// (k_attn_dec), where m-tiles would stay mostly empty and run slower, in chunks of kSwaChunkCells (the fastest decodes
/// at long contexts).
// k_fa_dec masks a tile only where the rows' bounds cross it: a chunk's cells are whole tiles, or the zeros past a
// partial tile's cells would enter the sums
static_assert(kChunkCells % fa_dec::kBc == 0 && kSwaChunkCells % fa_dec::kBc == 0, "a decode chunk in whole tiles");
template <int HD, class Cells>
void attn_launch(const float* q, const Cells& c, const int32_t* pos0, int T, int H, int HKV, int window, int n_chunk,
                 float* pacc, float* pm, float* pl, float* out, cudaStream_t st) {
    const int G = H / HKV, chunk = window > 0 ? kSwaChunkCells : kChunkCells;
    if constexpr (HD == sizes::kHeadWide) {
        const auto cells = dec_cells(c, pos0, window);
        const auto by_rows = [&](auto q8) {
            constexpr bool Q8 = decltype(q8)::value;
            if (T * G <= fa_dec::kMTileRows)
                dec_launch<HD, 1, Q8>(q, cells, T, H, HKV, chunk, n_chunk, pacc, pm, pl, st);
            else if (T * G <= 2 * fa_dec::kMTileRows)
                dec_launch<HD, 2, Q8>(q, cells, T, H, HKV, chunk, n_chunk, pacc, pm, pl, st);
            else dec_launch<HD, 4, Q8>(q, cells, T, H, HKV, chunk, n_chunk, pacc, pm, pl, st);
        };
        if (c.q8) by_rows(std::true_type{});
        else by_rows(std::false_type{});
    } else {   // (a window layer's ring: FP16)
        const int np = std::min(T * G, attn_pairs<HD, Cells>());
        const dim3 grid((unsigned) n_chunk, (unsigned) HKV, (unsigned) ((T * G + np - 1) / np));
        g4k::k_attn_dec<HD, Cells><<<grid, 32 * std::max(np, g4k::kDecWarps), g4k::attn_smem<HD>(np), st>>>(
            q, c, pos0, T, H, np, window, chunk, n_chunk, pacc, pm, pl);
    }
    g4k::k_attn_merge<<<T * H, HD, 0, st>>>(pacc, pm, pl, pos0, H, window, chunk, n_chunk, out);
}

/// A prompt chunk's attention of a layer (gemma4_fa.cuh), `see` its pictures' rows' reach (null: none), Q8: the cells
/// in q8_0 rows: the kernel's dynamic shared memory allowed on its first launch
template <int HD, bool PICTURES, bool Q8>
void fa_launch(const float* q, const g4fa::Src& src, float* out, int T, int H, int HKV, int p0, int window,
               const int32_t* see, cudaStream_t st) {
    static K::SmemOnce smem;
    constexpr size_t bytes = g4fa::smem_bytes<HD, Q8>();
    smem(g4fa::k_fa<HD, PICTURES, Q8>, (int) bytes, "Gemma 4's prompt attention");
    const int tt = g4fa::rows<HD>() / (H / HKV);
    g4fa::k_fa<HD, PICTURES, Q8><<<dim3((unsigned) ((T + tt - 1) / tt), (unsigned) HKV), g4fa::kThreads, bytes, st>>>(
        q, src, out, T, H, p0, window, see);
}

/// q8: a full layer's q8_0 cells, which no picture's rows see past (`see` null)
template <int HD>
void fa_launch(const float* q, const g4fa::Src& src, bool q8, float* out, int T, int H, int HKV, int p0, int window,
               const int32_t* see, cudaStream_t st) {
    if constexpr (HD == sizes::kHeadWide) {
        if (q8) {
            fa_launch<HD, false, true>(q, src, out, T, H, HKV, p0, window, nullptr, st);
            return;
        }
    }
    if (see != nullptr) fa_launch<HD, true, false>(q, src, out, T, H, HKV, p0, window, see, st);
    else fa_launch<HD, false, false>(q, src, out, T, H, HKV, p0, window, see, st);
}

}   // namespace

void Engine::put_tokens(const int32_t* toks, int T) {
    each_card([&](int) { tok_stage.put(pos0, pos, toks, T, st); });
}

void Engine::window(const std::vector<int32_t>& rows) {
    put_tokens(rows.data(), (int) rows.size());
    forward((int) rows.size(), (int) rows.size());
}

void Engine::window(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    const int T = (int) rows.size();
    put_tokens(rows.data(), T);
    each_card([&](int) { shared_pass.begin(of, st); });
    forward(T, T);
    each_card([&](int) { shared_pass.end(); });
}

void Engine::shared_part(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    // (its words by kernels, as its rows: lamina/core/pass_hand.hpp)
    const int T = (int) rows.size();
    hands[(size_t) cur].receive(x, T, st);
    tok_stage.put(pos, rows.data(), T, st,
                  [&](const int32_t* from, size_t bytes) { K::exchange_copy(pos0, from, bytes, st); });
    shared_pass.begin(of, st,
                      [&](int32_t* to, const int32_t* from, size_t bytes) { K::exchange_copy(to, from, bytes, st); });
    forward_part(T, T);
    shared_pass.end();
}

void Engine::window_ahead(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    const int T = (int) rows.size(), last = n_cards() - 1;
    use_card(last);
    embed_rows(rows.data(), T, [&](const int32_t* from, size_t bytes) {
        K::exchange_copy(split_embd.tok_pos, from, bytes, split_embd.st);
    });
    hands[0].send(split_embd.x, T, split_embd.st);
    for (int s = 0; s < last; ++s) {
        use_card(s);
        shared_part(rows, of);
        hands[(size_t) s + 1].send(x, T, st);
    }
    use_card(last);
}

void Engine::window_end(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    use_card(n_cards() - 1);
    shared_part(rows, of);
}

void Engine::attention(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const LayerCells& c = cells[(size_t) li];
    const bool own = own_cells((size_t) li);   // (else a shared layer: its queries over the cells it reads)
    quant(h, (int) g.n_embd, T);
    mm_group({{L.wq, qp}, {L.wk, kp}, {L.wv, vp}}, T);   // (a shared layer has no K and V matrices)
    // a prompt chunk's window layer keeps its own K and V apart until the last attention over its cells is done (its
    // ring holds a window's rows past the window, fewer than the chunk's); a forward with a picture's rows is one too
    // (its window layers' rows may see later ones)
    const bool prompt = T > kMaxT || map_on, apart = prompt && !L.full;
    // rows r0 .. r0 + n - 1, at *p0 on, into their cells
    const auto put_cells = [&](int r0, int n, const int32_t* p0, const auto& to) {
        const size_t q = (size_t) r0 * L.n_head * L.hd, kv = (size_t) r0 * L.n_kv * L.hd;
        g4k::k_qkv<<<dim3((unsigned) (L.n_head + (own ? 2 * L.n_kv : 0)), (unsigned) n), L.hd, 0, st>>>(
            qp + q, kp + kv, L.wv.d ? vp + kv : nullptr, L.q_norm, L.k_norm, qr + q, to, apart ? sk : nullptr,
            apart ? sv : nullptr, L.n_head, L.n_kv, L.hd, L.n_rot, L.theta_scale, L.rope_ff, p0, g.eps);
    };
    const int window = L.full ? 0 : (int) g.n_swa;
    if (prompt) {
        put_cells(0, T, pos0, cells_of(c));
        const g4fa::Src src{c.k, c.v, c.cap, c.ring, apart ? sk : nullptr, apart ? sv : nullptr};
        const int32_t* see = map_on && !L.full && g.pictures_see_ahead() ? d_map + 1 + T : nullptr;
        at_width(L.hd, [&](auto hd) {
            fa_launch<decltype(hd)::value>(qr, src, c.q8, att, T, L.n_head, L.n_kv, (int) pos, window, see, st);
        });
        if (apart && L.last_on_cells) {   // the chunk's last rows into the ring
            const int n = std::min(T, c.ring);
            g4fa::k_ring_put<<<dim3((unsigned) n, (unsigned) L.n_kv), L.hd / 8, 0, st>>>(sk, sv, c.k, c.v, T, n, L.n_kv,
                                                                                         L.hd, c.ring, (int) pos);
        }
    } else {
        const int n_chunk = L.full ? chunks_full : chunks_swa;
        const auto attend = [&](const lamina::core::RowSpan& s, const auto& over) {
            const size_t q = (size_t) s.first * L.n_head * L.hd;
            put_cells(s.first, s.rows, s.pos0, over);
            at_width(L.hd, [&](auto hd) {
                attn_launch<decltype(hd)::value>(qr + q, over, s.pos0, s.rows, L.n_head, L.n_kv, window, n_chunk, pacc,
                                                 pm, pl, att + q, st);
            });
        };
        for (const lamina::core::RowSpan& s : shared_pass.spans(pos0, T)) {
            if (s.session == nullptr) attend(s, cells_of(c));
            else attend(s, cells_of(c, session, s.session));
        }
    }
    quant(att, L.n_head * L.hd, T);
    mm(L.wo, o, T);
    const bool routed = L.router != nullptr;   // (the experts' input and the router's beside the MLP's)
    g4k::k_post_attn<<<T, kRowThreads, 0, st>>>(x, o, L.post_attn, L.ffn_norm, h, L.pre_ffw2, routed ? h2 : nullptr,
                                                L.router_scale, routed ? ri : nullptr, (int) g.n_embd, g.eps);
}

void Engine::experts(const Layer& L, int li, int T) {
    if (T > kMaxT && use_mmq) {   // (use_mmq: the sorted entries' buffers)
        if (L.gl.gu_type == lamina::GgmlType::BF16) experts_gemm(L, li, T);
        else experts_mmq(L, li, T);
        return;
    }
    if (T <= kMaxT) {   // (routed before the MLP: ffn)
        experts_rows(L, li, 0, T);
        return;
    }
    for (int r0 = 0; r0 < T; r0 += kMaxT) {
        const int n = std::min(kMaxT, T - r0);
        route_rows(L, li, r0, n);
        experts_rows(L, li, r0, n);
    }
}

void Engine::route_rows(const Layer& L, int li, int r0, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k;
    const size_t at = (size_t) r0 * N;
    g4k::k_router_logits<<<grid1(E, kThreads / 32), kThreads, 0, st>>>(L.router, ri + at, N, E, T, lg_r);
    g4k::k_route_rows<<<T, 32, 0, st>>>(lg_r, L.down_scale, E, Kp, ids, ewts);
    if (ram.split(li)) ram.publish(li, ids, h2 + at, T);
}

void Engine::experts_rows(const Layer& L, int li, int r0, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, Kp = (int) g.top_k, n_ent = T * Kp;
    const size_t at = (size_t) r0 * N;
    const bool split = ram.split(li);
    const bool floats = L.gl.gu_act == lamina::GgmlType::F32;
    if (!floats) quant(h2 + at, N, T);
    const auto grouped = [&](const unsigned long long* blobs) {
        K::native_expert_grouped(L.gl, blobs, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, floats ? (const void*) (h2 + at) : pr.xq,
                                 K::native_expert_x_bytes(L.gl.gu_act, N), escr, erows, st);
    };
    if (split)
        K::group_rank<true><<<1, K::kGroupRankEntries, 0, st>>>(ids, n_ent, Kp, ram.slots(li), L.ex.card, L.ex.stride,
                                                                grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    else
        K::group_rank<false><<<1, K::kGroupRankEntries, 0, st>>>(ids, n_ent, Kp, nullptr, L.ex.card, L.ex.stride,
                                                                 grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    grouped(grp_ptr);
    if (split && !ram.cpu()) {   // those in RAM on the card too, their blobs into VRAM first
        K::group_rank<true><<<1, K::kGroupRankEntries, 0, st>>>(
            ids, n_ent, Kp, ram.ram_cells(li), L.ex.ram, L.ex.stride, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
        grouped(ram.stage(li, grp_ptr, n_groups));
    }
    if (split && ram.cpu()) ram.merge(li, ids, erows, T);
    K::k_moe_sum<<<dim3(grid1(N), T), kThreads, 0, st>>>(erows, ewts, moe + at, Kp, N);
}

Engine::Sorted Engine::route_sorted(const Layer& L, int li, int T, bool to_host) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, n_ent = T * Kp;
    // the router's logits as one product, each row's picks
    K::Gemm32 r;
    r.x = ri;
    r.w = L.router;
    r.y = lg_r;
    r.T = T;
    r.N = E;
    r.K = N;
    K::gemm32(r, pr.gscr, st);
    g4k::k_route_rows<<<T, 32, 0, st>>>(lg_r, L.down_scale, E, Kp, ids, ewts);
    const auto sort = [&] {
        CK(K::sort_entries(ids, n_ent, Kp, E, rcnt, rcur, rbounds, rmax, ent_dst, ent_tok, rinv, st));
    };
    if (ram.split(li)) {
        const lamina::core::ChunkOrder* const c = ram.plan_chunk(li, ids, n_ent);
        sort();
        return c != nullptr ? Sorted{c->max_rows, c->bounds.data()} : Sorted{T, nullptr};
    }
    sort();
    if (!to_host) return {T, nullptr};   // (a token picks an expert once)
    CK(cudaMemcpyAsync(hroute, rmax, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(hroute + 1, rbounds, ((size_t) E + 1) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return {hroute[0], hroute + 1};
}

void Engine::experts_mmq(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, FE = (int) g.n_ff_exp, n_ent = T * Kp;
    // on one card MMQ's tiles come from the bounds on the host, none empty; a split lays them out on the device, so
    // that the host waits for no layer and the cards run a prompt's chunks at once
    const Sorted sorted = route_sorted(L, li, T, cards.empty());
    // gate+up of each expert's rows, GEGLU, down into the sorted rows; the combine reads them through rinv
    MMQ::quantize(h2, ent_tok, pr.mq_x, L.gl.gu_type, N, N, n_ent, st);
    MMQ::Product gu;
    gu.w = L.ex.card;
    gu.type = L.gl.gu_type;
    gu.w_rows = 2 * FE;
    gu.w_cols = N;
    gu.expert_bytes = L.ex.stride;
    gu.n = E;
    gu.xq = pr.mq_x;
    gu.bounds = rbounds;
    gu.bounds_h = sorted.bounds_h;
    gu.ids = ident;
    gu.ids_rows = ident_rows;
    gu.total_rows = n_ent;
    gu.max_rows = sorted.max_rows;
    // (without the host's bounds the tile width for an expert's mean rows, as llama.cpp's launches)
    gu.opt_rows = sorted.bounds_h ? 0 : (n_ent + E - 1) / E;
    gu.dst = mq_gu;
    gu.ld_dst = 2 * FE;
    const auto geglu = [&](int64_t row, int64_t rows) {
        g4k::k_geglu_rows<<<grid1(rows * FE), kThreads, 0, st>>>(mq_gu + row * 2 * FE, mq_h + row * FE, (int) rows, FE);
    };
    const MMQ::Context::Down down{L.gl.down_off, L.gl.d_type, mq_h, mq_hq, erows, true};
    if (!ram.split(li)) pr.mctx->run_all(gu, E, nullptr, down, geglu, st);
    else if (ram.streams(li))
        ram.run_streamed(li, [&](const uint8_t* rest) { pr.mctx->run_all(gu, L.ex.on_card, rest, down, geglu, st); });
    else
        ram.run_chunk(li, h2, ent_tok, erows, [&](const uint8_t* w, int first, int n) {
            pr.mctx->run_part(gu, w, first, n, down, rrel, geglu, st);
        });
    K::k_moe_sum<<<dim3(grid1(N), T), kThreads, 0, st>>>(erows, ewts, moe, Kp, N, rinv);
}

void Engine::experts_gemm(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, FE = (int) g.n_ff_exp;
    const int32_t* const bounds = route_sorted(L, li, T, true).bounds_h;
    // the experts at the places [first, first + n), the first one's blob at w: a product each over its rows - X its
    // rows (BF16), W its matrix, the rows of Y at its bound
    const auto part = [&](const uint8_t* w, int first, int n) {
        const int row = bounds[first], rows = bounds[first + n] - row;
        if (rows == 0) return;
        const lamina::prefill::Bf16Experts there{w, L.ex.stride, bounds + first, n};
        float *const gu = mq_gu + (size_t) row * 2 * FE, *const hidden = mq_h + (size_t) row * FE;
        lamina::prefill::gather_bf16(h2, ent_tok + row, ex16, rows, N, st);
        lamina::prefill::bf16_experts(there, 0, ex16, N, gu, 2 * FE, pr.gscr, st);
        g4k::k_geglu_rows<<<grid1((int64_t) rows * FE), kThreads, 0, st>>>(gu, hidden, rows, FE);
        lamina::prefill::round16(hidden, ex16, (int64_t) rows * FE, true, st);
        lamina::prefill::bf16_experts(there, L.gl.down_off, ex16, FE, erows + (size_t) row * N, N, pr.gscr, st);
    };
    if (ram.split(li)) ram.run_chunk(li, h2, ent_tok, erows, part);
    else part(L.ex.card, 0, E);
    K::k_moe_sum<<<dim3(grid1(N), T), kThreads, 0, st>>>(erows, ewts, moe, Kp, N, rinv);
}

void Engine::ffn(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const auto dense = [&] {
        const lamina::prefill::Products::SecondImage image(pr, T);
        quant(h, (int) g.n_embd, T);
        mm_group({{L.gate, fg}, {L.up, fu}}, T);
        const int64_t nf = (int64_t) L.gate.n_out * T;
        g4k::k_geglu<<<grid1(nf), kThreads, 0, st>>>(fg, fu, fg, nf);
        quant(fg, L.gate.n_out, T);
        mm(L.down, mlp, T);
    };
    // (a graph has the MLP on a branch beside the experts, where none of these wait for the CPU's)
    constexpr int kNone = lamina::core::GraphBranches::kNone;
    const int branch = L.router && !ram.split(li) ? pr.branches.launch(st, dense) : kNone;
    if (L.router && T <= kMaxT) route_rows(L, li, 0, T);   // (the CPU's experts beside the MLP)
    if (branch == kNone) dense();
    if (L.router) experts(L, li, T);
    pr.branches.join(branch, st);
    const bool last = li + 1 == (int) m->layers.size();
    // the next layer's input norm: the next card's own after a split's hand-off (part_body)
    const bool edge = !last && li + 1 == m->stages.end[(size_t) cur];
    const float* w_next = last ? m->out_norm : edge ? nullptr : m->layers[(size_t) li + 1].attn_norm;
    float* h_next = last ? hfin : h;
    const bool ple = L.ple_gate.d != nullptr;   // (its block after the MLP's residual, the layer's scale after it)
    g4k::k_layer_end<<<T, kRowThreads, 0, st>>>(x, mlp, L.post_ffw1, L.router ? moe : nullptr, L.post_ffw2, L.post_ffw,
                                                ple ? 1.f : L.out_scale, ple ? nullptr : w_next, h_next, (int) g.n_embd,
                                                g.eps);
    if (!ple) return;
    const int P = (int) g.n_ple;
    quant(x, (int) g.n_embd, T);
    mm(L.ple_gate, fg, T);
    g4k::k_ple_gate<<<grid1((int64_t) T * P), kThreads, 0, st>>>(fg, ple_in, li, (int) g.n_layers, P, (int64_t) T * P);
    quant(fg, P, T);
    mm(L.ple_proj, mlp, T);
    g4k::k_layer_end<<<T, kRowThreads, 0, st>>>(x, mlp, /*w_a=*/nullptr, /*b=*/nullptr, /*w_b=*/nullptr, L.ple_norm,
                                                L.out_scale, w_next, h_next, (int) g.n_embd, g.eps);
}

void Engine::ple_inputs(int T) {
    const Geometry& g = m->g;
    const int P = (int) g.n_ple, NL = (int) g.n_layers;
    const int32_t* toks = tok;
    if (map_on) {
        g4k::k_ple_tokens<<<grid1(T), kThreads, 0, st>>>(tok, d_map + 1, ple_tok, T);
        toks = ple_tok;
    }
    K::iq_embed_rows(m->ple.type, m->ple.d, m->ple_row, g.n_vocab, toks, T, (int64_t) P * NL, ple_in, st);
    quant(x, (int) g.n_embd, T);
    mm(m->ple_model, fg, T);
    // llama.cpp's scales (src/models/gemma4.cpp): the projection's 1 / sqrt(n_embd), the table's sqrt(P), the sum's
    // 1 / sqrt(2)
    g4k::k_ple_in<<<dim3((unsigned) T, (unsigned) NL), kThreads, 0, st>>>(
        fg, ple_in, m->ple_model_norm, P, 1.0f / std::sqrt((float) g.n_embd), std::sqrt((float) P),
        1.0f / std::sqrt(2.0f), g.eps);
}

void Engine::layer(int li, int T) {
    const Layer& L = m->layers[(size_t) li];
    attention(L, li, T);
    ffn(L, li, T);
}

void Engine::head(const float* hn, int rows, float* lg, int32_t* pk) {
    const Geometry& g = m->g;
    quant(hn, (int) g.n_embd, rows);
    mm(m->embd, lg, rows);
    if (g.softcap > 0) {
        const int64_t n = (int64_t) rows * g.n_vocab;
        g4k::k_softcap<<<grid1(n), kThreads, 0, st>>>(lg, n, 1.0f / g.softcap, g.softcap);
    }
    K::argmax_rows(lg, rows, (int) g.n_vocab, argmax_scratch, pk, st);
}

void Engine::part_body(int T, int heads) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, l0 = m->stages.begin(cur), l1 = m->stages.end[(size_t) cur];
    if (l0 == 0) {   // (a split's embedding rows: the last card's, handed to this one by forward)
        if (cards.empty()) K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, tok, T, g.n_embd, x, st);
        if (map_on) lamina::program::lay_picture_rows(*img, pos, T, x, N, st);
        g4k::k_embed_norm<<<T, kRowThreads, 0, st>>>(x, map_on ? d_map + 1 : nullptr, std::sqrt((float) N),
                                                     m->layers[0].attn_norm, h, N, g.eps);
        if (m->ple.d != nullptr) ple_inputs(T);
    } else {   // the handed rows' norm for this card's first layer, as the layer before would have made it
        g4k::k_rms<<<T, kRowThreads, 0, st>>>(x, N, m->layers[(size_t) l0].attn_norm, h, N, N, g.eps);
    }
    for (int li = l0; li < l1; ++li) layer(li, T);
    if (l1 < g.n_layers) return;
    // the last row's normed hidden: the drafter's seed (a shared pass: keep_rows')
    if (!shared_pass.on())
        CK(cudaMemcpyAsync(hlast, hfin + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
    if (heads > 0) head(hfin + (size_t) (T - heads) * N, heads, logits, pick);
}

void Engine::forward_part(int T, int heads) {
    // graphs for the decode and verify windows (every row's logits), eagerly otherwise
    if (use_graphs && !map_on && heads == T) {
        cudaGraphExec_t& graph = shared_pass.on() ? shared_pass.graph() : gx[T];
        ram.window(cur, T, [&] { lamina::core::graph_launch(st, graph, [&] { part_body(T, heads); }); });
        return;
    }
    part_body(T, heads);
}

template <class Send> void Engine::embed_rows(const int32_t* toks, int T, Send send) {
    SplitEmbedding& e = split_embd;
    e.stage.put(pos, toks, T, e.st, send);
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, m->g.n_vocab, e.tok_pos + 1, T, m->g.n_embd, e.x, e.st);
}

void Engine::embed_ahead(const int32_t* toks, int T) {
    SplitEmbedding& e = split_embd;
    use_card(n_cards() - 1);
    embed_rows(toks, T, [&](const int32_t* from, size_t bytes) {
        CK(cudaMemcpyAsync(e.tok_pos, from, bytes, cudaMemcpyHostToDevice, e.st));
    });
    hand_off(0, cards[0].x, e.x, (size_t) T * m->g.n_embd * sizeof(float), e.st, e.ev);
}

void Engine::chunk(const int32_t* toks, int T, int heads, int next) {
    const std::vector<int32_t> words = picture_words(T);
    const auto put = [&] {   // the current card's words of the rows
        tok_stage.put(pos0, pos, toks, T, st);
        map_on = !words.empty();
        if (map_on) map_stage.put(d_map, 0, words.data(), (int) words.size(), st);
    };
    if (cards.empty()) {
        put();
        forward_part(T, heads);
        CK(cudaStreamSynchronize(st));   // (feed's progress counts chunks read; nothing else to run meanwhile)
        return;
    }
    // Every copy is queued in the order the cards come to it: a copy behind a wait holds up those queued after it on
    // its GPU's copy engine.  So a card's tokens go out with its layers, not with the first card's, and the next
    // chunk's embedding before this one's rows go to the last card.
    const int last = n_cards() - 1;
    if (!split_embd.ahead) embed_ahead(toks, T);
    for (int s = 0; s <= last; ++s) {
        use_card(s);
        put();
        forward_part(T, heads);
        if (s < last) hand(s + 1, T);
        if (s == 0 && next > 0) embed_ahead(toks + T, next);
    }
    split_embd.ahead = next > 0;
}

void Engine::forward(int T, int heads) {
    if (cards.empty()) {
        forward_part(T, heads);
        return;
    }
    // a layer split: the embedding's rows where the embedding is (the last card, the head's), to the first card; each
    // card's layers, its rows to the next
    const int last = n_cards() - 1;
    use_card(last);
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, m->g.n_vocab, tok, T, m->g.n_embd, x, st);
    hand(0, T);
    for (int s = 0; s <= last; ++s) {
        use_card(s);
        forward_part(T, heads);
        if (s < last) hand(s + 1, T);
    }
}

void Engine::draft_step() {
    const Drafter& D = m->drafter;
    const Geometry& g = m->g;
    const DraftGeometry& dg = D.g;
    const int N = (int) dg.n_embd, NT = (int) g.n_embd;
    // [embedding(tok) * sqrt(n_target) | h] -> pre_projection
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, d_pick, 1, g.n_embd, d_emb, st);
    g4k::k_draft_in<<<1, kRowThreads, 0, st>>>(d_emb, d_h, d_in, NT, std::sqrt((float) NT));
    quant(d_in, 2 * NT, 1);
    mm(D.pre, d_x, 1);
    for (size_t li = 0; li < D.layers.size(); ++li) {
        const Layer& L = D.layers[li];
        const LayerCells& c = cells[(size_t) D.src[li]];
        g4k::k_rms<<<1, kRowThreads, 0, st>>>(d_x, N, L.attn_norm, h, N, N, dg.eps);
        quant(h, N, 1);
        mm(L.wq, qp, 1);
        // q alone (no K / V of its own): its rows of k_qkv, at the next position
        g4k::k_qkv<<<dim3((unsigned) L.n_head, 1), L.hd, 0, st>>>(
            qp, /*k_in=*/nullptr, /*v_in=*/nullptr, L.q_norm, /*kw=*/nullptr, qr, cells_of(c), /*sk=*/nullptr,
            /*sv=*/nullptr, L.n_head, L.n_kv, L.hd, L.n_rot, L.theta_scale, L.rope_ff, d_pos, dg.eps);
        // its cells: the model's up to the position before (d_pos[1]), a window layer's the window's others
        const int window = L.full ? 0 : (int) dg.n_swa - 1, n_chunk = L.full ? chunks_full : chunks_swa;
        at_width(L.hd, [&](auto hd) {
            attn_launch<decltype(hd)::value>(qr, cells_of(c), d_pos + 1, 1, L.n_head, L.n_kv, window, n_chunk, pacc, pm,
                                             pl, att, st);
        });
        quant(att, L.n_head * L.hd, 1);
        mm(L.wo, o, 1);
        g4k::k_post_attn<<<1, kRowThreads, 0, st>>>(d_x, o, L.post_attn, L.ffn_norm, h, /*w_h2=*/nullptr,
                                                    /*h2=*/nullptr, /*w_ri=*/nullptr, /*ri=*/nullptr, N, dg.eps);
        quant(h, N, 1);
        mm_group({{L.gate, fg}, {L.up, fu}}, 1);
        g4k::k_geglu<<<grid1(L.gate.n_out), kThreads, 0, st>>>(fg, fu, fg, L.gate.n_out);
        quant(fg, L.gate.n_out, 1);
        mm(L.down, mlp, 1);
        const bool last = li + 1 == D.layers.size();
        const float* w_next = last ? D.out_norm : D.layers[li + 1].attn_norm;
        g4k::k_layer_end<<<1, kRowThreads, 0, st>>>(d_x, mlp, /*w_a=*/nullptr, /*b=*/nullptr, /*w_b=*/nullptr,
                                                    L.post_ffw, L.out_scale, w_next, last ? d_hn : h, N, dg.eps);
    }
    // the drafter's head (its own embedding) and its next step's state
    quant(d_hn, N, 1);
    if (draft_head.on()) {
        draft_head.pick(d_hn, pr.xq, d_pick, d_prob, st);
    } else {
        mm(D.head, d_logits, 1);
        K::argmax_rows(d_logits, 1, (int) dg.n_vocab, argmax_scratch, d_pick, st);
    }
    mm(D.post, d_h, 1);
}

}   // namespace lamina::gemma4
