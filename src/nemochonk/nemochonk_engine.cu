// src/nemochonk/nemochonk_engine.cu - the NemoChonk engine's methods that launch kernels: a forward's parts on a
// card, the hand-off of the streams between cards, the head, the MTP block, a verify window's commit.  The host's:
// nemochonk_engine.cpp.
#include "nemochonk_engine.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/ram_experts.hpp"
#include "lamina/kernels/route.cuh"
#include "lamina/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <type_traits>
#include <utility>

#include "nemochonk_fa.cuh"
#include "nemochonk_gdp.cuh"
#include "nemochonk_kernels.cuh"

namespace lamina::nemochonk {

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) lamina::kernels::cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

/// k_attn's shared memory on the current device
template <class Half> void attention_setup() {
    CK(cudaFuncSetAttribute(nck::k_attn<false, Half>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(nck::FaSmem<false>)));
    CK(cudaFuncSetAttribute(nck::k_attn<true, Half>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) sizeof(nck::FaSmem<true>)));
}

/// f(the cells of the rows `s`), c the selected session's
template <class F> void at_cells(const Engine& e, const AttnCells& c, const lamina::core::RowSpan& s, F f) {
    const bool q8 = e.m->kv_q8;
    if (s.session == nullptr) {
        f(nck::Cells{c.k, c.v, c.ik, q8});
        return;
    }
    const size_t kv = cells_stride(*e.m, e.ctx), ik = (size_t) (e.ctx * e.m->g.idx_dim);
    f(nck::SharedCells{K::session_ref(c.k, kv, e.session, s.session), K::session_ref(c.v, kv, e.session, s.session),
                       K::session_ref(c.ik, ik, e.session, s.session), q8});
}
/// f(the recurrence, the conv's rows before) of the rows `s`, `at` the selected session's
template <class F> void at_state(const Engine& e, const GdpState& at, const lamina::core::RowSpan& s, F f) {
    if (s.session == nullptr) {
        f(at.s, at.conv);
        return;
    }
    f(K::session_ref(at.s, (size_t) e.m->g.ssm_recurrence(), e.session, s.session),
      K::session_ref(at.conv, (size_t) e.m->g.ssm_conv_rows(), e.session, s.session));
}

}   // namespace

void Engine::kernels_setup(int n_embd) {
    CK(cudaFuncSetAttribute(nck::k_hc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nck::hc_smem(n_embd, 2)));
    CK(cudaFuncSetAttribute(nck::k_layer_norm, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) nck::layer_norm_smem(n_embd)));
    attention_setup<__half*>();
    attention_setup<K::SessionRef<__half>>();
    CK(cudaFuncSetAttribute(nck::k_gdp_chunk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(nck::GcSmem)));
}

int Engine::score_grid(int64_t cells) {
    int dev = 0, sms = 0, per_sm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, nck::k_scores<nck::kScoreMTiles, nck::kNanoHeads, __half*>, nck::kThreads, 0));
    return (int) std::clamp<int64_t>(nck::blocks(cells, nck::kScoreCells), 1, (int64_t) sms * std::max(1, per_sm));
}

void Engine::put_tokens(const int32_t* toks, int T) {
    each_card([&](int) {
        if (expert_split()) put_rows(toks, pos, T);
        else tok_stage.put(pos0, pos, toks, T, st);
    });
}

void Engine::window(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    const int T = (int) rows.size();
    put_tokens(rows.data(), T);
    each_card([&](int) {
        if (!expert_split()) shared_pass.begin(of, st);
        else   // (by kernels, as put_rows)
            shared_pass.begin(of, st,
                              [&](int32_t* to, const int32_t* from, size_t n) { K::exchange_copy(to, from, n, st); });
    });
    forward(T, T, true);
    each_card([&](int) { shared_pass.end(); });
}

void Engine::shared_part(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    // (its words by kernels, as its rows: lamina/core/pass_hand.hpp)
    const int T = (int) rows.size();
    if (cur > 0) hands[(size_t) cur].receive(hs, T, st);
    tok_stage.put(pos, rows.data(), T, st,
                  [&](const int32_t* from, size_t bytes) { K::exchange_copy(pos0, from, bytes, st); });
    shared_pass.begin(of, st,
                      [&](int32_t* to, const int32_t* from, size_t bytes) { K::exchange_copy(to, from, bytes, st); });
    verifying = true;
    forward_part(T, T);
    verifying = false;
    shared_pass.end();
}

void Engine::window_inputs(size_t n, bool back) {
    if (win_floats == 0) return;   // (no DeltaProduct layer here)
    float* const aside = win_passes + n % (size_t) n_cards() * win_floats;
    CK(cudaMemcpyAsync(back ? win_block : aside, back ? aside : win_block, win_floats * sizeof(float),
                       cudaMemcpyDeviceToDevice, st));
}

void Engine::window_ahead(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    const int last = n_cards() - 1;
    for (int s = 0; s < last; ++s) {
        use_card(s);
        shared_part(rows, of);
        hands[(size_t) s + 1].send(hs, (int) rows.size(), st);
        window_inputs(passes_ahead, false);
    }
    ++passes_ahead;
    use_card(last);
}

void Engine::window_end(const std::vector<int32_t>& rows, const std::vector<lamina::core::SessionRows>& of) {
    const int last = n_cards() - 1;
    for (int s = 0; s < last; ++s) {   // (behind the passes begun since)
        use_card(s);
        window_inputs(passes_ended, true);
    }
    ++passes_ended;
    use_card(last);
    shared_part(rows, of);
}

void Engine::put_rows(const int32_t* toks, int64_t at, int T) {
    // (by kernels: core/expert_exchange.hpp)
    const auto put = [&](lamina::core::TokenStage& stage, int32_t* dst, int r0, int n) {
        stage.put(at + r0, toks + r0, n, st,
                  [&](const int32_t* from, size_t bytes) { K::exchange_copy(dst, from, bytes, st); });
    };
    put(tok_stage, pos0, 0, T);
    if (const int first = first_half(T); first < T) put(half_stage, half_pos0, first, T - first);
}

void Engine::pick_cells(const AttnCells& c, const int32_t* p0, int T) {
    using lamina::core::RowSpan;
    const int64_t IH = m->g.idx_heads, W = m->g.idx_dim;
    const int K = (int) m->g.idx_top_k;
    const float wscale = 1.0f / std::sqrt((float) (W * IH));
    // rows r0 .. r0 + n - 1 of `s` over their keys, into the rows of `to` (`rec`: their records, null: none)
    const auto score = [&](const RowSpan& s, const auto& keys, int r0, int n, float* to, int32_t* rec) {
        nck::with_score_tiles(n, (int) IH, [&](auto tiles, auto places) {
            constexpr int M = decltype(tiles)::value, P = decltype(places)::value;
            nck::k_scores<M, P><<<dim3(score_blocks, nck::blocks(n, nck::kScoreRows<M, P>)), nck::kThreads, 0, st>>>(
                iq + s.first * IH * W, iw + s.first * IH, (int) IH, keys, s.pos0, K, r0, n, wscale, to, (size_t) ctx,
                rec);
        });
    };
    if (T <= kMaxT) {
        each_span(p0, T, [&](const RowSpan& s) {
            at_cells(*this, c, s, [&](const auto& cells_) {
                score(s, cells_.ik, 0, s.rows, scores + s.first * ctx, steps + s.first * lamina::kernels::kStepCount);
            });
        });
        K::topk_cells(scores, steps, T, ctx, K, 1, sel, st, true);
    } else
        for (int r0 = 0; r0 < T; r0 += score_rows) {
            const int n = std::min(score_rows, T - r0);
            score({0, T, p0}, c.ik, r0, n, scores, nullptr);
            nck::k_select<<<n, nck::kSelectThreads, 0, st>>>(scores, (size_t) ctx, p0, K, r0, sel);
        }
    check("the cells' selection");
}

void Engine::attention(const Layer& L, const AttnCells& c, const int32_t* p0, bool picked, int T) {
    using lamina::core::RowSpan;
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, H = (int) g.n_head, HD = (int) g.head_dim, K = (int) g.idx_top_k;
    const auto query = [&] {   // the indexer's
        const lamina::prefill::Products::SecondImage image(pr, T);
        nck::k_layer_norm<<<T, nck::layer_norm_threads(T), nck::layer_norm_smem(N), st>>>(x, L.iq_norm, L.iq_norm_b,
                                                                                          xln, N, g.eps_ln);
        quant(xln, N, T);
        mm(L.iq, iq, T);
    };
    const auto heads = [&] {
        quant(x, N, T);
        mm_group({{L.wq, aq}, {L.wk, ak}, {L.wv, av}, {L.ik, ikr}, {L.iw, iw}}, T);
        each_span(p0, T, [&](const RowSpan& s) {
            const size_t kv = (size_t) s.first * HD, ik = (size_t) (s.first * g.idx_dim);
            at_cells(*this, c, s, [&](const auto& to) {
                nck::k_put_cells<<<s.rows, nck::kIdxDim, 0, st>>>(ak + kv, av + kv, ikr + ik, L.ik_norm, L.ik_norm_b,
                                                                  g.eps_ln, to, s.pos0);
            });
        });
        check("k_put_cells");
    };
    if (picked) {
        beside(query, heads);
        pick_cells(c, p0, T);
    } else heads();
    // a window's rows split over blocks of kAttnPer cells (their partials combined), as many as the most cells a row
    // attends take (the position's own: empty); a short chunk's over the blocks a full window has, a long one's a
    // block a row
    const int parts = T <= kMaxT ? attn_parts : std::max(1, kMaxT * attn_parts / T);
    const int tiles = (attn_parts * kAttnPer / nck::kFaBc + parts - 1) / parts, per = tiles * nck::kFaBc;
    const float scale = 1.0f / std::sqrt((float) g.head_dim);
    const auto attend = [&](const RowSpan& s, const auto& over, auto q8) {
        constexpr bool Q8 = decltype(q8)::value;
        const size_t q = (size_t) s.first * H * HD, part = (size_t) s.first * parts * H;
        nck::k_attn<Q8>
            <<<dim3(parts, s.rows, nck::blocks(H, nck::kFaRows)), nck::kFaThreads, sizeof(nck::FaSmem<Q8>), st>>>(
                aq + q, over.k, over.v, picked ? sel + (size_t) s.first * K : nullptr, K, s.pos0, H, scale, per,
                att + q, pm + part, pl + part, pacc + part * HD);
    };
    each_span(p0, T, [&](const RowSpan& s) {
        at_cells(*this, c, s, [&](const auto& over) {
            if (over.q8) attend(s, over, std::true_type{});
            else attend(s, over, std::false_type{});
        });
    });
    check("k_attn");
    if (parts > 1) {
        nck::k_attn_combine<<<dim3(H, T), nck::kHeadDim, 0, st>>>(pm, pl, pacc, parts, H, att);
        check("k_attn_combine");
    }
    quant(att, (int) g.q_width(), T);
    mm(L.wo, o, T);
}

void Engine::deltaproduct(size_t li, int T) {
    const Geometry& g = m->g;
    const Layer& L = m->layers[li];
    const int N = (int) g.n_embd, H = (int) g.ssm_heads, C = (int) g.ssm_channels();
    // (a verify window's inputs into the layer's own buffers, its kept rows replayed from them: commit_part)
    const GdpWindow all = verifying ? wins[li] : GdpWindow{gq, gk, gv, gmix, ga, gb};
    quant(x, N, T);
    mm_group({{L.wq, all.q}, {L.wk, all.k}, {L.wv, all.v}, {L.wg, gz}, {L.alpha, all.a}, {L.beta, all.b}}, T);
    each_span(pos0, T, [&](const lamina::core::RowSpan& s) {
        const GdpWindow w = gdp_rows(g, all, s.first);
        const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
        const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
        float* const y = gy + s.first * g.ssm_inner;
        at_state(*this, states[li], s, [&](const auto& recurrence, const auto& before) {
            const auto convolve = [&](auto rows) {
                constexpr int R = decltype(rows)::value;
                nck::k_gdp_conv<R>
                    <<<dim3(nck::blocks(C, nck::kSsmState), nck::blocks(s.rows, R)), nck::kSsmState, 0, st>>>(
                        in, L.conv, before, w.mix, lamina::nemochonk::kL2Eps, s.rows);
            };
            if (T > kMaxT) return convolve(std::integral_constant<int, nck::kConvRows>{});
            convolve(std::integral_constant<int, 1>{});
            nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, st>>>(
                recurrence, w.mix, C, gates, H, y, s.rows, !verifying);
        });
        if (!verifying) nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, st>>>(in, states[li].conv, T);
        if (T > kMaxT)
            nck::k_gdp_chunk<<<dim3(H, nck::kSsmV / nck::kGcCols), nck::kGcThreads, sizeof(nck::GcSmem), st>>>(
                states[li].s, w.mix, C, gates, H, y, T);
    });
    nck::k_gdp_norm<<<dim3(H, T), nck::kSsmV, 0, st>>>(gy, gz, L.ssm_norm, g.eps, H);
    check("deltaproduct");
    quant(gy, (int) g.ssm_inner, T);
    mm(L.wo, o, T);
}

void Engine::mlp(const Layer& L, int T) {
    quant(x, L.up.n_in, T);
    mm(L.up, fu, T);
    const int64_t n = (int64_t) T * L.down.n_in;
    nck::k_relu2<<<nck::blocks(n), nck::kThreads, 0, st>>>(fu, n);
    quant(fu, L.down.n_in, T);
    mm(L.down, o, T);
}

void Engine::group(Card& c, const Layer& L, const int32_t* picks, int n_ent, const int32_t* cell,
                   const uint8_t* blobs) {
    const Geometry& g = m->g;
    const int E = (int) g.n_expert, Kp = (int) g.top_k;
    const auto launch = [&](auto held) {
        constexpr bool HY = decltype(held)::value;
        if (g.n_expert <= K::kGroupScanExperts && n_ent <= K::kGroupScanEntries)
            K::group_scan<HY><<<1, K::kGroupScanExperts, 0, c.st>>>(picks, n_ent, Kp, E, cell, blobs, L.ex.stride,
                                                                    c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst,
                                                                    c.ent_tok);
        else
            K::group_serial<1024, HY><<<1, K::kGroupScanExperts, 0, c.st>>>(picks, n_ent, Kp, E, cell, blobs,
                                                                            L.ex.stride, c.grp_ptr, c.grp_start,
                                                                            c.n_groups, c.ent_dst, c.ent_tok);
    };
    if (cell != nullptr) launch(std::true_type{});
    else launch(std::false_type{});
}

void Engine::grouped(Card& c, const Layer& L, const unsigned long long* blobs, int n_ent, float* rows) {
    K::native_expert_grouped(L.gl, blobs, c.grp_start, c.n_groups, c.ent_dst, c.ent_tok,
                             std::min<int64_t>(n_ent, m->g.n_expert), n_ent, c.pr.xq,
                             (int64_t) (m->g.n_latent / 32) * lamina::kQ8_1Bytes, c.escr, rows, c.st);
}

void Engine::experts_rows(const Layer& L, int li, int r0, int T) {
    const Geometry& g = m->g;
    const int Kp = (int) g.top_k, LT = (int) g.n_latent, n_ent = T * Kp;
    const int32_t* rid = ids + (size_t) r0 * Kp;
    float* const rows = erows + (size_t) r0 * Kp * LT;
    quant(lat + (size_t) r0 * LT, LT, T);
    const bool split = ram.split(li);
    group(*this, L, rid, n_ent, split ? ram.slots(li) : nullptr, L.ex.card);
    grouped(*this, L, grp_ptr, n_ent, rows);
    if (!split) return;
    if (ram.cpu()) {
        ram.merge(li, rid, rows, T);
        return;
    }
    group(*this, L, rid, n_ent, ram.ram_cells(li), L.ex.ram);   // those in RAM on the card too, their blobs in VRAM
                                                                // first
    grouped(*this, L, ram.stage(li, grp_ptr, n_groups), n_ent, rows);
}

MMQ::Product Engine::up_product(Card& c, const Layer& L, const uint8_t* blobs, int n, const float* in, int T) {
    const int LT = (int) m->g.n_latent, E = (int) m->g.n_expert, n_ent = T * (int) m->g.top_k, FE = (int) L.gl.n_ff;
    MMQ::quantize_scatter(in, c.rinv, c.pr.mq_x, L.gl.gu_type, LT, LT, T, (int) m->g.top_k, c.st);
    MMQ::Product up;
    up.w = blobs;
    up.type = L.gl.gu_type;
    up.w_rows = FE;
    up.w_cols = LT;
    up.expert_bytes = L.ex.stride;
    up.n = n;
    up.xq = c.pr.mq_x;
    up.bounds = c.rbounds;
    up.ids = c.ident;
    up.ids_rows = c.ident_rows;
    up.total_rows = n_ent;
    up.max_rows = T;                     // (a token picks an expert once)
    up.opt_rows = (n_ent + E - 1) / E;   // the tile width for an expert's mean rows, as llama.cpp's launches
    up.dst = c.mq_u;
    up.ld_dst = FE;
    return up;
}

MMQ::Context::Down Engine::down_product(Card& c, const Layer& L) {
    const bool direct = MMQ::relu2_quantizes(L.gl.d_type);
    return {L.gl.down_off, L.gl.d_type, direct ? nullptr : c.mq_u, c.mq_hq, c.erows, false, direct};
}

MMQ::Context::Act Engine::activation(Card& c, const Layer& L, const int32_t* used) {
    const int64_t FE = L.gl.n_ff;
    const int t = L.gl.d_type;
    if (MMQ::relu2_quantizes(t))
        return [&c, FE, t, used](int64_t row, int64_t rows) {
            MMQ::relu2_quantize(c.mq_u + row * FE, c.mq_hq, t, rows, FE, kReluClamp, used, c.st);
        };
    return [&c, FE](int64_t row, int64_t rows) {
        nck::k_relu2<<<nck::blocks(rows * FE), nck::kThreads, 0, c.st>>>(c.mq_u + row * FE, rows * FE);
    };
}

void Engine::experts_mmq(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int E = (int) g.n_expert, Kp = (int) g.top_k, n_ent = T * Kp;
    const lamina::core::ChunkOrder* const c = ram.split(li) ? ram.plan_chunk(li, ids, n_ent) : nullptr;
    // the entries sorted by expert, MMQ's tiles laid out from the bounds on the device where every expert is there (no
    // wait for the host, so a layer split's cards run a prompt's chunks at once)
    CK(K::sort_entries(ids, n_ent, Kp, E, rcnt, rcur, rbounds, rmax, ent_dst, ent_tok, rinv, st));
    // up of each expert's rows, relu^2, down into the sorted rows (k_moe_sum reads them through rinv)
    MMQ::Product up = up_product(*this, L, L.ex.card, E, lat, T);
    if (c) {
        up.bounds_h = c->bounds.data();
        up.max_rows = c->max_rows;
        up.opt_rows = 0;
    }
    const MMQ::Context::Act relu2 = activation(*this, L, nullptr);
    const MMQ::Context::Down down = down_product(*this, L);
    if (!ram.split(li)) pr.mctx->run_all(up, E, nullptr, down, relu2, st);
    else if (c == nullptr)
        ram.run_streamed(li, [&](const uint8_t* rest) { pr.mctx->run_all(up, L.ex.on_card, rest, down, relu2, st); });
    else
        ram.run_chunk(li, lat, ent_tok, erows, [&](const uint8_t* w, int first, int n) {
            pr.mctx->run_part(up, w, first, n, down, rrel, relu2, st);
        });
}

void Engine::route(const Layer& L, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k;
    if (T > kMaxT) {
        K::Gemm32 r;
        r.x = xr;
        r.w = L.router;
        r.y = lg_r;
        r.T = T;
        r.N = E;
        r.K = N;
        K::gemm32(r, pr.gscr, st);
    } else {
        constexpr int kRows = nck::kThreads / 32;
        K::k_gemv_f32<<<dim3((unsigned) ((E + kRows - 1) / kRows), T), nck::kThreads, 0, st>>>(L.router, xr, lg_r, N, E,
                                                                                               1.f);
    }
    K::k_route_w<<<(unsigned) ((T + K::kRouteBlock / 32 - 1) / (K::kRouteBlock / 32)), K::kRouteBlock, 0, st>>>(
        lg_r, L.probs_b, E, Kp, g.w_norm, g.w_scale, T, ids, ewts, g.bias_on_logits);
    check("router");
}

void Engine::publish(const Layer& L, int li, const lamina::core::ExpertRows& r, int T) {
    if (!shared(li)) {
        if (ram.split(li) && T <= kMaxT) ram.publish(li, r.ids, r.x, T);   // (a chunk's: experts_here)
        return;
    }
    if (by_flags) {
        home().exchange.post(r, T);
        return;
    }
    home().exchange.send(half, r, T);
    if (n_cards() == 1) peers_half(home(), half, L, T);   // (else run_chunks', once the rows are out)
}

void Engine::experts_here(const Layer& L, int li, int T) {
    const int Kp = (int) m->g.top_k, LT = (int) m->g.n_latent;
    const bool chunk = T > kMaxT;
    if (chunk && use_mmq) experts_mmq(L, li, T);
    else
        for (int r0 = 0; r0 < T; r0 += kMaxT) {
            const int n = std::min(kMaxT, T - r0);
            if (ram.split(li) && chunk) ram.publish(li, ids + (size_t) r0 * Kp, lat + (size_t) r0 * LT, n);
            experts_rows(L, li, r0, n);
        }
    K::k_moe_sum<<<dim3(nck::blocks(LT), T), nck::kThreads, 0, st>>>(erows, ewts, lsum, Kp, LT,
                                                                     chunk && use_mmq ? rinv : nullptr);
    check("experts");
}

void Engine::moe_start(const Layer& L, int li, int T) {
    const lamina::core::ExpertRows r{ids, ewts, lat};
    const auto shared_expert = [&] {
        const lamina::prefill::Products::SecondImage image(pr, T);
        mlp(L, T);
    };
    // a graph has the shared expert on a branch: beside all of this, or, where other cards compute experts, behind the
    // rows they wait for, which it would delay.  Else (and with experts in RAM, whose picks the CPU waits for) it runs
    // once the picks are out
    constexpr int kNone = lamina::core::GraphBranches::kNone;
    const auto start = [&] { return ram.split(li) ? kNone : pr.branches.launch(st, shared_expert); };
    int branch = shared(li) ? kNone : start();
    const auto latent = [&] {
        quant(xr, (int) m->g.n_embd, T);
        mm(L.latent_down, lat, T);
    };
    beside(latent, [&] { route(L, T); });
    publish(L, li, r, T);
    if (shared(li)) branch = start();
    if (branch == kNone) shared_expert();
    if (!shared(li)) experts_here(L, li, T);
    else if (n_held > 0) share(*this, L, r, lsum, T);
    pr.branches.join(branch, st);   // (before a wait for the other cards: a waiting kernel slows those beside it)
}

void Engine::moe_end(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int LT = (int) g.n_latent;
    if (shared(li)) {
        if (by_flags) home().exchange.add(lsum, n_held > 0, T);
        else home().exchange.collect(half, lsum, n_held > 0, T);
    }
    nck::k_rms<<<T, nck::kThreads, 0, st>>>(lsum, L.routed_norm, lsum, LT, g.eps);
    check("routed_norm");
    quant(lsum, LT, T);
    mm(L.latent_up, o2, T);
}

void Engine::share(Card& c, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T) {
    if (T > kMaxT && use_mmq) {
        share_chunk(c, L, r, sum, T);
        return;
    }
    const size_t Kp = (size_t) m->g.top_k, LT = (size_t) m->g.n_latent;
    for (int r0 = 0; r0 < T; r0 += kMaxT)
        share_rows(c, L, {r.ids + (size_t) r0 * Kp, r.wts + (size_t) r0 * Kp, r.x + (size_t) r0 * LT},
                   sum + (size_t) r0 * LT, std::min(kMaxT, T - r0));
}

void Engine::share_rows(Card& c, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T) {
    const int Kp = (int) m->g.top_k, LT = (int) m->g.n_latent, n_ent = T * Kp;
    c.pr.quant(r.x, LT, T, c.st);
    group(c, L, r.ids, n_ent, c.slot, L.shares[(size_t) c.share_at]);
    grouped(c, L, c.grp_ptr, n_ent, c.erows);
    K::k_held_sum<<<dim3(nck::blocks(LT), T), nck::kThreads, 0, c.st>>>(c.erows, r.wts, r.ids, c.slot, sum, Kp, LT,
                                                                        nullptr);
    check("a share's rows");
}

void Engine::share_chunk(Card& c, const Layer& L, const lamina::core::ExpertRows& r, float* sum, int T) {
    const int Kp = (int) m->g.top_k, LT = (int) m->g.n_latent, n_ent = T * Kp;
    // the entries sorted by the expert's place here, those of other cards' experts last (no product reads them)
    K::ram_lookup(r.ids, n_ent, c.place, c.ent_place, c.st);
    CK(K::sort_entries(c.ent_place, n_ent, Kp, c.n_held + 1, c.rcnt, c.rcur, c.rbounds, c.rmax, c.ent_dst, c.ent_tok,
                       c.rinv, c.st));
    const MMQ::Product up = up_product(c, L, L.shares[(size_t) c.share_at], c.n_held, r.x, T);
    c.pr.mctx->run_all(up, c.n_held, nullptr, down_product(c, L), activation(c, L, c.rbounds + c.n_held), c.st);
    K::k_held_sum<<<dim3(nck::blocks(LT), T), nck::kThreads, 0, c.st>>>(c.erows, r.wts, r.ids, c.slot, sum, Kp, LT,
                                                                        c.rinv);
    check("a share's chunk");
}

void Engine::peer_window(int p, int T) {
    const Peer& c = home().peers[(size_t) p];
    for (int li = m->stages.begin(cur); li < m->stages.end[(size_t) cur]; ++li) {
        if (!m->g.moe(li)) continue;
        home().exchange.take(p + 1, c.in[0], T);
        share(*c.on, m->layers[(size_t) li], c.in[0], c.sum[0], T);
        home().exchange.answer(p + 1, c.sum[0], T);
    }
}

void Engine::peers_half(Home& at, int h, const Layer& L, int T) {
    for (int p = 0; p < (int) at.peers.size(); ++p) {
        const Peer& c = at.peers[(size_t) p];
        const lamina::core::OnDevice on(c.on->dev);
        at.exchange.receive(p + 1, h, c.in[h], T);
        share(*c.on, L, c.in[h], c.sum[h], T);
        at.exchange.reply(p + 1, h, c.sum[h], T);
    }
}

void Engine::head(const float* rows, int n) {
    const Geometry& g = m->g;
    quant(rows, (int) g.n_embd, n);
    mm(m->head, logits, n);
    K::argmax_rows(logits, n, (int) g.n_vocab, argmax_scratch, pick, st);
}

void Engine::commit_part(int n, int first) {
    const Geometry& g = m->g;
    const int H = (int) g.ssm_heads, C = (int) g.ssm_channels();
    const auto layer = [&](int li, cudaStream_t on) {
        const Layer& L = m->layers[(size_t) li];
        if (L.attn) return;
        const GdpWindow w = gdp_rows(g, wins[(size_t) li], first);
        const GdpState& s = states[(size_t) li];
        const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
        nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, on>>>(in, s.conv, n);
        const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
        nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, on>>>(s.s, w.mix, C, gates, H,
                                                                                              nullptr, n, true);
    };
    // (the layers' states are apart: as many at once as there are branches)
    const int begin = m->stages.begin(cur), end = m->stages.end[(size_t) cur];
    pr.branches.each(st, std::min(lamina::core::GraphBranches::kMost, end - begin), [&](int i, cudaStream_t on) {
        for (int li = begin + i; li < end; li += lamina::core::GraphBranches::kMost) layer(li, on);
    });
    check("commit");
}

void Engine::mtp_body(const int32_t* p0, int64_t at, int R, const float* h0, int nh, const float* h1, bool head_on) {
    const Geometry& g = m->g;
    const Mtp& M = m->mtp;
    const Layer& L = M.L;
    const int N = (int) g.n_embd;
    const int64_t n = (int64_t) R * N;
    // x = eh_proj [rms(e) enorm | rms(h) hnorm]; the attention's input rms(x) attn_norm, the routed rms(x) pre_exp_norm
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, p0 + 1, R, N, x, st);
    picture_rows(x, R);   // (a prompt chunk's rows: mtp_after's)
    nck::k_mtp_in<<<R, nck::kThreads, 0, st>>>(x, h0, nh, h1, M.enorm, M.hnorm, mcat, N, g.eps);
    quant(mcat, 2 * N, R);
    mm(M.eh_proj, mx, R);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.attn_norm, x, N, g.eps);
    if (L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.pre_exp_norm, xr, N, g.eps);
    attention(L, cells.back(), p0, picks_at(at, R), R);
    // r = x + attention; out = r + moe(rms(r) ffn_norm, the routed input), into mx
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, nullptr, n);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, x, N, g.eps);
    if (!L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, xr, N, g.eps);
    moe(L, -1, R);
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, o2, n);
    check("mtp");
    if (!head_on) return;
    nck::k_rms<<<1, nck::kThreads, 0, st>>>(mx + (size_t) (R - 1) * N, M.shnorm, hseed, N, g.eps);
    draft_head();
}

void Engine::draft_head() {
    const bool floor = draft_min_p > 0.f;
    if (vocab.wide()) {
        head(hseed, 1);
        if (floor) K::row_top_prob_split(logits, 1, (int) m->g.n_vocab, pick, pick_prob, prob_scratch, st);
        return;
    }
    quant(hseed, (int) m->g.n_embd, 1);
    if (head_copy.on()) {
        head_copy.pick(hseed, pr.xq, pick, pick_prob, st);
        return;
    }
    Mat first = m->head;   // (its first rows: the matrix is row-major, so they are its first bytes)
    first.n_out = vocab.n;
    mm(first, logits, 1);
    const bool tail = dtail.rows.d != nullptr;
    if (tail) mm(dtail.rows, logits + vocab.n, 1);
    const int width = (int) vocab.n + (tail ? (int) dtail.rows.n_out : 0);
    K::argmax_rows(logits, 1, width, argmax_scratch, pick, st);
    if (floor) K::row_top_prob_split(logits, 1, width, pick, pick_prob, prob_scratch, st);   // (the pick in the row)
    if (tail) K::pick_tail(pick, vocab.n, dtail.ids, st);
}

void Engine::mtp_after(int T) {
    const int N = (int) m->g.n_embd, first = first_half(T);
    mtp_body(pos0, pos, first, hpend, 1, hfin, false);
    if (first < T) {   // (an expert split's chunk in the passes its buffers hold)
        int32_t* const map = d_map;
        if (map != nullptr) d_map += first;
        mtp_body(half_pos0, pos + first, T - first, hfin + (size_t) (first - 1) * N, T - first, nullptr, false);
        d_map = map;
    }
    CK(cudaMemcpyAsync(hpend, hfin + (size_t) (T - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

void Engine::mtp_rows(int64_t at, int R, bool chained) {
    const auto body = [&] { mtp_body(mpos0, at, R, chained ? hseed : hpend, R, nullptr, true); };
    if (use_graphs)
        lamina::core::graph_launch(
            st, gm[chained ? 1 : 0][picks_at(at, R) ? 1 : 0][vocab.wide() ? 1 : 0][draft_min_p > 0.f ? 1 : 0][R], body);
    else body();
}

struct Pass {
    int li = -1;         // the layer it is at (-1: before the first)
    bool away = false;   // layer li's experts are under way on the other cards
    nck::HcWrite pend;   // the last part's write, applied with the next part's read
};

/// A stage's way through the chunks (Engine::run_chunks): the chunks it took up, has the streams of and is through
/// with, the halves of the one it is at
struct StageRun {
    struct Half {
        Pass pass;
        int steps = 0;         // up to the next layer whose experts other cards compute, each
        bool served = false;   // they have been given the last step's rows
        bool done = false;
    };
    int64_t begun = 0, taken = 0, ended = 0;
    Half half[kHalves];
};

void Engine::part_body(int T, int heads) {
    if (by_flags && cur > 0) homes[(size_t) cur - 1].hand.take(hs, T);
    Pass p;
    (void) advance(p, T, heads, false);
    if (by_flags && !last_card()) home().hand.post(hs, T);
}

bool Engine::advance(Pass& p, int T, int heads, bool pause) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    if (p.li < 0) {
        p.li = m->stages.begin(cur);
        if (cur == 0) {   // the embedding's rows as every stream
            K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, pos0 + 1, T, N, x, st);
            picture_rows(x, T);
            const int64_t n = (int64_t) T * N;
            nck::k_streams<<<nck::blocks(n), nck::kThreads, 0, st>>>(x, hs, N, T);
        }
    }
    auto hc = [&](nck::HcRead r0, nck::HcRead r1) {
        const int reads = (r0.out ? 1 : 0) + (r1.out ? 1 : 0);
        nck::k_hc<<<T, nck::kRowThreads, nck::hc_smem(N, reads), st>>>(hs, N, p.pend, r0, r1, g.eps);
        check("k_hc");
        p.pend = {};
    };
    for (; p.li < m->stages.end[(size_t) cur]; ++p.li) {
        const int li = p.li;
        const Layer& L = m->layers[(size_t) li];
        if (!p.away) {
            hc({L.hc_attn.read, L.attn_norm, x}, g.moe(li) ? nck::HcRead{L.hc_moe, L.pre_exp_norm, xr} : nck::HcRead{});
            if (L.attn) attention(L, cells[(size_t) li], pos0, picks(T), T);
            else deltaproduct((size_t) li, T);
            p.pend = {L.hc_attn.mix, L.hc_attn.write, o};
            if (!g.has_ffn(li)) continue;
            hc({L.hc_ffn.read, L.ffn_norm, x}, {});
            if (g.moe(li)) moe_start(L, li, T);
            else mlp(L, T);
            if (g.moe(li) && pause) {
                p.away = true;
                return false;
            }
        }
        p.away = false;
        if (g.moe(li)) moe_end(L, li, T);
        p.pend = {L.hc_ffn.mix, L.hc_ffn.write, o, g.moe(li) ? o2 : nullptr};
    }
    if (!last_card()) {
        hc({}, {});   // (the last write, before the hand-off)
        return true;
    }
    if (heads == 0 && !mtp()) return true;   // (the streams are the forward's alone; the MTP block reads every row's)
    hc({m->hc_head, m->out_norm, hfin}, {});
    if (heads > 0) head(hfin + (size_t) (T - heads) * N, heads);
    return true;
}

/// The current card's rows of half h of a chunk (its first `r0` rows left out) in place of the whole chunk's, for what
/// a paused pass keeps, and their position, as long as this lives
struct Engine::HalfRows {
    Engine& e;
    float *hs, *o, *hfin, *lsum, *lat, *ewts;
    int32_t *ids, *pos0, *d_map;
    int64_t pos;

    HalfRows(Engine& en, const Chunk& c, int h, int r0)
        : e(en), hs(en.hs), o(en.o), hfin(en.hfin), lsum(en.lsum), lat(en.lat), ewts(en.ewts), ids(en.ids),
          pos0(en.pos0), d_map(en.d_map), pos(en.pos) {
        const Geometry& g = e.m->g;
        const size_t r = (size_t) r0, N = (size_t) g.n_embd;
        e.hs += r * g.hc * N;
        e.o += r * N;
        e.hfin += r * N;
        e.lsum += r * g.n_latent;
        e.lat += r * g.n_latent;
        e.ids += r * g.top_k;
        e.ewts += r * g.top_k;
        if (e.d_map != nullptr) e.d_map += r;
        if (h > 0) e.pos0 = e.half_pos0;
        e.pos = c.at + r0;
        e.half = h;
    }
    ~HalfRows() {
        e.hs = hs;
        e.o = o;
        e.hfin = hfin;
        e.lsum = lsum;
        e.lat = lat;
        e.ewts = ewts;
        e.ids = ids;
        e.pos0 = pos0;
        e.d_map = d_map;
        e.pos = pos;
    }
    HalfRows(const HalfRows&) = delete;
    HalfRows& operator=(const HalfRows&) = delete;
};

bool Engine::advance_half(Pass& p, const Chunk& c, int h) {
    const int rows = half_rows(c, h), r0 = h == 0 ? 0 : c.T - rows;
    const HalfRows view(*this, c, h, r0);
    lamina::core::StageHand* const from = cur > 0 ? &homes[(size_t) cur - 1].hand : nullptr;
    if (p.li < 0) {
        if (!last_card()) home().hand.clear(h);
        if (from != nullptr) from->receive(h, hs, rows);
    }
    if (!advance(p, rows, r0 + rows == c.T ? c.heads : 0, true)) return false;
    if (!last_card()) home().hand.send(h, hs, rows);
    if (from != nullptr) from->through(h, last_card() ? st : home().hand.out());
    return true;
}

int Engine::half_rows(const Chunk& c, int h) const {
    const int first = first_half(c.T);
    return h == 0 ? first : c.T - first;
}

bool Engine::ask_peers(int s, StageRun& f, const Chunk& c) {
    for (int h = 0; h < kHalves; ++h) {
        StageRun::Half& at = f.half[h];
        if (!at.pass.away || at.served || !homes[(size_t) s].exchange.rows_out(h)) continue;
        peers_half(homes[(size_t) s], h, m->layers[(size_t) at.pass.li], half_rows(c, h));
        at.served = true;
        return true;
    }
    return false;
}

int Engine::next_half(int s, const StageRun& f) const {
    const bool alone = n_cards() == 1;
    for (int h = kHalves - 1; h >= 0; --h) {   // (the half behind first; it stays behind: the states' order)
        const StageRun::Half& at = f.half[h];
        if (at.done || (h > 0 && !f.half[0].done && f.half[0].steps <= at.steps)) continue;
        if (alone || (at.steps == 0 ? s == 0 || homes[(size_t) s - 1].hand.rows_out(h)
                                    : at.served && homes[(size_t) s].exchange.sums_in(h)))
            return h;
    }
    return -1;
}

bool Engine::owes_no_answer(int s) const {
    const int gpu = m->stages.dev[(size_t) s];
    for (const Home& h : homes)
        for (size_t p = 0; p < h.peers.size(); ++p)
            if (h.peers[p].on->dev == gpu && !h.exchange.answered((int) p + 1)) return false;
    return true;
}

void Engine::enter_chunk(StageRun& f, const Chunk& c) {
    if (!last_card() && f.begun > 0) keep_states((int) ((f.begun - 1) % n_cards()), false);
    for (int h = 0; h < kHalves; ++h) {
        f.half[h] = {};
        f.half[h].done = half_rows(c, h) == 0;
    }
    ++f.begun;
}

bool Engine::step_half(StageRun& f, const Chunk& c, int h) {
    StageRun::Half& at = f.half[h];
    at.served = false;
    at.done = advance_half(at.pass, c, h);
    ++at.steps;
    const auto each = [&](auto what) { return std::all_of(std::begin(f.half), std::end(f.half), what); };
    if (each([](const StageRun::Half& i) { return i.steps > 0 || i.done; })) f.taken = f.begun;
    return each([](const StageRun::Half& i) { return i.done; });
}

bool Engine::land_chunk(const std::vector<StageRun>& stages, int slot_, const Chunk& c,
                        const std::function<bool(const Chunk&)>& land) {
    const int before = n_cards() - 1;   // the stages that may be at a later chunk
    for (int s = 0; s < before; ++s)
        homes[(size_t) s].landed = stages[(size_t) s].begun > stages.back().ended ? slot_ : -1;
    const bool on = land(c);
    for (int s = 0; s < before; ++s) {
        const int from = std::exchange(homes[(size_t) s].landed, -1);
        if (on || from < 0) continue;
        use_card(s);
        keep_states(from, true);
    }
    return on;
}

void Engine::run_chunks(const std::function<bool(Chunk&)>& next, const std::function<void(const Chunk&)>& enter,
                        const std::function<bool(const Chunk&)>& land) {
    const int S = n_cards();
    std::vector<StageRun> stages((size_t) S);
    std::vector<Chunk> chunks((size_t) S);   // those under way, by number
    by_flags = false;
    bool more = true, on = true;
    // stage s may take up its next chunk: the stage before is through with it, the one after has the streams of the
    // chunk before (their pinned memory is free)
    const auto enters = [&](int s) {
        const StageRun& f = stages[(size_t) s];
        if (s == 0 ? !more : stages[(size_t) s - 1].ended == f.begun) return false;
        return s + 1 == S || stages[(size_t) s + 1].taken == f.begun;
    };
    // what stage s can queue now, queued: false: nothing
    const auto runs = [&](int s) {
        StageRun& f = stages[(size_t) s];
        if (f.begun == f.ended) {
            Chunk& c = chunks[(size_t) (f.begun % S)];
            if (!enters(s) || (s == 0 && !(more = next(c)))) return false;
            use_card(s);
            enter_chunk(f, c);
            enter(c);
            return true;
        }
        const int n = (int) (f.ended % S);
        const Chunk& c = chunks[(size_t) n];
        if (S > 1 && ask_peers(s, f, c)) return true;
        const int h = next_half(s, f);
        if (h < 0 || (S > 1 && !owes_no_answer(s))) return false;
        use_card(s);
        if (!step_half(f, c, h)) return true;
        ++f.ended;
        if (s + 1 == S) on = land_chunk(stages, n, c, land);
        return true;
    };
    const auto under_way = [&] {
        return more ||
               std::any_of(stages.begin(), stages.end(), [&](const StageRun& f) { return f.ended < stages[0].begun; });
    };
    while (on && under_way()) {
        bool any = false;
        for (int s = S - 1; on && s >= 0; --s) any = runs(s) || any;
        if (!any) lamina::core::poll_pause();
    }
    use_card(S - 1);
}

void Engine::picture_rows(float* rows, int T) {
    if (map_on) K::put_rows<<<T, nck::kThreads, 0, st>>>(rows, d_img, d_map, (int) m->g.n_embd);
}

bool Engine::graphed(int T, int heads) const { return use_graphs && T <= kMaxT && heads == T && !map_on; }

cudaGraphExec_t& Engine::window_graph(int T) {   // (one each: the rows, whether the indexer picks)
    const int picked = picks(T) ? 1 : 0;
    return shared_pass.on() ? shared_pass.graph(picked) : gx[verifying ? 1 : 0][picked][T];
}

void Engine::forward_part(int T, int heads) {
    if (graphed(T, heads)) {
        ram.window(cur, T, [&] { lamina::core::graph_launch(st, window_graph(T), [&] { part_body(T, heads); }); });
        return;
    }
    part_body(T, heads);
}

void Engine::forward_graphs(int T) {
    by_flags = true;
    // every graph captured before any runs: a kernel's load waits for the card's running ones, and one of those that
    // waits for another card would never end
    each_card([&](int) {
        for (int p = 0; p < (int) home().peers.size(); ++p) {
            Peer& c = home().peers[(size_t) p];
            const lamina::core::OnDevice on(c.on->dev);
            if (c.gx[T] == nullptr) c.gx[T] = lamina::core::graph_capture(c.on->st, [&] { peer_window(p, T); });
        }
        cudaGraphExec_t& own = window_graph(T);
        if (own == nullptr) own = lamina::core::graph_capture(st, [&] { part_body(T, T); });
    });
    each_card([&](int) {
        for (const Peer& c : home().peers) {   // (first: the stage's part waits for them)
            const lamina::core::OnDevice on(c.on->dev);
            CK(cudaGraphLaunch(c.gx[T], c.on->st));
            (void) cudaStreamQuery(c.on->st);   // (submitted now)
        }
        CK(cudaGraphLaunch(window_graph(T), st));
        (void) cudaStreamQuery(st);
    });
}

void Engine::forward(int T, int heads, bool verify) {
    verifying = verify;
    if (expert_split() && graphed(T, heads)) forward_graphs(T);
    else if (expert_split()) {
        bool given = false;
        run_chunks(
            [&](Chunk& c) {
                c = {pos, T, heads};
                return !std::exchange(given, true);
            },
            [](const Chunk&) {}, [](const Chunk&) { return true; });
    } else
        for (int s = 0; s < n_cards(); ++s) {
            use_card(s);
            forward_part(T, heads);
            if (s + 1 < n_cards()) hand(s + 1, T);
        }
    verifying = false;
}

}   // namespace lamina::nemochonk
