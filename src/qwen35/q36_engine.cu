// src/qwen35/q36_engine.cu - the qwen35 engine's methods that launch kernels (q36_engine.hpp): a forward's layers
// (the GDN and the attention, the MoE block, the dense FFN), the F32 products, the head and the argmax, the MTP
// block's forward, the LoRA sites, the rows' and the sessions' kernels; the kernels: q36_engine_kernels.cuh (in its
// anonymous namespace: they keep their names), q36_kernels.cuh, q36_attn.cuh, q36_lora.cuh.
#include "q36_attn.cuh"
#include "q36_engine.hpp"
#include "q36_kernels.cuh"
#include "q36_lora.cuh"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/fa_dec.cuh"
#include "lamina/kernels/gdn_norm.cuh"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/q8_halves.cuh"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/prefill/kernels.hpp"

// ------------------------------------------------------------------------------------------------ the kernels
// (an anonymous namespace: q36_engine_kernels.cuh's kernels keep their names; what they read declared there, and
// again in tests/kernels/q36k_parity.cu, which includes them too)
namespace {
using lamina::kernels::block128_sum;
using lamina::kernels::gated;
using lamina::kernels::sigmoid_expf;
using lamina::kernels::silu_expf;
using lamina::kernels::silu_rn;
using lamina::kernels::warp_dot_f32;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;
using lamina::qwen35::kArgBlocks;
using lamina::qwen35::kChunkCells;
using lamina::qwen35::kConvTile;
using lamina::qwen35::kKvQ8Row;
using lamina::qwen35::kThreads;

#include "q36_engine_kernels.cuh"
}   // namespace

namespace lamina::qwen35 {

void Engine::make_attention() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax;
    n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
    const FaPrompt fa = kFaPrompt[m->kv_q8][g.n_head / g.n_head_kv - 1];
    CK(cudaFuncSetAttribute(fa, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) q36a::smem_bytes(m->kv_q8)));
    // the prompt attention's blocks at once: its registers and shared memory against the card's SMs
    int per_sm = 0, sms = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fa, q36a::kThreads, q36a::smem_bytes(m->kv_q8)));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    fa_slots = per_sm * sms;
    att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, kGemmT));   // the decode branch's rows
    pacc = dzero<float>((size_t) att_rows * n_chunk * g.head_dim);
    pm = dzero<float>((size_t) att_rows * n_chunk);
    pl = dzero<float>((size_t) att_rows * n_chunk);
}

void Engine::f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
    if (T <= kGemmT) {
        k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
        return;
    }
    if (n_in % 4 == 0) {
        // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows
        // per thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
        const int tm = n_out > 64 ? 4 : 1;
        const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
        const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
        const int kz = (n_in / want + 15) / 16 * 16;
        const int splits = (n_in + kz - 1) / kz;
        float* dst = splits > 1 ? sk_part : out;
        if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
        else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
        if (splits > 1)
            k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
        return;
    }
    lamina::kernels::Gemm32 g;   // (an input that is no multiple of four values wide)
    g.x = xin;
    g.w = W;
    g.y = out;
    g.T = T;
    g.N = n_out;
    g.K = n_in;
    lamina::kernels::gemm32(g, gscratch, st);
}

void Engine::apply(const Mat& w, const float* xin, const void* xq81, float* out, int T) {
    const bool floats = lamina::prefill::float_matrix(w);
    if (T <= kGemmT) {
        if (floats) lamina::prefill::float_window(w, xin, out, T, st);
        else mmq(w, xq81, out, T);
    } else if (floats) {
        if (w.type != GgmlType::F32) image16(w.type == GgmlType::BF16, T);
        lamina::prefill::float_chunk(w, px, reinterpret_cast<const uint16_t*>(x16), out, T, gscratch, st);
    } else if (mq_dx != nullptr && MMQ::fits(w.type, w.n_out)) {
        if (pq != w.type) {
            MMQ::quantize(px, nullptr, mq_dx, w.type, pn, pn, T, st);
            pq = w.type;
        }
        mctx->run_dense(w.d, w.type, w.n_out, w.n_in, mq_dx, T, out, w.n_out, st);
    } else {
        image16(false, T);
        gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
    }
}

void Engine::image16(bool bf16, int T) {
    const int type = bf16 ? GgmlType::BF16 : GgmlType::F16;
    if (p16 == type) return;
    lamina::prefill::round16(px, reinterpret_cast<uint16_t*>(x16), (int64_t) pn * T, bf16, st);
    p16 = type;
}

void Engine::add_rms_post(const Layer& L, int T) { xq_post = row_end(y, nullptr, L.post_norm, h, T); }

bool Engine::row_end(const float* wr, const float* cv, const float* wn, float* hout, int T) {
    const int N = (int) m->g.n_embd;
    const bool mkq = fast_k && T <= kGemmT && wn != nullptr && hout == h;   // the next product's input, quantized here
    const auto launch = [&](auto steer) {
        q36k::k_row_end<decltype(steer)::value>
            <<<T, q36k::kRowEndThreads, 0, st>>>(x, wr, cv, wn, hout, mkq ? (K::BlockQ8_1*) xq : nullptr, N, m->eps);
    };
    if (cv != nullptr) launch(std::true_type{});
    else launch(std::false_type{});
    if (mkq) il_stale(xq);
    return mkq;
}

bool Engine::route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
    const int Kp = (int) m->top_k;
    grouped_by_route = false;
    if (!fast_k || T > q36k::kRouteGroupTokens || m->g.n_expert != K::kRouteA3BExperts || Kp != K::kRouteA3BPicks)
        return false;
    if (slot_of)
        q36k::k_route_group<true><<<1, dim3(32, q36k::kRouteGroupTokens), 0, st>>>(
            logits_r, ids, ewts, T, ld, slot_of, L.ex.card, L.ex.stride, grp_ptr, grp_start, n_groups, ent_dst,
            ent_tok);
    else
        q36k::k_route_group<false><<<1, dim3(32, q36k::kRouteGroupTokens), 0, st>>>(
            logits_r, ids, ewts, T, ld, nullptr, L.ex.card, L.ex.stride, grp_ptr, grp_start, n_groups, ent_dst,
            ent_tok);
    grouped_by_route = true;
    return true;
}

void Engine::group_entries(const Layer& L, const uint8_t* blobs, const int32_t* cell, const int32_t* picks, int T) {
    if (grouped_by_route) {   // route_group did it
        grouped_by_route = false;
        return;
    }
    const int Kp = (int) m->top_k, n_ent = T * Kp, E = (int) m->g.n_expert;
    const auto launch = [&](auto some) {
        constexpr bool kSome = decltype(some)::value;
        if (fast_k && n_ent <= K::kGroupRankEntries)
            K::group_rank<kSome><<<1, K::kGroupRankEntries, 0, st>>>(picks, n_ent, Kp, cell, blobs, L.ex.stride,
                                                                     grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
        else
            K::group_serial<512, kSome><<<1, kThreads, 0, st>>>(picks, n_ent, Kp, E, cell, blobs, L.ex.stride, grp_ptr,
                                                                grp_start, n_groups, ent_dst, ent_tok);
    };
    if (cell != nullptr) launch(std::true_type{});
    else launch(std::false_type{});
}

void Engine::expert_rows(const Layer& L, int li, int r0, int T) {
    const int N = (int) m->g.n_embd, Kp = (int) m->top_k, n_ent = T * Kp;
    const int32_t* const picks = ids + (size_t) r0 * Kp;
    const bool floats = L.L.gu_act == GgmlType::F32;
    const int64_t row = floats ? N * (int64_t) sizeof(float) : (int64_t) (N / 32) * kQ8_1Bytes;
    const auto* const x_rows = floats ? reinterpret_cast<const uint8_t*>(h) : static_cast<const uint8_t*>(xq);
    const auto run = [&](const unsigned long long* blobs) {
        K::native_expert_grouped(L.L, blobs, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, m->g.n_expert), n_ent, x_rows + (size_t) r0 * row, row, escr,
                                 eparts + (size_t) r0 * Kp * N, st);
    };
    const bool divided = ram.split(li);
    group_entries(L, L.ex.card, divided ? ram.slots(li) : nullptr, picks, T);
    run(grp_ptr);
    if (!divided || ram.cpu()) return;
    group_entries(L, L.ex.ram, ram.ram_cells(li), picks, T);   // those in RAM on the card too, their blobs into VRAM
                                                               // first
    run(ram.stage(li, grp_ptr, n_groups));
}

void Engine::experts_mmq(const Layer& L, int li, int T) {
    const int N = (int) m->g.n_embd, Kp = (int) m->top_k, FF = (int) m->g.n_ff, E = (int) m->g.n_expert, n_ent = T * Kp;
    const bool divided = ram.split(li);
    const bool bf16 = L.L.d_type == GgmlType::BF16;
    const lamina::core::ChunkOrder* const c = divided ? ram.plan_chunk(li, ids, n_ent) : nullptr;
    // the entries sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
    // combine reads through entry -> sorted row
    CK(K::sort_entries(ids, n_ent, Kp, E, rcnt, rcur, rbounds, rmax, ent_dst, ent_tok, rinv, st));
    MMQ::Product gu;
    gu.max_rows = T;   // (a token picks an expert once)
    if (c != nullptr) {
        gu.max_rows = c->max_rows;
        gu.bounds_h = c->bounds.data();
    } else if (divided) {   // (streamed: the host waits for no layer)
        gu.opt_rows = (n_ent + E - 1) / E;
    } else if (bf16) {
        CK(cudaMemcpyAsync(h_bounds, rbounds, (size_t) (E + 1) * 4, cudaMemcpyDeviceToHost, st));
        CK(lamina::core::wait_stream(st));
        gu.bounds_h = h_bounds;
        for (int e = 0; e < E; ++e)
            gu.max_rows = std::max<int64_t>(e == 0 ? 0 : gu.max_rows, h_bounds[e + 1] - h_bounds[e]);
    } else {
        CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
        CK(lamina::core::wait_stream(st));
        gu.max_rows = hpin[10];
    }
    if (L.L.gu_type != GgmlType::BF16) MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
    gu.w = L.ex.card;
    gu.type = L.L.gu_type;
    gu.w_rows = 2 * FF;
    gu.w_cols = N;
    gu.expert_bytes = L.ex.stride;
    gu.n = E;
    gu.xq = mq_x;
    gu.bounds = rbounds;
    gu.ids = ident;
    gu.ids_rows = ident_rows;
    gu.total_rows = n_ent;
    gu.dst = mq_gu;
    gu.ld_dst = 2 * FF;
    const auto act = [&](int64_t row, int64_t rows) {
        MMQ::swiglu(mq_gu + row * 2 * FF, mq_h + row * FF, rows, FF, false, st);
    };
    if (bf16) {
        const auto part = [&](const uint8_t* w, int first, int n) { experts_bf16(L, w, first, n, gu, act); };
        if (divided) ram.run_chunk(li, h, ent_tok, eparts, part);
        else part(L.ex.card, 0, E);
        return;
    }
    const MMQ::Context::Down down{L.L.down_off, L.L.d_type, mq_h, mq_hq, eparts};
    if (!divided) mctx->run_all(gu, E, nullptr, down, act, st);
    else if (c == nullptr)
        ram.run_streamed(li, [&](const uint8_t* rest) { mctx->run_all(gu, L.ex.on_card, rest, down, act, st); });
    else
        ram.run_chunk(li, h, ent_tok, eparts, [&](const uint8_t* w, int first, int n) {
            mctx->run_part(gu, w, first, n, down, rrel, act, st);
        });
}

void Engine::experts_bf16(const Layer& L, const uint8_t* w, int first, int n, const MMQ::Product& gu,
                          const MMQ::Context::Act& act) {
    const int N = (int) m->g.n_embd, FF = (int) m->g.n_ff;
    const lamina::prefill::Bf16Experts there{w, L.ex.stride, gu.bounds_h + first, n};
    const int64_t row = there.bounds[0], rows = there.bounds[n] - row;
    if (rows == 0) return;
    if (L.L.gu_type == GgmlType::BF16) {
        lamina::prefill::gather_bf16(h, ent_tok + row, ex16, rows, N, st);
        lamina::prefill::bf16_experts(there, 0, ex16, N, mq_gu + row * 2 * FF, 2 * FF, gscratch, st);
    } else {
        MMQ::Product p = gu;
        p.w = w;
        p.n = n;
        p.bounds += first;
        p.bounds_h += first;
        mctx->run(p, st);
    }
    act(row, rows);
    lamina::prefill::round16(mq_h + row * FF, ex16, rows * FF, true, st);
    lamina::prefill::bf16_experts(there, L.L.down_off, ex16, FF, eparts + row * N, N, gscratch, st);
}

void Engine::moe_end(int T, const int32_t* prow, const float* shared, const float* sgate_in, const float* wn,
                     float* hout, int sgs, const float* cv) {
    const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
    const bool small = fast_k && T <= K::kMmvqMaxCols && N <= q36k::kMoeOutSmallN && N % q36k::kMoeOutTree == 0 &&
                       Kp <= q36k::kMoeOutMaxK;
    if (small) {
        const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
        const auto launch = [&](auto steer) {
            q36k::k_moe_out_small<decltype(steer)::value>
                <<<T, q36k::kMoeOutSmallThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate_in, sgs, wn, hout, N,
                                                          m->eps, mkq ? (K::BlockQ8_1*) xq : nullptr, cv);
        };
        if (cv != nullptr) launch(std::true_type{});
        else launch(std::false_type{});
        if (mkq) il_stale(xq);
        xq_ready = mkq;
        return;
    }
    xq_ready = false;
    k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate_in, sgs, cv != nullptr ? nullptr : wn,
                                      hout, N, m->eps);
    if (cv != nullptr) xq_ready = row_end(nullptr, cv, wn, hout, T);
}

void Engine::lora_site(const float* xin, const float* u, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs,
                       bool assign) {
    if (!lora_live || T <= 0) return;
    bool any = false;
    for (const LoraOut& o : outs) any = any || o.lm != nullptr;
    if (!any) return;
    if (T > kGemmT) {
        lora_gemms(xin, ldx, n_in, T, outs);
        return;
    }
    static const int kslice = [] {   // a K split's elements (LAMINA_Q36_LORA_KSLICE: A/B, up to kSliceMax)
        const char* v = std::getenv("LAMINA_Q36_LORA_KSLICE");
        const int k = v ? std::atoi(v) : q36lora::kSliceMax;
        return std::min(q36lora::kSliceMax, std::max(1, k / q36lora::kChunk) * q36lora::kChunk);
    }();
    q36lora::Site s;
    s.x = xin;
    s.u = u;
    s.ldx = ldx;
    s.n_in = n_in;
    s.kslice = kslice;
    s.ks = (n_in + kslice - 1) / kslice;
    s.T = T;
    s.n_ad = n_ad;
    s.scale = d_lscale;
    s.part = l_part;
    auto launch = [&] {
        for (int m_ = 0; m_ < s.n_mem; ++m_) s.ob[m_ + 1] = s.ob[m_] + (s.n_out[m_] + 255) / 256;
        q36lora::k_lora_a<<<dim3((unsigned) s.n_groups, (unsigned) s.ks), 256, 0, st>>>(s);
        q36lora::k_lora_b<<<(unsigned) s.ob[s.n_mem], 256, 0, st>>>(s);
        s.n_seg = s.n_groups = s.R = s.n_mem = 0;
    };
    if (assign)   // the deltas alone: zeros, the pairs then added
        for (const LoraOut& o : outs)
            CK(cudaMemset2DAsync(o.y, (size_t) o.ld * 4, 0, (size_t) o.n * 4, (size_t) T, st));
    // the members in order, a launch taking their pairs while kMaxSeg pairs, kMaxR ranks and 3 members hold them
    for (const LoraOut& o : outs) {
        if (o.lm == nullptr) continue;
        const std::vector<LoraSeg>& segs = o.lm->segs;
        for (size_t i = 0; i < segs.size();) {
            if (s.n_mem == 3 || s.n_seg == q36lora::kMaxSeg || s.R + segs[i].rank > q36lora::kMaxR) launch();
            const int mi = s.n_mem++;
            s.out[mi] = o.y;
            s.ld_out[mi] = o.ld;
            s.n_out[mi] = o.n;
            for (; i < segs.size() && s.n_seg < q36lora::kMaxSeg && s.R + segs[i].rank <= q36lora::kMaxR; ++i) {
                const LoraSeg& pr = segs[i];
                q36lora::Seg& d = s.seg[s.n_seg++];
                d.a = pr.a;
                d.b = pr.b;
                d.alpha = m->loras[(size_t) pr.adapter].alpha;
                d.rank_true = pr.rank_true;
                d.rank = pr.rank;
                d.r0 = s.R;
                d.adapter = pr.adapter;
                d.member = mi;
                d.f32 = pr.f32 ? 1 : 0;
                d.g0 = s.n_groups;
                s.R += pr.rank;
                s.n_groups += pr.rank / q36lora::kGroup;
            }
        }
    }
    if (s.n_mem > 0) launch();
}

void Engine::lora_gemms(const float* xin, int ldx, int n_in, int T, std::initializer_list<LoraOut> outs) {
    const float* sc = h_lscale.data();
    bool f16_ready = false;
    for (const LoraOut& o : outs) {
        if (o.lm == nullptr) continue;
        for (const LoraSeg& pr : o.lm->segs) {
            const float us = sc[(size_t) pr.adapter];
            if (us == 0.f) continue;
            const float scale = q36lora::pair_scale(us, m->loras[(size_t) pr.adapter].alpha, pr.rank_true);
            if (pr.f32) {
                lamina::kernels::Gemm32 a;   // t [T][rank] = x A^T
                a.x = xin;
                a.ldx = ldx;
                a.w = (const float*) pr.a;
                a.y = l_t;
                a.T = T;
                a.N = pr.rank;
                a.K = n_in;
                lamina::kernels::gemm32(a, gscratch, st);
                lamina::kernels::Gemm32 b;   // out += scale t B^T
                b.x = l_t;
                b.w = (const float*) pr.b;
                b.y = o.y;
                b.ldy = o.ld;
                b.T = T;
                b.N = o.n;
                b.K = pr.rank;
                b.alpha = scale;
                b.beta = 1.f;
                lamina::kernels::gemm32(b, gscratch, st);
                continue;
            }
            if (!f16_ready) {   // the input in FP16 once for the site's F16 pairs (x16: the prompt GEMMs' buffer)
                if (!(xin == px && p16 == GgmlType::F16 && pn == n_in)) {
                    const int64_t total = (int64_t) T * n_in;
                    q36lora::k_lora_f16<<<(unsigned) ((total + 255) / 256), 256, 0, st>>>(xin, ldx, x16, n_in, total);
                    p16 = xin == px && pn == n_in && ldx == n_in ? (int) GgmlType::F16 : -1;   // x16 holds the
                                                                                               // projections' input
                                                                                               // again, or not
                }
                f16_ready = true;
            }
            __half* t16 = (__half*) l_t;
            lamina::kernels::Gemm16 a;   // t [T][rank] (halves) = x A^T
            a.x = (const uint16_t*) x16;
            a.w = (const uint16_t*) pr.a;
            a.y = t16;
            a.y_half = true;
            a.T = T;
            a.N = pr.rank;
            a.K = n_in;
            lamina::kernels::gemm16(a, gscratch, st);
            lamina::kernels::Gemm16 b;   // out += scale t B^T
            b.x = (const uint16_t*) t16;
            b.w = (const uint16_t*) pr.b;
            b.y = o.y;
            b.ldy = o.ld;
            b.T = T;
            b.N = o.n;
            b.K = pr.rank;
            b.alpha = scale;
            b.beta = 1.f;
            lamina::kernels::gemm16(b, gscratch, st);
        }
    }
}

void Engine::layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
                   const float* wn, float* hout) {
    if (!L.attn) mixer_gdn(L, li, T, verify);
    else mixer_attention(L, li, T, p0, dpos, graph_mode);
    add_rms_post(L, T);
    if (!m->moe) {
        dense_ffn(L, T, wn, hout);
        return;
    }
    ffn_moe(L, li, T, wn, hout);
}

void Engine::gdn_rates(const Layer& L, int T, float* al, float* be) {
    const int N = (int) m->g.n_embd, HV = (int) m->g.ssm_v_heads;
    if (T <= kGemmT) {
        const float* dab = nullptr;   // the adapters' alpha / beta deltas, added before the epilogues
        if (lora_live && (L.lora_alpha != nullptr || L.lora_beta != nullptr)) {
            lora_site(h, nullptr, N, N, T, {{L.lora_alpha, l_dab, 2 * HV, HV}, {L.lora_beta, l_dab + HV, 2 * HV, HV}},
                      true);
            dab = l_dab;
        }
        k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al, be, N, HV, dab);
        return;
    }
    f32mm(L.alpha, h, al, N, HV, T);
    f32mm(L.beta, h, be, N, HV, T);
    lora_site(h, nullptr, N, N, T, {{L.lora_alpha, al, HV, HV}, {L.lora_beta, be, HV, HV}});
    k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al, L.dt, L.ssm_a, be, HV, T);
}

void Engine::mixer_gdn(const Layer& L, size_t li, int T, bool verify) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads;
    const int C = (int) g.ssm_conv_channels;
    float* qkv_b = verify ? v_qkv[li] : qkv;
    float* hc_b = verify ? v_hc[li] : hc;
    float* al_b = verify ? v_alpha[li] : alpha;
    float* be_b = verify ? v_beta[li] : beta;
    prep_in(T);
    il_ready(xq, {&L.qkv, &L.zg}, T);
    constexpr int kInputs = 3;
    branches.each(st, kInputs, [&](int i, cudaStream_t on) {
        const lamina::core::OnStream part(st, on);
        if (i == 0) apply(L.zg, h, xq, z, T);
        else if (i == 1) gdn_rates(L, T, al_b, be_b);
        else apply(L.qkv, h, xq, qkv_b, T);
    });
    lora_site(h, nullptr, N, N, T,
              {{L.qkv.lora, qkv_b, L.qkv.n_out, L.qkv.n_out}, {L.zg.lora, z, L.zg.n_out, L.zg.n_out}});
    if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
        k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1, !verify,
                                                          d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
        lamina::kernels::fused_gdn_seq(nullptr, hc_b, hc_b + (size_t) HK * 128, hc_b + (size_t) 2 * HK * 128, C, al_b,
                                       be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV, 1, !verify, true, st, rows_G,
                                       d_S_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
    } else {
        // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step
        // and a verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.
        // (Flash-Next's one-token conv is not used here: gdn_conv_l2_multi's 4-tap sum contracts into FMAs
        // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn
        // into a flipped near-tie later; with it the KL is the same, 1.05x / 0.81x the floor, but MTP would
        // not be exact.) a prompt chunk: tiles of kConvTile tokens
        // side by side (tile mode); else one block per head walks the tokens
        const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
        // the checkpoints inside the chunk: the state after its first `sr` rows goes into the image
        // (snap_row), after each later one's rows out through the ring (`marks`).  The scan walks the tokens
        // one after the other, so it runs in pieces between their rows with the state copied out between two,
        // the same arithmetic as one launch; the conv history there is the last three inputs before the row
        // (the image's taken before k_conv_seq moves the history on, which a row under 3 reads; the ring's rows
        // are 2 or more past it)
        const int sr = !verify && snap_row > 0 && snap_row < T ? snap_row : 0;
        float* const image = sr ? reinterpret_cast<float*>(snap + snap_at[li]) : nullptr;
        const bool mk = sr > 0 && !marks.empty();
        const size_t cb = (size_t) C * (g.ssm_d_conv - 1), sb = (size_t) HV * g.ssm_state_size * g.ssm_state_size;
        const size_t ZV = (size_t) HV * g.ssm_state_size;   // a row of z / gdn_y
        if (sr) k_conv_hist<<<C / 128, 128, 0, st>>>(conv[li], qkv_b, image, C, sr);
        k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
        // a prompt chunk: the delta rule chunkwise on the tensor cores where a compiled shape has this GDN (the prompt
        // path's recurrence, FP16 products into FP32 sums and state), else column-split; then the norm; a short one,
        // decode, verify windows and commits: the decode kernel (one launch: a window's rows are a decode step's rows)
        const bool cols = T > kGemmT && !verify;
        auto scan = [&](int a, int b) {   // rows [a, b)
            if (cols && gdn_sh >= 0)
                lamina::prefill::gdn_scan(S[li], hc_b + (size_t) a * C, al_b + (size_t) a * HV, be_b + (size_t) a * HV,
                                          gdn_y + (size_t) a * ZV, b - a, st, gdn_sh);
            else if (cols)
                k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(
                    S[li], hc_b + (size_t) a * C, C, al_b + (size_t) a * HV, be_b + (size_t) a * HV,
                    gdn_y + (size_t) a * ZV, HK, HV, b - a);
            else {
                const float* const ha = hc_b + (size_t) a * C;   // a row: q | k | v
                lamina::kernels::fused_gdn_seq(S[li], ha, ha + (size_t) HK * 128, ha + (size_t) 2 * HK * 128, C,
                                               al_b + (size_t) a * HV, be_b + (size_t) a * HV, z + (size_t) a * ZV,
                                               L.ssm_norm, m->eps, gdn_y + (size_t) a * ZV, HK, HV, b - a, !verify,
                                               true, st);
            }
        };
        int from = 0;
        if (sr) {
            scan(0, sr);
            CK(cudaMemcpyAsync(image + cb, S[li], sb * 4, cudaMemcpyDeviceToDevice, st));
            from = sr;
        }
        for (size_t k = 0; mk && k < marks.size(); ++k) {
            const int slot = ring_take(), r = marks[k].row;
            float* const part = ring_part(slot);
            k_conv_hist<<<C / 128, 128, 0, st>>>(conv[li], qkv_b, part, C, r);
            scan(from, r);
            CK(cudaMemcpyAsync(part + cb, S[li], sb * 4, cudaMemcpyDeviceToDevice, st));
            ring_out(slot, marks[k].host + snap_at[li], (cb + sb) * 4, marks[k].buf);
            from = r;
        }
        scan(from, T);
        if (cols) k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
    }
    mm(L.ssm_out, gdn_y, y, T);
    lora_site(gdn_y, nullptr, L.ssm_out.n_in, L.ssm_out.n_in, T, {{L.ssm_out.lora, y, N, N}});
}

void Engine::mixer_attention(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
    prep_in(T);
    products(h, xq, T, {{L.wk, kx}, {L.wv, vx}, {L.wq, qg}});
    lora_site(h, nullptr, N, N, T,
              {{L.wq.lora, qg, L.wq.n_out, L.wq.n_out},
               {L.wk.lora, kx, L.wk.n_out, L.wk.n_out},
               {L.wv.lora, vx, L.wv.n_out, L.wv.n_out}});
    RowSel rs;
    if (rows_mode) {
        rs.cell = d_rcell;
        rs.slot = d_rslot;
        rs.delta = d_rdelta;
        rs.kc = d_kc_tab + li * n_sess;
        rs.vc = d_vc_tab + li * n_sess;
    }
    k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(
        qg, kx, vx, L.q_norm, L.k_norm, q, gate, rows_mode ? nullptr : kc[li], rows_mode ? nullptr : vc[li], H, HKV, HD,
        m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs, m->kv_q8);
    if (T > kGemmT) {
        // a prompt chunk: flash attention on the tensor cores (q36_attn.cuh), the output gated; at depth each block's
        // cells in the parts that fill the card's waves best, joined after
        const int G = H / HKV, tt = q36a::kRows / G, bx = (T + tt - 1) / tt;
        const size_t rows = (size_t) T * H;
        const int np = q36a::parts_for(bx * HKV, fa_slots, q36a::parts_room(fa_scratch_n, rows), (int) p0, T);
        q36a::Parts parts;
        if (np > 1) {   // part 0 in att itself
            parts.o0 = att;
            parts.o = fa_scratch;
            parts.m = parts.o + (size_t) (np - 1) * rows * HD;
            parts.l = parts.m + (size_t) np * rows;
        }
        kFaPrompt[m->kv_q8][G - 1]<<<dim3(bx, HKV, np), q36a::kThreads, q36a::smem_bytes(m->kv_q8), st>>>(
            q, kc[li], vc[li], gate, att, T, H, ctx, (int) p0, 1.0f / sqrtf((float) HD), parts);
        if (np > 1) q36a::k_fa_merge<<<T * H, HD, 0, st>>>(parts, np, T * H, gate, att);
    } else {
        // flash-decoding on the tensor cores over kChunkCells chunks (lamina/kernels/fa_dec.cuh): those that hold a
        // cell a row can see (graph mode: the whole context's, past-the-end chunks return at once)
        const DecCells cells{kc[li], vc[li], ctx, dpos, rs};
        const int nc =
            graph_mode ? n_chunk : (int) std::min<int64_t>(n_chunk, (p0 + T + kChunkCells - 1) / kChunkCells);
        const int block = (rows_mode ? 1 : T) * (H / HKV);
        (m->kv_q8 ? attn_dec_for<true>(block) : attn_dec_for<false>(block))(q, cells, T, H, HKV, nc, n_chunk, pacc, pm,
                                                                            pl, st);
        k_attn_merge<<<T * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, H, n_chunk, att, rs);
    }
    mm(L.wo, att, y, T);
    lora_site(att, nullptr, L.wo.n_in, L.wo.n_in, T, {{L.wo.lora, y, N, N}});
}

void Engine::ffn_moe(const Layer& L, size_t l, int T, const float* wn, float* hout) {
    const auto& g = m->g;
    const int N = (int) g.n_embd, Kp = (int) m->top_k, li = (int) l;
    constexpr int kNone = lamina::core::GraphBranches::kNone;
    const bool divided = ram.split(li), window = T <= kGemmT;
    auto shared_expert = [&] { glu(L.sh_gate, L.sh_up, L.sh_down, (int) g.n_ff_shexp, T); };
    // in a captured window beside the router and the routed experts; behind the picks that the CPU waits for
    const auto fork_shared = [&] { return xq_post ? branches.launch(st, shared_expert) : kNone; };
    int beside = divided ? kNone : fork_shared();
    // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
    const bool one = T == 1;
    // a decode batch of up to kGemmT rows takes the router and the shared expert's gate in one product too (rows of
    // 257) when the fused router follows; the prompt chunks keep the separate products
    static_assert(kGemmT <= q36k::kRouteGroupTokens, "route_group alone reads the rows of 257");
    const bool ext =
        one || (fast_k && std::getenv("LAMINA_Q36_NO_EXT") == nullptr && window && g.n_expert == 256 && Kp == 8);
    if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
    else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
    const bool mmq_rows = !window && use_mmq;
    if (mmq_rows ||
        !route_group(L, divided ? ram.slots(li) : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert))
        K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
    if (divided && window) {
        ram.publish(li, ids, h, T);
        beside = fork_shared();
    }
    if (mmq_rows) experts_mmq(L, li, T);
    else {
        prep_post(T);
        if (window || !divided) expert_rows(L, li, 0, T);
        else
            for (int r0 = 0; r0 < T; r0 += kGemmT) {   // (a chunk without MMQ: a window's rows at a time)
                const int n = std::min(kGemmT, T - r0);
                const int32_t* const picks = ids + (size_t) r0 * Kp;
                ram.publish(li, picks, h + (size_t) r0 * N, n);
                expert_rows(L, li, r0, n);
                if (ram.cpu()) ram.merge(li, picks, eparts + (size_t) r0 * Kp * N, n);
            }
    }
    // the shared expert, scaled by sigmoid(w . h)
    if (beside == kNone) shared_expert();
    else branches.join(beside, st);
    if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
    if (divided && window && ram.cpu()) ram.merge(li, ids, eparts, T);
    // the combine, the shared expert's gate, the residual add and the next norm in one launch
    moe_end(T, mmq_rows ? rinv : nullptr, sy, ext ? logits_r + g.n_expert : sgate, wn, hout,
            ext ? (int) g.n_expert + 1 : 1, L.cvec);
}

void Engine::glu(const Mat& wg, const Mat& wu, const Mat& wd, int width, int T) {
    const int N = (int) m->g.n_embd;
    const bool window = T <= kGemmT;
    if (window) prep_post(T);
    else prep(h, N, T, xq);
    products(h, xq, T, {{wg, sg}, {wu, su}});
    lora_site(h, nullptr, N, N, T, {{wg.lora, sg, width, width}, {wu.lora, su, width, width}});
    if (window && !lamina::prefill::float_matrix(wd)) {
        K::native_swiglu_quantize_q8_1(sg, su, q8, width, T, st);   // SwiGLU and its q8_1 image in one launch
        il_stale(q8);
        mmq(wd, q8, sy, T);
        lora_site(sg, su, width, width, T, {{wd.lora, sy, N, N}});   // SwiGLU(gate, up), as the product
    } else {
        k_swiglu<<<grid1((int64_t) T * width), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * width);
        mm(wd, shh, sy, T);
        lora_site(shh, nullptr, width, width, T, {{wd.lora, sy, N, N}});
    }
}

void Engine::dense_ffn(const Layer& L, int T, const float* wn, float* hout) {
    glu(L.ffn_gate, L.ffn_up, L.ffn_down, (int) m->g.n_ff, T);
    xq_ready = row_end(sy, L.cvec, wn, hout, T);
}

void Engine::forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    if (l0 == 0) {
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, tok, T, N, x, st);
        if (map_on) K::put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
    }
    // the stage's first layer's norm (later layers: from k_moe_out; a later stage: over the residual handed in),
    // its q8_1 image made by the layer
    k_rms_ld<<<T, kThreads, 0, st>>>(x, N, m->layers[l0].attn_norm, h, N, N, m->eps);
    xq_ready = false;
    for (size_t l = l0; l < l1; ++l) {
        const bool last = l + 1 == m->layers.size();
        // the next layer's norm fused into this one's end; a
        // stage's last layer hands x over (no norm: the next GPU's)
        const float* wn = last ? m->out_norm : l + 1 < l1 ? m->layers[l + 1].attn_norm : nullptr;
        layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, wn, last ? hmain : h);
    }
    if (heads > 0 && l1 == m->layers.size()) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
}

void Engine::head_rows(const float* hn, int n, float* lg, int32_t* pk) {
    const auto& g = m->g;
    mm(m->head, hn, lg, n);
    lora_site(hn, nullptr, (int) g.n_embd, (int) g.n_embd, n, {{m->head.lora, lg, (int) g.n_vocab, (int) g.n_vocab}});
    k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
    k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
}

void Engine::head_draft(const float* hn) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    const Mat& hd = m->head;
    if (draft_wide || vocab.n <= 0) {
        head_rows(hn, 1, logits_m, pick_m);
        if (draft_min_p > 0.f) k_pmax<<<1, 1024, 0, st>>>(logits_m, (int) g.n_vocab, p_draft);
        return;
    }
    quant(hn, N, 1, q8);
    if (draft_head.on()) {
        draft_head.pick(hn, q8, pick_m, p_draft, st);
        return;
    }
    Mat sub = hd;   // the head's first vocab.n rows: the matrix is row-major, so they are its first bytes
    sub.n_out = vocab.n;
    apply(sub, hn, q8, logits_m, 1);
    lora_site(hn, nullptr, N, N, 1, {{hd.lora, logits_m, vocab.n, vocab.n}});   // (B's first vocab.n rows)
    // the special tokens' rows after them (no adapter pairs), a pick there to its token's id
    const int n = vocab.n + (dtail.d != nullptr ? dtail.n_out : 0);
    if (dtail.d != nullptr) apply(dtail, hn, q8, logits_m + vocab.n, 1);
    k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, n, pick_m, amv, ami, false);
    k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
    if (dtail.d != nullptr) lamina::kernels::pick_tail(pick_m, vocab.n, draft_ids, st);
    if (draft_min_p > 0.f) k_pmax<<<1, 1024, 0, st>>>(logits_m, n, p_draft);
}

void Engine::forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
    if (map_on) K::put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
    k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);           // [e | ...]
    k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
    mm(m->eh_proj, mtp_cat, x, T);
    lora_site(mtp_cat, nullptr, 2 * N, 2 * N, T, {{m->eh_proj.lora, x, N, N}});
    k_rms_ld<<<T, kThreads, 0, st>>>(x, N, m->mtp.attn_norm, h, N, N, m->eps);
    layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
    if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
}

void Engine::commit_own(int n_keep) {
    const auto& g = m->g;
    const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
    for (size_t l = l0; l < l1; ++l) {
        const Layer& L = m->layers[l];
        if (L.attn) continue;
        k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
        lamina::kernels::fused_gdn_seq(S[l], v_hc[l], v_hc[l] + (size_t) HK * 128, v_hc[l] + (size_t) 2 * HK * 128, C,
                                       v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps, nullptr, HK, HV, n_keep, true,
                                       true, st);
    }
}

int64_t Engine::process_tokens(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk,
                               const std::function<Chunk(int64_t, int)>* plan) {
    const int N = (int) m->g.n_embd;
    auto chunk_at = [&](int64_t i, int cap) {   // the chunk that starts at token i, of cap rows at most
        const int most = (int) std::min<int64_t>(cap, n - i);
        Chunk c = plan != nullptr ? (*plan)(i, most) : Chunk{};
        if (c.T <= 0 || c.T > most) c = Chunk{most};
        if (snap == nullptr || c.host == nullptr || c.snap <= 0 || c.snap >= c.T) {
            c.snap = 0;
            c.marks.clear();
        }
        return c;
    };
    lora_rows(nullptr, 0);   // the current session's adapters
    Engine& L = *lst;        // the head, the MTP block and hlast are the last stage's
    auto g1 = [](Engine& e) -> cudaGraphExec_t& { return e.gs().g1; };
    if (n == 1) {
        sync_all();   // the pinned staging is free again
        hpin[0] = toks[0];
        CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
        put_pos(pos());
        pictures(pos(), 1);
        // a prompt cell of a picture request (its rotary position
        // is in the table, its row a picture's) runs eagerly
        bool eager = false;
        for (Engine* e = this; e != nullptr; e = e->nxt) eager = eager || e->mtab_now || e->map_on;
        pass(g1, !eager, 1, pos(), 1, false);
        pictures_off();
        L.on();
        CK(cudaMemcpyAsync(L.hlast, L.hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        on();
        advance(1);
        ram.kept(1);
        on_chunk(1);
        return 1;
    }
    static const bool serial = std::getenv("LAMINA_Q36_SERIAL_CHUNKS") != nullptr;   // A/B: the stages in turn
    const bool overlap = split && !img_active && !serial;
    auto cap_of = [&](int j) { return overlap && j < (int) ramp.size() ? ramp[(size_t) j] : tmax; };   // chunk j's
    const Chunk first = chunk_at(0, cap_of(0));
    if (overlap && first.T < n) {
        // several chunks over a layer split, no picture: the stages overlap (pass_chunk); a chunk goes in once the
        // callback of the one before is done, so a cancel leaves every stage at the same chunk
        pictures_off();
        sync_all();
        int64_t i = 0;
        for (int slot = 0, j = 0; i < n; slot ^= 1, ++j) {
            const Chunk ck = j == 0 ? first : chunk_at(i, cap_of(j));
            const int T = ck.T;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            for_each([&](Engine& e) { k_set_i32<<<1, 1, 0, e.st>>>(e.pos0, (int32_t) pos()); });
            snap_rows(ck.snap);
            mark_rows(ck.marks);
            pass_chunk(T, pos(), i + T == n ? 1 : 0, slot);
            L.on();
            if (m->has_mtp && mtp_d > 0) {
                CK(cudaMemcpyAsync(L.mtp_seed(), L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
                if (T > 1)
                    CK(cudaMemcpyAsync(L.mtp_seed() + N, L.hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice,
                                       L.st));
                CK(cudaMemcpyAsync(L.tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, L.st));
                k_set_i32<<<1, 1, 0, L.st>>>(L.pos0_m, (int32_t) pos());
                L.forward_mtp(T, pos(), L.mtp_seed(), false, false);
            }
            if (timing) CK(cudaEventRecord(L.ev_te, L.st));
            CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice,
                               L.st));
            on();
            if (ck.snap > 0 && !snap_send(ck.host, ck.snap, ck.pinned)) marks_lost.push_back(ck.host);
            if (!ck.marks.empty()) mark_tails();
            advance(T);
            i += T;
            if (!on_chunk(i)) break;
        }
        sync_all();
        return i;
    }
    ram.begin_feed((n + tmax - 1) / tmax);
    int64_t i = 0;
    while (i < n) {
        const Chunk ck = i == 0 ? first : chunk_at(i, tmax);
        const int T = ck.T;
        sync_all();
        CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        put_pos(pos());
        pictures(pos(), T);
        snap_rows(ck.snap);
        mark_rows(ck.marks);
        pass(g1, false, T, pos(), i + T == n ? 1 : 0, false);
        L.on();
        if (m->has_mtp && mtp_d > 0) {
            // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
            CK(cudaMemcpyAsync(L.mtp_seed(), L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            if (T > 1)
                CK(cudaMemcpyAsync(L.mtp_seed() + N, L.hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice,
                                   L.st));
            CK(cudaMemcpyAsync(L.tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, L.st));
            CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
            L.forward_mtp(T, pos(), L.mtp_seed(), false, false);
        }
        CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        on();
        if (ck.snap > 0 && !snap_send(ck.host, ck.snap, ck.pinned)) marks_lost.push_back(ck.host);
        if (!ck.marks.empty()) mark_tails();
        advance(T);
        sync_all();
        pictures_off();
        i += T;
        if (!on_chunk(i)) break;
    }
    ram.end_feed();
    return i;
}

void Engine::commit_rows(const Group* gr, const int* keep, int G) {
    const auto& g = m->g;
    const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
    for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
    CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
    rows_mode = true;
    rows_G = G;
    run_graph_key(2000 + G, {}, [&] {
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                         d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
            lamina::kernels::fused_gdn_seq(nullptr, v_hc[l], v_hc[l] + (size_t) HK * 128,
                                           v_hc[l] + (size_t) 2 * HK * 128, C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                           m->eps, nullptr, HK, HV, 1, true, true, st, G, d_S_tab + l * n_sess, d_gslot,
                                           d_grow0, d_gcnt);
        }
    });
    rows_mode = false;
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
}

void Engine::mtp_rows(const MtpRow* rows, int T) {
    const auto& g = m->g;
    const int N = (int) g.n_embd;
    if (!logits_mr) {
        logits_mr = dzero<float>((size_t) kVerify * g.n_vocab);
        pick_mr = dzero<int32_t>(kVerify);
    }
    CK(cudaStreamSynchronize(st));
    int64_t pmax = 0;
    int row_sess[kVerify];
    for (int r = 0; r < T; ++r) row_sess[r] = rows[r].slot;
    lora_rows(row_sess, T);
    for (int r = 0; r < T; ++r) {
        hrow[r] = rows[r].tok;
        hrow[8 + r] = (int32_t) rows[r].cell;
        hrow[16 + r] = rows[r].slot;
        hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
        pmax = std::max<int64_t>(pmax, rows[r].cell);
        CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * N, rows[r].seed, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    mtab_now = nullptr;
    map_on = false;
    rows_mode = true;
    rows_G = T;
    auto body = [&] {
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        lora_site(mtp_cat, nullptr, 2 * N, 2 * N, T, {{m->eh_proj.lora, x, N, N}});
        k_rms_ld<<<T, kThreads, 0, st>>>(x, N, m->mtp.attn_norm, h, N, N, m->eps);
        layer(m->mtp, m->layers.size(), T, pmax, pos0_m, use_graph, false, m->mtp_shnorm, hmtp);
        mm(m->head, hmtp, logits_mr, T);
        lora_site(hmtp, nullptr, N, N, T, {{m->head.lora, logits_mr, (int) g.n_vocab, (int) g.n_vocab}});
        k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
        k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
    };
    run_graph_key(3000 + T, mtp_layer(T), body);
    rows_mode = false;
    CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
}

bool Engine::snap_send(uint8_t* host, int row, bool pinned, bool end) {
    const size_t N4 = (size_t) m->g.n_embd * 4, V4 = (size_t) m->g.n_vocab * 4;
    bool ok = true;
    if (!pinned) {
        if (snap_to[end] != nullptr) snap_wait();   // (the one before is in its buffer first)
        snap_to[end] = host;
        host = snap_via[end];
    }
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        uint8_t* const image = end ? e->snap_end : e->snap;
        const size_t bytes = (size_t) e->state_bytes_own(), out = bytes - e->out_bytes();   // (`out`: where its
                                                                                            // output starts)
        if (row > 0)
            ok = ok && soft(cudaMemcpyAsync(image + out - N4,
                                            e == lst ? e->hmain + (size_t) (row - 1) * m->g.n_embd : e->hlast, N4,
                                            cudaMemcpyDeviceToDevice, e->st));
        if (e->out_bytes() > 0) {
            if (end)
                ok = ok && soft(cudaMemcpyAsync(image + out, e->logits, V4, cudaMemcpyDeviceToDevice, e->st)) &&
                     soft(cudaMemcpyAsync(image + out + V4, e->pick, 4, cudaMemcpyDeviceToDevice, e->st));
            k_set_i32<<<1, 1, 0, e->st>>>(reinterpret_cast<int32_t*>(image + out + V4 + 4), end ? 1 : 0);
        }
        ok = ok && soft(cudaEventRecord(e->ev_snap, e->st)) && soft(cudaStreamWaitEvent(e->st_snap, e->ev_snap, 0)) &&
             soft(cudaMemcpyAsync(host, image, bytes, cudaMemcpyDeviceToHost, e->st_snap)) &&
             soft(cudaEventRecord(end ? e->ev_landed_end : e->ev_landed, e->st_snap));
        host += bytes;
        e->snap_row = 0;
    }
    on();
    return ok;
}

}   // namespace lamina::qwen35
