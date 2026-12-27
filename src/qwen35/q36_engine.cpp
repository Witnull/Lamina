// src/qwen35/q36_engine.cpp - the qwen35 engine's host methods (q36_engine.hpp): its buffers and sessions, the
// stages' hand-overs, the prompt's and the decode's host parts, the drafts' host part, the conversation cache's state;
// the experts' placement (place_experts).
#include "q36_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/core/weight_loan.hpp"
#include "lamina/kernels/expert_exchange.hpp"

namespace lamina::qwen35 {

bool Engine::mark_lost(const void* buf) {
    bool lost = false;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        const size_t n = e->marks_lost.size();
        e->marks_lost.erase(std::remove(e->marks_lost.begin(), e->marks_lost.end(), static_cast<const uint8_t*>(buf)),
                            e->marks_lost.end());
        lost = lost || e->marks_lost.size() != n;
    }
    return lost;
}

void Engine::on() const {
    if (split) CK(cudaSetDevice(dev));
}

void Engine::sync_all() {
    for_each([](Engine& e) { CK(cudaStreamSynchronize(e.st)); });
}

void Engine::put_pos(int64_t p) {
    for_each([&](Engine& e) {
        e.hpin[1] = (int32_t) p;
        CK(cudaMemcpyAsync(e.pos0, e.hpin + 1, 4, cudaMemcpyHostToDevice, e.st));
    });
}

void Engine::advance(int64_t n) {
    for (Engine* e = this; e != nullptr; e = e->nxt) e->pos() += n;
}

void Engine::alloc_session(Sess& ss) const {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels;
    for (size_t l = 0; l < m->layers.size(); ++l) {
        const Layer& L = m->layers[l];
        const bool here = l >= l0 && l < l1;   // another stage's layer: nothing here
        if (L.attn) {
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            ss.kc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
            ss.vc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
        } else {
            ss.conv.push_back(here ? dzero<float>(C * (g.ssm_d_conv - 1)) : nullptr);
            ss.S.push_back(here ? dzero<float>((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) : nullptr);
            ss.kc.push_back(nullptr);
            ss.vc.push_back(nullptr);
        }
    }
    if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers), on the last stage
        const bool here = lst == this;
        ss.conv.push_back(nullptr);
        ss.S.push_back(nullptr);
        ss.kc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
        ss.vc.push_back(here ? dzero<__half>((size_t) g.n_head_kv * ctx * m->kv_row() / 2) : nullptr);
    }
    ss.hlast = dzero<float>((size_t) g.n_embd);
    if (m->has_mtp && lst == this) ss.seeds = dzero<float>((size_t) kVerify * g.n_embd);
}

void Engine::select(int i) {
    for_each([&](Engine& e) { e.select_own(i); });
}

void Engine::select_own(int i) {
    if (i == cur) return;
    cur = i;
    load_cur();
}

void Engine::load_cur() {
    Sess& ss = sess[(size_t) cur];
    conv = ss.conv;
    S = ss.S;
    kc = ss.kc;
    vc = ss.vc;
    hlast = ss.hlast;
    ss.used = ++use_clock;
    set_delta_own(ss.rdelta);
}

void Engine::set_delta_own(int32_t d) {
    sess[(size_t) cur].rdelta = d;
    if (!d_delta) return;
    hpin[60] = d;
    CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
}

void Engine::init(const Model& model, int ctx_, int tmax_, int n_sessions, bool vision_, bool snapshots) {
    m = &model;
    ctx = ctx_;
    n_sess = std::max(1, std::min(n_sessions, kVerify));
    vision = vision_;
    tmax = std::max(tmax_, kVerify);
    on();
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd;
    gdn_sh = lamina::core::gdn_shape(g);
    st = stream_new();
    branches.start();
    make_activations();
    setup_mmq();
    make_gemm();
    make_grouping();
    make_attention();
    make_window_gdn();
    if (m->has_mtp) make_mtp();
    make_sessions();
    if (vision) {
        d_mtab = dzero<int32_t>((size_t) ctx * 3);
        d_map = dzero<int32_t>(T);
        CK(hmalloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
    }
    d_delta = dzero<int32_t>(1);
    if (nxt != nullptr) ev_hand = event_new();
    if (split) {
        ev_tb = event_new(cudaEventDefault);
        ev_te = event_new(cudaEventDefault);
    }
    if (l0 > 0) hand.start(m->stage_dev[(size_t) stage() - 1], dev, (int) N, kVerify, (int) m->stage_dev.size());
    for (int i = 0; i < 2 && split; ++i) {
        if (nxt != nullptr) ev_out[i] = event_new();
        if (l0 > 0) {
            x_in[i] = dzero<float>(T * N);
            ev_free[i] = event_new();
        }
    }
    cur = 0;
    load_cur();
    if (snapshots) make_snapshots();
    CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    std::fprintf(stderr, "lamina: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                 m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
}

void Engine::make_activations() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, m->top_k);
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const size_t C = (size_t) g.ssm_conv_channels;
    x = dzero<float>(T * N);
    h = dzero<float>(T * N);
    y = dzero<float>(T * N);
    hmain = dzero<float>(T * N);
    qkv = dzero<float>(T * C);
    hc = dzero<float>(T * C);
    z = dzero<float>(T * g.ssm_value_dim);
    alpha = dzero<float>(T * g.ssm_v_heads);
    beta = dzero<float>(T * g.ssm_v_heads);
    gdn_y = dzero<float>(T * g.ssm_value_dim);
    qg = dzero<float>(T * 2 * g.n_head * g.head_dim);
    kx = dzero<float>(T * g.n_head_kv * g.head_dim);
    vx = dzero<float>(T * g.n_head_kv * g.head_dim);
    q = dzero<float>(T * g.n_head * g.head_dim);
    gate = dzero<float>(T * g.n_head * g.head_dim);
    att = dzero<float>(T * g.n_head * g.head_dim);
    logits_r = dzero<float>(T * (g.n_expert + 1));
    eparts = dzero<float>(T * Kp * N);
    moe_out = dzero<float>(T * N);
    sg = dzero<float>(T * FW);
    // the prompt attention's parts (q36a::Parts) in the larger of the two, which the layer fills after its attention
    fa_scratch_n = std::max(T * Kp * N, T * (size_t) FW);
    fa_scratch = T * Kp * N >= T * (size_t) FW ? eparts : sg;
    su = dzero<float>(T * FW);
    shh = dzero<float>(T * FW);
    sy = dzero<float>(T * N);
    sgate = dzero<float>(T);
    ewts = dzero<float>(T * Kp);
    logits = dzero<float>((size_t) kVerify * g.n_vocab);
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    CK(dmalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
    CK(dmalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
    if (il_mode) {
        CK(dmalloc(&q8_il, K::native_q8_1_il_bytes(max_in, 8)));
        CK(dmalloc(&xq_il, K::native_q8_1_il_bytes((int) N, 8)));
        for (const Layer& L : m->layers)
            for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up,
                                 &L.sh_down, &L.ffn_gate, &L.ffn_up, &L.ffn_down})
                il_quant = il_quant || (w->d != nullptr && w->type != GgmlType::Q8_0 && il_pays(*w, 4));
    }
    x16 = dzero<__half>(T * (size_t) max_in);
    // the F32 projections' widest output: the router with the
    // shared expert's gate (n_expert + 1), or GDN alpha / beta
    sk_part = dzero<float>((size_t) kSplitK * T * (size_t) std::max<int64_t>(g.n_expert + 1, g.ssm_v_heads));
}

void Engine::setup_mmq() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, Kp = (size_t) std::max<int64_t>(1, m->top_k), FF = (size_t) g.n_ff;
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    const bool mmq_built = MMQ::built() && std::getenv("LAMINA_Q36_NO_MMQ") == nullptr;
    use_mmq = mmq_built && m->moe;                    // the prompt's experts on MMQ
    const auto takes = [](int type, int64_t rows) {   // (BF16: a product an expert on the tensor cores)
        return type == GgmlType::BF16 || (MMQ::supported(type) && MMQ::fits(type, rows));
    };
    auto mmq_ok = [&](const Layer& L) {
        bf16_experts = bf16_experts || L.L.d_type == GgmlType::BF16;
        return takes(L.L.gu_type, 2 * g.n_ff) && takes(L.L.d_type, g.n_embd);
    };
    for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
    if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
    if (mmq_built) {   // the prompt's projections on MMQ (apply)
        mctx = std::make_unique<MMQ::Context>();
        CK(dmalloc(&mq_dx, MMQ::q8_bytes(T, max_in)));
    }
    if (use_mmq) {
        const int64_t ne = (int64_t) T * Kp;
        rcnt = dzero<int32_t>((size_t) g.n_expert);
        rcur = dzero<int32_t>((size_t) g.n_expert);
        rbounds = dzero<int32_t>((size_t) g.n_expert + 1);
        rrel = dzero<int32_t>((size_t) g.n_expert + 1);
        rmax = dzero<int32_t>(1);
        ident_rows = MMQ::ids_table_rows(ne);
        ident = dzero<int32_t>((size_t) ident_rows);
        rinv = dzero<int32_t>((size_t) ne);
        CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before
                                       // the iota on the non-blocking stream
        MMQ::iota(ident, ident_rows, st);
        CK(dmalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
        CK(dmalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
        mq_gu = dzero<float>((size_t) ne * 2 * FF);
        mq_h = dzero<float>((size_t) ne * FF);
        if (bf16_experts) {
            CK(dmalloc(&ex16, (size_t) ne * std::max((size_t) g.n_embd, FF) * sizeof(uint16_t)));
            CK(hmalloc((void**) &h_bounds, ((size_t) g.n_expert + 1) * sizeof(int32_t), cudaHostAllocDefault));
        }
    }
    if (m->moe)
        std::fprintf(stderr, "lamina: prompt experts on %s\n",
                     !use_mmq       ? "the native grouped kernels"
                     : bf16_experts ? "MMQ (int8), the BF16 ones on the tensor cores"
                                    : "MMQ (int8)");
}

void Engine::make_gemm() {
    int64_t big = 0;
    auto take = [&](const Layer& L) {
        for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
            big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
    };
    for (const Layer& L : m->layers) take(L);
    if (m->has_mtp) {
        take(m->mtp);
        big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
    }
    gemm.init(st);
    constexpr size_t kGemmWs = 32u << 20;   // the products' scratch, as the Flash-Next prompt path's
    uint16_t* gscr = dzero<uint16_t>((size_t) big);
    void* gws = nullptr;
    CK(dmalloc(&gws, kGemmWs));
    gemm.set_buffers(gscr, big, gws, kGemmWs);
    gscratch = {gws, kGemmWs};
}

void Engine::make_grouping() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, Kp = (size_t) std::max<int64_t>(1, m->top_k), FF = (size_t) g.n_ff;
    const auto floats = [](const Layer& L) { return L.L.d_act == GgmlType::F32; };
    CK(dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF,
                                                     std::any_of(m->layers.begin(), m->layers.end(), floats) ||
                                                         (m->has_mtp && floats(m->mtp)))));
    ids = dzero<int32_t>(T * Kp);
    grp_ptr = dzero<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
    grp_start = dzero<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
    n_groups = dzero<int32_t>(1);
    ent_dst = dzero<int32_t>(T * Kp);
    ent_tok = dzero<int32_t>(T * Kp);
    tok = dzero<int32_t>(T);
    pos0 = dzero<int32_t>(1);
    pick = dzero<int32_t>(kVerify);
    amv = dzero<float>((size_t) kArgBlocks * kVerify);
    ami = dzero<int32_t>((size_t) kArgBlocks * kVerify);
    CK(hmalloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
}

void Engine::make_window_gdn() {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels, HV = (size_t) g.ssm_v_heads;
    const auto here = [&](size_t l) { return l >= l0 && l < l1 && !m->layers[l].attn; };
    for (size_t l = 0; l < m->layers.size(); ++l) win_floats += here(l) ? kVerify * 2 * (C + HV) : 0;
    win_block = dzero<float>(win_floats);
    if (split && nxt != nullptr && n_sess > 1) win_passes = dzero<float>(m->stage_dev.size() * win_floats);
    float* at = win_block;
    for (size_t l = 0; l < m->layers.size(); ++l) {
        const auto part = [&](std::vector<float*>& v, size_t row) {
            v.push_back(here(l) ? at : nullptr);
            if (here(l)) at += kVerify * row;
        };
        part(v_qkv, C);
        part(v_hc, C);
        part(v_alpha, HV);
        part(v_beta, HV);
    }
}

void Engine::make_mtp() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax, N = (size_t) g.n_embd;
    mtp_cat = dzero<float>(T * 2 * N);
    hmtp = dzero<float>(T * N);
    logits_m = dzero<float>((size_t) g.n_vocab);
    tok_m = dzero<int32_t>(T);
    pos0_m = dzero<int32_t>(1);
    pick_m = dzero<int32_t>(kVerify);
    p_draft = dzero<float>(kVerify);
    CK(hmalloc((void**) &hpick, kVerify * sizeof(int32_t), cudaHostAllocDefault));
    CK(hmalloc((void**) &hprob, kVerify * sizeof(float), cudaHostAllocDefault));
}

bool Engine::draft_copy() {
    if (vocab.n <= 0 || m->head.lora != nullptr) return false;
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const size_t keep = least_reserve(dev) + (size_t) lamina::core::loan_keep(dev);
    return draft_head.make_subset(m->head, vocab, fr > keep ? fr - keep : 0, st) == lamina::core::DraftHead::Made::yes;
}

void Engine::draft_subset() {
    on();
    if (draft_copy()) return;
    const lamina::core::DraftTail t = lamina::core::gather_draft_tail(m->head, vocab.tail, st);
    if (t.rows.d == nullptr) return;
    dtail = m->head;
    static_cast<lamina::core::Mat&>(dtail) = t.rows;
    dtail.lora = nullptr;
    draft_ids = t.ids;
}

void Engine::make_sessions() {
    const auto& g = m->g;
    const size_t T = (size_t) tmax;
    const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
    const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW});
    sess.resize((size_t) n_sess);
    n_ad = (int) m->loras.size();
    if (n_ad > 0) {
        d_lscale = dzero<float>((size_t) kVerify * n_ad);
        h_lscale.assign((size_t) kVerify * n_ad, 0.f);
        const size_t ks_max = (size_t) (max_in + q36lora::kChunk - 1) / q36lora::kChunk;
        l_part = dzero<float>(ks_max * kVerify * q36lora::kMaxR);
        l_t = dzero<float>(T * q36lora::kMaxR);   // a prompt chunk's t (one pair a GEMM)
        l_dab = dzero<float>((size_t) kVerify * 2 * g.ssm_v_heads);
    }
    {   // the sessions' caches: said before they fail (a slot's K / V at the context, in the --kv format, for this
        // stage's attention layers and the MTP block, and its recurrent state)
        size_t n_attn = m->has_mtp && lst == this ? 1 : 0, n_gdn = 0;
        for (size_t l = l0; l < l1; ++l) (m->layers[l].attn ? n_attn : n_gdn) += 1;
        const size_t per = (size_t) g.n_head_kv * m->kv_row() * 2 * (size_t) ctx * n_attn +
                           (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
        size_t fr0 = 0, tot0 = 0;
        CK(lamina::core::device_mem_info(&fr0, &tot0));
        if (n_sess > 1)
            std::fprintf(stderr,
                         "lamina: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                         "all), %.2f GiB free before them\n",
                         n_sess, (double) per / (1 << 30), ctx, (double) per * n_sess / (1 << 30),
                         (double) fr0 / (1 << 30));
        if (n_sess > 1 && per * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
            std::fprintf(stderr,
                         "lamina: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                         "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n",
                         n_sess, ctx, (double) per / (1 << 30), (double) fr0 / (1 << 30));
            throw Fatal{1};
        }
    }
    for (Sess& ss : sess) alloc_session(ss);
    // the windows' tables: per state index the session pointers, on the device
    const size_t ns = sess[0].conv.size();
    std::vector<float*> hcs(ns * (size_t) n_sess), hs(hcs);
    std::vector<__half*> hk(ns * (size_t) n_sess), hv(hk);
    for (size_t li = 0; li < ns; ++li)
        for (int s_ = 0; s_ < n_sess; ++s_) {
            hcs[li * n_sess + s_] = sess[(size_t) s_].conv[li];
            hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
            hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
            hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
        }
    auto upload = [](void** dst, const void* src, size_t bytes) {
        CK(dmalloc(dst, bytes));
        CK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
    };
    upload((void**) &d_conv_tab, hcs.data(), hcs.size() * sizeof(float*));
    upload((void**) &d_S_tab, hs.data(), hs.size() * sizeof(float*));
    upload((void**) &d_kc_tab, hk.data(), hk.size() * sizeof(__half*));
    upload((void**) &d_vc_tab, hv.data(), hv.size() * sizeof(__half*));
    constexpr int kWords = kRowWords * kVerify;
    d_rows = dzero<int32_t>(1 + kWords);
    d_kept = dzero<int32_t>(1 + kWords);
    rows_stage.alloc(kWords);
    kept_stage.alloc(kWords);
}

void Engine::make_snapshots() {
    const auto& g = m->g;
    const size_t C = (size_t) g.ssm_conv_channels;
    size_t at = 0;
    for (size_t l = 0; l < conv.size(); ++l) {
        snap_at.push_back(at);
        if (conv[l])
            at += C * (g.ssm_d_conv - 1) * 4 + (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
    }
    snap = dzero<uint8_t>((size_t) state_bytes_own());
    snap_end = dzero<uint8_t>((size_t) state_bytes_own());
    st_snap = stream_new();
    ev_snap = event_new();
    ev_landed = event_new();
    ev_landed_end = event_new();
    // (a GDN layer's part: its conv history and state; a tail: hlast's part and the word)
    ring_slot = ((C * (g.ssm_d_conv - 1) + (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) * 4 + 255) &
                ~(size_t) 255;
    tail_slot = ((size_t) g.n_embd * 4 + 4 + 255) & ~(size_t) 255;
    ring = dzero<uint8_t>(kRingSlots * ring_slot);
    tail = dzero<uint8_t>(kMaxMarks * tail_slot);
    ev_ring_in = event_new();
    for (cudaEvent_t& e : ev_ring_free) e = event_new();
    ev_tail_free = event_new();
}

void Engine::reset() {
    for_each([](Engine& e) { e.reset_own(); });
}

void Engine::reset_own() {
    const auto& g = m->g;
    for (size_t l = 0; l < conv.size(); ++l) {
        if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
        if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
    }
    CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
    CK(cudaStreamSynchronize(st));
    sess[(size_t) cur].pos = 0;
    sess[(size_t) cur].unread.clear();
    set_delta_own(0);
}

void Engine::mm(const Mat& w, const float* xin, float* out, int T) {
    if (T > kGemmT || !lamina::prefill::float_matrix(w)) prep(xin, w.n_in, T, q8);
    apply(w, xin, q8, out, T);
}

void Engine::prep(const float* xin, int n, int T, void* xq81) {
    if (T > kGemmT) {
        px = xin;
        pn = n;
        pq = -1;
        p16 = -1;
    } else {
        quant(xin, n, T, xq81);
    }
}

void Engine::quant(const float* xin, int n, int T, void* xq81) {
    bool* ok = il_ok(xq81);
    if (ok && il_mode && il_quant && T >= 2 && T <= 8) {
        K::native_quantize_q8_1_il(xin, xq81, il_buf(xq81), n, T, st);
        *ok = true;
        return;
    }
    if (ok) *ok = false;
    K::native_quantize_q8_1(xin, xq81, n * T, 1, st);
}

void Engine::il_stale(const void* p) {
    if (bool* ok = il_ok(p)) *ok = false;
}

bool Engine::il_pays(const Mat& w, int T) {
    switch (w.type) {
        case GgmlType::Q6_K: return T >= 2;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::IQ4_XS: return T >= 3;
        case GgmlType::Q8_0: return T >= 4;
        default: return K::native_mmvq_il_takes(w.type, w.n_in, w.n_out, T);
    }
}

void Engine::prep_in(int T) {
    if (xq_ready && T <= kGemmT) {
        xq_ready = false;
        return;
    }
    xq_ready = false;
    prep(h, (int) m->g.n_embd, T, xq);
}

void Engine::prep_post(int T) {
    if (!xq_post) quant(h, (int) m->g.n_embd, T, xq);
    xq_post = true;
}

bool Engine::on_il(const Mat& w, const void* xq81, int T) {
    return il_ok(xq81) != nullptr && il_mode && T >= 2 && T <= 8 && il_pays(w, T);
}

void Engine::il_ready(const void* xq81, std::initializer_list<const Mat*> ws, int T) {
    for (const Mat* w : ws) {
        if (!on_il(*w, xq81, T) || *il_ok(xq81)) continue;
        K::native_q8_1_il_from(xq81, il_buf(xq81), w->n_in, T, st);
        *il_ok(xq81) = true;
    }
}

void Engine::products(const float* xin, const void* xq81, int T, std::initializer_list<Product> ps) {
    for (const Product& p : ps) il_ready(xq81, {&p.w}, T);
    branches.each(st, (int) ps.size(), [&](int i, cudaStream_t on) {
        const lamina::core::OnStream part(st, on);
        const Product& p = ps.begin()[i];
        apply(p.w, xin, xq81, p.out, T);
    });
}

void Engine::mmq(const Mat& w, const void* xq81, float* out, int T) {
    if (on_il(w, xq81, T)) {
        il_ready(xq81, {&w}, T);
        K::native_mmvq_il(w.type, w.d, xq81, il_buf(xq81), out, w.n_in, w.n_out, T, st, il_mode == 2);
        return;
    }
    if (T == 1 && il_mode && !m->moe && !split) {   // (a dense model whole on this card)
        K::native_mmvq_steady(w.type, w.d, xq81, out, w.n_in, w.n_out, st);
        return;
    }
    const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
    for (int c0 = 0; c0 < T; c0 += 8) {
        const int nc = std::min(8, T - c0);
        K::native_mmvq(w.type, w.d, (const char*) xq81 + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                       nc, st);
    }
}

void Engine::set_scales(const std::vector<float>& scales) {
    for (Engine* e = this; e != nullptr; e = e->nxt) e->sess[(size_t) e->cur].lora = scales;
}

void Engine::lora_rows(const std::vector<SessionRows>& of) {
    if (n_ad == 0) return;
    std::vector<float> tab((size_t) kVerify * n_ad, 0.f);
    for (const SessionRows& r : of) {
        const std::vector<float>& sc = sess[(size_t) r.session].lora;
        for (int t = r.first; t < r.first + r.rows; ++t)
            std::copy_n(sc.begin(), std::min(sc.size(), (size_t) n_ad), tab.begin() + (std::ptrdiff_t) t * n_ad);
    }
    lora_live = std::any_of(tab.begin(), tab.end(), [](float s) { return s != 0.f; });
    if (tab == h_lscale) return;
    h_lscale = tab;
    CK(cudaMemcpyAsync(d_lscale, h_lscale.data(), tab.size() * 4, cudaMemcpyHostToDevice, st));
}

void Engine::pass_chunk(int T, int64_t p0, int heads, int slot) {
    const size_t bytes = (size_t) T * m->g.n_embd * 4;
    for (Engine *e = this, *prev = nullptr; e != nullptr; prev = e, e = e->nxt) {
        e->on();
        if (prev != nullptr) {
            CK(cudaStreamWaitEvent(e->st, prev->ev_out[slot], 0));
            CK(cudaMemcpyAsync(e->x, e->x_in[slot], bytes, cudaMemcpyDeviceToDevice, e->st));
            CK(cudaEventRecord(e->ev_free[slot], e->st));
        }
        if (timing) CK(cudaEventRecord(e->ev_tb, e->st));
        e->lora_rows({{e->cur, 0, kVerify, 0}});
        e->forward(T, p0, heads, false);
        if (timing && e->nxt != nullptr) CK(cudaEventRecord(e->ev_te, e->st));   // (the last stage's: with its MTP)
        if (Engine* n = e->nxt) {   // the input the next stage copied two chunks ago is free again
            CK(cudaStreamWaitEvent(e->st, n->ev_free[slot], 0));
            CK(cudaMemcpyPeerAsync(n->x_in[slot], n->dev, e->x, e->dev, bytes, e->st));
            CK(cudaEventRecord(e->ev_out[slot], e->st));
        }
    }
    on();
}

void Engine::set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                        const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta) {
    for_each([&](Engine& e) { e.set_images_own(rows, cell_row, mrope, n_prompt, delta); });
}

void Engine::set_images_own(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                            const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta) {
    const size_t need = takes_rows() ? rows.size() : 0;
    if (need > img_cap) {
        CK(cudaDeviceSynchronize());
        if (d_img) CK(dfree(d_img));
        CK(dmalloc((void**) &d_img, need * 4));
        img_cap = need;
    }
    if (need > 0) CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
    img_map = cell_row;
    img_prompt_cells = n_prompt;
    img_session = cur;
    set_delta_own(delta);
}

void Engine::clear_images() {
    for_each([](Engine& e) { e.clear_images_own(); });
}

void Engine::clear_images_own() {
    img_map.clear();
    img_session = -1;
    img_prompt_cells = 0;
    mtab_now = nullptr;
    map_on = false;
    set_delta_own(0);
}

void Engine::pictures(int64_t c0, int T) {
    for_each([&](Engine& e) { e.chunk_pictures(c0, T); });
}

void Engine::pictures_off() {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->mtab_now = nullptr;
        e->map_on = false;
    }
}

void Engine::chunk_pictures(int64_t c0, int T) {
    mtab_now = nullptr;
    map_on = false;
    if (img_session != cur) return;
    if (c0 < img_prompt_cells) mtab_now = d_mtab;
    bool any = false;
    for (int j = 0; j < T; ++j) {
        const int64_t c = c0 + j;
        const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
        h_map[j] = v;
        any = any || v >= 0;
    }
    if (any && takes_rows()) {
        CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        map_on = true;
    }
}

cudaGraphExec_t& Engine::graph_of(Graph what, std::vector<int> shape) {
    shape.insert(shape.begin(), {(int) what, lora_live ? 1 : 0});
    return graphs.of(shape, lamina::core::graph_drop);
}

void Engine::put_rows(int32_t* to, lamina::core::TokenStage& stage, const std::vector<int32_t>& rows,
                      const std::vector<SessionRows>& of) {
    int32_t w[kRowWords][kVerify] = {};
    std::copy(rows.begin(), rows.end(), w[kToken]);
    for (size_t g = 0; g < of.size(); ++g) {
        const SessionRows& r = of[g];
        w[kGroupSession][g] = r.session;
        w[kGroupFirst][g] = r.first;
        w[kGroupRows][g] = r.rows;
        for (int j = 0; j < r.rows; ++j) {
            w[kCell][r.first + j] = (int32_t) (r.pos + j);
            w[kSession][r.first + j] = r.session;
            w[kDelta][r.first + j] = sess[(size_t) r.session].rdelta;
        }
    }
    if (!split) stage.put(to, 0, w[0], kRowWords * kVerify, st);
    else   // (by kernels, as the rows between the stages: lamina/core/pass_hand.hpp)
        stage.put(0, w[0], kRowWords * kVerify, st,
                  [&](const int32_t* from, size_t bytes) { K::exchange_copy(to, from, bytes, st); });
}

void Engine::begin_rows(const std::vector<SessionRows>& of) {
    groups.clear();
    for (const SessionRows& r : of) groups.push_back(r.rows);
    mtab_now = nullptr;
    map_on = false;
}

namespace {
/// The cells the rows see at most
int64_t cells_of(const std::vector<lamina::core::SessionRows>& of) {
    int64_t cells = 0;
    for (const lamina::core::SessionRows& r : of) cells = std::max(cells, r.pos + r.rows);
    return cells;
}
}   // namespace

void Engine::window_part(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of) {
    const int T = (int) rows.size();
    on();
    lora_rows(of);
    put_rows(d_rows, rows_stage, rows, of);
    if (l0 > 0) hand.receive(x, T, st);
    begin_rows(of);
    graph_run(graph_of(Graph::window, groups), main_layers(T),
              [&] { forward(T, cells_of(of) - T, nxt == nullptr ? T : 0, use_graph); });
    begin_rows({});
    if (nxt != nullptr) nxt->hand.send(x, T, st);
}

void Engine::window(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of) {
    for (Engine* e = this; e != nullptr; e = e->nxt) e->window_part(rows, of);
}

void Engine::window_ahead(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of) {
    for (Engine* e = this; e->nxt != nullptr; e = e->nxt) {
        e->window_part(rows, of);
        e->put_aside(windows_ahead, false);
    }
    ++windows_ahead;
    on();
}

void Engine::window_end(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of) {
    for (Engine* e = this; e->nxt != nullptr; e = e->nxt) {   // (behind the windows begun since)
        e->on();
        e->put_aside(windows_ended, true);
    }
    ++windows_ended;
    lst->window_part(rows, of);
}

void Engine::put_aside(size_t n, bool back) {
    if (win_floats == 0) return;   // (no GDN layer here)
    float* const aside = win_passes + n % m->stage_dev.size() * win_floats;
    CK(cudaMemcpyAsync(back ? win_block : aside, back ? aside : win_block, win_floats * sizeof(float),
                       cudaMemcpyDeviceToDevice, st));
}

void Engine::keep_rows(const std::vector<int32_t>& tokens, const SessionRows& at) {
    Sess& ss = sess[(size_t) at.session];
    ss.live.insert(ss.live.end(), tokens.begin(), tokens.end());
    for (const int32_t t : tokens) ss.vocab.note(t);
    ss.unread.assign(tokens.begin() + 1, tokens.end());
    for (Engine* e = this; e != nullptr; e = e->nxt) e->sess[(size_t) at.session].pos += at.rows;
    kept.push_back(at);
}

void Engine::commit() {
    if (kept.empty()) return;
    for_each([&](Engine& e) { e.commit_part(kept); });
    lst->on();
    if (mtp_d > 0)
        for (const SessionRows& k : kept) lst->keep_hidden(k);
    on();
    ram.kept(kept);
    kept.clear();
}

void Engine::keep_hidden(const SessionRows& k) {
    const size_t N = (size_t) m->g.n_embd;
    const Sess& ss = sess[(size_t) k.session];
    const float* const rows = hmain + (size_t) k.first * N;
    const size_t before = (size_t) k.rows - 1;
    if (before > 0) CK(cudaMemcpyAsync(ss.seeds, rows, before * N * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(ss.hlast, rows + before * N, N * 4, cudaMemcpyDeviceToDevice, st));
}

uint64_t Engine::state_bytes_own() const {
    const auto& g = m->g;
    uint64_t n = (uint64_t) g.n_embd * 4 + out_bytes();
    for (size_t l = 0; l < conv.size(); ++l)
        if (conv[l])
            n += (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4 +
                 (uint64_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4;
    return n;
}

uint64_t Engine::state_bytes() const {
    uint64_t n = 0;
    for (const Engine* e = this; e != nullptr; e = e->nxt) n += e->state_bytes_own();
    return n;
}

bool Engine::state_copy_own(uint8_t* host, bool to_host) {
    const auto& g = m->g;
    bool ok = true;
    auto part = [&](void* d, size_t n) {
        ok = ok && soft(to_host ? cudaMemcpyAsync(host, d, n, cudaMemcpyDeviceToHost, st)
                                : cudaMemcpyAsync(d, host, n, cudaMemcpyHostToDevice, st));
        host += n;
    };
    for (size_t l = 0; l < conv.size(); ++l)
        if (conv[l]) {
            part(conv[l], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
            part(S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
        }
    part(hlast, (size_t) g.n_embd * 4);
    if (out_bytes() > 0) {   // the last stage: an image loaded brings its output back; a state saved here has none
        const size_t V4 = (size_t) g.n_vocab * 4;
        int32_t held = 0;
        if (!to_host) std::memcpy(&held, host + V4 + 4, 4);
        if (held == 1) {
            part(logits, V4);
            part(pick, 4);
        }
        ok = soft(cudaStreamSynchronize(st)) && ok;
        if (to_host) std::memset(host + V4, 0, 8);
        return ok;
    }
    return soft(cudaStreamSynchronize(st)) && ok;   // (a pageable buffer's copy has landed too)
}

bool Engine::state_copy(uint8_t* host, bool to_host) {
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        ok = e->state_copy_own(host, to_host) && ok;
        host += e->state_bytes_own();
    }
    on();
    return ok;
}

int Engine::ring_take() {
    const int s = ring_next;
    ring_next = (ring_next + 1) % kRingSlots;
    if (ring_used[s]) CK(cudaStreamWaitEvent(st, ev_ring_free[s], 0));
    return s;
}

void Engine::ring_out(int s, uint8_t* host, size_t bytes, const uint8_t* buf) {
    CK(cudaEventRecord(ev_ring_in, st));
    CK(cudaStreamWaitEvent(st_snap, ev_ring_in, 0));
    if (!soft(cudaMemcpyAsync(host, ring + (size_t) s * ring_slot, bytes, cudaMemcpyDeviceToHost, st_snap)))
        marks_lost.push_back(buf);
    CK(cudaEventRecord(ev_ring_free[s], st_snap));
    ring_used[s] = true;
}

void Engine::snap_rows(int r) {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->snap_row = r;
        if (r > 0) {
            e->on();
            CK(cudaStreamWaitEvent(e->st, e->ev_landed, 0));
        }
    }
    if (r > 0) on();
}

void Engine::mark_rows(const std::vector<Mark>& ms) {
    uint64_t at = 0;   // (a stage's part of the buffer)
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->marks.clear();
        for (const Mark& k : ms) e->marks.push_back({k.row, k.host + at, k.host});
        at += e->state_bytes_own();
    }
}

void Engine::mark_tails() {
    const size_t N4 = (size_t) m->g.n_embd * 4, V4 = (size_t) m->g.n_vocab * 4;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        if (e->marks.empty()) continue;
        e->on();
        if (e->tail_used) CK(cudaStreamWaitEvent(e->st, e->ev_tail_free, 0));
        for (size_t k = 0; k < e->marks.size(); ++k)
            CK(cudaMemcpyAsync(e->tail + k * e->tail_slot,
                               e == lst ? e->hmain + (size_t) (e->marks[k].row - 1) * m->g.n_embd : e->hlast, N4,
                               cudaMemcpyDeviceToDevice, e->st));
        CK(cudaEventRecord(e->ev_ring_in, e->st));
        CK(cudaStreamWaitEvent(e->st_snap, e->ev_ring_in, 0));
        const size_t out = (size_t) e->state_bytes_own() - e->out_bytes();   // (where its output starts)
        for (size_t k = 0; k < e->marks.size(); ++k) {
            uint8_t* const host = e->marks[k].host;
            const uint8_t* const t = e->tail + k * e->tail_slot;
            bool ok = soft(cudaMemcpyAsync(host + out - N4, t, N4, cudaMemcpyDeviceToHost, e->st_snap));
            if (e->out_bytes() > 0)
                ok = soft(cudaMemcpyAsync(host + out + V4 + 4, t + N4, 4, cudaMemcpyDeviceToHost, e->st_snap)) && ok;
            if (!ok) e->marks_lost.push_back(e->marks[k].buf);
        }
        CK(cudaEventRecord(e->ev_tail_free, e->st_snap));
        e->tail_used = true;
        e->marks.clear();
    }
    on();
}

bool Engine::snap_state(uint8_t* host, bool pinned, bool end) {
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        ok = ok && soft(cudaStreamWaitEvent(e->st, end ? e->ev_landed_end : e->ev_landed, 0));
        uint8_t* at = end ? e->snap_end : e->snap;
        auto part = [&](const void* d, size_t n) {
            ok = ok && soft(cudaMemcpyAsync(at, d, n, cudaMemcpyDeviceToDevice, e->st));
            at += n;
        };
        const auto& g = m->g;
        for (size_t l = 0; l < e->conv.size(); ++l)
            if (e->conv[l]) {
                part(e->conv[l], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
                part(e->S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
            }
        part(e->hlast, (size_t) g.n_embd * 4);
    }
    on();
    return snap_send(host, 0, pinned, end) && ok;
}

void Engine::snap_wait() {
    if (snap == nullptr) return;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        if (e->split) (void) cudaSetDevice(e->dev);
        (void) cudaStreamSynchronize(e->st_snap);
    }
    if (split) (void) cudaSetDevice(dev);
    (void) cudaGetLastError();
    for (int i = 0; i < 2; ++i) {
        if (snap_to[i] != nullptr) std::memcpy(snap_to[i], snap_via[i], (size_t) state_bytes());
        snap_to[i] = nullptr;
    }
}

void Engine::snap_flush() {
    if (snap_to[0] != nullptr || snap_to[1] != nullptr) snap_wait();
}

void Engine::set_cells(int64_t p) {
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->sess[(size_t) e->cur].pos = p;
        e->sess[(size_t) e->cur].unread.clear();
    }
}

uint64_t Engine::kv_bytes(int64_t cells) const {
    uint64_t n = 0;
    for (const Engine* e = this; e != nullptr; e = e->nxt)
        for (size_t l = 0; l < e->kc.size(); ++l)
            if (e->kc[l]) n += 2 * (uint64_t) m->g.n_head_kv * (uint64_t) cells * m->kv_row();
    return n;
}

bool Engine::kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) {
    return kv_range(0, cells, held, host, to_host);
}

std::vector<lamina::core::KvSpan> Engine::kv_spans(int64_t lo, int64_t hi, int64_t held, uint8_t* host) {
    const size_t H = (size_t) m->g.n_head_kv, kr = m->kv_row();
    std::vector<lamina::core::KvSpan> spans;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        for (size_t l = 0; l < e->kc.size(); ++l) {
            if (!e->kc[l]) continue;
            for (__half* d : {e->kc[l], e->vc[l]})
                spans.push_back(lamina::core::kv_rows_span(d, H, (size_t) e->ctx, kr, lo, hi, held, host, e->st));
        }
    }
    on();
    return spans;
}

bool Engine::kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    bool ok = lamina::core::kv_spans_queue(kv_spans(lo, hi, held, host), to_host);
    for_each([&](Engine& e) { ok = soft(cudaStreamSynchronize(e.st)) && ok; });
    return ok;
}

void Engine::kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    size_t rows = 0;   // a KV head's cells of a layer's K or V
    for (const Engine* e = this; e != nullptr; e = e->nxt)
        for (size_t l = 0; l < e->kc.size(); ++l)
            if (e->kc[l]) rows += 2 * (size_t) m->g.n_head_kv;
    lamina::core::kv_rows_pack(copy, rows, m->kv_row(), lo, hi, held, out);
}

bool Engine::kv_from(int src, int64_t cells) {
    const size_t H = (size_t) m->g.n_head_kv, w = (size_t) cells * m->kv_row();
    bool ok = true;
    for (Engine* e = this; e != nullptr; e = e->nxt) {
        e->on();
        const Sess& a = e->sess[(size_t) src];
        const size_t row = (size_t) e->ctx * m->kv_row();
        for (size_t l = 0; l < e->kc.size() && src != e->cur && w > 0; ++l) {
            if (!e->kc[l]) continue;
            ok = ok && soft(cudaMemcpy2DAsync(e->kc[l], row, a.kc[l], row, w, H, cudaMemcpyDeviceToDevice, e->st)) &&
                 soft(cudaMemcpy2DAsync(e->vc[l], row, a.vc[l], row, w, H, cudaMemcpyDeviceToDevice, e->st));
        }
        ok = soft(cudaStreamSynchronize(e->st)) && ok;
    }
    on();
    return ok;
}

void Engine::draft(std::vector<Chain>& chains) {
    // as many at once as their first step's rows fit a window
    for (size_t from = 0; from < chains.size();) {
        size_t to = from;
        for (size_t rows = 0; to < chains.size(); ++to) {
            rows += sess[(size_t) chains[to].session].unread.size() + 1;
            if (rows > (size_t) kVerify) break;
        }
        draft_together(chains.data() + from, to - from);
        from = to;
    }
    on();
}

void Engine::draft_together(Chain* chains, size_t n) {
    const size_t N = (size_t) m->g.n_embd;
    Engine& L = *lst;   // the block, its picks and the hidden states are the last stage's
    L.on();
    const auto seed = [&](int row, const float* from, size_t rows) {
        CK(cudaMemcpyAsync(L.mtp_seed() + (size_t) row * N, from, rows * N * 4, cudaMemcpyDeviceToDevice, L.st));
    };
    struct Going {
        Chain* chain;
        float joint = 1.f;   // its drafts' probability together under the draft head
    };
    std::vector<Going> going;
    std::vector<int32_t> rows;
    std::vector<SessionRows> of;
    for (size_t i = 0; i < n; ++i) {   // the drafts the last window kept, each after the state before it, then x
        Sess& ss = sess[(size_t) chains[i].session];
        const Sess& hidden = L.sess[(size_t) chains[i].session];
        const int first = (int) rows.size(), unread = (int) ss.unread.size();
        rows.insert(rows.end(), ss.unread.begin(), ss.unread.end());
        rows.push_back(chains[i].x);
        of.push_back({chains[i].session, first, unread + 1, ss.pos - unread});
        if (unread > 0) seed(first, hidden.seeds, (size_t) unread);
        seed(first + unread, hidden.hlast, 1);
        ss.unread.clear();
        going.push_back({&chains[i]});
    }
    while (!going.empty()) {
        std::vector<int> heads;
        for (const Going& g : going)
            heads.push_back(g.chain->most <= 0                             ? kNone
                            : sess[(size_t) g.chain->session].vocab.wide() ? kWhole
                                                                           : kSubset);
        L.draft_step(rows, of, heads);
        // each pick is a draft where the drafts so far are together sure enough (--spec-min-p)
        std::vector<Going> on_;
        std::vector<int32_t> next;
        std::vector<SessionRows> next_of;
        for (size_t g = 0; g < going.size(); ++g) {
            Chain& c = *going[g].chain;
            if (heads[g] == kNone) continue;
            going[g].joint *= draft_min_p > 0.f ? L.hprob[g] : 1.f;
            if (going[g].joint < draft_min_p) continue;
            c.drafts.push_back(L.hpick[g]);
            if ((int) c.drafts.size() >= c.most) continue;
            // the next one: the block's output after the last, at the next cell
            const int row = (int) next.size(), last = of[g].first + of[g].rows - 1;
            seed(row, L.hmtp + (size_t) last * N, 1);
            next.push_back(c.drafts.back());
            next_of.push_back({c.session, row, 1, of[g].pos + of[g].rows});
            on_.push_back(going[g]);
        }
        going = std::move(on_);
        rows = std::move(next);
        of = std::move(next_of);
    }
}

void Engine::draft_step(const std::vector<int32_t>& rows, const std::vector<SessionRows>& of,
                        const std::vector<int>& heads) {
    const int T = (int) rows.size(), G = (int) of.size();
    lora_rows(of);
    put_rows(d_rows, rows_stage, rows, of);
    begin_rows(of);
    std::vector<int> shape = groups;
    shape.insert(shape.end(), heads.begin(), heads.end());
    graph_run(graph_of(Graph::draft, shape), mtp_layer(T), [&] {
        forward_mtp(T, cells_of(of) - T, mtp_seed(), use_graph);
        for (int g = 0; g < G; ++g)
            if (heads[(size_t) g] != kNone)
                head_draft(hmtp + (size_t) (of[(size_t) g].first + of[(size_t) g].rows - 1) * m->g.n_embd, g,
                           heads[(size_t) g] == kWhole);
    });
    begin_rows({});
    if (std::all_of(heads.begin(), heads.end(), [](int h) { return h == kNone; })) return;
    CK(cudaMemcpyAsync(hpick, pick_m, (size_t) G * 4, cudaMemcpyDeviceToHost, st));
    if (draft_min_p > 0.f) CK(cudaMemcpyAsync(hprob, p_draft, (size_t) G * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::plan_ramp(const std::vector<float>& ms) {
    ramp.clear();
    const auto slow = std::max_element(ms.begin(), ms.end());
    const double g =
        slow == ms.begin() ? 1.0 : std::round(*slow / *std::max_element(ms.begin(), slow) * kRampSteps) / kRampSteps;
    const double least = kRampTile / (g - 1);   // a chunk under it grows by less than a tile (g 1: none grows)
    if (least < tmax)
        for (int r = std::max(kRampFirst, (int) std::ceil(least / kRampTile) * kRampTile); r < tmax;
             r = (int) (r * g) / kRampTile * kRampTile)
            ramp.push_back(r);
}

void Engine::time_stages(std::vector<float>& ms) {
    size_t i = 0;
    for_each([&](Engine& e) {
        float t = 0;
        CK(cudaEventElapsedTime(&t, e.ev_tb, e.ev_te));
        if (i == ms.size()) ms.push_back(t);
        ms[i] = std::min(ms[i], t);
        ++i;
    });
}

void Engine::say_ramp(const std::vector<float>& ms) const {
    std::string at, rows;
    for (const float t : ms) at += (at.empty() ? "" : " / ") + std::to_string((int) std::lround(t));
    for (const int r : ramp) rows += (rows.empty() ? "" : ", ") + std::to_string(r);
    std::fprintf(stderr, "lamina: a prompt chunk takes %s ms over the stages: %s\n", at.c_str(),
                 ramp.empty() ? "chunks of the same size" : ("the first chunks of " + rows + " rows").c_str());
}

void Engine::warmup() {
    const auto t0 = Clock::now();
    ram.warm_up(true);
    const int32_t filler = 198;   // a newline: any token works
    // a split's stages timed on a chunk of tmax rows behind one of kRampFirst that loads their kernels, when the cache
    // holds both and the steps below: the ramp of a prompt's chunks; the ids spread over the vocabulary, so the
    // experts' routes spread as a text's do
    const bool timed = split && (int64_t) kRampFirst + tmax + kGemmT + 2 + kVerify <= ctx;
    std::vector<int32_t> toks((size_t) tmax + (timed ? kRampFirst : 0), filler);
    constexpr size_t kSpread = 7919;   // a prime
    if (timed)
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) (i * kSpread % (size_t) m->g.n_vocab);
    const std::function<Chunk(int64_t, int)> lead = [](int64_t i, int most) {
        Chunk c;
        c.T = i == 0 ? std::min(most, kRampFirst) : most;
        return c;
    };
    // with adapters, the steps twice: without them and with them (their graphs are others; the scales --lora gave,
    // or 1 each where they start at 0)
    const std::vector<float> keep = sess[(size_t) cur].lora;
    for (int round = 0; round < (n_ad > 0 ? 2 : 1); ++round) {
        if (n_ad > 0) {
            std::vector<float> w((size_t) n_ad, 0.f);
            if (round == 1)
                for (int a = 0; a < n_ad; ++a)
                    w[(size_t) a] = lora_default[(size_t) a] != 0.f ? lora_default[(size_t) a] : 1.f;
            set_scales(w);
            reset();
        }
        const auto chunk = [&] {
            process(toks.data(), (int64_t) toks.size(), [](int64_t) {}, timed ? &lead : nullptr);
        };
        timing = timed && round == 0;
        chunk();
        if (timing) {
            std::vector<float> ms;
            time_stages(ms);
            plan_ramp(ms);
            // (now and then a chunk takes half as long again: a slow stage counts when it is slow twice)
            if (!ramp.empty()) {
                ramp.clear();
                reset();
                chunk();
                time_stages(ms);
                plan_ramp(ms);
            }
            say_ramp(ms);
            timing = false;
        }
        if (tmax > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<Chain> chain{{cur, filler, mtp_d, {}}};
            draft(chain);
            const std::vector<int32_t> rows((size_t) mtp_d + 1, filler);
            window(rows, {{cur, 0, mtp_d + 1, pos()}});
            keep_rows(rows, {cur, 0, mtp_d + 1, pos()});
            commit();
            sess[(size_t) cur].live.clear();
        }
    }
    set_scales(keep);
    sync_all();
    ram.warm_up(false);
    reset();
    std::fprintf(stderr, "lamina: warmed up in %.1f s (%s, a decode step%s%s)\n", ms_since(t0) / 1000.0,
                 timed ? "two prompt chunks" : "one prompt chunk", mtp_d > 0 ? ", a speculative step" : "",
                 n_ad > 0 ? "; without the LoRA adapters and with them" : "");
}

int Engine::greedy() {
    Engine& L = *lst;
    L.on();
    CK(cudaMemcpyAsync(L.hpin + 2, L.pick, 4, cudaMemcpyDeviceToHost, L.st));
    CK(cudaStreamSynchronize(L.st));
    on();
    return L.hpin[2];
}

int Engine::sampled(const lamina::kernels::SamplerParams& sp, const std::vector<int32_t>& hist) {
    Engine& L = *lst;
    L.on();
    int32_t t = -1;
    L.sampler.pick(sp, L.logits, 1, (int) m->g.n_vocab, pos(), hist.data(), (int64_t) hist.size(), nullptr, L.st, &t);
    on();
    return t;
}

void Engine::host_logits(std::vector<float>& out) {
    Engine& L = *lst;
    out.resize((size_t) m->g.n_vocab);
    L.on();
    CK(cudaMemcpyAsync(out.data(), L.logits, out.size() * 4, cudaMemcpyDeviceToHost, L.st));
    CK(cudaStreamSynchronize(L.st));
    on();
}

namespace {

constexpr size_t kLeftFree = (size_t) 256 << 20;    // the least of the card's VRAM the experts leave
constexpr size_t kTightFree = (size_t) 512 << 20;   // ... and what they leave where their budget would take more
constexpr size_t kMtpRoom = (size_t) 64 << 20;      // the stage of the MTP block's experts beside the main layers

/// `held` of L's experts are its card's (take_card), the others filled into pinned RAM, mapped for the card
bool pin_rest(Model& m, Layer& L, int held, std::string& err) {
    lamina::core::ExpertStore& x = L.ex;
    x.on_card = held;
    if (!x.split()) return true;
    lamina::core::Mapped<uint8_t>& ram = m.ram_experts.emplace_back();
    const size_t rest = (size_t) (x.n - held) * x.stride + kWeightPad;
    if (!ram.alloc(rest, cudaHostAllocMapped | cudaHostAllocPortable)) {
        err = "the pinned RAM for a layer's experts (" + std::to_string(rest >> 20) + " MiB) was refused";
        return false;
    }
    x.ram = ram.d;
    x.ram_h = ram.h;
    for (int e = held; e < x.n; ++e) expert_blob(L, e, ram.h + (size_t) (e - held) * x.stride);
    return true;
}

/// The card's experts of L (pin_rest): their blobs taken from the model's weight range and zeroed, each expert's three
/// parts queued in `jobs` straight from the mapping to their places in its blob (expert_blob's layout) for
/// upload_parallel
void take_card(Model& m, Layer& L, std::vector<lamina::core::Upload>& jobs) {
    lamina::core::ExpertStore& x = L.ex;
    const int held = x.on_card;
    if (x.split()) m.weights.moving();   // (its experts trade places)
    if (held == 0) return;
    const size_t bytes = (size_t) held * x.stride + kWeightPad;
    x.card = m.weights.take(bytes);
    CK(cudaMemset(x.card, 0, bytes));
    for (int e = 0; e < held; ++e) {
        uint8_t* const b = x.card + (size_t) e * x.stride;
        jobs.push_back({b, L.src_g + (size_t) e * L.src_gsz, L.src_gsz});
        jobs.push_back({b + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz});
        jobs.push_back({b + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz});
    }
}

/// Whether this PC's RAM takes `bytes` of `what`, said on the console
bool ram_takes(size_t bytes, const std::string& what, bool serve, std::string& err) {
    const lamina::platform::RamFit ram = lamina::platform::ram_fit(bytes);
    if (ram.total > 0)
        std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                     (double) bytes / kGiB, (double) ram.available / kGiB, (double) ram.total / kGiB);
    if (ram.too_much()) {
        err = ram.say(what, "with the layers over more GPUs (--second-gpu) or a shorter --max-context, every expert "
                            "fits in VRAM and none takes RAM");
        return false;
    }
    if (ram.tight())
        lamina::program::serve_warn(serve, ram.say(what, "close other programs, or fit every expert in VRAM (more "
                                                         "GPUs through --second-gpu, a shorter --max-context)"));
    return true;
}

}   // namespace

bool place_experts(Model& m, Engine& E, const ExpertOptions& o, std::string& err) {
    if (!m.moe) return true;   // a dense FFN: no experts to place
    const auto t0 = Clock::now();
    const int ne = (int) m.g.n_expert;
    std::vector<Layer*> all;   // the stage's layers (and the MTP block on the last)
    for (size_t l = E.l0; l < E.l1; ++l) all.push_back(&m.layers[l]);
    if (m.has_mtp && E.lst == &E) all.push_back(&m.mtp);
    const auto whole = [&](const Layer& L) { return L.ex.stride * (size_t) ne + kWeightPad; };
    size_t total = 0;
    for (const Layer* L : all) total += whole(*L);
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const size_t reserve = vram_reserve(E.dev);
    size_t budget = o.vram_gib >= 0 ? (size_t) (o.vram_gib * kGiB) : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text - and the MTP block's experts divided (its drafts only).  When that needs it: the
    // reserve at 256 MiB instead of 768, the desktop's share kept (said in the log; --expert-vram sets the budget
    // instead).  LAMINA_Q36_NO_MTP_CPU=1: every layer divided.
    size_t main_bytes = 0;
    for (size_t l = E.l0; l < E.l1; ++l) main_bytes += whole(m.layers[l]);
    bool mtp_only = false;
    if (o.slots <= 0 && o.vram_gib < 0 && m.has_mtp && total > budget &&
        std::getenv("LAMINA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t small_reserve = least_reserve(E.dev);
        const size_t room = fr > small_reserve ? fr - small_reserve : 0;
        if (main_bytes + kMtpRoom <= budget) {
            mtp_only = true;
        } else if (main_bytes + kMtpRoom <= room) {
            budget = room;
            mtp_only = true;
            std::fprintf(stderr,
                         "lamina: the experts nearly fit: the VRAM reserve at %zu MiB (instead of %zu) so that "
                         "every main layer's experts fit; a driver or another program needing more VRAM later can "
                         "make it fail - --expert-vram GiB sets the experts' budget instead\n",
                         small_reserve >> 20, reserve >> 20);
        }
    }
    const bool fits = o.slots <= 0 && total <= budget && total + kLeftFree <= fr;
    E.main_in_vram = fits || mtp_only;
    // the layers whose experts are divided, the same number of each in VRAM
    std::vector<Layer*> divided;
    if (mtp_only) divided = {&m.mtp};
    else if (!fits) divided = all;
    int held = ne;
    if (!divided.empty()) {
        // (what a loan asked of this card keeps free never changes that every expert fits)
        const size_t loan = o.vram_gib >= 0 || mtp_only ? 0 : (size_t) lamina::core::loan_keep(E.dev);
        size_t room = budget > loan ? budget - loan : 0;
        if (room + kLeftFree > fr) room = fr > kTightFree ? fr - kTightFree : 0;
        size_t per = 0, widest = 0;
        for (const Layer* L : divided) {
            per += L->ex.stride;
            widest = std::max(widest, L->ex.stride);
        }
        const size_t fixed = (mtp_only ? main_bytes : 0) + divided.size() * kWeightPad;
        const auto bytes = [&](int n) {   // ... with n of each divided layer's
            return fixed + (size_t) n * per + (size_t) lamina::core::stage_bytes(n < ne ? widest : 0);
        };
        if (o.slots > 0) held = std::min(ne, o.slots);
        else
            while (held > 0 && bytes(held) > room) --held;
        if (bytes(held) > fr) {
            err = "not enough VRAM left for the experts (" + std::to_string(bytes(held) >> 20) + " MiB needed, " +
                  std::to_string(fr >> 20) +
                  " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (o.slots > 0 || o.vram_gib >= 0 ? " or a smaller --expert-slots / --expert-vram" : "");
            return false;
        }
        if (!ram_takes((size_t) (ne - held) * per + divided.size() * kWeightPad,
                       mtp_only ? "the MTP block's routed experts outside VRAM" : "the routed experts outside VRAM",
                       o.serve, err))
            return false;
    }
    std::vector<lamina::core::Upload> jobs;
    // every layer's RAM before any of their VRAM: pinned on a card nearly full, it leaves Windows refusing the CUDA
    // calls that follow, out of memory
    for (Layer* L : all) {
        const bool part = std::find(divided.begin(), divided.end(), L) != divided.end();
        if (!pin_rest(m, *L, part ? held : ne, err)) return false;
    }
    for (Layer* L : all) take_card(m, *L, jobs);
    if (!lamina::core::upload_parallel(jobs, "the routed experts' upload", err)) return false;
    size_t in_vram = 0;
    for (const Layer* L : all) in_vram += (size_t) L->ex.on_card * L->ex.stride;
    std::fprintf(stderr, "lamina: %s in VRAM (%.2f GiB) in %.1f s\n",
                 fits       ? "every routed expert"
                 : mtp_only ? "every main layer's routed experts"
                            : "a part of each layer's routed experts",
                 (double) in_vram / kGiB, ms_since(t0) / 1000.0);
    for (size_t l = E.l0; l < E.l1; ++l)
        if (m.layers[l].ex.split()) E.ram.add((int) l, 0, m.layers[l].ex, m.layers[l].L);
    if (E.lst == &E && m.has_mtp && m.mtp.ex.split()) E.ram.add((int) m.layers.size(), 0, m.mtp.ex, m.mtp.L, true);
    lamina::core::RamOptions ram = o.ram;
    ram.stream = ram.stream && !E.bf16_experts;   // (experts_bf16 reads the bounds on the host)
    E.ram.start(ram, {E.dev}, {E.st}, (int) m.g.n_embd, (int) m.top_k, Engine::kVerify);
    return true;
}

}   // namespace lamina::qwen35
