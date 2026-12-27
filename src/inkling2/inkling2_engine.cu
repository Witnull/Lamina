// src/inkling2/inkling2_engine.cu - the Inkling 2 engine's methods that launch kernels (inkling2_engine.hpp): a
// forward's steps (the mixes and norms, the products, the attention and the cell cards' scans, the experts on the
// card and their groups, the head and the sampler's rows), the drafter's launches, a split's crossings; the
// kernels: inkling2_kernels.cuh, inkling2_draft.cuh.
#include "inkling2_draft.cuh"
#include "inkling2_engine.hpp"
#include "inkling2_kernels.cuh"

namespace lamina::inkling2 {

void Engine::tc_launch(const ik::TcIn& a, int n_seg, cudaStream_t s, int arch) {
    const int nw = tc_warps(a.T, arch, a.win > 0);
    const dim3 grid((unsigned) ((a.T + 16 * nw - 1) / (16 * nw)), (unsigned) a.H, (unsigned) n_seg);
    if (tc_prods(arch, a.win > 0) > 0) {
        ik::attn_tc_kernel<8, true, 4><<<grid, 384, 0, s>>>(a);
    } else if (nw == 8) {
        if (kv_q8) ik::attn_tc_kernel<8, true><<<grid, 256, 0, s>>>(a);
        else ik::attn_tc_kernel<8, false><<<grid, 256, 0, s>>>(a);
    } else {
        if (kv_q8) ik::attn_tc_kernel<4, true><<<grid, 128, 0, s>>>(a);
        else ik::attn_tc_kernel<4, false><<<grid, 128, 0, s>>>(a);
    }
}

void Engine::cards_scan(int fi, int T, cudaEvent_t after) {
    const Geometry& g = m->g;
    const int H = (int) g.n_head, HK = (int) g.n_head_kv, D_ = (int) g.head_dim;
    const bool peer = cell_peer_now();
    const size_t one = (size_t) kMaxT * H * (D_ + 2), sum_bytes = (size_t) T * H * (D_ + 2) * 4;
    for (size_t ci = 0; ci < cards.size(); ++ci) {
        Card& c = cards[ci];
        if (c.cells == 0 && !peer) continue;
        CK(cudaSetDevice(c.dev));
        if (after != nullptr) CK(cudaStreamWaitEvent(c.st, after, 0));
        if (c.cells == 0) {   // (peer) its empty sums in its place among the home card's
            CK(cudaMemcpyPeerAsync(cell_sums + ci * one, cell_home, c.empty_d, c.dev, sum_bytes, c.st));
            CK(cudaEventRecord(c.ev, c.st));
            (void) cudaStreamQuery(c.st);
            continue;
        }
        for (int t = 0; t < kMaxT; ++t) c.step_h[t] = kFar;
        c.step_h[kMaxT] = (int32_t) c.cells;
        c.step_h[kMaxT + 1] = 0;
        c.step_h[kMaxT + 2] = (int32_t) stretches(c.cells);
        c.step_h[kMaxT + 3] = 0;
        CK(cudaMemcpyAsync(c.step, c.step_h, (kMaxT + 4) * 4, cudaMemcpyHostToDevice, c.st));
        if (peer) {   // the home card's rows read across
            CK(cudaMemcpyPeerAsync(c.q, c.dev, cell_q, cell_home, (size_t) T * H * D_ * 4, c.st));
            CK(cudaMemcpyPeerAsync(c.ns, c.dev, cell_ns, cell_home, (size_t) T * H * 4, c.st));
        } else {
            CK(cudaMemcpyAsync(c.q, xq_h, (size_t) T * H * D_ * 4, cudaMemcpyHostToDevice, c.st));
            CK(cudaMemcpyAsync(c.ns, xs_h, (size_t) T * H * 4, cudaMemcpyHostToDevice, c.st));
        }
        ik::AttnIn at{};
        at.c.k = c.k_vm[(size_t) fi]->base();
        at.c.v = c.v_vm[(size_t) fi]->base();
        at.c.first = 0;
        at.c.cap = c.cap;
        at.c.ring = 0;
        at.c.q8 = kv_q8 ? 1 : 0;
        at.q = c.q;
        at.bias = c.ns;   // (a bias row of one value: -sink)
        at.pos = c.step;
        at.live = c.step + kMaxT;
        at.dyn = c.step + kMaxT + 1;
        at.part = c.part;
        at.H = H;
        at.HK = HK;
        at.ext = 0;
        at.win = 0;
        at.n_chunks = c.n_part;
        scan(at, T, c.st);
        ik::JoinIn j{c.part, c.sum, at.dyn, H, D_, c.n_part};
        ik::attn_join_kernel<<<dim3((unsigned) T, (unsigned) H), (unsigned) D_, 0, c.st>>>(j);
        if (peer)   // its sums into its place among the home card's
            CK(cudaMemcpyPeerAsync(cell_sums + ci * one, cell_home, c.sum, c.dev, sum_bytes, c.st));
        else CK(cudaMemcpyAsync(c.sum_h, c.sum, sum_bytes, cudaMemcpyDeviceToHost, c.st));
        CK(cudaEventRecord(c.ev, c.st));
        (void) cudaStreamQuery(c.st);   // submit now, not at the next driver call: the cards score side by side
    }
    CK(cudaSetDevice(cur_dev()));
}

void Engine::cards_scan_chunk(int fi, int T) {
    const Geometry& g = m->g;
    const int H = (int) g.n_head, HK = (int) g.n_head_kv, D_ = (int) g.head_dim;
    for (Card& c : cards) {
        if (c.cells == 0) continue;
        CK(cudaSetDevice(c.dev));
        const bool two = second();   // (the split's card's driver in a staged run: its own rows here)
        float *const cq = two ? c.cq2 : c.cq, *const cns = two ? c.cns2 : c.cns, *const csum = two ? c.csum2 : c.csum;
        CK(cudaMemcpyAsync(cq, two ? pq_h2 : pq_h, (size_t) T * H * D_ * (q_half ? 2 : 4), cudaMemcpyHostToDevice,
                           c.st));
        CK(cudaMemcpyAsync(cns, two ? ps_h2 : ps_h, (size_t) T * H * 4, cudaMemcpyHostToDevice, c.st));
        ik::Cells cc{};
        cc.k = c.k_vm[(size_t) fi]->base();
        cc.v = c.v_vm[(size_t) fi]->base();
        cc.cap = c.cap;
        cc.q8 = kv_q8 ? 1 : 0;
        // (a few rows over the card's cells: in segments, their sums joined here)
        const int n_seg = tc_segments(T, (long long) c.cells, false, c.arch, c.sms, c.seg_rows);
        float* const cseg = two ? c.cseg2 : c.cseg;
        ik::TcIn a{cc,
                   q_half ? nullptr : cq,
                   nullptr,
                   cns,
                   nullptr,
                   c.cpos,
                   nullptr,
                   T,
                   H,
                   HK,
                   0,
                   0,
                   (long long) c.cells,
                   csum,
                   1,
                   0,
                   n_seg > 1 ? cseg : nullptr,
                   q_half ? reinterpret_cast<const __half*>(cq) : nullptr};
        tc_launch(a, n_seg, c.st, c.arch);
        if (n_seg > 1) {
            ik::SegJoinIn j{csum, cseg, H, D_, n_seg - 1, T};
            ik::tc_join_kernel<<<dim3((unsigned) T, (unsigned) H), (unsigned) D_, 0, c.st>>>(j);
        }
        CK(cudaMemcpyAsync(two ? c.csum_h2 : c.csum_h, csum, (size_t) T * H * (D_ + 2) * 4, cudaMemcpyDeviceToHost,
                           c.st));
        CK(cudaEventRecord(two ? c.ev2 : c.ev, c.st));
        (void) cudaStreamQuery(c.st);
    }
    CK(cudaSetDevice(cur_dev()));
}

namespace {

/// The kernel of these cells' format and kind, launched
template <bool Q8, bool Ring> void rows_launch(const ik::AttnIn& at, int T, cudaStream_t s, const ik::PlaceRef* place) {
    const dim3 grid((unsigned) at.n_chunks, (unsigned) at.HK);
    if (place != nullptr) ik::attn_rows_shared_kernel<Q8, Ring><<<grid, ik::kRowsThreads, 0, s>>>(at, T, *place);
    else ik::attn_rows_kernel<Q8, Ring><<<grid, ik::kRowsThreads, 0, s>>>(at, T);
}

}   // namespace

void Engine::scan(const ik::AttnIn& at, int T, cudaStream_t s, const ik::PlaceRef* place) {
    if (at.c.q8 && at.c.ring) rows_launch<true, true>(at, T, s, place);
    else if (at.c.q8) rows_launch<true, false>(at, T, s, place);
    else if (at.c.ring) rows_launch<false, true>(at, T, s, place);
    else rows_launch<false, false>(at, T, s, place);
}

void Engine::probe(const char* what, const float* x, size_t rows, size_t width) {
    if (!nan_probe || nan_found) return;
    const long long n = (long long) (rows * width), none = -1;
    CK(cudaMemcpyAsync(nan_at, &none, 8, cudaMemcpyHostToDevice, st));
    ik::nonfinite_kernel<<<(unsigned) ((n + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(x, n, nan_at);
    long long at = -1;
    CK(cudaMemcpyAsync(&at, nan_at, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (at < 0) return;
    nan_found = true;
    std::fprintf(stderr, "lamina: a non-finite value: visit %d (layer %d, pass %d), %s, row %lld, value %lld of %zu\n",
                 nan_visit, visits[(size_t) nan_visit].layer, visits[(size_t) nan_visit].pass, what,
                 at / (long long) width, at % (long long) width, width);
}

void Engine::norm(const ik::NormIn& a, int T, bool rows) {
    if (rows)
        ik::norm_rows_kernel<<<dim3((unsigned) ((T + (ik::kNormRows - 1)) / ik::kNormRows), (unsigned) a.n),
                               ik::kNormRows * 32, 0, st>>>(a, T);
    else ik::norm_kernel<<<dim3((unsigned) T, (unsigned) a.n), row4(), 0, st>>>(a);
}

void Engine::mmb(Rows& R, const Mat& W, int input, const float* xf, float* y, int T) {
    if (W.type == GgmlType::BF16) {   // BF16: its floats, then a GEMM
        const long long n = (long long) W.n_out * W.n_in;
        ik::bf16_floats_kernel<<<(unsigned) ((n + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>((const uint16_t*) W.d,
                                                                                               R.wf, n);
        gemm(R, R.wf, W.n_out, W.n_in, xf, T, y);
        return;
    }
    const int lay = MMQ::ds_layout(W.type);
    uint8_t* xq = input == 3 ? R.aq[lay] : R.xq[input][lay];
    if (!R.have[input][lay]) {
        MMQ::quantize(xf, nullptr, xq, W.type, W.n_in, W.n_in, T, st);
        R.have[input][lay] = true;
    }
    mmq->run_dense(W.d, W.type, W.n_out, W.n_in, xq, T, y, W.n_out, st);
}

void Engine::mix(const float* const* blks, int nb, const float* cur, const float* queries, int nq, float* out,
                 float* cur_n, int T) {
    mix_launch(mix_in(blks, nb, cur, queries, nq, out, cur_n, T));
}

ik::MixIn Engine::mix_in(const float* const* blks, int nb, const float* cur, const float* queries, int nq, float* out,
                         float* cur_n, int T) const {
    ik::MixIn a{};
    for (int j = 0; j < nb; ++j) a.blk[j] = blks[j];
    a.cur = cur;
    a.q = queries;
    a.out = out;
    a.cur_n = cur_n;
    a.nb = nb;
    a.nq = nq;
    a.N = (int) m->g.n_embd;
    a.T = T;
    return a;
}

void Engine::mix_launch(const ik::MixIn& a, const ik::NormIn* with) {
    const dim3 grid((unsigned) std::max(a.nq, 1), (unsigned) a.T);
    if (with != nullptr) ik::mix_norm_kernel<<<grid, row4(), 0, st>>>(a, *with);
    else ik::mix_kernel<<<grid, row4(), 0, st>>>(a);
}

void Engine::ctrl_h(const ik::CtrlIn& a, int T) {
    const bool four = T > 1 && a.R % 4 == 0;
    const dim3 grid((unsigned) (four ? a.R / 4 : a.R), (unsigned) T, (unsigned) a.n);
    if (four) ik::ctrl_h_kernel<4><<<grid, row4(), 0, st>>>(a);
    else ik::ctrl_h_kernel<1><<<grid, row4(), 0, st>>>(a);
}

void Engine::ctrl_apply(const ik::CtrlIn& a, int T) {
    const dim3 grid((unsigned) ((4 * (unsigned) a.N + ik::kTB - 1) / ik::kTB), (unsigned) T, (unsigned) a.n);
    ik::ctrl_apply_kernel<<<grid, ik::kTB, 0, st>>>(a);
}

void Engine::ctrl_batch(Rows& R, const float* u, const float* msg, const float* Dm, const float* G, const float* F,
                        float* out, int T) {
    const int N = (int) m->g.n_embd, rank = (int) m->g.gate_rank;
    const int bt = (T + ik::kGateRows - 1) / ik::kGateRows;
    int S = 4;   // (h's K slices: some 160 blocks or more; a short chunk's at most 32)
    while (S < 32 && bt * S < 160) S *= 2;
    if (gate_fuse > 0 && T >= gate_fuse && rank == 64 && N % 64 == 0 && (2 * N / S) % ik::kGateK == 0 &&
        N % (2 * N / S) == 0 && 65 * S <= 2 * N) {
        float* const part = R.cz;   // (the slices' sums, then their rows' squares: z's room, 2 N a row)
        float* const sq = R.cz + (size_t) S * T * 64;
        ik::gate_h_part_kernel<<<dim3((unsigned) bt, (unsigned) S), ik::kGateThreads, 0, st>>>(u, msg, Dm, part, sq, T,
                                                                                               N);
        ik::gate_h_join_kernel<<<(unsigned) ((T * 64 + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(part, sq, R.ctl_h,
                                                                                                    T, N, S);
        ik::gate_apply_rows_kernel<<<dim3((unsigned) (N / 64), (unsigned) bt), ik::kGateThreads, 0, st>>>(
            u, msg, R.ctl_h, G, F, out, T, N);
        return;
    }
    ik::ctrl_cat_kernel<<<(unsigned) T, ik::kTB, 0, st>>>(u, msg, R.cz, N);
    gemm(R, Dm, rank, 2 * N, R.cz, T, R.ctl_h);
    gemm(R, G, N, rank, R.ctl_h, T, R.cs1);
    gemm(R, F, N, rank, R.ctl_h, T, R.cs2);
    const long long cnt = (long long) T * N;
    ik::ctrl_gate_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(u, msg, R.cs1, R.cs2, out,
                                                                                           cnt);
}

void Engine::conv_keep(float* state, const float* raw, int n, int T) {
    ik::conv_state_kernel<<<(unsigned) ((n + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(state, raw, n, T,
                                                                                          (int) m->g.n_conv);
}

void Engine::group_on_card(Rows& R, const Layer& L, int T) {
    const int E = (int) m->g.n_expert, top_k = (int) m->g.top_k, n_ent = T * top_k, W = (T + 31) / 32;
    CK(cudaMemsetAsync(R.grp, 0, ((size_t) ik::kExpertMax + (size_t) E * (size_t) W) * 4, st));
    ik::GroupIn a{};
    a.ids = R.ids;
    a.n_ent = n_ent;
    a.top_k = top_k;
    a.E = E;
    a.W = W;
    a.cnt = R.grp;
    a.bounds = R.bounds;
    a.ent_row = R.ent_row;
    a.ent_dst = R.ent_dst;
    a.ent_exp = R.ent_exp;
    a.tiles = R.tiles;
    a.tiles_cap = n_ent / K::kNvfp4GemmEntries + E;
    a.pptr = R.pptr;
    a.slots = L.slots;
    a.stride = L.stride;
    ik::group_mark_kernel<<<(unsigned) ((n_ent + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(a);
    ik::group_kernel<<<(unsigned) E, 64, 0, st>>>(a);
    const int c = at_sat ? 1 : 0;
    CK(cudaEventRecord(lag_ev[c][lag_n[c] % kLag], st));
    if (++lag_n[c] >= kLag) event_wait(lag_ev[c][lag_n[c] % kLag]);   // (recorded kLag - 1 applications ago)
}

/// A chunk's routed entries on their way through a layer's experts
struct Engine::ChunkExperts {
    ChunkExperts(Engine& e, Rows& R, const Layer& L, int T, int v)
        : v(v), T(T), R(R), L(L), g(e.m->g), ns(e.m->in_ram ? e.on_card[(size_t) L.il] : E),
          at_of(e.m->in_ram ? e.slot_at[(size_t) L.il].data() : L.slot_at.data()) {
        // An NVFP4 matrix on the FP16 tensor cores (a card without FP4 tensor cores): the card's places in tiles of 64
        // entries, the entries' rows as halves
        const bool tc = e.tc_on && T >= e.tc_min;
        tc_gu = tc && L.gl.gu_type == GgmlType::NVFP4 && K::nvfp4_gemm_fits(2 * F, N);
        tc_d = tc && L.gl.d_type == GgmlType::NVFP4 && K::nvfp4_gemm_fits(N, F);
        // A chunk of up to group_rows rows outside a staged run has its entries grouped on the card where every expert
        // is in its own slot, and the host goes on without the routing; else (and for MMQ on FP4 tensor cores, whose
        // grid for an expert with every row costs more than the wait) the host groups them.  MMQ's grid is then the
        // bound's, its tile for an expert's mean.
        const bool fp4 = (!tc_gu && MMQ::native_fp4(L.gl.gu_type)) || (!tc_d && MMQ::native_fp4(L.gl.d_type));
        dev = T <= e.group_rows && !e.staging && !e.m->in_ram && !e.prof && e.route_f == nullptr &&
              L.gl.gu_type != GgmlType::BF16 && L.gl.d_type != GgmlType::BF16 && !fp4;
    }

    const int v, T;
    Rows& R;
    const Layer& L;
    const Geometry& g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, top_k = (int) g.top_k, F = (int) g.n_ff, n_ent = T * top_k;
    const int ns;   ///< the experts in the layer's slots (every one, each in its own, where the card holds
                    ///< them all)
    const int32_t* const at_of;         ///< each expert's slot, or -1
    bool tc_gu, tc_d;                   ///< gate/up, down in tiles on the FP16 tensor cores
    bool dev;                           ///< the entries are grouped on the card
    int rows_of[ik::kExpertMax] = {};   ///< each expert's entries (none known where the card groups them)
    /// The experts in the launches' order: the layer's slots, then, with experts in RAM, those of the others this
    /// chunk routes, in the scratch, then the CPU's; -1: not routed
    int place[ik::kExpertMax] = {};
    bool ahead[ik::kExpertMax] = {};   ///< sent ahead for this visit, in the scratch (most often: the products wait for
                                       ///< the rest)
    bool cpus[ik::kExpertMax] = {};    ///< the CPU's
    int n_ahead = 0, hit = 0;          ///< the experts sent ahead, and those of them this chunk routes
    int n_sent = 0, n_cpu = 0;         ///< the experts sent now; the CPU's entries
    int n_gpu = 0;                     ///< the places the card's products take
    int max_rows = 0, max_x = 0;       ///< the most entries of an expert in the slots, in the scratch
    int n_tiles = 0;
    uint8_t* scratch_at = nullptr;   ///< the visit's block of the scratch

    const uint8_t* blob_at(int i) const {
        return i < ns ? L.slots + (size_t) i * L.stride : scratch_at + (size_t) (i - ns) * L.stride;
    }
};

/// The entries by expert - each expert's bounds, an entry's token row and its row of the output - on the card, or their
/// routing on the host
void Engine::experts_routed(ChunkExperts& x) {
    Rows& R = x.R;
    const Layer& L = x.L;
    if (x.dev) {
        group_on_card(R, L, x.T);
    } else {
        CK(cudaMemcpyAsync(R.ids_h, R.ids, (size_t) x.n_ent * 4, cudaMemcpyDeviceToHost, st));
        stream_wait();
        tick_part("experts: the routing, to the host");
    }
    if (m->in_ram) up_rate();   // (the stream's last timed uploads and products are through)
    route_dump(0, L.il, x.n_ent, R.ids_h);
    if (!x.dev)
        for (int i = 0; i < x.n_ent; ++i) ++x.rows_of[R.ids_h[i]];
    for (int e = 0; e < x.E; ++e) x.place[e] = x.at_of[e];
}

/// The experts sent ahead for this visit taken
void Engine::take_ahead(ChunkExperts& x) {
    const int32_t* const at_of = x.at_of;
    // (a set the layer's slots still leave off the card - a forward between may have swapped one in - else
    // its copies are through before this application's own go to the scratch)
    const bool take = ahead_v == x.v && ahead_ns == x.ns &&
                      std::all_of(ahead_exp.begin(), ahead_exp.end(), [&](int e) { return at_of[e] < 0; });
    if (ahead_v >= 0 && !take) CK(cudaStreamSynchronize(st_up));
    if (take) {
        const auto tw = Clock::now();
        CK(cudaStreamSynchronize(st_up));
        // (the products waited for what went ahead: the budget a tenth less; else a twentieth more)
        ahead_k = std::clamp(ms_since(tw) > 0.2 ? ahead_k * 0.9 : ahead_k * 1.05, 0.5, 4.0);
        x.n_ahead = (int) ahead_exp.size();
        for (const int e : ahead_exp) {
            x.ahead[e] = true;
            x.hit += x.rows_of[e] > 0;
            ck_entries += x.rows_of[e];
        }
        ck_ahead += x.n_ahead;
        ck_hit += x.hit;
    }
    ahead_v = -1;
    for (int e = 0; e < x.E; ++e) sent_rows[(size_t) x.v][(size_t) e] = at_of[e] < 0 ? x.rows_of[e] : 0;
}

/// The CPU's of the other RAM experts this chunk routes: those with the fewest rows, while their jobs take it no longer
/// than the uploads of the others take the link (those sent ahead among them: the link's time all the same).  The MoE's
/// input rows go to the host for them.
void Engine::choose_cpu(ChunkExperts& x) {
    const Layer& L = x.L;
    int cand[ik::kExpertMax], nc = 0;
    const double up = up_ms_mb * (double) L.stride / 1e6;
    double t_up = up * (double) x.hit;
    for (int e = 0; e < x.E; ++e)
        if (x.place[e] < 0 && x.rows_of[e] > 0 && !x.ahead[e]) {
            cand[nc++] = e;
            t_up += up;
            ck_entries += x.rows_of[e];
        }
    std::sort(cand, cand + nc, [&](int a, int b) { return x.rows_of[a] < x.rows_of[b]; });
    double t_cpu = 0;
    for (int i = 0; i < nc; ++i) {
        const int r = x.rows_of[cand[i]], nj = (r + kMaxT - 1) / kMaxT;
        const double c = (double) cpu_job_ms[(size_t) L.il] * nj + (double) cpu_row_ms[(size_t) L.il] * (r - nj);
        if (x.n_cpu + r > kChunkCpu || t_cpu + c > t_up - up) break;
        t_cpu += c;
        t_up -= up;
        x.cpus[cand[i]] = true;
        x.n_cpu += r;
    }
    ck_cpu += x.n_cpu;
    if (x.n_cpu > 0) {
        *bell_h = -1;
        CK(cudaMemcpyAsync(nrm_p, x.R.nrm, (size_t) x.T * x.N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(bell_h, x.R.ids, 4, cudaMemcpyDeviceToHost, st));
    }
}

/// The rest sent, in a row with those sent ahead - from the scratch's start, those sent ahead first (an even visit), or
/// up to its end, those sent ahead last; slots in a row in one copy (their blobs are in a row in RAM too)
void Engine::send_experts(ChunkExperts& x) {
    const Layer& L = x.L;
    const int E = x.E, ns = x.ns;
    const auto sent = [&](int k) {
        const int e = k < E ? L.order[(size_t) k] : 0;
        return k < E && x.place[e] < 0 && x.rows_of[e] > 0 && !x.cpus[e] && !x.ahead[e];
    };
    for (int k = L.n_slots; k < E; ++k) x.n_sent += sent(k);
    const bool top = (x.v & 1) != 0;
    const size_t in_use = (size_t) (x.n_ahead + x.n_sent);
    x.scratch_at = x_vm->base() + (top ? (scratch_cap(L) - in_use) * L.stride : 0);
    blk_lo = (size_t) (x.scratch_at - x_vm->base());
    blk_hi = blk_lo + in_use * L.stride;
    CK(cudaEventRecord(up_ev[0], st));
    for (int i = 0; i < x.n_ahead; ++i) x.place[ahead_exp[(size_t) i]] = ns + (top ? x.n_sent : 0) + i;
    int n_place = ns + (top ? 0 : x.n_ahead);
    for (int k = L.n_slots; k < E;) {   // (the order's experts after those in VRAM alone: their blobs' order)
        if (!sent(k)) {
            ++k;
            continue;
        }
        const int k0 = k, p0 = n_place;
        for (; sent(k); ++k) x.place[L.order[(size_t) k]] = n_place++;
        CK(cudaMemcpyAsync(x.scratch_at + (size_t) (p0 - ns) * L.stride, L.blob_h[(size_t) L.order[(size_t) k0]],
                           (size_t) (k - k0) * L.stride, cudaMemcpyHostToDevice, st));
        ck_sent += k - k0;
    }
    CK(cudaEventRecord(up_ev[1], st));
    up_mb = (double) x.n_sent * (double) L.stride / 1e6;
    tick_part("experts: the uploads");
}

/// The entries in the launches' order, by the routing on the host
void Engine::group_on_host(ChunkExperts& x) {
    Rows& R = x.R;
    const int E = x.E, n_ent = x.n_ent;
    std::fill(R.bounds_h, R.bounds_h + E + 1, 0);
    for (int e = 0; e < E; ++e) {
        if (x.place[e] < 0) continue;   // (an expert in RAM that this chunk does not route)
        R.bounds_h[x.place[e] + 1] = x.rows_of[e];
        if (x.cpus[e]) continue;
        int& most = x.place[e] < x.ns ? x.max_rows : x.max_x;
        most = std::max(most, x.rows_of[e]);
    }
    for (int i = 0; i < E; ++i) R.bounds_h[i + 1] += R.bounds_h[i];
    std::vector<int32_t> at(R.bounds_h, R.bounds_h + E);
    for (int i = 0; i < n_ent; ++i) {
        const int e = R.ids_h[i], p = at[(size_t) x.place[e]]++;
        R.ent_row_h[p] = i / x.top_k;
        R.ent_dst_h[p] = i;
        R.ent_exp_h[p] = e;
    }
    CK(cudaMemcpyAsync(R.bounds, R.bounds_h, (size_t) (E + 1) * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.ent_row, R.ent_row_h, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.ent_dst, R.ent_dst_h, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.ent_exp, R.ent_exp_h, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
}

/// The FP16 tiles' list: the card's own (its tail tiles of no entries), or made here
void Engine::list_tiles(ChunkExperts& x) {
    Rows& R = x.R;
    if (x.dev) {
        x.n_tiles = x.n_ent / K::kNvfp4GemmEntries + x.E;
        return;
    }
    for (int i = 0; i < x.n_gpu; ++i) {
        R.pptr_h[i] = (unsigned long long) (uintptr_t) x.blob_at(i);
        const int n = R.bounds_h[i + 1] - R.bounds_h[i];
        for (int k = 0; k * K::kNvfp4GemmEntries < n; ++k) R.tiles_h[x.n_tiles++] = i << 16 | k;
    }
    CK(cudaMemcpyAsync(R.pptr, R.pptr_h, (size_t) x.n_gpu * 8, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(R.tiles, R.tiles_h, (size_t) std::max(x.n_tiles, 1) * 4, cudaMemcpyHostToDevice, st));
}

/// The entries' rows through one matrix of their experts, `off` in a blob, [w_rows, w_cols]
void Engine::mmq_product(const ChunkExperts& x, MMQ::Product& p, size_t off) {
    const Rows& R = x.R;
    p.w = x.L.slots + off;
    p.n = x.ns;
    p.bounds = R.bounds;
    p.bounds_h = x.dev ? nullptr : R.bounds_h;   // (grouped on the card: the bounds are the card's alone)
    p.max_rows = x.max_rows;
    mmq->run(p, st);
    if (x.n_gpu == x.ns) return;
    p.w = x.scratch_at + off;
    p.n = x.n_gpu - x.ns;
    p.bounds = R.bounds + x.ns;
    p.bounds_h = x.dev ? nullptr : R.bounds_h + x.ns;
    p.max_rows = x.max_x;
    mmq->run(p, st);
}
/// ... on the FP16 tensor cores: `in` their floats, `map` an entry's row of them, `xh` room for the halves
void Engine::tc_product(const ChunkExperts& x, size_t off, size_t row_bytes, int w_rows, int w_cols, const float* in,
                        const int32_t* map, void* xh, const int32_t* ids, float* y) {
    const Rows& R = x.R;
    K::nvfp4_gemm_halves(in, map, xh, x.n_ent, w_cols, st);
    K::Nvfp4Gemm q;
    q.ptr = R.pptr;
    q.off = off;
    q.row_bytes = row_bytes;
    q.w_rows = w_rows;
    q.w_cols = w_cols;
    q.bounds = R.bounds;
    q.tiles = R.tiles;
    q.n_tiles = x.n_tiles;
    q.x = xh;
    q.ids = ids;
    q.y = y;
    q.ld = w_rows;
    K::nvfp4_gemm(q, st);
}
/// ... of a BF16 matrix (MMQ has none): an expert's rows widened to floats, a GEMM over the rows routed to it
void Engine::bf16_product(const ChunkExperts& x, size_t off, int w_rows, int w_cols, const float* in, float* y) {
    Rows& R = x.R;
    for (int i = 0; i < x.n_gpu; ++i) {
        const int b0 = R.bounds_h[i], n = R.bounds_h[i + 1] - b0;
        if (n == 0) continue;
        const long long cnt = (long long) w_rows * w_cols;
        ik::bf16_floats_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(
            (const uint16_t*) (x.blob_at(i) + off), R.wf, cnt);
        gemm(R, R.wf, w_rows, w_cols, in + (size_t) b0 * w_cols, n, y + (size_t) b0 * w_rows);
    }
}

/// The entries' rows through gate and up, SiTU, then down
void Engine::expert_products(ChunkExperts& x) {
    Rows& R = x.R;
    const Layer& L = x.L;
    const int N = x.N, F = x.F, n_ent = x.n_ent;
    const Geometry& g = x.g;
    MMQ::Product p{};
    p.expert_bytes = L.stride;
    p.ids_rows = R.ids_rows;
    p.total_rows = n_ent;
    if (x.dev) p.opt_rows = (n_ent + x.E - 1) / x.E;   // (MMQ's tile for an expert's mean rows, its grid for the bound)
    if (x.tc_gu || x.tc_d) list_tiles(x);
    if (L.gl.gu_type == GgmlType::BF16) {   // the entries' inputs in their experts' order first
        const long long cnt = (long long) n_ent * N;
        ik::rows_index_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(R.nrm, R.ent_row,
                                                                                                R.rows, n_ent, N, 0);
        bf16_product(x, 0, 2 * F, N, R.rows, R.gu);
    } else if (x.tc_gu) {   // (the halves in the rows' buffer, which the down product fills after)
        tc_product(x, 0, L.gl.gu_row, 2 * F, N, R.nrm, R.ent_row, R.rows, nullptr, R.gu);
    } else {
        MMQ::quantize(R.nrm, R.ent_row, R.tq, L.gl.gu_type, N, N, n_ent, st, R.tqs);
        p.type = L.gl.gu_type;
        p.w_rows = 2 * F;
        p.w_cols = N;
        p.xq = R.tq;
        p.scale = R.tqs;
        p.ids = R.ident;
        p.dst = R.gu;
        p.ld_dst = 2 * F;
        mmq_product(x, p, 0);
    }
    const long long cnt = (long long) n_ent * F;
    ik::situ_rows_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(
        R.gu, R.ent_exp, L.gu_scale, R.h, n_ent, F, g.situ_beta, g.situ_lbeta);
    if (L.gl.d_type == GgmlType::BF16) {   // (gu is free again: the down rows in the experts' order, then to their
                                           // entries)
        bf16_product(x, L.gl.down_off, N, F, R.h, R.gu);
        const long long all = (long long) n_ent * N;
        ik::rows_index_kernel<<<(unsigned) ((all + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(R.gu, R.ent_dst, R.rows,
                                                                                                n_ent, N, 1);
    } else if (x.tc_d) {   // (h's halves in the gate/up product's MMQ image, free by now)
        tc_product(x, L.gl.down_off, L.gl.d_row, N, F, R.h, nullptr, R.tq, R.ent_dst, R.rows);
    } else {
        MMQ::quantize(R.h, nullptr, R.hq, L.gl.d_type, F, F, n_ent, st, R.hqs);
        p.type = L.gl.d_type;
        p.w_rows = N;
        p.w_cols = F;
        p.xq = R.hq;
        p.scale = R.hqs;
        p.ids = R.ent_dst;
        p.dst = R.rows;
        p.ld_dst = N;
        mmq_product(x, p, L.gl.down_off);
    }
}

/// The CPU's experts, while the card works: jobs of up to kMaxT of an expert's rows, their rows packed in the jobs'
/// order, then to their entries behind the card's own
void Engine::run_cpu_experts(ChunkExperts& x) {
    Rows& R = x.R;
    const Layer& L = x.L;
    const int N = x.N;
    (void) bell_wait();
    ++cvisit;
    jobs.clear();
    int k = 0;
    for (int e = 0; e < x.E; ++e) {
        if (!x.cpus[e]) continue;
        for (int i = R.bounds_h[x.place[e]]; i < R.bounds_h[x.place[e] + 1]; ++i) {
            const int row = R.ent_row_h[i];
            uint8_t* const act = cacts.data() + (size_t) row * C::kNativeActBytes;
            if (cact_of[(size_t) row] != cvisit) {
                C::native_quant_act(L.fmt, nrm_p + (size_t) row * N, act);
                cact_of[(size_t) row] = cvisit;
            }
            if (jobs.empty() || jobs.back().blob != L.blob_h[(size_t) e] || jobs.back().nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.blob_h[(size_t) e];
                jobs.push_back(j);
            }
            C::ExpertJobMulti& j = jobs.back();
            j.nact[j.nt] = act;
            j.out[j.nt] = crow_p + (size_t) k * N;
            ++j.nt;
            cdst_p[k++] = R.ent_dst_h[i];
        }
    }
    pool->run_native(L.fmt, jobs.data(), (int) jobs.size());
    CK(cudaMemcpyAsync(x_rows, crow_p, (size_t) k * N * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(x_dst, cdst_p, (size_t) k * 4, cudaMemcpyHostToDevice, st));
    const long long all = (long long) k * N;
    ik::rows_index_kernel<<<(unsigned) ((all + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(x_rows, x_dst, R.rows, k, N,
                                                                                            1);
}

void Engine::experts_batch(Rows& R, const Layer& L, int T, int v) {
    ChunkExperts x(*this, R, L, T, v);
    experts_routed(x);
    blk_lo = blk_hi = 0;   // (a layer with every expert on the card: no block)
    if (x.ns < x.E) {
        take_ahead(x);
        choose_cpu(x);
        send_experts(x);
    }
    if (m->in_ram) CK(cudaEventRecord(up_ev[2], st));
    x.n_gpu = x.ns + x.n_ahead + x.n_sent;
    int n_place = x.n_gpu;   // (the CPU's experts after the card's: no launch reads those)
    for (int e = 0; e < x.E; ++e)
        if (x.cpus[e]) x.place[e] = n_place++;
    if (x.dev) x.max_rows = T;   // (an expert has a token's entry at most)
    else group_on_host(x);
    expert_products(x);
    // the next visit's experts go up beside these products (and the CPU's work here)
    if (m->in_ram) {
        CK(cudaEventRecord(up_ev[3], st));
        gpu_timed = true;
    }
    if (ahead_on && m->in_ram && !prof) {
        if (v + 1 < (int) visits.size()) ahead_send(v + 1);
        else if (ahead_next) {   // (the next chunk's first application)
            ahead_send(0);
            ahead_sent_next = ahead_v == 0;
        }
    }
    if (x.n_cpu > 0) run_cpu_experts(x);
}

/// One visit of a forward's rows: its sizes, its buffers and what a step leaves the next ones
struct Engine::Pass {
    Pass(Engine& e, int v, int T, Rows& R, int64_t p0)
        : v(v), T(T), R(R), p0(p0), V(e.visits[(size_t) v]), L(e.m->layer_at(v)), g(e.m->g),
          one_row(!R.batch && T == 1 && e.parts.empty()) {
        // a decode forward of several rows leaves the convolutions' inputs a visit, a shared pass of any number, and
        // the states are taken from them once it is known how many rows stay (conv_commit)
        if (batch || one_row) return;
        kraw = e.win_raw + (size_t) v * e.win_raw_floats();
        vraw = kraw + (size_t) kMaxT * KV;
        oraw = vraw + (size_t) kMaxT * KV;
        fraw = oraw + (size_t) kMaxT * N;
    }

    const int v, T;
    Rows& R;
    const int64_t p0;
    Visit& V;
    const Layer& L;
    const Geometry& g;
    const int N = (int) g.n_embd, H = (int) g.n_head, HK = (int) g.n_head_kv, D_ = (int) g.head_dim, C = (int) g.n_conv,
              KV = HK * D_, Rr = (int) g.n_rel, E = (int) g.n_expert, top_k = (int) g.top_k, win = (int) g.n_swa;
    const size_t TN = (size_t) T * (size_t) N, TB = (size_t) T * (size_t) (N / 32);
    const bool batch = R.batch;
    const bool msgs = V.pass > 0;   ///< a pass of the loop after its first
    const bool one_row;
    const bool marked = batch && !R.marks.empty();   ///< checkpoints inside the chunk (Rows::marks)
    /// a chunk's window visit scores a range in position order (the win - 1 cells before the chunk out of the ring,
    /// then the chunk's)
    const bool slide = batch && V.cells.ring;
    // the convolutions' states and their inputs
    float *const ck = V.conv, *const cv = ck + (size_t) (C - 1) * KV, *const ca = cv + (size_t) (C - 1) * KV,
                 *const cf = ca + (size_t) (C - 1) * N;
    float *kraw = R.kraw, *vraw = R.vraw, *oraw = R.oraw, *fraw = R.fraw;
    const float* blks[ik::kBlk] = {};                          ///< the residual blocks before this layer's
    float* newblk = nullptr;                                   ///< the block this layer starts
    const float *fq = nullptr, *fk = nullptr, *fv = nullptr;   ///< the attention inputs' norms
    int ki = 0, vi = 0;                                        ///< ... k's and v's places among them
    const void* il[3] = {};                                    ///< ... their interleaved columns (none: the images)
    ik::Cells cells{};                                         ///< the cells the rows attend
    dim3 grid(int rows) const { return {(unsigned) ((N + ik::kTB - 1) / ik::kTB), (unsigned) rows}; }
};

/// A sublayer's output into the stream, over the rows before (`state`: the selected session's in V.conv)
void Engine::convolve(const Pass& s, const char* what, const float* raw, const float* state, const float* taps,
                      int fresh) {
    each_part(s.T, [&](int p, int first, int rows) {
        const size_t row = (size_t) first * s.N;
        run(what, [&] {
            if (parts.empty())
                ik::post_conv_kernel<<<s.grid(rows), ik::kTB, 0, st>>>(raw, state, taps, s.R.x, s.N, s.C, fresh);
            else
                ik::post_conv_shared_kernel<<<s.grid(rows), ik::kTB, 0, st>>>(
                    raw + row, place_of(s.R, p, s.v), (int) (state - s.V.conv), taps, s.R.x + row, s.N, s.C, fresh);
        });
    });
}

/// The loop's gates [first, first + n) on u, by the messages of the pass before, into R.ctl: u then points there
void Engine::loop_gates(Pass& s, const float** u, int first, int n, const char* h_name, const char* apply_name) {
    Rows& R = s.R;
    const Layer& L = s.L;
    const int T = s.T, N = s.N;
    const size_t TN = s.TN;
    if (s.batch) {
        for (int c = 0; c < n; ++c) {
            const int k = first + c;
            float* const out = R.ctl + (size_t) c * TN;
            ctrl_batch(R, u[c], R.msg + (size_t) k * TN, L.cD[k], L.cG[k], L.cF[k], out, T);
            u[c] = out;
        }
        return;
    }
    ik::CtrlIn a{};
    for (int c = 0; c < n; ++c) {
        const int k = first + c;
        a.u[c] = u[c];
        a.m[c] = R.msg + (size_t) k * TN;
        a.D[c] = L.cD[k];
        a.G[c] = L.cG[k];
        a.F[c] = L.cF[k];
        a.out[c] = R.ctl + (size_t) c * TN;
        u[c] = a.out[c];
    }
    a.h = R.ctl_h;
    a.n = n;
    a.N = N;
    a.R = (int) s.g.gate_rank;
    run(h_name, [&] { ctrl_h(a, T); });
    run(apply_name, [&] { ctrl_apply(a, T); });
}

/// The visit's stream and residual blocks, and in a later pass of the loop the messages of the one before
void Engine::visit_start(Pass& s) {
    Rows& R = s.R;
    Visit& V = s.V;
    const Layer& L = s.L;
    const Geometry& g = m->g;
    const int v = s.v, l = V.layer, pass = V.pass, res = (int) g.res_block;
    const int T = s.T, C = s.C;
    const size_t TN = s.TN;
    const bool msgs = s.msgs, marked = s.marked;
    // The checkpoints inside the chunk (Rows::marks): this visit's part of each as the chunk passes its row - a
    // window visit's ring before the chunk's cells go into it (below), the convolutions' states at the visit's end;
    // one within C - 1 rows of the chunk's start takes those from before the chunk, which conv_keep writes over.
    MarkBufs& mb = mark_bufs();
    for (size_t k = 0; marked && k < R.marks.size(); ++k)
        if (R.marks[k].row < C - 1)
            CK(cudaMemcpyAsync(mark_conv(mb, k), V.conv, conv_floats * 4, cudaMemcpyDeviceToDevice, st));

    // a pass of the loop starts from the state before the loop; the pass before it speaks through messages
    if (L.looped && l == g.loop_start) {
        if (pass == 0) {
            copy(R.prelude, R.x, TN);
        } else {
            copy(R.pass_out, R.x, TN);
            copy(R.x, R.prelude, TN);
        }
    }
    if (sp != nullptr)
        for (size_t k = 0; k + 1 < sp->taps.size(); ++k)
            if (sp->taps[k] == v) run("d: tap", [&] { spark_tap(R, (int) k, T, R.x); });
    const int use_pass = l >= g.loop_end ? (int) g.n_pass - 1 : pass;
    const int nb = (l + res - 1) / res;
    for (int j = 0; j < nb; ++j) s.blks[j] = blk_at(R, j, use_pass);
    s.newblk = L.first ? blk_at(R, l / res, use_pass) : nullptr;
    if (msgs) {
        const float* bank[ik::kBlk] = {};
        int nbank = 0;
        for (int b = 0; b < nblocks(); ++b)
            if (varying(b)) bank[nbank++] = blk_at(R, b, pass - 1);
        const ik::MixIn mx_msg = mix_in(bank, nbank, R.pass_out, L.msg_query, 4, R.msg, nullptr, T);
        run("a: mix of the messages", [&] { mix_launch(mx_msg); });
        tick_part("inputs: the messages' mix");
    }
}

/// Attention's inputs: the mixes over the blocks, the loop's gates, the norms
void Engine::attention_inputs(Pass& s) {
    Rows& R = s.R;
    const Layer& L = s.L;
    Visit& V = s.V;
    const Geometry& g = m->g;
    const int T = s.T, N = s.N;
    const size_t TN = s.TN, TB = s.TB;
    const bool batch = s.batch, msgs = s.msgs;
    const int nb = (V.layer + (int) g.res_block - 1) / (int) g.res_block;
    // (a decode forward without the loop's gate: the mix and the norm in one launch, below)
    const float* u[3];
    const int n_in = msgs || L.full ? 3 : 1;
    const bool mix_norm = fuse_mix && !batch && !msgs && (L.nq == 0 ? n_in == 1 : L.nq == n_in);
    const ik::MixIn mx =
        mix_in(s.blks, nb, R.x, L.nq == 0 ? nullptr : L.attn_query, L.nq, L.nq == 0 ? nullptr : R.mixed, s.newblk, T);
    if (L.nq == 0) u[0] = u[1] = u[2] = R.x;
    else
        for (int c = 0; c < 3; ++c) u[c] = R.mixed + (size_t) (L.nq == 3 ? c : 0) * TN;
    if (!mix_norm) run("a: mix", [&] { mix_launch(mx); });
    tick_part("inputs: the mix");
    if (msgs) loop_gates(s, u, 0, 3, "a: gates' h", "a: gates applied");
    tick_part("inputs: the loop gates");
    bool quantized = false, uniform = true;
    for (const Mat* W : {&L.wq, &L.wgate, &L.wrel, &L.wk, &L.wv}) {
        quantized = quantized || W->type != GgmlType::BF16;
        uniform = uniform && W->type == L.wq.type;
    }
    // the projections from interleaved columns
    const bool ilp = !batch && il_proj && fuse_products && quantized && T >= (uniform ? il_proj_min : il_apart_min());
    {
        ik::NormIn a{};
        for (int c = 0; c < n_in; ++c) {
            a.x[c] = u[c];
            a.w[c] = L.norm[c];
            a.y[c] = R.nrm + (size_t) c * TN;
            a.q[c] = batch ? nullptr : R.img + (size_t) c * TB;
            if (ilp) {
                const K::Q81IlView ilv = K::native_q8_1_il_view(il_att[c], N, T);
                a.bm[c] = ilv.bm;
                a.pm[c] = ilv.pm;
                a.dl[c] = ilv.d;
                a.sl[c] = ilv.s;
            }
        }
        a.n = n_in;
        a.N = N;
        a.cp = K::native_q8_1_il_cp(T);
        a.eps = g.eps;
        if (mix_norm) run("a: mix, norm", [&] { mix_launch(mx, &a); });
        else run("a: norm", [&] { norm(a, T, batch); });
    }
    tick("attention inputs");
    nan_visit = s.v;
    probe("the visit's input x", R.x, (size_t) T, (size_t) N);
    probe("the attention inputs' norms", R.nrm, (size_t) T * (size_t) n_in, (size_t) N);
    s.ki = n_in == 3 ? 1 : 0;
    s.vi = n_in == 3 ? 2 : 0;
    s.fq = R.nrm;
    s.fk = R.nrm + (size_t) s.ki * TN;
    s.fv = R.nrm + (size_t) s.vi * TN;
    if (ilp)
        for (int c = 0; c < 3; ++c) s.il[c] = il_att[c == 0 ? 0 : c == 1 ? s.ki : s.vi];
}

/// Attention's projections, its sinks and, on a full visit, its convolutions' taps
void Engine::attention_products(Pass& s) {
    Rows& R = s.R;
    const Layer& L = s.L;
    const Geometry& g = m->g;
    const float *const fq = s.fq, *const fk = s.fk, *const fv = s.fv;
    const int ki = s.ki, vi = s.vi;
    const int T = s.T, N = s.N, H = s.H, HK = s.HK, D_ = s.D_, C = s.C, KV = s.KV, Rr = s.Rr;
    const size_t TB = s.TB;
    const bool batch = s.batch;
    float *const kraw = s.kraw, *const vraw = s.vraw;
    if (batch) {
        std::memset(R.have, 0, sizeof R.have);
        mmb(R, L.wq, 0, fq, R.qraw, T);
        mmb(R, L.wgate, 0, fq, R.graw, T);
        mmb(R, L.wrel, 0, fq, R.rraw, T);
        mmb(R, L.wk, ki, fk, kraw, T);
        mmb(R, L.wv, vi, fv, vraw, T);
    } else {
        const K::BlockQ8_1 *iq = R.img, *ikk = R.img + (size_t) ki * TB, *iv = R.img + (size_t) vi * TB;
        const void *lq = s.il[0], *lk = s.il[1], *lv = s.il[2];
        run("a: the projections", [&] {
            mm_group({{L.wq, iq, fq, lq, R.qraw},
                      {L.wgate, iq, fq, lq, R.graw},
                      {L.wrel, iq, fq, lq, R.rraw},
                      {L.wk, ikk, fk, lk, kraw},
                      {L.wv, iv, fv, lv, vraw}},
                     T);
        });
    }
    // a decode forward takes the sink's product, tau, q's clip and the bias in one launch (q_bias_kernel)
    if (batch)
        run("a: sink",
            [&] { ik::sproj_kernel<<<dim3((unsigned) H, (unsigned) T), ik::kTB, 0, st>>>(L.sink, fq, R.sink, N, H); });
    if (L.full) {
        run("a: taps", [&] {
            ik::sproj_kernel<<<dim3((unsigned) (HK * C), (unsigned) T), ik::kTB, 0, st>>>(L.k_dyn, fk, R.dynk, N,
                                                                                          HK * C);
            ik::sproj_kernel<<<dim3((unsigned) (HK * C), (unsigned) T), ik::kTB, 0, st>>>(L.v_dyn, fv, R.dynv, N,
                                                                                          HK * C);
        });
        if (batch)
            run("a: tau", [&] {
                ik::tau_kernel<<<(unsigned) ((T + 31) / 32), 32, 0, st>>>(R.pos_d, R.tau, T, g.log_alpha,
                                                                          (float) g.log_floor);
            });
    }
    tick("attention projections");
    probe("q's projection", R.qraw, (size_t) T, (size_t) H * D_);
    probe("the gate's projection", R.graw, (size_t) T, (size_t) H * D_);
    probe("the distance projection", R.rraw, (size_t) T, (size_t) H * Rr);
    probe("k's projection", kraw, (size_t) T, (size_t) KV);
    probe("v's projection", vraw, (size_t) T, (size_t) KV);
}

/// q and the bias of each row; K and V convolved into the visit's cells; the cells the rows attend
void Engine::attention_cells(Pass& s) {
    Rows& R = s.R;
    Visit& V = s.V;
    const Layer& L = s.L;
    const Geometry& g = m->g;
    const int64_t p0 = s.p0;
    const int v = s.v, T = s.T, N = s.N, H = s.H, HK = s.HK, D_ = s.D_, C = s.C, KV = s.KV, Rr = s.Rr, win = s.win;
    const bool batch = s.batch, one_row = s.one_row, slide = s.slide;
    float *const ck = s.ck, *const cv = s.cv, *const kraw = s.kraw, *const vraw = s.vraw;
    if (batch) {   // r clipped in place; the bias by cell of the range the rows score, and -sink
        run("a: q's clip", [&] {
            ik::q_clip_kernel<<<dim3((unsigned) T, (unsigned) H), (unsigned) D_, 0, st>>>(
                R.qraw, L.q_scale, L.full ? R.tau : nullptr, R.q, H, D_, g.qk_clip);
        });
        ik::r_clip_kernel<<<dim3((unsigned) T, (unsigned) H), 32, 0, st>>>(
            R.rraw, L.rel_scale, L.full ? R.tau : nullptr, R.rraw, H, Rr, g.rel_clip);
        ik::RingIn rb{R.rraw,
                      L.rel_table,
                      R.sink,
                      R.pos_d,
                      R.bias,
                      R.ns,
                      slide ? (long long) p0 - (win - 1) : (long long) V.cells.first,
                      H,
                      Rr,
                      L.ext};
        tick_part("q, k, v: q's and r's clips");
        run("a: bias by cell", [&] {
            if (Rr == 16) ik::bias_ring_kernel<4><<<(unsigned) T, ik::kTB, 0, st>>>(rb);
            else ik::bias_ring_kernel<0><<<(unsigned) T, ik::kTB, 0, st>>>(rb);
        });
        tick_part("q, k, v: the bias by cell");
    }
    // (a decode forward: q and the bias with the cells' store below, one launch where fuse_qkv)
    const ik::QbIn qb{R.qraw,      L.q_scale,  R.rraw,      L.rel_scale,
                      L.rel_table, L.sink,     s.fq,        R.pos_d,
                      R.q,         R.bias,     H,           D_,
                      Rr,          L.ext,      N,           L.full ? 1 : 0,
                      g.qk_clip,   g.rel_clip, g.log_alpha, (float) g.log_floor};
    const bool qkv = fuse_qkv && parts.empty();   // (a shared pass: K and V a session at a time)
    if (!batch && !qkv)
        run("a: q, bias", [&] {
            if (Rr == 16) ik::q_bias_kernel<4><<<dim3((unsigned) T, (unsigned) H), ik::kWide, 0, st>>>(qb);
            else ik::q_bias_kernel<0><<<dim3((unsigned) T, (unsigned) H), ik::kWide, 0, st>>>(qb);
        });
    // the cells the rows attend: the visit's own, or for a chunk's window visit the range
    ik::Cells& cells = s.cells;
    cells = V.cells;
    {
        ik::KvIn a{};
        a.raw[0] = kraw;
        a.raw[1] = vraw;
        a.state[0] = ck;
        a.state[1] = cv;
        a.w[0] = L.k_conv;
        a.w[1] = L.v_conv;
        a.dyn[0] = L.full ? R.dynk : nullptr;
        a.dyn[1] = L.full ? R.dynv : nullptr;
        a.out[0] = R.kc;
        a.out[1] = R.vc;
        a.HK = HK;
        a.D = D_;
        a.C = C;
        a.clip = g.qk_clip;
        a.eps = g.eps;
        if (batch) {
            run("a: k, v convolved",
                [&] { ik::kv_conv_kernel<<<dim3((unsigned) HK, 2, (unsigned) T), (unsigned) D_, 0, st>>>(a); });
        } else if (qkv) {   // with the cells' store, and a forward of one row its states
            const ik::KvCellsIn b{a, {one_row ? ck : nullptr, one_row ? cv : nullptr}, cells, R.pos_d};
            run("a: q, bias, k, v convolved, stored", [&] {
                const dim3 grid((unsigned) T, (unsigned) (H + 2 * HK));
                if (Rr == 16) ik::qkv_cells_kernel<4><<<grid, ik::kWide, 0, st>>>(qb, b);
                else ik::qkv_cells_kernel<0><<<grid, ik::kWide, 0, st>>>(qb, b);
            });
        } else {
            each_part(T, [&](int p, int first, int rows) {
                ik::KvCellsIn b{a, {one_row ? ck : nullptr, one_row ? cv : nullptr}, cells, R.pos_d + first};
                const size_t at_kv = (size_t) first * KV, at_dyn = (size_t) first * HK * C;
                for (int side = 0; side < 2; ++side) {
                    b.kv.raw[side] += at_kv;
                    b.kv.out[side] += at_kv;
                    if (b.kv.dyn[side] != nullptr) b.kv.dyn[side] += at_dyn;
                }
                const dim3 grid((unsigned) rows, 2, (unsigned) HK);
                run("a: k, v convolved, stored", [&] {
                    if (parts.empty()) ik::kv_cells_kernel<<<grid, (unsigned) D_, 0, st>>>(b);
                    else ik::kv_cells_shared_kernel<<<grid, (unsigned) D_, 0, st>>>(b, place_of(R, p, v));
                });
            });
        }
    }
    tick_part("q, k, v: K and V convolved");
    if (batch)
        run("a: k, v states kept", [&] {
            conv_keep(ck, kraw, KV, T);
            conv_keep(cv, vraw, KV, T);
        });
    tick_part("q, k, v: the states kept");
    if (slide) {
        ik::ring_to_range_kernel<<<dim3((unsigned) (win - 1), 2), ik::kTB, 0, st>>>(V.cells, R.wk, R.wv, (long long) p0,
                                                                                    win, (int) cell_bytes);
        cells.k = R.wk;
        cells.v = R.wv;
        cells.first = p0 - (win - 1);
        cells.cap = T + win - 1;
        cells.ring = 0;
    }
    tick_part("q, k, v: a window's range");
    if (batch)
        run("a: cells stored", [&] {
            ik::cells_put_kernel<<<dim3((unsigned) T, 2, (unsigned) HK), ik::kPutThreads, 0, st>>>(cells, R.kc, R.vc,
                                                                                                   R.pos_d, HK, D_);
        });
    tick("q, k, v, bias");
    xten("Qcur", v, R.q, T, H, D_);
    xten("Kcur", v, R.kc, T, HK, D_);
    xten("Vcur", v, R.vc, T, HK, D_);
    if (batch) xten("Rcur", v, R.rraw, T, H, Rr);
    probe("q", R.q, (size_t) T, (size_t) H * D_);
    probe("the bias", R.bias, (size_t) T, (size_t) H * (L.ext + (batch ? 0 : 1)));
    probe("k", R.kc, (size_t) T, (size_t) KV);
    probe("v", R.vc, (size_t) T, (size_t) KV);
}

/// The scores and sums of a chunk's rows, on the tensor cores: 16 rows of a query head a warp, 4 or 8 warps a block
/// (tc_warps), over the cells its rows see
void Engine::attend_chunk(Pass& s) {
    Rows& R = s.R;
    const Layer& L = s.L;
    const int64_t p0 = s.p0;
    const int v = s.v, T = s.T, H = s.H, HK = s.HK, D_ = s.D_, win = s.win;
    const bool slide = s.slide;
    const ik::Cells& cells = s.cells;
    // cells on cards: the chunk's q and -sink go to them, each scores its cells while this card scores its
    // own from `lo`, and the partial sums are joined; so are this card's own where it scores a few rows'
    // cells in segments
    const bool carded = L.full && lo > 0;
    if (carded) {
        if (q_half) {   // (the cards' kernel rounds q to halves itself: they go as halves)
            const long long n2 = (long long) T * H * D_ / 2;
            ik::q_halves_kernel<<<(unsigned) ((n2 + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(
                R.q, reinterpret_cast<__half2*>(R.qh), n2);
            CK(cudaMemcpyAsync(second() ? pq_h2 : pq_h, R.qh, (size_t) T * H * D_ * 2, cudaMemcpyDeviceToHost, st));
        } else {
            CK(cudaMemcpyAsync(second() ? pq_h2 : pq_h, R.q, (size_t) T * H * D_ * 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaMemcpyAsync(second() ? ps_h2 : ps_h, R.ns, (size_t) T * H * 4, cudaMemcpyDeviceToHost, st));
        stream_wait();
        cards_scan_chunk(full_of[(size_t) v], T);
    }
    const long long in_use = slide ? (long long) (T + win - 1) : (long long) (p0 + T);
    const long long from = L.full ? (long long) lo : 0LL;
    const int n_seg = tc_segments(T, slide ? (long long) win : in_use - from, !L.full);
    float* const part = carded ? R.tpart : n_seg > 1 ? R.spart : nullptr;
    float* const seg = n_seg > 1 ? R.spart + (carded ? 0 : (size_t) T * H * (D_ + 2)) : nullptr;
    ik::TcIn a{cells, R.q,   R.bias,           R.ns,   R.graw, R.pos_d, R.aout, T,  H,
               HK,    L.ext, L.full ? 0 : win, in_use, part,   0,       from,   seg};
    tc_launch(a, n_seg, st, main_arch());
    if (carded) {
        (void) cudaStreamQuery(st);
        cards_wait();
        const size_t one = (size_t) R.cap * H * (D_ + 2);
        for (size_t ci = 0; ci < cards.size(); ++ci) {   // (a card without cells: sums of nothing)
            const size_t bytes = (size_t) T * H * (D_ + 2) * 4;
            if (cards[ci].cells > 0)
                CK(cudaMemcpyAsync(R.rpart + ci * one, second() ? cards[ci].csum_h2 : cards[ci].csum_h, bytes,
                                   cudaMemcpyHostToDevice, st));
            else CK(cudaMemsetAsync(R.rpart + ci * one, 0, bytes, st));
        }
    }
    if (part != nullptr) {
        ik::TcMergeIn mg{part,  R.rpart,   seg, R.graw, R.aout, H, D_, carded ? (int) cards.size() : 0,
                         R.cap, n_seg - 1, T};
        ik::tc_merge_kernel<<<dim3((unsigned) T, (unsigned) H), (unsigned) D_, 0, st>>>(mg);
    }
}

/// ... of a decode forward's rows
void Engine::attend_rows(Pass& s) {
    Rows& R = s.R;
    Visit& V = s.V;
    const Layer& L = s.L;
    const int v = s.v, T = s.T, H = s.H, HK = s.HK, D_ = s.D_, win = s.win;
    ik::AttnIn at{};
    at.c = s.cells;
    at.q = R.q;
    at.bias = R.bias;
    at.pos = R.pos_d;
    at.live = R.live_d();
    at.part = R.part;
    at.H = H;
    at.HK = HK;
    at.ext = L.ext;
    at.win = L.full ? 0 : win;
    if (V.cells.ring) {   // three tiles a block, where the ring divides so
        at.chunk = ring_cap % (3 * kRingSub) == 0 ? 3 * kRingSub : kRingSub;
        at.n_chunks = (int) (ring_cap / at.chunk);
    } else {   // the stretches from the step record: the same launch for any number of cells
        at.dyn = R.dyn_d();
        at.n_chunks = R.n_part;
    }
    // cells on cards: the rows' q and -sink go to them (pinned memory), they score their cells while this card
    // scores its own, and their sums come back for the join
    const bool carded = far_mode && L.full;
    const bool cells_across = cells_peer[at_sat ? 1 : 0];   // the cell cards read and write this card's rows
    if (carded) {
        ik::nsink_kernel<<<(unsigned) ((T * H + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(R.bias, R.ns, T * H,
                                                                                             L.ext);
        if (!cells_across) {
            CK(cudaMemcpyAsync(xq_h, R.q, (size_t) T * H * D_ * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(xs_h, R.ns, (size_t) T * H * 4, cudaMemcpyDeviceToHost, st));
        }
        cell_q = R.q;
        cell_ns = R.ns;
        cell_sums = R.rpart;
        cell_home = cur_dev();
        seg_end(full_of[(size_t) v], T);
        if (capturing) {
            Seg& sg = cur_segs->back();
            sg.at = at;
            sg.q = R.q;
            sg.ns = R.ns;
            sg.sums = R.rpart;
            sg.home = cur_dev();
        }
    }
    const size_t per_row = (size_t) H * at.n_chunks * (D_ + 2);   // (a row's partial sums)
    each_part(T, [&](int p, int first, int rows) {
        ik::AttnIn own = at;
        own.q += (size_t) first * H * D_;
        own.bias += (size_t) first * H * (L.ext + 1);
        own.pos += first;
        own.live = R.live_d(p);
        if (at.dyn != nullptr) own.dyn = R.dyn_d(p);
        own.part += (size_t) first * per_row;
        const ik::PlaceRef place = place_of(R, p, v);
        run(L.full ? "a: attention's sums, full" : "a: attention's sums, window",
            [&] { scan(own, rows, st, parts.empty() ? nullptr : &place); });
    });
    ik::AttnOutIn a{R.part, R.graw, L.wo.type == GgmlType::BF16 ? R.aout : nullptr, R.aimg, at.dyn, H, D_, at.n_chunks};
    if (carded) {
        (void) cudaStreamQuery(st);   // (this card's scan runs beside theirs)
        seg_begin();
        const size_t one = (size_t) kMaxT * H * (D_ + 2);
        for (size_t ci = 0; ci < cards.size() && !cells_across; ++ci)
            CK(cudaMemcpyAsync(R.rpart + ci * one, cards[ci].sum_h, (size_t) T * H * (D_ + 2) * 4,
                               cudaMemcpyHostToDevice, st));
        a.extra = R.rpart;
        a.n_extra = (int) cards.size();
        a.T = kMaxT;
    }
    const auto output = [&](const ik::AttnOutIn& o, int rows) {
        run("a: attention's output",
            [&] { ik::attn_out_kernel<<<dim3((unsigned) rows, (unsigned) H), (unsigned) D_, 0, st>>>(o); });
    };
    if (at.dyn == nullptr) output(a, T);
    else   // (the stretches in use: the session's)
        each_part(T, [&](int p, int first, int rows) {
            ik::AttnOutIn o = a;
            const size_t q = (size_t) first * H * D_;
            o.part += (size_t) first * per_row;
            o.gate += q;
            if (o.out != nullptr) o.out += q;
            o.q += q / 32;
            o.dyn = R.dyn_d(p);
            output(o, rows);
        });
}

/// The attention's output into the stream; a window chunk's cells into the ring
void Engine::attention_output(Pass& s) {
    Rows& R = s.R;
    Visit& V = s.V;
    const Layer& L = s.L;
    const int64_t p0 = s.p0;
    const int v = s.v, T = s.T, N = s.N, H = s.H, D_ = s.D_, C = s.C, top_k = s.top_k, win = s.win;
    const bool batch = s.batch, one_row = s.one_row, slide = s.slide, marked = s.marked;
    float *const oraw = s.oraw, *const ca = s.ca;
    MarkBufs& mb = mark_bufs();
    for (size_t k = 0; slide && marked && k < R.marks.size(); ++k) {   // (the ring as it stands at each mark's row)
        const int slot = mark_ring(mb);
        const size_t side = (size_t) ring_cap * cell_bytes;
        uint8_t* const kp = mb.ring + (size_t) slot * 2 * side;
        ik::ring_at_kernel<<<dim3((unsigned) ring_cap, 2), ik::kTB, 0, st>>>(
            V.cells, R.wk, R.wv, kp, kp + side, (long long) p0, (long long) (p0 + R.marks[k].row), win,
            (int) cell_bytes);
        mark_out(mb, R.marks[k].host, (size_t) V.ring_at * 2 * side, kp, 2 * side, mb.ev_ring[slot]);
        mb.ring_used[slot] = true;
    }
    if (slide)
        ik::range_to_ring_kernel<<<dim3((unsigned) std::min<int64_t>(T, ring_cap), 2), ik::kTB, 0, st>>>(
            V.cells, R.wk, R.wv, (long long) p0, T, win, (int) cell_bytes);
    tick(L.full ? "attention, full" : "attention, window");
    if (batch || L.wo.type == GgmlType::BF16) probe("the attention's output", R.aout, (size_t) T, (size_t) H * D_);
    if (batch) mmb(R, L.wo, 3, R.aout, oraw, T);
    else run("a: the output's product", [&] { mm(L.wo, R.aimg, R.aout, oraw, T); });
    if (one_row) {   // (a sublayer's end is one launch)
        run("a: convolved into the stream", [&] {
            ik::post_one_kernel<<<s.grid(1).x, ik::kTB, 0, st>>>(nullptr, nullptr, oraw, ca, L.a_conv, R.x, N, C, top_k,
                                                                 L.first ? 1 : 0);
        });
    } else {
        convolve(s, "a: convolved into the stream", oraw, ca, L.a_conv, L.first ? 1 : 0);
        if (batch) run("a: output's state kept", [&] { conv_keep(ca, oraw, N, T); });
    }
    tick("attention output");
    probe("the output projection", oraw, (size_t) T, (size_t) N);
    probe("x after the attention", R.x, (size_t) T, (size_t) N);
    xrow("ffn_inp", v, R.x, T);
}

/// The MoE's input, its experts' rows and their sums into the stream
void Engine::visit_moe(Pass& s) {
    Rows& R = s.R;
    const Layer& L = s.L;
    const Geometry& g = m->g;
    const int v = s.v, T = s.T, N = s.N, E = s.E, C = s.C, top_k = s.top_k;
    const size_t TN = s.TN;
    const bool batch = s.batch, msgs = s.msgs, one_row = s.one_row;
    float *const fraw = s.fraw, *const cf = s.cf;
    const int l = s.V.layer, res = (int) g.res_block;
    const int nb2 = l / res + 1;
    if (L.first) s.blks[nb2 - 1] = s.newblk;
    const bool mix_norm_f = fuse_mix && !batch && !msgs;   // (the mix and the norm in one launch, below)
    const ik::MixIn mxf = mix_in(s.blks, nb2, R.x, L.ffn_query, 1, R.mixed, nullptr, T);
    if (!mix_norm_f) run("f: mix", [&] { mix_launch(mxf); });
    tick_part("MoE: the mix");
    const float* fu = R.mixed;
    if (msgs) loop_gates(s, &fu, 3, 1, "f: gate's h", "f: gate applied");
    {
        ik::NormIn a{};
        a.x[0] = fu;
        a.w[0] = L.ffn_norm;
        a.y[0] = R.nrm;
        a.q[0] = batch ? nullptr : R.img;
        a.il = L.gl.x_il;
        a.n = 1;
        a.N = N;
        a.eps = g.eps;
        tick_part("MoE: the loop gate");
        if (mix_norm_f) run("f: mix, norm", [&] { mix_launch(mxf, &a); });
        else run("f: norm", [&] { norm(a, T, batch); });
        tick_part("MoE: the norm");
    }
    const int n_ent = T * top_k;
    const float w_scale = g.w_scale != 0.f ? g.w_scale : 1.0f;
    if (batch) {
        gemm(R, L.router, E, N, R.nrm, T, R.probs);
        ik::PickIn a{R.probs, L.route_bias, R.ids, R.w, E, top_k, w_scale};
        ik::pick_kernel<<<(unsigned) T, 32, 0, st>>>(a);
        tick("MoE input and router");
        probe("the MoE's input", R.nrm, (size_t) T, (size_t) N);
        probe("the router's weights", R.w, (size_t) T, (size_t) top_k);
        experts_batch(R, L, T, v);
        tick("experts");
        probe("the experts' gate/up rows", R.gu, (size_t) n_ent, (size_t) 2 * g.n_ff);
        probe("the experts' hidden rows", R.h, (size_t) n_ent, (size_t) g.n_ff);
        probe("the experts' rows", R.rows, (size_t) n_ent, (size_t) N);
        ik::expert_sum_kernel<<<s.grid(T), ik::kTB, 0, st>>>(R.rows, R.w, fraw, N, top_k, L.d_scale, R.ids);
    } else {
        run("f: router's products", [&] {
            ik::route_dot_kernel<<<dim3((unsigned) E, (unsigned) T), ik::kTB, 0, st>>>(L.router, R.nrm, R.probs, E, N);
        });
        ik::PlanIn a{R.probs,     L.route_bias,
                     L.slot_of,   (unsigned long long) (uintptr_t) L.slots,
                     L.stride,    R.ids,
                     R.w,         R.grp_ptr,
                     R.grp_start, R.n_groups,
                     R.ent_dst,   R.ent_tok,
                     R.n_miss,    T,
                     E,           top_k,
                     w_scale};
        run("f: experts picked", [&] {
            if (T == 1) ik::pick_one_kernel<<<1, ik::kTB, 0, st>>>(a);
            else ik::pick_plan_kernel<<<1, ik::kTB, 0, st>>>(a);
        });
        tick("MoE input and router");
        if (moe_cuts) {   // the routing and the MoE's input to the host, the bell behind them
            if (!capturing) *bell_h = -1;
            run("f: routing to the host", [&] {
                CK(cudaMemcpyAsync(moe_h, R.ids, ((size_t) kMaxT * top_k + TN) * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(bell_h, R.n_miss, 4, cudaMemcpyDeviceToHost, st));
            });
        }
        run("f: experts", [&] {
            const void* const x = L.gl.gu_act == GgmlType::F32 ? (const void*) R.nrm : R.img;
            K::native_expert_grouped(L.gl, R.grp_ptr, R.grp_start, R.n_groups, R.ent_dst, R.ent_tok, n_ent, n_ent, x,
                                     K::native_expert_x_bytes(L.gl.gu_act, N), R.scratch, R.rows, st);
        });
        if (moe_cuts) {
            moe_cut(v, T);
            run("f: the CPU's rows", [&] {
                // (the card of the RAM experts scales them as the card's kernels do: no scale here)
                ik::cpu_rows_kernel<<<(unsigned) n_ent, ik::kTB, 0, st>>>(R.crows, R.ids, L.slot_of,
                                                                          xc ? nullptr : L.d_scale, R.rows, N);
            });
        }
        tick("experts");
        if (!one_row)
            run("f: experts' rows summed", [&] {
                ik::expert_sum_kernel<<<s.grid(T), ik::kTB, 0, st>>>(R.rows, R.w, fraw, N, top_k, nullptr, nullptr);
            });
    }
    if (one_row) {
        run("f: summed, convolved into the stream", [&] {
            ik::post_one_kernel<<<s.grid(1).x, ik::kTB, 0, st>>>(R.rows, R.w, fraw, cf, L.f_conv, R.x, N, C, top_k, 0);
        });
    } else {
        convolve(s, "f: convolved into the stream", fraw, cf, L.f_conv, 0);
        if (batch) run("f: output's state kept", [&] { conv_keep(cf, fraw, N, T); });
    }
}

/// The convolutions' states at each checkpoint inside the chunk
void Engine::keep_marks(Pass& s) {
    Rows& R = s.R;
    const Geometry& g = m->g;
    const int v = s.v, N = s.N, C = s.C, KV = s.KV;
    float *const kraw = s.kraw, *const vraw = s.vraw, *const oraw = s.oraw, *const fraw = s.fraw;
    MarkBufs& mb = mark_bufs();
    for (size_t k = 0; s.marked && k < R.marks.size(); ++k) {
        float* const cp = mark_conv(mb, k);
        const int per = (int) g.conv_channels();
        ik::conv_at_kernel<<<(unsigned) ((per + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(cp, kraw, vraw, oraw, fraw,
                                                                                             KV, N, C, R.marks[k].row);
        mark_out(mb, R.marks[k].host, ring_bytes + (size_t) v * conv_floats * 4, cp, conv_floats * 4, mb.ev_conv[k]);
        mb.conv_used[k] = true;
    }
}

void Engine::visit(int v, int T, Rows& R, int64_t p0) {
    Pass s(*this, v, T, R, p0);
    visit_start(s);
    attention_inputs(s);
    attention_products(s);
    attention_cells(s);
    if (s.batch) attend_chunk(s);
    else attend_rows(s);
    attention_output(s);
    visit_moe(s);
    keep_marks(s);
    tick("MoE output");
    probe("the MoE's output", s.fraw, (size_t) T, (size_t) s.N);
    probe("x after the MoE", R.x, (size_t) T, (size_t) s.N);
    xrow("l_out", v, R.x, T);
}

void Engine::head_norm(Rows& R, int r0, int T, bool image, bool rows) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    const float* blks[ik::kBlk] = {};
    for (int b = 0; b < nblocks(); ++b) blks[b] = blk_at(R, b, (int) g.n_pass - 1) + (size_t) r0 * N;
    mix(blks, nblocks(), R.x + (size_t) r0 * N, m->out_query, 1, R.mixed, nullptr, T);
    ik::NormIn a{};
    a.x[0] = R.mixed;
    a.w[0] = m->out_norm;
    a.y[0] = R.nrm;
    a.q[0] = image ? R.img : nullptr;
    a.n = 1;
    a.N = N;
    a.eps = g.eps;
    norm(a, T, rows);
}

void Engine::head_logits(Rows& R, const K::BlockQ8_1* q8rows, const float* nrm, int n) {
    const Geometry& g = m->g;
    mm(m->head, q8rows, nrm, R.logits, n);
    CK(cudaMemsetAsync(R.bad, 0, (size_t) n * 4, st));
    const long long cnt = (long long) n * g.n_vocab;
    ik::softcap_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(R.logits, cnt, g.softcap,
                                                                                         (int) g.n_vocab, R.bad);
    lg_rows = &R;
}

void Engine::make_spark_state() {
    const Spark& s = *sp;
    // the rings: a layer's cells, the block's after them, and the slack; whole stretches of whole tiles
    sp_ring.resize((size_t) s.n_layer);
    for (int l = 0; l < s.n_layer; ++l) {
        SparkRing& r = sp_ring[(size_t) l];
        r.see = s.layers[(size_t) l].window ? s.n_swa : std::max<int64_t>(sp_reach, s.n_swa);
        const lamina::inkling2::DrafterRing shape = lamina::inkling2::drafter_ring(r.see);
        r.chunk = shape.chunk;
        r.n_chunks = (int) ((r.see + kMaxT + r.chunk - 1) / r.chunk);
        r.cells.ring = 1;
        r.cells.q8 = sp_q8 ? 1 : 0;
        r.cells.cap = shape.cap;
        r.cells.k = dzero<uint8_t>((size_t) r.cells.cap * sp_cell);
        r.cells.v = dzero<uint8_t>((size_t) r.cells.cap * sp_cell);
    }
    frnn = dzero<float>((size_t) kMaxT * (size_t) s.N);
}

void Engine::spark_init() {
    const Spark& s = *sp;
    const size_t N = (size_t) s.N, Q = (size_t) s.H * s.D, KV = (size_t) s.HK * s.D, F = (size_t) s.F, T = kMaxT,
                 V = (size_t) s.V, R_ = (size_t) s.R;
    for (int k = 0; k < s.D / 2; ++k) sp_theta.push_back(std::pow(s.rope_base, -2.0 * k / (double) s.D));
    // (its cells in the model's format: q8_0 halves their VRAM - 590 -> 314 MiB at a reach of 131,072 cells)
    sp_q8 = kv_q8;
    if (const char* e = std::getenv("LAMINA_INK_SPARK_KV")) sp_q8 = std::string(e) == "q8_0";
    sp_cell = sp_q8 ? (size_t) s.HK * (size_t) (s.D / 32) * kQ8_0Bytes : KV * 2;
    make_spark_state();
    int max_ch = 1;
    for (const SparkRing& r : sp_ring) max_ch = std::max(max_ch, r.n_chunks);
    for (const SparkLayer& y : s.layers)
        if ((y.wk_ctx.type == GgmlType::BF16 || y.wv_ctx.type == GgmlType::BF16) && sp_wf == nullptr)
            sp_wf = dzero<float>(KV * N);
    SparkBlock& b = sb;
    b.x = dzero<float>(T * N);
    b.x0 = dzero<float>(T * N);
    b.xn = dzero<float>(T * N);
    b.img = dzero<K::BlockQ8_1>(T * (N / 32));
    b.qr = dzero<float>(T * Q);
    b.q = dzero<float>(T * Q);
    b.kr = dzero<float>(T * KV);
    b.vr = dzero<float>(T * KV);
    b.kn = dzero<float>(T * KV);
    b.cs = dzero<float>(T * (size_t) s.D);
    b.zero = dzero<float>(T * (size_t) s.H);
    b.part = dzero<float>(T * (size_t) s.H * (size_t) max_ch * (size_t) (s.D + 2));
    b.sum = dzero<float>(T * (size_t) s.H * (size_t) (s.D + 2));
    b.ao = dzero<float>(T * Q);
    b.aimg = dzero<K::BlockQ8_1>(T * (Q / 32));
    b.o = dzero<float>(T * N);
    b.g = dzero<float>(T * F);
    b.u = dzero<float>(T * F);
    b.h = dzero<float>(T * F);
    b.himg = dzero<K::BlockQ8_1>(T * (F / 32));
    b.d = dzero<float>(T * N);
    b.hn = dzero<float>(T * N);
    b.hnimg = dzero<K::BlockQ8_1>(T * (N / 32));
    b.base = dzero<float>(T * V);
    b.pre = dzero<float>(T * 3 * R_);
    b.state = dzero<float>(R_);
    b.lat = dzero<int8_t>(R_);
    b.vpart = dzero<float>((V + (ik::kTB - 1)) / ik::kTB * 3);
    b.ctx = dzero<float>(N);
    b.c0 = dzero<float>(V);
    b.M8 = dzero<int8_t>(V * R_);
    b.mscale = dzero<float>(V);
    b.n_step = 2 * (int) T + 11 + 3 * s.n_layer;
    b.step = dzero<int32_t>((size_t) b.n_step);
    b.out = dzero<int32_t>(2 * T);
    b.emb_h = hzero<float>(N);
    b.cs_h = hzero<float>(T * (size_t) s.D);
    b.step_h = hzero<int32_t>((size_t) b.n_step);
    b.out_h = hzero<int32_t>(2 * T);
    // a block's rows before its layers: the token's row comes into the first, the others are the mask's
    for (size_t t = 1; t < T; ++t)
        CK(cudaMemcpyAsync(b.x0 + t * N, s.mask + (s.mask_rows > 1 ? (t - 1) * N : 0), N * 4, cudaMemcpyDeviceToDevice,
                           st));
    __half* M = nullptr;
    CK(cudaMalloc(&M, V * R_ * 2));
    if (!s.w2.empty()) {   // the head's product as the file folds it, its
                           // bias; through a stretch of floats at a time
        const size_t n = V * R_, step = (size_t) 1 << 22;
        float* w = nullptr;
        CK(cudaMalloc(&w, std::min(n, step) * 4));
        for (size_t i = 0; i < n; i += step) {
            const size_t k = std::min(step, n - i);
            CK(cudaMemcpyAsync(w, s.w2.data() + i, k * 4, cudaMemcpyHostToDevice, st));
            ik::half_rows_kernel<<<(unsigned) ((k + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(w, M + i,
                                                                                                 (long long) k);
        }
        CK(cudaMemcpyAsync(b.c0, s.w2_bias.data(), V * 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(w));
    } else {   // the target's head over hidden_out's columns, 8 a pass; over its bias
        float* cols = nullptr;
        CK(cudaMalloc(&cols, s.hidden_cols.size() * 4));
        CK(cudaMemcpyAsync(cols, s.hidden_cols.data(), s.hidden_cols.size() * 4, cudaMemcpyHostToDevice, st));
        for (size_t c = 0; c <= R_; c += T) {
            const int n = (int) std::min(T, R_ + 1 - c);
            K::native_quantize_q8_1(cols + c * N, b.img, (int) N, n, st);
            mm(m->head, b.img, cols + c * N, b.base, n);
            const int nm = (int) std::min<size_t>((size_t) n, R_ - std::min(c, R_));
            if (nm > 0) {
                const long long cnt = (long long) nm * (long long) V;
                ik::head_m_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(
                    b.base, M, (int) V, (int) R_, (int) c, nm);
            }
            if (c + (size_t) n > R_)   // the bias's row is this pass's last
                CK(cudaMemcpyAsync(b.c0, b.base + (size_t) (n - 1) * V, V * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(cols));
    }
    // then as bytes
    ik::head_m8_kernel<<<(unsigned) V, ik::kMarkovRank, 0, st>>>(M, b.M8, b.mscale, (int) R_);
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(M));
}

void Engine::spark_tap(Rows& R, int k, int T, const float* x) {
    const Spark& s = *sp;
    ik::FuseIn a{x, R.f_fused, {}, s.n_layer + 1, s.N, R.cap, k == 0 ? 1 : 0};
    for (int r = 0; r <= s.n_layer; ++r) a.c[r] = s.fuse[(size_t) r * s.taps.size() + (size_t) k];
    ik::fuse_kernel<<<dim3((unsigned) ((s.N / 4 + ik::kTB - 1) / ik::kTB), (unsigned) T), ik::kTB, 0, st>>>(a);
}

void Engine::spark_inject(Rows& R, int T) {
    const Spark& s = *sp;
    const int N = s.N, L = s.n_layer;
    const size_t TN = (size_t) R.cap * (size_t) N;
    ik::NormIn a{};
    for (int l = 0; l < L; ++l) {
        a.x[l] = a.y[l] = R.f_fused + (size_t) l * TN;
        a.w[l] = s.layers[(size_t) l].ctx_norm;
        a.q[l] = R.batch ? nullptr : R.f_img + (size_t) l * (size_t) R.cap * (size_t) (N / 32);
    }
    a.n = L;
    a.N = N;
    a.eps = s.eps;
    run("d: mixes normed", [&] { norm(a, T, R.batch); });
    {
        const int r0 = R.batch ? T - 1 : 0, n = R.batch ? 1 : T;
        ik::NormIn b{};
        b.x[0] = R.f_fused + (size_t) L * TN + (size_t) r0 * N;
        b.w[0] = s.rnn_norm;
        b.y[0] = parts.empty() ? frnn : R.f_rnn;
        b.n = 1;
        b.N = N;
        b.eps = s.eps;
        run("d: head's context", [&] { ik::norm_kernel<<<dim3((unsigned) n, 1), row4(), 0, st>>>(b); });
    }
    for (int l = 0; l < L; ++l) {
        const SparkLayer& y = s.layers[(size_t) l];
        const float* cx = R.f_fused + (size_t) l * TN;
        if (R.batch) {   // MMQ over the rows' image, made once a layout; a BF16 matrix widened, then a GEMM
            int have = -1;
            for (const auto& [W, out] : {std::pair<const Mat*, float*>{&y.wk_ctx, R.f_kc}, {&y.wv_ctx, R.f_vc}}) {
                if (W->type == GgmlType::BF16) {
                    const long long cnt = (long long) W->n_out * W->n_in;
                    ik::bf16_floats_kernel<<<(unsigned) ((cnt + (ik::kTB - 1)) / ik::kTB), ik::kTB, 0, st>>>(
                        (const uint16_t*) W->d, sp_wf, cnt);
                    gemm(R, sp_wf, W->n_out, W->n_in, cx, T, out);
                    continue;
                }
                if (const int lay = MMQ::ds_layout(W->type); lay != have) {
                    MMQ::quantize(cx, nullptr, R.f_q, W->type, N, N, T, st);
                    have = lay;
                }
                mmq->run_dense(W->d, W->type, W->n_out, N, R.f_q, T, out, W->n_out, st);
            }
        } else {
            const K::BlockQ8_1* ctx_q8 = R.f_img + (size_t) l * (size_t) R.cap * (size_t) (N / 32);
            run("d: context's products", [&] {
                const void* const il = il_copy(ctx_q8, N, T);
                mm_group({{y.wk_ctx, ctx_q8, cx, il, R.f_kc}, {y.wv_ctx, ctx_q8, cx, il, R.f_vc}}, T);
            });
        }
        run("d: context cells", [&] {
            ik::head_rope_kernel<<<dim3((unsigned) T, (unsigned) s.HK), ik::kHeadDim, 0, st>>>(
                R.f_kc, y.k_ctx_norm, R.f_cs, R.f_kn, s.HK, s.D, s.eps);
            each_part(T, [&](int p, int first, int rows) {
                // (a chunk's last rows, as many as the ring holds: an earlier row's slot is a later one's)
                const ik::Cells& rc = sp_ring[(size_t) l].cells;
                const int n = (int) std::min<int64_t>(rows, rc.cap), t0 = first + rows - n;
                const size_t kv0 = (size_t) t0 * (size_t) s.HK * (size_t) s.D;
                const dim3 grid((unsigned) n, 2, (unsigned) s.HK);
                if (parts.empty())
                    ik::cells_put_kernel<<<grid, ik::kPutThreads, 0, st>>>(rc, R.f_kn + kv0, R.f_vc + kv0, R.pos_d + t0,
                                                                           s.HK, s.D);
                else
                    ik::cells_put_shared_kernel<<<grid, ik::kPutThreads, 0, st>>>(
                        context_of(R, p, l), R.f_kn + kv0, R.f_vc + kv0, R.pos_d + t0, s.HK, s.D);
            });
        });
    }
    tick("drafter's context");
}

void Engine::spark_steps(int i0, int i1) {
    const Spark& s = *sp;
    SparkBlock& b = sb;
    const int N = s.N, V = s.V, R_ = s.R, T = kMaxT, nb = (V + (ik::kTB - 1)) / ik::kTB;
    int32_t* prev = b.step + 2 * T + 1 + 3 * s.n_layer;
    int32_t* ctl = prev + 1;
    mm(m->head, b.hnimg + (size_t) i0 * (size_t) (N / 32), b.hn + (size_t) i0 * N, b.base + (size_t) i0 * (size_t) V,
       i1 - i0 + 1);
    tick("drafter: the target's head");
    for (int i = i0; i <= i1; ++i) {
        ik::StepIn si{s.joint_w, b.pre + (size_t) i * 3 * (size_t) R_, s.w1, prev, b.state, b.lat, R_, 2 * R_ + 2 * N,
                      ctl + 2};
        ik::head_step_kernel<<<1, ik::kMarkovRank, 0, st>>>(si);
        ik::VocabIn vi{b.base + (size_t) i * (size_t) V, b.c0, b.mscale, b.M8, b.lat, b.vpart, V, R_, s.cap, ctl + 2};
        ik::head_vocab_kernel<<<(unsigned) nb, ik::kTB, 0, st>>>(vi);
        ik::head_pick_kernel<<<1, ik::kPickThreads, 0, st>>>(b.vpart, nb, b.out + 2 * (i - 1), prev, ctl, i - 1);
    }
    tick("drafter: the head's steps");
    CK(cudaMemcpyAsync(b.out_h, b.out, (size_t) 2 * T * 4, cudaMemcpyDeviceToHost, st));
}

void Engine::spark_launches(int n1) {
    const Spark& s = *sp;
    SparkBlock& b = sb;
    const int T = kMaxT, N = s.N, F = s.F, R_ = s.R;
    const size_t TN = (size_t) T * (size_t) N;
    CK(cudaMemcpyAsync(b.x, b.x0, TN * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(b.x, b.emb_h, (size_t) N * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(b.step, b.step_h, (size_t) b.n_step * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(b.cs, b.cs_h, (size_t) T * (size_t) s.D * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemsetAsync(b.state, 0, (size_t) R_ * 4, st));
    CK(cudaMemsetAsync(b.out, 0xff, (size_t) 2 * T * 4, st));
    const int32_t *pos_scan = b.step, *live = b.step + T, *pos_own = b.step + T + 1, *dyn0 = b.step + 2 * T + 1;
    const dim3 gN((unsigned) ((TN + (ik::kTB - 1)) / ik::kTB));
    auto norm = [&](const float* x, const float* w, float* y, K::BlockQ8_1* q) {
        ik::NormIn a{};
        a.x[0] = x;
        a.w[0] = w;
        a.y[0] = y;
        a.q[0] = q;
        a.n = 1;
        a.N = N;
        a.eps = s.eps;
        ik::norm_kernel<<<dim3((unsigned) T, 1), row4(), 0, st>>>(a);
    };
    for (int l = 0; l < s.n_layer; ++l) {
        const SparkLayer& y = s.layers[(size_t) l];
        const SparkRing& r = sp_ring[(size_t) l];
        norm(b.x, y.attn_norm, b.xn, b.img);
        const void* const at_il = il_copy(b.img, N, T);
        mm_group({{y.wq, b.img, b.xn, at_il, b.qr}, {y.wk, b.img, b.xn, at_il, b.kr}, {y.wv, b.img, b.xn, at_il, b.vr}},
                 T);
        ik::head_rope_kernel<<<dim3((unsigned) T, (unsigned) s.H), ik::kHeadDim, 0, st>>>(b.qr, y.q_norm, b.cs, b.q,
                                                                                          s.H, s.D, s.eps);
        ik::head_rope_kernel<<<dim3((unsigned) T, (unsigned) s.HK), ik::kHeadDim, 0, st>>>(b.kr, y.k_norm, b.cs, b.kn,
                                                                                           s.HK, s.D, s.eps);
        ik::cells_put_kernel<<<dim3((unsigned) T, 2, (unsigned) s.HK), ik::kPutThreads, 0, st>>>(r.cells, b.kn, b.vr,
                                                                                                 pos_own, s.HK, s.D);
        ik::AttnIn at{};
        at.c = r.cells;
        at.q = b.q;
        at.bias = b.zero;
        at.pos = pos_scan;
        at.live = live;
        at.dyn = dyn0 + 3 * l;
        at.part = b.part;
        at.H = s.H;
        at.HK = s.HK;
        at.ext = 0;
        at.win = (int) (r.see + T);
        at.chunk = r.chunk;
        at.n_chunks = r.n_chunks;
        scan(at, T, st);
        ik::JoinIn jn{b.part, b.sum, at.dyn, s.H, s.D, r.n_chunks};
        ik::attn_join_kernel<<<dim3((unsigned) T, (unsigned) s.H), (unsigned) s.D, 0, st>>>(jn);
        ik::attn_avg_kernel<<<dim3((unsigned) T, (unsigned) s.H), (unsigned) s.D, 0, st>>>(b.sum, b.ao, b.aimg, s.H,
                                                                                           s.D);
        mm(y.wo, b.aimg, b.ao, b.o, T);
        ik::add_kernel<<<gN, ik::kTB, 0, st>>>(b.x, b.o, (long long) TN);
        tick("drafter: attention");
        norm(b.x, y.ffn_norm, b.xn, b.img);
        const void* const ff_il = il_copy(b.img, N, T);
        mm_group({{y.gate, b.img, b.xn, ff_il, b.g}, {y.up, b.img, b.xn, ff_il, b.u}}, T);
        ik::swiglu_kernel<<<dim3((unsigned) ((F / 32 + 7) / 8), (unsigned) T), ik::kTB, 0, st>>>(b.g, b.u, b.h, b.himg,
                                                                                                 F);
        mm(y.down, b.himg, b.h, b.d, T);
        ik::add_kernel<<<gN, ik::kTB, 0, st>>>(b.x, b.d, (long long) TN);
        tick("drafter: the MLP");
    }
    norm(b.x, s.out_norm, b.hn, b.hnimg);
    ik::JointPreIn jp{s.joint_w, s.joint_b, b.hn, b.ctx, b.pre, 2 * R_, N, T, 3 * R_};
    ik::joint_pre_kernel<<<(unsigned) (3 * R_), ik::kTB, 0, st>>>(jp);
    spark_steps(1, n1);
}

void Engine::cross(Rows& R, int T, int v) {
    const bool there = !at_sat;
    const int N = (int) m->g.n_embd;
    ik::CarryIn a{};
    a.N = N;
    a.T = T;
    Rows& from = at_sat ? sat_rows(R) : R;
    Rows& to = there ? sat_rows(R) : R;
    const int from_dev = at_sat ? sat->dev : main_dev, to_dev = there ? sat->dev : main_dev;
    const bool pull = cross_pull[there ? 1 : 0];   // the receiver makes the copies (on its stream)
    if (R.batch && cross_peer) {                   // a chunk's rows: each buffer straight into the other card's
        const size_t row = (size_t) T * (size_t) N;
        float* src[ik::kCarry];
        const int nb = carry_list(from, v, src);
        (void) carry_list(to, v, a.buf);
        if (pull) carry(there);   // (this card's rows are through: the other card reads them)
        for (int i = 0; i < nb; ++i) CK(cudaMemcpyPeerAsync(a.buf[i], to_dev, src[i], from_dev, row * 4, st));
        if (!pull) carry(there);
        CK(cudaMemcpyAsync(to.step_d, R.step_h, (size_t) R.step_words() * 4, cudaMemcpyHostToDevice, st));
        return;
    }
    if (R.batch) {   // a chunk's rows: each buffer through pinned memory as it lies
        const size_t row = (size_t) T * (size_t) N;
        const int nb = carry_list(from, v, a.buf);
        for (int i = 0; i < nb; ++i)
            CK(cudaMemcpyAsync(sat->cpin + (size_t) i * row, a.buf[i], row * 4, cudaMemcpyDeviceToHost, st));
        carry(there);
        (void) carry_list(to, v, a.buf);
        for (int i = 0; i < nb; ++i)
            CK(cudaMemcpyAsync(a.buf[i], sat->cpin + (size_t) i * row, row * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(to.step_d, R.step_h, (size_t) R.step_words() * 4, cudaMemcpyHostToDevice, st));
        return;
    }
    const int n = carry_list(from, v, a.buf);
    float* const from_pack = at_sat ? sat->pack : sat->pack_main;
    float* const to_pack = there ? sat->pack : sat->pack_main;
    // with peer access no copy (one between the cards cannot be captured into a graph here): the card that has it
    // reaches across with the kernel it runs anyway - the sender's packing stores into the other card's pack, or the
    // receiver's unpacking loads from this card's (the segments' order, an event between them, orders the two)
    a.pack = cross_peer && !pull ? to_pack : from_pack;
    const dim3 grid((unsigned) ((N / 4 + ik::kTB - 1) / ik::kTB), (unsigned) T, (unsigned) n);
    ik::carry_kernel<true><<<grid, ik::kTB, 0, st>>>(a);
    const size_t bytes = (size_t) n * (size_t) T * (size_t) N * 4;
    if (!cross_peer) CK(cudaMemcpyAsync(sat->pin, a.pack, bytes, cudaMemcpyDeviceToHost, st));
    if (capturing) {
        Seg sg;
        sg.cross = there ? 1 : 0;
        seg_cut(sg);
    }
    carry(there);
    if (capturing) capture_begin(st);
    (void) carry_list(to, v, a.buf);
    a.pack = cross_peer && pull ? from_pack : to_pack;
    if (!cross_peer) CK(cudaMemcpyAsync(a.pack, sat->pin, bytes, cudaMemcpyHostToDevice, st));
    ik::carry_kernel<false><<<grid, ik::kTB, 0, st>>>(a);
    CK(cudaMemcpyAsync(to.step_d, R.step_h, (size_t) R.step_words() * 4, cudaMemcpyHostToDevice, st));
}

void Engine::conv_commit(int rows, int first) {
    const Geometry& g = m->g;
    const int KV = (int) g.kv_width(), N = (int) g.n_embd, per = (int) g.conv_channels();
    ik::conv_commit_kernel<<<dim3((unsigned) ((per + (ik::kTB - 1)) / ik::kTB), (unsigned) visits.size()), ik::kTB, 0,
                             st>>>(conv_all, win_raw, KV, N, (int) g.n_conv, first, rows, kMaxT);
}

}   // namespace lamina::inkling2
