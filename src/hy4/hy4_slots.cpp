// src/hy4/hy4_slots.cpp - the Hy4-flash engine's expert slots (hy4_engine.hpp): the routed experts' placement over
// the GPUs' slots (and the arena's), the moves the routing asks for and their copies (CopyQueue), a tier's queue
// and launch, the usage profile they start from and save.
#include "hy4_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/platform/whole_file.hpp"

#include <cstdlib>
#include <utility>

namespace lamina::hy4 {

bool CopyQueue::copy(uint8_t* dst, const uint8_t* src, size_t n) {
    for (size_t o = 0; o < n; o += piece)
        if (!soft(cudaMemcpyAsync(dst + o, src + o, std::min(piece, n - o), cudaMemcpyHostToDevice, st))) return false;
    return true;
}

void CopyQueue::push(SlotMove* m) {
    {
        std::lock_guard<std::mutex> lk(mu);
        q.push_back(m);
    }
    cv.notify_one();
}

void CopyQueue::run() {
    (void) cudaSetDevice(dev);
    if (bounce)
        for (int i = 0; i < kStage; ++i)
            if (!soft(cudaHostAlloc((void**) &stage[i], stage_bytes, cudaHostAllocPortable)) ||
                !soft(cudaEventCreateWithFlags(&staged[i], cudaEventDisableTiming)))
                bounce = false;
    for (;;) {
        SlotMove* m = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || !q.empty(); });
            if (quit) return;
            m = q.front();
            q.pop_front();
        }
        const uint8_t* src = m->src;
        cudaEvent_t copied = nullptr;   // the staging buffer's
        if (!m->pinned && bounce && m->bytes <= stage_bytes) {
            copied = staged[stage_at];
            (void) cudaEventSynchronize(copied);   // its last copy gone
            std::memcpy(stage[stage_at], m->src, m->bytes);
            src = stage[stage_at];
            stage_at = (stage_at + 1) % kStage;
        }
        if (!copy(m->dst, src, m->bytes) || (copied != nullptr && !soft(cudaEventRecord(copied, st))) ||
            !soft(cudaEventRecord(m->ev, st)))
            m->ok.store(false);
        m->issued.store(true, std::memory_order_release);
    }
}

static std::string device_name(int dev) {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    return p.name;
}

/// The slots a layer the current GPU holds in `gib` GiB, or (negative) in its free VRAM past `reserve`
int Engine::slots_for(double gib, size_t reserve) const {
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const size_t budget = gib >= 0 ? (size_t) (gib * kGiB) : (fr > reserve ? fr - reserve : 0);
    return (int) std::min<size_t>((size_t) m->g.n_expert, slot_row ? budget / slot_row : 0);
}

/// Tier GPU d: its buffers and its slots' count.  `tier_rows`: its rows go straight into the main GPU's memory where
/// its kernels reach that
Engine::Gpu Engine::tier_gpu(int d, bool tier_rows) {
    const auto& g = m->g;
    lamina::core::OnDevice ds(d);
    Gpu t;
    t.dev = d;
    t.name = device_name(d);
    t.st = stream_new();
    t.ev = event_new();
    const size_t n_ent = (size_t) kMaxT * (size_t) g.top_k;
    t.ids_d = dalloc<int32_t>(n_ent);
    t.rin_d = dalloc<float>((size_t) kMaxT * (size_t) g.n_latent);
    t.rinq_d = dalloc<uint8_t>((size_t) kMaxT * (size_t) g.n_latent / 32 * kQ8_1Bytes);
    t.grp_ptr = dalloc<unsigned long long>(n_ent + 1);
    t.grp_start = dalloc<int32_t>(n_ent + 2);
    t.n_groups = dalloc<int32_t>(1);
    t.ent_dst = dalloc<int32_t>(n_ent);
    t.ent_tok = dalloc<int32_t>(n_ent);
    t.escr = dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff_exp));
    t.rows_d = dalloc<float>(n_ent * (size_t) g.n_latent);
    t.out_d = dalloc<float*>(1);
    t.flag_d = dalloc<uint32_t*>(1);
    t.counter_d = dalloc<unsigned>(1);
    t.peer_rows = tier_rows && lamina::core::PeerLinks::get().reaches(d, main_dev);
    float* out = t.peer_rows ? parts : h_out_d;
    uint32_t* none = nullptr;
    CK(cudaMemcpy(t.out_d, &out, sizeof out, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(t.flag_d, &none, sizeof none, cudaMemcpyHostToDevice));
    CK(cudaMemset(t.counter_d, 0, sizeof(unsigned)));
    t.S = slots_for(-1, kTierReserve);
    if (elastic && std::find(lend_tiers.begin(), lend_tiers.end(), d) != lend_tiers.end())
        t.spare = std::make_unique<lamina::core::VmmPool>();
    return t;
}

/// The memory of layer l's slots on GPU gi, its slots empty
void Engine::make_slots(Layer& l, size_t gi) {
    const Gpu& gp = gpus[gi];
    SlotSet& s = l.held[gi];
    s.n = gp.S;
    s.slot_expert.assign((size_t) s.n, kEmptySlot);
    if (gi == 0 ? !elastic : gp.spare == nullptr) {
        s.slots = dalloc<uint8_t>((size_t) s.n * l.stride);
        return;
    }
    s.vm = std::make_shared<lamina::core::VmmRange>();   // a range that lends the last slots' chunks
    const int64_t mapped = lamina::core::vmm_chunks((uint64_t) s.n * l.stride + kWeightPad);
    if (!s.vm->reserve((uint64_t) (s.n + (gi == 0 ? lend_slots : 0)) * l.stride + kWeightPad) ||
        !s.vm->map_range(0, mapped, [] { return (lamina::core::VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: %s expert slots could not be mapped\n", whose((int) gi).c_str());
        throw Fatal{1};
    }
    s.slots = s.vm->base();
}

/// Layer l's slots on every GPU, filled with its most used experts, the main GPU's first
void Engine::fill_slots(Layer& l) {
    const auto& g = m->g;
    l.moving.assign((size_t) g.n_expert, 0);
    l.gl = K::native_expert_layout(l.fmt.gu_type, l.fmt.d_type, g.n_latent, g.n_ff_exp);
    l.gl.swiglu_limit = l.fmt.swiglu_limit;
    if (l.use.empty()) l.use.assign((size_t) g.n_expert, 0.f);
    l.total.assign((size_t) g.n_expert, 0.f);
    const bool ok = K::native_expert_supported(l.fmt.gu_type, l.fmt.d_type, g.n_latent, g.n_ff_exp);
    l.held.assign(gpus.size(), SlotSet{});
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        lamina::core::OnDevice ds(gpus[gi].dev, gi > 0);
        l.held[gi].slot_of.assign((size_t) g.n_expert, -1);
        l.held[gi].slot_of_d = dalloc<int32_t>((size_t) g.n_expert);
        if (ok && gpus[gi].S > 0) make_slots(l, gi);
    }
    const std::vector<int32_t> order = ranking(l);
    size_t at = 0;
    for (size_t gi = 0; gi < gpus.size(); ++gi)
        for (int k = 0; k < l.held[gi].n && at < order.size(); ++k) put_slot(l, (int) gi, k, order[at++]);
    for (size_t gi = 0; gi < gpus.size(); ++gi) upload_table(l, (int) gi);
}

/// Each GPU's copy rate from the arena, by the slots' fill since `begun` as one stretch
void Engine::time_fill(Clock::time_point begun) {
    size_t blob = 0;
    for (const Layer& l : m->layers)
        if (!l.dense) blob += l.fmt.bytes;
    for (Gpu& gp : gpus) {
        lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
        CK(cudaStreamSynchronize(gp.st));
        const double sec = ms_since(begun) / 1000.0;
        if (gp.S > 0 && sec > 0.05) gp.h2d_gbps = std::max(1.0, (double) gp.S * (double) blob / sec / 1e9);
        CK(cudaDeviceSynchronize());
    }
}

/// On a main GPU that shares the system's memory: where a layer's experts lie in one mapped block in their order (the
/// arena pinned whole, as nothing caps it outside Windows), the main GPU's slot set is that block, expert e in slot e:
/// every expert held where it lies, none copied, none left to the CPU.  A layer that does not (its hottest experts
/// pageable past a pin budget) computes them on the CPU.  No moves: the set is the arena, not slots to fill
void Engine::slots_in_arena() {
    const int32_t n_expert = (int32_t) m->g.n_expert;
    int whole = 0, layers = 0;
    for (Layer& l : m->layers) {
        if (l.dense || l.blob.empty() || l.held.empty()) continue;
        ++layers;
        bool one = true;
        for (size_t e = 0; e < l.blob.size() && one; ++e)
            one = l.blob_pinned[e] != 0 && l.blob[e] == l.blob[0] + e * l.stride;
        void* d = nullptr;
        if (!one || cudaHostGetDevicePointer(&d, l.blob[0], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        SlotSet& s = l.held[0];
        s.slots = (uint8_t*) d;
        s.n = n_expert;
        s.slot_expert.resize((size_t) s.n);
        for (int32_t e = 0; e < n_expert; ++e) s.slot_of[(size_t) e] = s.slot_expert[(size_t) e] = e;
        upload_table(l, 0);
        ++whole;
    }
    adapt = false;
    std::fprintf(stderr,
                 "lamina: GPU %d shares the system's memory: %d of %d layers' experts read where they lie in RAM%s, "
                 "none copied\n",
                 main_dev, whole, layers,
                 whole < layers ? " (the others' on the CPU: their arena not one pinned block)" : "");
}

void Engine::place_slots(double main_gib, const std::vector<int>& tier_devs) {
    CK(cudaGetDevice(&main_dev));
    for (const Layer& l : m->layers) {
        if (l.dense) continue;
        slot_row += l.stride;
        blob_max = std::max(blob_max, l.fmt.bytes);
    }
    gpus.clear();
    Gpu g0;
    g0.dev = main_dev;
    g0.name = device_name(main_dev);
    g0.st = st;
    g0.ev = ev;
    kReserve = (size_t) lamina::core::gpu_default_reserve(main_dev);
    // a main GPU that shares the system's memory keeps no copies of the experts: its slots are the arena
    const bool uma = lamina::core::gpu_shares_memory(main_dev);
    g0.S = uma ? 0 : slots_for(main_gib, kReserve);
    gpus.push_back(std::move(g0));
    // the tiers' pairs with the main GPU (core::PeerLinks): a tier whose kernels reach its memory stores its rows into
    // the layer's `parts` there, and the merge takes none of them from host memory (LAMINA_P2P_TIER_ROWS=0, an A/B:
    // through h_out)
    if (!tier_devs.empty()) {
        std::vector<std::pair<int, int>> crossings;
        for (const int d : tier_devs) {
            crossings.emplace_back(d, main_dev);
            crossings.emplace_back(main_dev, d);
        }
        lamina::core::PeerLinks::get().setup(crossings, "the GPU tiers' rows");
    }
    static const bool tier_rows = lamina::platform::switch_on("LAMINA_P2P_TIER_ROWS");
    for (const int d : tier_devs) gpus.push_back(tier_gpu(d, tier_rows));
    for (Gpu& gp : gpus) {   // the slots' copies: a stream and an issuing thread a GPU
        lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
        gp.cst = stream_new();
        gp.mover = std::make_unique<CopyQueue>(gp.dev, gp.cst, blob_max);
    }
    if (elastic && slot_row > 0)   // the slots the prompt path's buffers make when lent
        lend_slots = (int) (lend_bytes / slot_row);
    load_profile();
    const auto begun = Clock::now();
    for (Layer& l : m->layers)
        if (!l.dense) fill_slots(l);
    time_fill(begun);
    if (uma) slots_in_arena();
    tier_used.assign(gpus.size(), 0);
    const std::string ranked = profile_loaded ? ", ranked by " + profile_from : ", in order (no profile)";
    for (Gpu& gp : gpus) {
        gp.s_max = std::max(gp.S, 0);
        std::fprintf(stderr, "lamina: GPU %d, %s: %d of %lld routed experts a layer (%.2f GiB)%s\n", gp.dev,
                     gp.name.c_str(), gp.s_max, (long long) m->g.n_expert, (double) gp.s_max * (double) slot_row / kGiB,
                     &gp == &gpus.front() ? ranked.c_str() : "");
    }
}

void Engine::place_arena(bool dry) {
    const auto t0 = Clock::now();
    std::vector<const uint8_t*> places;
    std::vector<std::pair<int, int32_t>> owner;   // (layer, expert)
    size_t bytes = SIZE_MAX, widest = 0;          // the places timed over the smallest
                                                  // blob; a swap's buffer the widest
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& l = m->layers[li];
        if (l.dense || l.blob.empty()) continue;
        bytes = std::min(bytes, l.fmt.bytes);
        widest = std::max(widest, l.fmt.bytes);
        for (size_t e = 0; e < l.blob.size(); ++e)
            if (l.blob_pinned[e]) {
                places.push_back(l.blob[e]);
                owner.emplace_back((int) li, (int32_t) e);
            }
    }
    if (places.empty()) {
        std::fprintf(stderr, "lamina: --arena-place: no pinned places\n");
        return;
    }
    const lamina::core::PlaceRates rates = lamina::core::time_places(
        places.size(), [&](size_t q) { return places[q]; }, [&](size_t) { return (uint64_t) bytes; });
    const std::vector<float>& gbs = rates.gbs;
    const float cut = rates.cut;
    size_t slow = 0, cpu = 0, cpu_slow = 0;
    double sum_gbs = 0;
    for (size_t pq = 0; pq < places.size(); ++pq) {
        const Layer& l = m->layers[(size_t) owner[pq].first];
        const bool s = gbs[pq] < cut, c = l.holder(owner[pq].second) < 0;
        slow += s;
        cpu += c;
        cpu_slow += s && c;
        sum_gbs += gbs[pq];
    }
    // the swaps: within a layer, its pinned places' experts by key (the CPU's, the most used first; then the
    // GPUs'), the first as many as there are fast places into them
    size_t swaps = 0;
    if (!dry) {
        std::vector<uint8_t> tmp(widest);
        std::map<int, std::vector<int32_t>> rank_of;   // each layer's experts' places in its ranking
        for (size_t pq = 0; pq < places.size(); ++pq) {
            std::vector<int32_t>& r = rank_of[owner[pq].first];
            if (!r.empty()) continue;
            const Layer& l = m->layers[(size_t) owner[pq].first];
            r.assign(l.use.size(), 0);
            const std::vector<int32_t> order = ranking(l);
            for (size_t k = 0; k < order.size(); ++k) r[(size_t) order[k]] = (int32_t) k;
        }
        // a place's key: its expert's, the CPU's the most used first, then the GPUs'
        auto key = [&](size_t pq) {
            const Layer& l = m->layers[(size_t) owner[pq].first];
            const int32_t e = owner[pq].second, r = rank_of[owner[pq].first][(size_t) e];
            return l.holder(e) >= 0 ? (int64_t) 1 << 40 | r : (int64_t) r;
        };
        const std::vector<std::pair<size_t, size_t>> plan = lamina::core::plan_place_swaps(
            places.size(), [&](size_t pq) { return owner[pq].first; }, key, [&](size_t pq) { return gbs[pq] < cut; });
        for (const auto& [a, b] : plan) {   // (within a layer)
            Layer& l = m->layers[(size_t) owner[a].first];
            const int32_t ea = owner[a].second, eb = owner[b].second;
            lamina::core::swap_blobs(l.blob[(size_t) ea], l.blob[(size_t) eb], l.fmt.bytes, tmp.data());
            std::swap(l.blob[(size_t) ea], l.blob[(size_t) eb]);
            std::swap(owner[a].second, owner[b].second);
            ++swaps;
        }
    }
    std::fprintf(stderr,
                 "lamina: --arena-place: %zu pinned places timed in %.1f s (mean %.1f GB/s, slow under %.1f): "
                 "%zu slow (%.1f GiB), %zu of the CPU's %zu experts in them; %zu swapped%s\n",
                 places.size(), ms_since(t0) / 1000.0, sum_gbs / (double) places.size(), cut, slow,
                 (double) slow * (double) bytes / kGiB, cpu_slow, cpu, swaps, dry ? " (dry)" : "");
}

void Engine::put_slot(Layer& l, int gi, int k, int32_t e) {
    SlotSet& s = l.held[(size_t) gi];
    {
        lamina::core::OnDevice ds(gpus[(size_t) gi].dev, gi > 0);
        CK(cudaMemcpyAsync(s.slots + (size_t) k * l.stride, l.blob[(size_t) e], l.fmt.bytes, cudaMemcpyHostToDevice,
                           gpus[(size_t) gi].st));
    }
    s.slot_expert[(size_t) k] = e;
    s.slot_of[(size_t) e] = k;
}

int Engine::plan_moves(int max_copies, bool halve) {
    dump_route(4, halve ? max_copies : -max_copies, 0, nullptr);   // negative: the counts not halved
    std::vector<Planned> moves;
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& l = m->layers[li];
        if (l.dense || l.held.empty()) continue;
        const std::vector<int32_t> order = ranking(l);
        LayerSlots now{order, l.use, l.moving, {}};
        for (const SlotSet& s : l.held) now.slots.push_back(s.slot_expert);
        plan_layer_moves((int) li, now, moves);
    }
    size_t waiting = 0;
    for (const Gpu& gp : gpus) waiting += gp.backlog.size() - gp.next;
    keep_best_moves(moves, std::max((size_t) std::max(0, max_copies), waiting));
    for (Gpu& gp : gpus) {
        gp.backlog.clear();
        gp.next = 0;
    }
    for (const Planned& c : moves) gpus[(size_t) c.gi].backlog.push_back(c);
    if (halve)
        for (Layer& l : m->layers)
            for (float& u : l.use) u *= 0.5f;
    pump();
    return (int) moves.size();
}

void Engine::pump() {
    std::vector<std::vector<char>> dirty;
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        Gpu& gp = gpus[gi];
        if (gp.restore.empty() && gp.backlog.empty()) continue;
        const size_t window = (size_t) (gp.h2d_gbps * 1e9 * kMoveWindowMs / 1000.0 / (double) blob_max);
        const size_t cap = std::max(kMinMoves, window);
        const auto serve = [&](std::vector<Planned>& moves, size_t& next) {
            while (gp.moves.size() < cap && next < moves.size()) {
                const Planned c = moves[next++];
                Layer& l = m->layers[(size_t) c.li];
                SlotSet& s = l.held[gi];
                if (c.k >= s.n || s.slot_expert[(size_t) c.k] != c.out || l.moving[(size_t) c.e] || l.holder(c.e) >= 0)
                    continue;
                if (c.out >= 0) {
                    if (l.moving[(size_t) c.out]) continue;
                    s.slot_of[(size_t) c.out] = -1;
                    if (dirty.empty()) dirty.assign(m->layers.size(), std::vector<char>(gpus.size(), 0));
                    dirty[(size_t) c.li][gi] = 1;
                }
                issue(c.li, (int) gi, c.k, c.e);
            }
            if (next >= moves.size()) {
                moves.clear();
                next = 0;
            }
        };
        serve(gp.restore, gp.restore_next);   // the residents a lend displaced, ahead of the plan
        serve(gp.backlog, gp.next);
    }
    upload_tables(dirty);
}

void Engine::upload_tables(const std::vector<std::vector<char>>& dirty) {
    for (size_t li = 0; li < dirty.size(); ++li)
        for (size_t gi = 0; gi < gpus.size(); ++gi)
            if (dirty[li][gi]) upload_table(m->layers[li], (int) gi);
}

void Engine::step_moves() {
    settle(false);
    pump();
}

bool Engine::moves_waiting() const {
    for (const Gpu& gp : gpus)
        if (gp.restore_next < gp.restore.size() || gp.next < gp.backlog.size()) return true;
    return false;
}

void Engine::drain() {
    do {
        pump();
        settle(true);
    } while (moves_waiting());
}

void Engine::issue(int li, int gi, int k, int32_t e) {
    Layer& l = m->layers[(size_t) li];
    Gpu& gp = gpus[(size_t) gi];
    SlotSet& s = l.held[(size_t) gi];
    s.slot_expert[(size_t) k] = kPendingSlot;
    l.moving[(size_t) e] = 1;
    if (gp.free_ev.empty()) {
        lamina::core::OnDevice ds(gp.dev, gi > 0);
        cudaEvent_t made = nullptr;
        made = event_new();
        gp.free_ev.push_back(made);
    }
    gp.moves.emplace_back();
    SlotMove& mv = gp.moves.back();
    mv.li = li;
    mv.gi = gi;
    mv.k = k;
    mv.e = e;
    mv.dst = s.slots + (size_t) k * l.stride;
    mv.src = l.blob[(size_t) e];
    mv.bytes = l.fmt.bytes;
    mv.pinned = l.blob_pinned[(size_t) e] != 0;
    mv.ev = gp.free_ev.back();
    gp.free_ev.pop_back();
    gp.mover->push(&mv);
}

void Engine::settle(bool wait) {
    std::vector<std::vector<char>> dirty;
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        Gpu& gp = gpus[gi];
        while (!gp.moves.empty()) {   // in order: a copy that has not landed has none after it that has
            SlotMove& mv = gp.moves.front();
            if (!mv.issued.load(std::memory_order_acquire)) {
                if (!wait) break;
                while (!mv.issued.load(std::memory_order_acquire)) std::this_thread::yield();
            }
            if (mv.ok.load()) {
                lamina::core::OnDevice ds(gp.dev, gi > 0);
                if (wait) {
                    CK(cudaEventSynchronize(mv.ev));
                } else {
                    const cudaError_t qr = cudaEventQuery(mv.ev);
                    if (qr == cudaErrorNotReady) break;
                    CK(qr);
                }
            }
            Layer& l = m->layers[(size_t) mv.li];
            if (dirty.empty()) dirty.assign(m->layers.size(), std::vector<char>(gpus.size(), 0));
            SlotSet& s = l.held[gi];
            if (mv.ok.load() && mv.k < s.n && s.slot_expert[(size_t) mv.k] == kPendingSlot) {
                s.slot_expert[(size_t) mv.k] = mv.e;
                s.slot_of[(size_t) mv.e] = mv.k;
                dirty[(size_t) mv.li][gi] = 1;
                ++moves_landed;
            } else if (mv.k < s.n && s.slot_expert[(size_t) mv.k] == kPendingSlot) {
                s.slot_expert[(size_t) mv.k] = kEmptySlot;   // a copy that failed
            }
            l.moving[(size_t) mv.e] = 0;
            gp.free_ev.push_back(mv.ev);
            gp.moves.pop_front();
        }
    }
    upload_tables(dirty);
}

std::string Engine::vram_free() {
    std::string out;
    for (const Gpu& gp : gpus) {
        lamina::core::OnDevice ds(gp.dev, gp.dev != main_dev);
        size_t fr = 0, tot = 0;
        if (lamina::core::device_mem_info(&fr, &tot) != cudaSuccess) continue;
        char b[48];
        std::snprintf(b, sizeof b, "%sGPU %d %zu", out.empty() ? "" : ", ", gp.dev, fr >> 20);
        out += b;
    }
    return out;
}

void Engine::tier_enqueue(Gpu& gp, int gi, Layer& l, int T, cudaEvent_t done) {
    const auto& g = m->g;
    const int E = (int) g.n_expert, Kk = (int) g.top_k, Ld = (int) g.n_latent;
    SlotSet& s = l.held[(size_t) gi];
    CK(cudaMemcpyAsync(gp.ids_d, h_ids, (size_t) T * Kk * 4, cudaMemcpyHostToDevice, gp.st));
    CK(cudaMemcpyAsync(gp.rin_d, h_rin, (size_t) T * Ld * 4, cudaMemcpyHostToDevice, gp.st));
    K::quantize_q8_1_rows(gp.rin_d, T, Ld, gp.rinq_d, gp.st);
    group_slots(gp.ids_d, T * Kk, Kk, E, s.slot_of_d, s.slots, l.stride, gp.grp_ptr, gp.grp_start, gp.n_groups,
                gp.ent_dst, gp.ent_tok, gp.st);
    K::native_expert_grouped(l.gl, gp.grp_ptr, gp.grp_start, gp.n_groups, gp.ent_dst, gp.ent_tok,
                             std::min<int64_t>((int64_t) T * Kk, E), (int64_t) T * Kk, gp.rinq_d,
                             (int64_t) (Ld / 32) * kQ8_1Bytes, gp.escr, gp.rows_d, gp.st);
    K::native_expert_rows_out(gp.rows_d, gp.n_groups, gp.grp_start, gp.ent_dst, Ld, (int64_t) T * Kk, gp.out_d,
                              gp.flag_d, nullptr, gp.counter_d, gp.st);
    if (use_graphs) CK(cudaEventRecordWithFlags(done ? done : gp.ev, gp.st, cudaEventRecordExternal));
    else CK(cudaEventRecord(done ? done : gp.ev, gp.st));
}

void Engine::tier_launch(int gi, Layer& l, int T) {
    Gpu& gp = gpus[(size_t) gi];
    lamina::core::OnDevice ds(gp.dev);
    if (!use_graphs) {
        tier_enqueue(gp, gi, l, T);
        return;
    }
    const int key = graph_key(l.il, T);
    auto it = gp.graphs.find(key);
    if (it == gp.graphs.end())
        it = gp.graphs.emplace(key, graph_capture(gp.st, [&] { tier_enqueue(gp, gi, l, T); })).first;
    CK(cudaGraphLaunch(it->second, gp.st));
}

void Engine::load_profile() {
    const auto& g = m->g;
    auto read = [&](const std::string& path) {
        std::vector<std::vector<float>> shares;   // (the MoE layers': the trunk's dense ones come first)
        if (!read_hy4p(path, g.n_layers, g.n_dense, g.n_expert, shares)) {
            for (Layer& l : m->layers) l.start.clear();
            return false;
        }
        size_t i = 0;
        for (Layer& l : m->layers) {
            if (l.dense) continue;
            l.start = std::move(shares[i++]);
            double sum = 0;
            for (const float v : l.start) sum += v > 0 ? v : 0;
            for (float& v : l.start) v = sum > 0 && v > 0 ? (float) (v / sum) : 0.f;
        }
        return true;
    };
    if (read(save_path)) profile_from = save_path;
    else if (read(profile_path)) profile_from = profile_path;
    profile_loaded = !profile_from.empty();
    if (!profile_loaded) return;
    for (Layer& l : m->layers) {
        if (l.dense) continue;
        l.use.resize(l.start.size());
        for (size_t e = 0; e < l.start.size(); ++e) l.use[e] = 1000.f * l.start[e];
    }
}

void Engine::save_profile(bool force) {
    if (save_path.empty()) return;
    if (!force && (save_every_min <= 0 || ms_since(last_save) < save_every_min * 60000.0)) return;
    last_save = Clock::now();
    const auto& g = m->g;
    const int32_t hdr[3] = {kHy4pMagic, (int32_t) g.n_layers, (int32_t) g.n_expert};
    std::string bytes(reinterpret_cast<const char*>(hdr), sizeof hdr);
    std::vector<float> share((size_t) g.n_expert);
    for (const Layer& l : m->layers) {
        if (l.dense) continue;
        double sum = 0;
        for (const float v : l.total) sum += v;
        const bool run = sum > 0, base = !l.start.empty();
        for (size_t e = 0; e < share.size(); ++e) {
            const double r = run ? l.total[e] / sum : 0.0, b = base ? l.start[e] : 0.0;
            share[e] = (float) (run && base ? 0.5 * (r + b) : run ? r : b);
        }
        bytes.append(reinterpret_cast<const char*>(share.data()), share.size() * sizeof(float));
    }
    if (!lamina::platform::replace_whole_file(save_path, bytes) && !std::exchange(save_failed, true))
        std::fprintf(stderr, "lamina: the learned expert ranking cannot be written to %s\n", save_path.c_str());
}

}   // namespace lamina::hy4
