// src/program/serve_loop.cpp - Flash-Next's persistent engine (serve_loop.hpp): the loop's start up to READY, its
// requests and their steps.

#include "serve_loop.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/session.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/encoder_loan.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/sampling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

namespace {

/// A serve request that failed on a CUDA fault (an illegal address: the context is lost for the whole process) hands
/// it on at once, the clock locks released first: the server gives the engine up, a standalone engine ends
/// (destructors run on the lost context can hang).  An out-of-memory (a window's graph that did not fit) loses nothing:
/// it is taken off the thread and the engine ends the ordinary way, so the request's ERR reaches the client and the
/// next request starts the engine again.  cudaGetLastError() clears a fault from the thread too: the probe asks
/// each context (cudaMemGetInfo, which does not wait for queued work).
void hand_on_cuda_fault() {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void) cudaGetLastError();
    (void) lamina::core::failed_call_code();
}

constexpr int64_t kKvAhead = 256;   // the cells the elastic K/V keeps past a prompt's, for its answer's start

}   // namespace

ServeLoop::Request::Request(ServeLoop& s, int in_slot)
    : slot(in_slot), dr(s.ver, s.drafter, s.drive, *s.lookups[s.place(in_slot)], s.rounds, s.o, s.rv.eos_ids,
                        s.rv.max_context, s.rv.adapt_every),
      dprob((size_t) s.W, 0.0f) {}

int ServeLoop::run() {
    if (const int rc = start(); rc != 0) return rc;
    const auto line_done = [](int rc) {
        if (rc != 0) throw Failed{};
    };
    ServeLines lines{.request = [&](const std::string& line, bool) { line_done(request(line)); },
                     .lend = [this](const std::string& line) { lend(line); },
                     .unlend = [&] { line_done(unlend()); },
                     .idle = [this] { return idle_work(); }};
    if (slots.on()) {
        lines.turn = [this] { return slot_turn(); };
        lines.stop = [this](int slot) { slots.stop(slot); };
    }
    try {
        serve_lines(*in, lines);
    } catch (const Failed&) {
        return 1;
    }
    if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
    return 0;
}

int ServeLoop::start() {
    if (o.spec < 2 || rv.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
        std::fprintf(stderr, "lamina serve: needs --spec T, --prefill CHUNK, --expert-profile P and --expert-cache\n");
        return 2;
    }
    use_mtp = !rv.mtp.empty();
    use_dflash = !rv.dflash.empty();
    drafter = eng.drafter();
    if (!use_mtp && !o.dump_draft_data.empty()) {
        std::fprintf(stderr, "lamina serve: --dump-draft-data needs the draft layer (--drafter FILE)\n");
        return 2;
    }
    ddump.dir = o.dump_draft_data;
    if (!ddump.dir.empty()) {
        rv.feed_max = 0;
        rv.prompt_split = 0;
    }
    if (!pp.setup(o, rv, eng.prompt_inputs(), err)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    if (pbuf.lend || pbuf.lend2)
        std::fprintf(stderr,
                     "lamina serve: the prompt path borrows up to %lld cache slots (%.2f GiB), %lld (%.2f GiB) "
                     "on the second GPU\n",
                     (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / kGiB, (long long) pbuf.loan2.slots(),
                     (double) pbuf.loan2.bytes() / kGiB);
    else
        std::fprintf(stderr,
                     "lamina serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
    mem_mark("the head and the prompt path");
    if (!start_kv()) return 1;
    // Windows' VRAM budget (platform/vram_budget.hpp): the slots the K/V may take give VRAM back while it is short
    if (const lamina::core::OnDevice on(rv.main_gpu); kvg.on && vram.open(rv.main_gpu))
        std::fprintf(stderr,
                     "lamina serve: Windows' VRAM budget for GPU %d watched: the expert cache gives VRAM back while "
                     "other programs need it\n",
                     rv.main_gpu);
    if (!eng.make_verifier(ver)) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return 1;
    }
    mem_mark("the verifier and the drafter's binding");
    eng.hook_verifier(ver);
    prefill.draft = use_mtp ? &mtp : nullptr;
    prefill.taps = use_dflash ? &dflash.prompt_taps() : nullptr;
    if (!o.expert_profile_save.empty()) {
        if (drive.d.usage.empty())
            std::fprintf(stderr, "lamina serve: --expert-profile-save needs the adaptive tiers (--adapt-every and "
                                 "--adapt-swaps above 0): nothing will be saved\n");
        else {
            drive.d.routed.assign(drive.d.usage.size(), 0);
            prompt_heat.assign(drive.d.usage.size(), 0.0);
        }
    }
    profile_saved_at = Clock::now();
    start_cache();
    in.emplace(true);
    const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
    replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
              !(replace_env != nullptr && std::atoi(replace_env) == 0);
    if (!o.no_warmup && !warm_prompt()) return 1;
    pp_t0 = Clock::now();
    trace = std::getenv("LAMINA_TRACE") != nullptr;
    trace_t0 = Clock::now();
    hook_prompt();
    if (!capture_windows()) return 1;
    say_vram_left();
    constexpr size_t kHistSlots = (size_t) lamina::program::kPenaltyWindow * (size_t) lamina::kernels::kVerifyMaxT;
    if (!hist_buf.alloc(kHistSlots * sizeof(int32_t)) || !hist_rows.alloc(kHistSlots * sizeof(int32_t))) {
        std::fprintf(stderr, "lamina serve: the penalty-history allocation failed\n");
        return 1;
    }
    d_hist = (int32_t*) hist_buf.get();
    print_info();
    if (slots.on()) print_slots(slots.count());
    print_cache();
    wait_for_ple();
    std::string words;
    if (slots.on()) {
        std::vector<int32_t> ends;
        for (const int64_t id : rv.eos_ids) ends.push_back((int32_t) id);
        words = slot_words(ends, (int32_t) rv.chat.im_start);
    }
    serve_print("READY %lld stop%s\n", (long long) rv.max_context, words.c_str());   // "stop": it honours STOP
    for (int k = slots.on() ? slots.count() : 0; k >= 0; --k) {
        lookups.push_back(std::make_unique<lamina::spec::SuffixDrafter>(
            lamina::spec::SuffixDrafter::for_context(o.spec_lookup, o.spec_lookup > 0 ? rv.max_context : 0)));
        bias_rows.push_back(std::make_unique<lamina::program::BiasRow>());
    }
    return 0;
}

bool ServeLoop::start_kv() {
    // The slots it takes must stay below every loan the prompt path can take.  Its buffers grow with the experts the
    // cache does NOT hold (the prefetch area holds a layer's streamed experts, Prefill::bytes_for), and every slot
    // given up adds one: so the bound is the loan for the longest chunk with a whole layer streamed, not the loan at
    // start (that one let a later, larger loan reach the given-up slots).
    int64_t top = xcache.slots();
    if (pbuf.lend) {
        SlotLoan probe;
        probe.cache = &xcache;
        top = probe.plan(eng.worst_loan(pbuf.offload != nullptr))
                  ? std::min<int64_t>(probe.first, pbuf.loan.first >= 0 ? pbuf.loan.first : top)
                  : 0;   // no room for the worst loan: nothing can be given up
    }
    KvGrow::Home home;
    home.cache = &xcache;
    home.res = &host_res;
    home.d_res = d_res;
    home.profile = &profile;
    home.usage = &drive.d.usage;
    home.src = srcp;
    home.lay = &xlay;
    home.n_expert = g.n_expert;
    home.tier = &tier;
    home.quiesce = [&] {
        drive.join_adapt();
        cudaDeviceSynchronize();
        land_moves();
        cudaDeviceSynchronize();
    };
    if (!kvg.init(home, top, (int64_t) pin1.size(), rv.max_context, rv.vram_reserve_mib, o.max_context_fit))
        return false;
    rv.max_context = kvg.context();
    return true;
}

void ServeLoop::start_cache() {
    pcache.emplace(g, ss, eng.kv_states, main_cs, o.cache, slots.count());
    // the elastic K/V: a parked conversation's restore copies all its cells, and the request that takes it back goes on
    // past them
    if (kvg.on)
        pcache->ensure_kv = [&](int64_t cells) { return (!slots.on() || kvg.room(cells)) && kvg.ensure(cells); };
    pcache->room_ahead = kKvAhead;
    if (slots.on()) {
        pcache->select_session = [&](int s) { select(s); };
        pcache->empty_session = [&] { kvg.empty(); };
        if (use_dflash) pcache->lent = [&](int from) { dflash.take_context(from, bank.kept(from, dflash.ring())); };
    }
    // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
    // A 16 GiB park beside a 101 GiB arena on a 125 GiB PC swapped the rest of the system to a halt for hours.
    pcache->open(o.cache);
    if (slots.on()) {
        share = ReadShare::streamed(stream_s());
        std::fprintf(
            stderr,
            "lamina serve: a prompt beside other answers is read in pieces of %d tokens (a chunk's experts take "
            "%.2f s from RAM)\n",
            share.rows((int) rv.prefill_chunk), stream_s());
    }
}

bool ServeLoop::warm_prompt() {
    // A throw-away part of one chunk through the prompt path before READY: a fresh engine's first prompt loads
    // each kernel it launches on each GPU (CUDA's lazy loading: a first 2K-token part 0.5 s slower than the next
    // on IQ3_S), so the first request does not.  The lent slots come back from the arena as they were (not by the
    // part's routing), the session is as at load, and the tiers and the learned profile do not count its routing.
    const Clock::time_point w0 = Clock::now();
    const int64_t wn = std::min<int64_t>(2048, rv.prefill_chunk);
    const std::vector<int64_t> wtok((size_t) wn, 198);   // newlines: any token does
    land_moves();
    pbuf.use_helper(true);
    if ((kvg.on && !kvg.ensure(wn + kKvAhead)) || !pbuf.take(wn, err) || !prefill.run(wtok.data(), wn, 0, err) ||
        !pbuf.give_back(*srcp, err)) {
        std::fprintf(stderr, "lamina serve: the warm-up: %s\n", err.empty() ? "no VRAM for its cells" : err.c_str());
        return false;
    }
    prefill.clear_routed();
    lamina::core::session_zero(ss, g, main_cs);
    cudaStreamSynchronize((cudaStream_t) main_cs);
    std::fprintf(stderr, "lamina serve: warmed up in %.0f ms (a prompt part of %lld tokens)\n",
                 std::chrono::duration<double, std::milli>(Clock::now() - w0).count(), (long long) wn);
    return true;
}

void ServeLoop::hook_prompt() {
    prefill.on_progress = [&](double done) {
        if (!lead_split) lead_tick(((double) (pp_at - lead_from) + done * (double) lead_seg) / (double) lead_total);
    };
    psplit.on_progress = [&](int64_t p0, int64_t T, double done) {
        if (lead_split) lead_tick(((double) (p0 - lead_from) + done * (double) T) / (double) lead_total);
    };
    prefill.should_stop = [&] {
        pp_line(pp_at + prefill.processed());
        if (pp_at + pp_chunks++ * pp_chunk >= hold_from) clocks.hold();
        return in->stop.load();
    };
}

bool ServeLoop::capture_windows() {
    // every verify window's graph and the draft layer's, captured now rather than by the first request that
    // needs each: the VRAM line below counts their instantiates and the kernels they load
    const Clock::time_point c0 = Clock::now();
    if (!ver.capture_all(err) || (drafter != nullptr && !drafter->capture_all(err))) {
        std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
        return false;
    }
    std::fprintf(stderr, "lamina serve: the windows' graphs captured in %.0f ms\n",
                 std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
    return true;
}

void ServeLoop::say_vram_left() const {
    // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
    // and a page-in while the verify graph spins on a host flag stalls the request for good
    size_t free_b = 0, total_b = 0;
    lamina::core::device_mem_info(&free_b, &total_b);
    std::string others;
    for (int t = 0; t < n_tiers; ++t) {
        size_t free_t = 0, total_t = 0;
        {
            const lamina::core::OnDevice on(rv.tier_gpus[(size_t) t]);
            lamina::core::device_mem_info(&free_t, &total_t);
        }
        others += ", " + std::to_string(free_t >> 20) + " MiB on the " + kTierName[t] + " GPU";
    }
    std::fprintf(stderr, "lamina serve: %lld MiB of VRAM free with everything loaded%s%s\n", (long long) (free_b >> 20),
                 others.c_str(),
                 free_b < ((size_t) 128 << 20)
                     ? " - LOW: requests may stall; lower --max-context or raise --vram-reserve-mib"
                     : "");
}

void ServeLoop::print_info() const {
    // what the server's Monitor tab shows; the experts in VRAM are every GPU's, as its VRAM figures
    size_t free_b = 0, total_b = 0;
    lamina::core::device_mem_info(&free_b, &total_b);
    int64_t vram_slots = xcache.slots(), vram_bytes = xcache.bytes();
    for (int t = 0; t < n_tiers; ++t) {
        vram_slots += tiers[(size_t) t].gpu.cache().slots();
        vram_bytes += tiers[(size_t) t].gpu.cache().bytes();
    }
    serve_print("INFO context=%lld kv=%s kv_resident=0 expert_slots=%lld expert_cache_mib=%lld spec=%d "
                "mtp_max=%d lookup=%d vram_free_mib=%lld arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                "spec_min_p=%.2f second_gpu=%d tail_role_token=%lld engine=" LAMINA_VERSION " fork=lamina\n",
                (long long) rv.max_context, o.kv.c_str(), (long long) vram_slots, (long long) (vram_bytes >> 20),
                o.spec, o.spec, o.spec_lookup, (long long) (free_b >> 20), (long long) (xlay.total >> 20),
                pool.workers(), rv.pcie_frac, o.spec_min_p, rv.second_gpu, (long long) o.cache.tail_role);
}

void ServeLoop::wait_for_ple() {
    // --ple-io ram: READY only once the table is in RAM.  While it loads, its 28.8 GB of reads compete with the
    // requests and the rows still come from the SSD: a first chat right after READY decoded at ~21 tok/s instead
    // of ~95 and a 32K prompt read 13% slower.  LAMINA_PLE_RAM_NOWAIT=1: READY without the wait.
    if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
        !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
        const auto w0 = std::chrono::steady_clock::now();
        ple_table.wait_ram_load();
        std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
    }
}

void ServeLoop::save_profile(const char* why) {
    if (prompt_heat.empty()) return;
    const auto t0 = Clock::now();
    std::vector<double> heat(prompt_heat.size());
    for (size_t i = 0; i < heat.size(); ++i) heat[i] = (double) drive.d.routed[i] + prompt_heat[i];
    const auto ranked = lamina::core::blend_learned_profile(g.n_layers, g.n_expert, heat, profile);
    std::string e;
    if (lamina::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        std::fprintf(stderr, "lamina serve: expert profile saved to %s (%s, %.0f ms)\n", o.expert_profile_save.c_str(),
                     why, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    else std::fprintf(stderr, "lamina serve: the expert profile was not saved: %s\n", e.c_str());
    profile_saved_at = Clock::now();
    profile_dirty = false;
}

void ServeLoop::print_cache() {
    if (!pcache->enabled()) return;
    serve_print("%s\n", pcache->cache_line().c_str());
}

void ServeLoop::replan() {
    const auto sync_on = [](int dev) {
        const lamina::core::OnDevice on(dev);
        cudaDeviceSynchronize();
    };
    sync_on(rv.main_gpu);
    for (const int d : rv.tier_gpus) sync_on(d);
    // the CPU's experts the most routed lately first (the tiers' counts), the profile's order between equals
    const size_t n = profile_rank.size();
    std::vector<int32_t> order(n), rank(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int32_t) i;
    const std::vector<float>& u = drive.d.usage;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const float ua = u.empty() ? 0.0f : u[(size_t) a], ub = u.empty() ? 0.0f : u[(size_t) b];
        return ua != ub ? ua > ub : profile_rank[(size_t) a] < profile_rank[(size_t) b];
    });
    for (size_t k = 0; k < n; ++k) rank[(size_t) order[k]] = (int32_t) k;
    replace_planned = replace_left = arena_src.replan(rank, eng.arena_on_gpu());
    replace_t0 = Clock::now();
}

bool ServeLoop::refill_step() {
    bool left = false;
    const auto step = [&](lamina::core::AdaptiveTier& t) {
        if (!t.refill_left()) return;
        left = true;
        if (t.refill_step(err)) return;
        report("the lent slots' refill between requests: " + err);
        throw Failed{};
    };
    step(tier);
    for (TierSlot& ts : tiers) step(ts.adapt);
    return left;
}

bool ServeLoop::idle_work() {
    if (refill_step()) return true;
    if (std::exchange(replan_due, false)) {
        replan();
        return true;
    }
    if (replace_left > 0) {
        constexpr size_t kSwaps = 16;   // a step's
        replace_left = arena_src.replace_some(kSwaps);
        if (replace_left == 0)
            std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                         replace_planned, lamina::core::ms_since(replace_t0));
        return true;
    }
    // the parked conversations the next park would evict, written to the disk tier ahead
    if (pcache->write_ahead()) return true;
    // the learned profile, once its interval has passed since the last save
    if (prompt_heat.empty() || o.expert_profile_save_min <= 0 || !profile_dirty) return false;
    const auto due = profile_saved_at + std::chrono::duration_cast<Clock::duration>(
                                            std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
    if (Clock::now() >= due) save_profile("between requests");
    else in->wait_until(due);
    return true;
}

void ServeLoop::drop_replan() {
    if (replace_left > 0)
        std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                     replace_planned - replace_left, replace_planned);
    replace_left = 0;
    replan_due = false;
}

void ServeLoop::pp_line(int64_t done) {
    if (pp_total <= 0) return;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
    lamina::program::print_progress(done - pp_from, pp_total, ms);
}

void ServeLoop::land_moves() {
    tier.drop_queued();
    for (TierSlot& ts : tiers) ts.adapt.drop_queued();
    tier.apply_pending(true);
    for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
}

void ServeLoop::tr(const char* what, long long a, long long b) {
    if (!trace) return;
    std::fprintf(stderr, "lamina trace: %s %lld %lld (%.1f ms)\n", what, a, b,
                 std::chrono::duration<double, std::milli>(Clock::now() - trace_t0).count());
    std::fflush(stderr);
}

void ServeLoop::lead_tick(double all) {
    if (!lead_on.load(std::memory_order_relaxed)) return;
    const Clock::time_point now = Clock::now();
    if (lead_t0 == Clock::time_point{}) lead_t0 = now;
    if (all < 0.02 || std::chrono::duration<double>(now - lead_t0).count() * (1.0 - all) / all > o.clocks_lead) return;
    lead_on.store(false);
    clocks.hold();
    tr("clocks asked for, at this 1/1000 of the part", (long long) (1000.0 * all));
}

ServeLoop::TierCounters ServeLoop::tier_counters() {
    TierCounters c{tier.swaps, tier.fills, tier.dropped, drive.d.tier_skipped, {}};
    for (int t = 0; t < n_tiers; ++t) {
        const lamina::core::TierGpu& gp = tiers[(size_t) t].gpu;
        const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
        const Drive::TierPower& pw = drive.power[t];
        c.gpu[t] = {gp.entries_done, gp.experts,         gp.layers,        ad.swaps,  ad.fills,
                    ad.dropped,      gp.prefetch_copied, gp.prefetch_used, pw.rounds, pw.rounds_asleep,
                    pw.sleeps,       pw.us_awake,        pw.us_asleep};
    }
    return c;
}

bool ServeLoop::enc_unlend(std::string& why) {
    if (enc_loan.cache == nullptr) return true;
    const bool ok = enc_loan.give_back(*srcp, g.n_expert, why);
    enc_loan = SlotLoan{};
    drive.lent = false;
    return ok;
}

bool ServeLoop::vram_check(std::string& e, bool settle, bool may_take) {
    lamina::platform::VramReading r;
    if (settle) {
        const lamina::core::OnDevice on(rv.main_gpu);
        if (!vram.read_settled(r)) return true;
    } else if (!vram.read(r)) {
        return true;
    }
    const double now_s = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    const lamina::platform::VramStep s = vram_policy.step(r, kvg.lent_bytes(), now_s);
    const double budget_mib = (double) r.budget / kMiB, use_mib = (double) r.usage / kMiB;
    tr("VRAM budget, use (MiB)", (long long) budget_mib, (long long) use_mib);
    if (s.give > 0) {
        uint64_t freed = 0;
        int64_t given = 0, moved = 0;
        if (!kvg.give_vram(s.give, freed, given, moved)) {
            e = "giving VRAM back to other programs failed";
            return false;
        }
        if (freed > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f): the expert cache gave %.0f MiB back, %lld slots (%lld hotter experts moved "
                         "to colder ones' slots)\n",
                         rv.main_gpu, budget_mib, use_mib, (double) freed / kMiB, (long long) given, (long long) moved);
        } else if (!vram_floor_said) {
            vram_floor_said = true;
            std::fprintf(stderr,
                         "lamina serve: other programs need GPU %d's VRAM (Windows' budget for the engine %.0f MiB, "
                         "its use %.0f) and the expert cache is at its floor: Windows moves the rest to system RAM, "
                         "which slows generation\n",
                         rv.main_gpu, budget_mib, use_mib);
        }
    } else if (s.take > 0 && may_take) {
        uint64_t got = 0;
        int64_t back = 0;
        if (!kvg.take_vram(s.take, got, back)) {
            e = "taking VRAM back from other programs failed";
            return false;
        }
        if (got > 0) {
            vram_floor_said = false;
            std::fprintf(stderr,
                         "lamina serve: GPU %d's VRAM has room again (Windows' budget for the engine %.0f MiB, its use "
                         "%.0f): the expert cache took %.0f MiB back, %lld slots refilled with the hottest experts\n",
                         rv.main_gpu, budget_mib, use_mib, (double) got / kMiB, (long long) back);
        }
    }
    return true;
}

void ServeLoop::lend(const std::string& line) {
    drop_replan();
    long long dev = -1;
    unsigned long long bytes = 0;
    std::string why = lamina::program::lend_refusal(line, io.in_process, enc_loan.cache != nullptr, dev, bytes);
    if (why.empty()) why = lend_slots((int) dev, bytes);
    if (why.empty())
        lamina::program::print_lent(enc_loan.base(), (unsigned long long) enc_loan.bytes(),
                                    (long long) enc_loan.slots(), (long long) enc_loan.lent.size());
    else lamina::program::print_no_loan(why);
}

std::string ServeLoop::lend_slots(int dev, uint64_t bytes) {
    if (srcp == nullptr) return "the experts have no arena to come back from";
    SlotLoan l;
    if (dev == rv.main_gpu && d_res != nullptr && !host_res.empty()) {
        l.cache = &xcache;
        l.res = &host_res;
        l.d_res = d_res;
        l.keep = (int64_t) pin1.size();
    }
    for (int t = 0; t < n_tiers && l.cache == nullptr; ++t)
        if (tiers[(size_t) t].gpu.device() == dev && !tiers[(size_t) t].res.empty()) {
            l.cache = &tiers[(size_t) t].gpu.cache();
            l.res = &tiers[(size_t) t].res;
            l.keep = (int64_t) work_pins[(size_t) t].size();
        }
    l.device = dev;
    l.main_device = rv.main_gpu;
    if (l.cache == nullptr) return "the engine has no expert cache on GPU " + std::to_string(dev);
    land_moves();
    if (!l.plan(SlotLoan::rounded(bytes)))
        return "GPU " + std::to_string(dev) + "'s expert cache cannot spare " + std::to_string(bytes >> 20) + " MiB";
    if (kvg.reaches(l))   // (the slots below the prompt path's worst loan are the elastic K/V's to take)
        return "the main GPU's cache lends " + std::to_string(((uint64_t) xcache.bytes() - l.offset(kvg.top)) >> 20) +
               " MiB above the slots the K/V may take, less than the " + std::to_string(bytes >> 20) + " asked for";
    std::string why;
    if (!l.lend(why)) {
        report(why);
        throw Failed{};
    }
    enc_loan = l;
    drive.lent = true;
    return {};
}

int ServeLoop::unlend() {
    std::string why;
    return enc_unlend(why) ? 0 : failed("refilling a lent slot failed: " + why);
}

void ServeLoop::report(const std::string& e) {
    std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
    hand_on_cuda_fault();   // (a fault's FAULT first: lamina's read of the request ends at an ERR)
    serve_print("ERR %s\n", e.c_str());
}

int ServeLoop::failed(const std::string& e) {
    report(e);
    return 1;
}

double ServeLoop::stream_s() const {
    const bool second = pbuf.offload != nullptr;
    const std::vector<int32_t>* const res2 = second ? &tiers[0].res : nullptr;
    uint64_t bytes = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (host_res[i] < 0 && (res2 == nullptr || i >= res2->size() || (*res2)[i] < 0))
            bytes += xlay.blob_bytes((int64_t) i / g.n_expert);
    const double gbps = rv.transfer_for(second ? rv.second_gpu : rv.main_gpu).gbps;
    return gbps > 0 ? (double) bytes / (gbps * 1e9) : bytes > 0 ? 2 * ReadShare::kLongStream : 0.0;
}

void ServeLoop::select(int s) {
    bank.select(s);
    kvg.select(s);
    if (use_dflash) dflash.select(s);
}

bool ServeLoop::put_positions(int s) {
    const std::vector<int32_t>& own = positions[(size_t) s];
    const bool text = own.empty();
    const int want = text ? kIdentity : s;
    // a picture's session: the cells its K/V holds, more once it has grown (make_window); the identity: over what the
    // pictures' sessions have written
    const int64_t all = (int64_t) mrope_host.size() / 3, cells = text     ? written_cells
                                                                 : kvg.on ? std::min(kvg.cells, all)
                                                                          : all;
    if (want == placed_positions && (text || cells <= placed_cells)) return true;
    placed_positions = kUnknown;   // (a failed upload leaves a part of it)
    written_cells = std::max(written_cells, cells);
    cudaDeviceSynchronize();
    if (!mrope.upload(text ? mrope_host : own, cells)) {
        err = "the image position upload failed";
        return false;
    }
    placed_positions = want;
    placed_cells = cells;
    if (text) written_cells = 0;
    return true;
}

bool ServeLoop::take_up(Request& rq) {
    select(rq.session);
    if (!put_positions(rq.session)) return false;
    if (placed == &rq) return true;
    placed = &rq;
    ver.set_sampling(rq.sp);
    if (drafter != nullptr) drafter->set_sampling(rq.sp);   // a sampled request's drafts: by their chance to pass
    ver.set_history(hist_rows.d, d_hist, rq.hist_n);
    return true;
}

int ServeLoop::request(const std::string& line) {
    if (enc_loan.cache != nullptr) {   // a request while a loan is out: the slots come back first
        // (the encoder may still work in them: the batch slots' windows meanwhile)
        const bool came = slots.on() && await_unlend(*in, [this] { return slot_turn(); });
        if (!came)
            std::fprintf(stderr, "lamina serve: a request came while the image encoder's loan was out: taken back\n");
        if (const int rc = unlend(); rc != 0) return rc;
        if (came) print_unlent();
    }
    drop_replan();
    in->start_request();   // a STOP that arrived between requests is stale; one after the line is this request's
    err.clear();           // a stopped request's "cancelled" is stale
    const std::optional<GenHead> head = gen_head(line);   // (serve_lines': a GEN, or a BGEN where there are slots)
    if (head->batch && !slots.free(head->slot)) {
        print_no_slot(slots.count());
        return 0;
    }
    const TurnSlots<Request>::UnderWay under_way{slots};
    auto held = std::make_unique<Request>(*this, head->slot);
    Request& rq = *held;
    bool runs = parse(*head, rq);
    if (!runs) return 0;
    // Windows' VRAM budget (settled: the card idle since the last request)
    if (!vram_check(err, !slots.decoding())) return failed(err);
    if (const int rc = resume(rq, runs); rc != 0 || !runs) return rc;
    if (!ddump.dir.empty()) {
        if (!ddump.open(err)) return failed(err);
        const int64_t HCN = g.hc * g.n_embd;
        prefill.on_final = [this, &rq, HCN](const float* R, int64_t T, int64_t p0, void* s) {
            cudaStreamSynchronize((cudaStream_t) s);
            ddump.put_rows(R, T, HCN);
            for (int64_t t = 0; t < T; ++t)
                ddump.put_meta((int32_t) (p0 + t), (int32_t) rq.ids[(size_t) (p0 + t)], -1, nullptr, 0);
        };
    }
    if (drafter != nullptr) drafter->set_prompt(rq.ids.data(), rq.reuse, rq.n);
    // ---- the rest of the prompt, [reuse, n - 1): its batched part, the checkpoints on the way
    // (prompt_plan.hpp)
    rq.plan = plan_prompt(
        rq.ids, rq.imgs, prev_prompt, prev_imgs, rq.reuse,
        {rq.track, o.cache.tail_role, rv.feed_max, rv.prefill_chunk, lamina::prefill::Prefill::kMarkGrid}, rv.chat);
    prev_prompt.assign(rq.ids.begin(), rq.ids.end());
    prev_imgs = rq.imgs;
    rq.batched_end = rq.plan.batched_end;
    rq.read_to = rq.reuse;
    share.start();
    prefill.embd_rows = rq.row_ptr.empty() ? nullptr : rq.row_ptr.data();
    if (const int rc = prompt_part(rq); rc != 0) return rc;
    prefill.embd_rows = nullptr;
    if (ddump.on() && !ddump.whole(err)) return failed(err);   // (the batched part's rows)
    if (const int rc = feed_prompt(rq); rc != 0) return rc;
    begin(rq);
    if (rq.slot >= 0) {   // (its first window here: a slot's answer starts with a token)
        if (const int rc = rq.going ? turn(rq) : 0; rc != 0) return rc;
        admit(std::move(held));
        return 0;
    }
    while (rq.going) {
        if (const int rc = turn(rq); rc != 0) return rc;
        (void) slot_turn();
    }
    answer(rq);
    return 0;
}

bool ServeLoop::parse(const GenHead& head, Request& rq) {
    // optional keys between max_new and the ids: the sampler's (temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N, bias=ID:F,...), img_keys (each
    // picture's key from the server, its normalized bytes' hash, in prompt order: the conversation cache then
    // matches a picture by key and grid, not by its embedding floats), and this path's spec_min_p=F (this
    // request's draft floor) and score=ID:ID:... (an `LP` line with those ids' log-probabilities after the
    // prompt, before the first `T`); unknown keys are skipped.  Absent keys: greedy, no penalties.
    lamina::program::GenRequest gq;
    rq.spec_min_p = o.spec_min_p;
    std::string bad = lamina::program::parse_gen(head.rest, head.geni, gq, [&](const std::string& key, const char* v) {
        if (key == "spec_min_p") rq.spec_min_p = std::clamp((double) std::strtof(v, nullptr), 0.0, 1.0);
    });
    // the room: before a cell's position is written (the image path's table holds max_context + 64 of them)
    if (bad.empty()) bad = lamina::program::gen_fits(gq, n_vocab, rv.max_context - 8);
    if (bad.empty() && head.geni && !o.vision) bad = "this engine was started without --vision";
    if (!bad.empty()) {
        serve_print("ERR %s\n", bad.c_str());
        return false;
    }
    rq.max_new = gq.max_new;
    rq.score = std::move(gq.score);
    rq.ids.assign(gq.ids.begin(), gq.ids.end());
    rq.n = (int64_t) rq.ids.size();
    rq.sp = lamina::program::sampler_params(gq.smp);
    rq.hist_n = rq.sp.penalty_last_n;                   // (kPenaltyWindow at most)
    if (const lamina::core::OnDevice on(rv.main_gpu);   // the head's GPU, the verifier's sampling
        !bias_rows[place(rq.slot)]->set(gq.smp.bias, n_vocab, rq.sp.logit_bias, bad)) {
        serve_print("ERR %s\n", bad.c_str());
        return false;
    }
    if (!head.geni) return true;
    lamina::program::ImageCells ic;
    if (const std::string ve = lamina::program::picture_cells(
            gq.emb, rq.ids, {(int32_t) rv.chat.image_pad, (int32_t) rv.chat.video_pad}, g.n_embd, gq.img_keys, ic);
        !ve.empty()) {
        serve_print("ERR %s\n", ve.c_str());
        return false;
    }
    rq.img_rows = std::move(ic.rows);
    for (const auto& pic : ic.pictures) rq.imgs.push_back({pic.cell, pic.key});
    // positions for every cell this request can reach
    rq.row_ptr.assign((size_t) rq.n, nullptr);
    for (int64_t c = 0; c < rq.n; ++c)
        if (ic.cell_row[(size_t) c] >= 0)
            rq.row_ptr[(size_t) c] = rq.img_rows.data() + (size_t) ic.cell_row[(size_t) c] * (size_t) g.n_embd;
    rq.positions.resize(mrope_host.size());
    std::copy(ic.mrope.begin(), ic.mrope.end(), rq.positions.begin());
    for (int64_t c = rq.n; c < (int64_t) mrope_host.size() / 3; ++c)
        std::fill_n(rq.positions.begin() + c * 3, 3, (int32_t) (ic.next + (c - rq.n)));
    tr("positions built", (long long) rq.img_rows.size());
    return true;
}

int ServeLoop::resume(Request& rq, bool& runs) {
    runs = false;
    rq.tiers = tier_counters();
    rq.r0 = Clock::now();
    // ---- the prompt cache: continue from the longest prefix it holds (or start from an empty sequence).
    // GENI requests are cacheable too, but only after the parser has supplied embedding/grid identities.
    rq.track = pcache->enabled();
    rq.reuse = pcache->begin(rq.ids, rq.imgs, 0, slots.sessions(), &rq.session);
    const bool room = rq.reuse >= 0 && (!slots.on() || pcache->make_room(rq.n + kKvAhead));
    if (rq.reuse < 0) {
        print_sessions_busy();
        return 0;
    }
    if (!room) {
        serve_print("ERR no VRAM for the prompt's %lld tokens of context\n", (long long) rq.n);
        return 0;
    }
    tr("request", rq.n, rq.reuse);
    slots.under_way = rq.session;
    select(rq.session);
    // the elastic K/V: room for this prompt (KvGrow::fit)
    if (const char* no = kvg.fit(rq.n)) {
        serve_print("ERR %s\n", no);
        return 1;
    }
    positions[(size_t) rq.session] = std::move(rq.positions);
    if (placed_positions == rq.session) placed_positions = kUnknown;   // (its last request's)
    if (!take_up(rq)) {
        positions[(size_t) rq.session].clear();
        serve_print("ERR %s\n", err.c_str());
        return 0;
    }
    if (rq.reuse > 0) serve_print("RESUME %lld\n", (long long) rq.reuse);
    runs = true;
    return 0;
}

int ServeLoop::prompt_part(Request& rq) {
    if (rq.batched_end <= rq.reuse) return 0;
    tr("prompt tiers", rq.batched_end - rq.reuse);
    land_moves();
    tr("prompt tiers landed");
    // --prompt-split: a prompt of more than one chunk, when the stages' caches can lend the split's bytes.
    // The checkpoints every --prompt-cache-every cells fall at the chunks' ends.
    // --prompt-split-from: a part of one chunk in two, where it is long enough for the stages to pay.
    // Beside decoding slots in pieces of a chunk, the slots' windows between them: no stages, whose copies run on
    // past a chunk's end.
    const int64_t part = rq.batched_end - rq.reuse;
    const bool beside = slots.decoding();
    if (!pp.take_for(part, rq.batched_end, err, beside ? share.rows((int) rv.prefill_chunk) : 0)) return failed(err);
    const bool halves = pp.halves, split_on = pp.split_on();
    const int64_t chunk = pp.chunk;
    if (pp.split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
    // (a part in two halves keeps its one checkpoint, at its end)
    const int64_t step = halves && split_on ? part
                         : beside           ? chunk
                                            : std::max<int64_t>(1, o.cache.every / rv.prefill_chunk) * chunk;
    reading = drive.lent = true;
    pp_chunk = chunk;
    tr("prompt slots lent", chunk);
    lead_clocks(rq, part);
    // a return on an error below lets the second stage end first: its worker writes checkpoints into
    // pcache's buffers, which go before psplit (finish after a finish does nothing)
    struct SplitEnd {
        lamina::prefill::PromptSplit* s = nullptr;
        ~SplitEnd() {
            std::string e;
            if (s != nullptr) s->finish(e);
        }
    } split_end;
    if (split_on) {
        if (!psplit.begin(pbuf.split_regions, chunk, rq.reuse, rq.batched_end, rq.track, err)) return failed(err);
        split_end.s = &psplit;
        pcache->split_from = psplit.at();
        pcache->split_save = [this](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
    }
    prefill.clear_routed();
    // --prefill-profile: this part's sections (the stats count from the start)
    prefill.profile = o.prefill_profile;
    if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
    const PartStats before = o.prefill_profile ? part_stats() : PartStats{};
    if (pbuf.lend && kvg.reaches(pbuf.loan) && kvg.lo < kvg.top)
        return failed("the prompt path's loan reached the slots the elastic K/V took (a bug: --no-kv-grow)");
    tr("prompt start", rq.reuse, rq.batched_end);
    pp_from = rq.reuse;
    pp_total = rq.n - 1 - rq.reuse;
    pp_t0 = rq.r0;
    if (!read_runs(rq, step, beside)) return failed(err);
    if (split_on) {   // the second stage's last chunk, and its layers' state back in the session
        pcache->split_from = 0;
        pcache->split_save = nullptr;
        if (!psplit.finish(err)) return failed(err);
        tr("prompt split done");
    }
    // the tiers' moves (deterministic modes: refilled before the windows)
    if (!pp.give_back(err)) return failed("refilling a lent slot failed: " + err);
    reading = drive.lent = false;
    add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
    add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);   // (empty: no learned profile)
    tr("prompt done (slots refilled)");
    // the DFlash2 drafter's context: the part's positions its first block reaches (a stopped part's are left)
    if (use_dflash && !prefill.stopped() && !dflash.inject_prompt(rq.batched_end, err)) return failed(err);
    if (o.prefill_profile) print_part(rq, before);
    if (trace) trace_experts();
    return 0;
}

void ServeLoop::lead_clocks(const Request& rq, int64_t part) {
    const bool split_on = pp.split_on();
    // (a later tier that computes its experts in the prompt, or runs a stage of it, works from its first
    // chunk on; a part in two halves is held from its start, as in one chunk)
    const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
    hold_from = tier_in_prompt || pp.halves ? rq.reuse : rq.batched_end - pp.chunk;
    lead_on.store(false);
    if (tier_in_prompt) {
        clocks.sleep(rv.tier_gpus[1], false);   // (a tier that sleeps wakes for a prompt it computes in)
    } else if (o.clocks_lead >= 0) {
        hold_from = INT64_MAX;
        lead_split = split_on;
        lead_from = rq.reuse;
        lead_total = part;
        lead_t0 = Clock::time_point{};
        lead_on.store(true);
    }
}

bool ServeLoop::read_runs(Request& rq, int64_t step, bool beside) {
    const bool split_on = pp.split_on();
    int64_t saved = rq.reuse;   // the last checkpoint
    while (rq.read_to < rq.batched_end) {
        const Clock::time_point piece_from = Clock::now();
        const int64_t from = rq.read_to;
        // Windows' VRAM budget between runs, gives alone while the slots are lent (those given up are below the
        // loan; a prompt in stages, whose stages borrow the tiers' slots, is checked at its start alone)
        if (from > rq.reuse && !split_on && !vram_check(err, false, false)) return false;
        const int64_t end = rq.track ? std::min(rq.batched_end, from + step) : rq.batched_end;
        // (a piece beside the slots that ends short of the next place for a checkpoint: none)
        const bool ends_step = !beside || end == rq.batched_end || end - saved >= o.cache.every;
        const Run run = plan_run(rq, from, end, ends_step);
        prefill.set_checkpoint(run.end, run.at_end);
        tr("prompt run begins", from, run.end);   // (its checkpoints' buffers ready)
        pp_at = from;
        pp_chunks = 0;
        lead_seg = run.end - from;
        if (!prefill.run(rq.ids.data() + from, run.end - from, from, err)) {
            prefill.checkpoint_wait();   // (its copies land before the buffers go back)
            // an error while a STOP is set is still an error: the states may have gone past the chunks
            if (!prefill.stopped()) return false;
            // STOP: the session holds the chunks read before it
            rq.read_to += prefill.processed();
            if (rq.track && rq.read_to > from) pcache->set(from, rq.ids.data() + from, rq.read_to - from);
            return true;
        }
        tr("prompt run", from, run.end);
        const bool filled = prefill.checkpoint_wait();
        if (rq.track) {
            int64_t at = from;
            for (const auto& [pos, host] : run.marks) {
                pcache->set(at, rq.ids.data() + at, pos - at);
                if (filled) pcache->checkpoint(pos, host);
                tr("prompt checkpoint inside the run", pos);
                at = pos;
            }
            pcache->set(at, rq.ids.data() + at, run.end - at);
            if (ends_step || run.cut) {
                pcache->checkpoint(run.end, filled ? run.at_end : nullptr);
                saved = run.end;
                tr("prompt checkpoint", run.end);
            }
        }
        if (split_on) psplit.ran(run.end);
        rq.read_to = run.end;
        if (beside && rq.read_to < rq.batched_end && !share_with_slots(rq, piece_from)) return false;
    }
    return true;
}

ServeLoop::Run ServeLoop::plan_run(Request& rq, int64_t from, int64_t end, bool ends_step) {
    Run run{end};
    if (rq.track && ends_step) run.at_end = pcache->prepare();
    std::vector<int64_t>& wanted = rq.plan.wanted;
    for (auto c = wanted.begin(); c != wanted.end() && !run.cut;) {
        void* host = nullptr;
        if (*c <= from || *c >= run.end) {
            ++c;
        } else if ((host = pcache->prepare_more()) != nullptr) {
            run.marks.emplace_back(*c++, host);
        } else if (*c == rq.plan.optional) {
            c = wanted.erase(c);
        } else {
            run.end = *c;
            run.cut = true;
        }
    }
    const bool split_on = pp.split_on();
    if ((split_on && !psplit.set_marks(run.marks)) || !prefill.set_marks(run.marks)) {
        std::erase(wanted, rq.plan.optional);
        for (const auto& mark : run.marks)   // (set_marks fails with marks alone; they ascend)
            if (mark.first != rq.plan.optional) {
                run.end = mark.first;
                run.cut = true;
                break;
            }
        run.marks.clear();   // (their buffers go back at the next prepare())
        prefill.set_marks({});
        if (split_on) psplit.set_marks({});
    }
    // a short piece after such a cut goes through verify windows, as a short last chunk
    if (run.cut && run.end >= rq.plan.media_end && rq.batched_end - run.end <= rv.feed_max) rq.batched_end = run.end;
    return run;
}

bool ServeLoop::share_with_slots(Request& rq, Clock::time_point piece_from) {
    share.beside(lamina::core::ms_since(piece_from), [this] { return slot_turn(); });
    return take_up(rq);
}

ServeLoop::PartStats ServeLoop::part_stats() const {
    PartStats at{prefill.stats(), {}};
    for (int st = 0; pp.split_on() && st < psplit.stages(); ++st) at.stages.push_back(psplit.stats(st));
    return at;
}

void ServeLoop::print_part(const Request& rq, const PartStats& before) const {
    const lamina::prefill::PrefillStats& now = prefill.stats();
    std::fprintf(stderr,
                 "lamina serve: a batched part of %lld tokens at %lld, %.1f ms; its PLE rows "
                 "waited for %.1f ms\n",
                 (long long) (rq.batched_end - rq.reuse), (long long) rq.reuse, now.ms_total - before.main.ms_total,
                 now.ms_ple - before.main.ms_ple);
    print_sections("", now, &before.main);
    for (size_t st = 0; st < before.stages.size(); ++st)
        print_sections(st == 0 ? " (the second stage)" : " (the third stage)", psplit.stats((int) st),
                       &before.stages[st]);
    std::fflush(stderr);
}

void ServeLoop::trace_experts() const {
    const lamina::prefill::PrefillStats& ps = prefill.stats();
    std::fprintf(stderr,
                 "lamina trace: prompt experts so far: %lld chunks in %.0f ms; main GPU streamed %lld, "
                 "resident %lld, %.1f ms queuing",
                 (long long) ps.chunks, ps.ms_total, (long long) ps.experts_streamed, (long long) ps.experts_resident,
                 ps.ms_experts_host);
    if (pbuf.offload != nullptr)
        std::fprintf(stderr,
                     "; second GPU streamed %lld (%lld ahead), resident %lld, %.1f ms queuing, %.1f "
                     "ms GPU",
                     (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                     (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
    if (pbuf.help)
        std::fprintf(stderr, "; %s GPU resident %lld, %.1f ms queuing, %.1f ms GPU", kTierName[1],
                     (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
    for (int st = 0; pbuf.split != nullptr && st < psplit.stages(); ++st) {
        const lamina::prefill::PrefillStats& p2 = psplit.stats(st);
        std::fprintf(stderr,
                     "; stage %d %lld chunks in %.0f ms, streamed %lld (%lld ahead), resident %lld, "
                     "%.1f ms queuing",
                     st + 2, (long long) p2.chunks, p2.ms_total, (long long) p2.experts_streamed,
                     (long long) p2.experts_prefetched, (long long) p2.experts_resident, p2.ms_experts_host);
        if (pbuf.mid && st == 0)
            std::fprintf(stderr,
                         ", its share on the second GPU streamed %lld (%lld ahead), resident %lld, "
                         "%.1f ms queuing, %.1f ms GPU",
                         (long long) pbuf.offload_mid.experts_streamed, (long long) pbuf.offload_mid.experts_prefetched,
                         (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                         pbuf.offload_mid.ms_gpu);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

bool ServeLoop::feed(Request& rq, int64_t to) {
    DecodeRound& dr = rq.dr;
    while (rq.read_to < to && rq.poison_at < 0 && !in->stop.load()) {
        const Clock::time_point piece_from = Clock::now();
        const int64_t at = rq.read_to;
        const int T = (int) std::min<int64_t>(W, to - at);
        const auto token = [&](int64_t i) { return (int32_t) rq.ids[(size_t) (at + i)]; };
        for (int i = 0; i < T; ++i) dr.window[(size_t) i] = token(i);
        {
            struct NoHeadSampling {   // every token is committed and the picks are discarded
                lamina::core::Verifier& v;
                explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                ~NoHeadSampling() { v.set_head_sampling(true); }
            } no_head_sampling(ver);
            if (dr.run_window(T, at, true, err) != DecodeRound::Fail::None) {
                if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                return false;
            }
        }
        if (const int r = ver.nonfinite(T); r >= 0) {
            rq.poison_at = at + r;
            return true;
        }
        if (!ver.commit(T, err, false)) return false;   // beside the draft
        for (int i = 0; i < T; ++i) dr.outv[(size_t) i] = token(i + 1);
        if ((drafter != nullptr && !drafter->catch_up(dr.outv.data(), at, T, err)) || !ver.wait_commit(err))
            return false;
        if (rq.track) pcache->set(at, rq.ids.data() + at, T);
        rq.read_to = at + T;
        if (slots.decoding() && !share_with_slots(rq, piece_from)) return false;
    }
    return true;
}

bool ServeLoop::feed_marked(Request& rq, int64_t to) {
    for (const int64_t c : rq.plan.wanted) {
        if (!rq.track || c <= rq.read_to || c >= to) continue;
        if (!feed(rq, c)) return false;
        if (rq.read_to == c) pcache->checkpoint(c);
    }
    return feed(rq, to);
}

int ServeLoop::feed_prompt(Request& rq) {
    rq.merge_from = rq.n - 1;
    clocks.hold();
    if (!in->stop.load()) {
        if (pp_total == 0) {
            pp_from = rq.reuse;
            pp_total = rq.n - 1 - rq.reuse;
            pp_t0 = rq.r0;
        }
        // the turn's checkpoint, and the last feed window as the first decode window where it has room
        const MergePoint mp = merge_point(rq.n, rq.plan.q, rq.batched_end, rq.plan.wanted, rq.track, W,
                                          rq.max_new > 0 && rq.score.empty() && !ddump.on());
        rq.merge_from = mp.merge_from;
        const auto feed_to = [&](int64_t to, bool mark) {
            const int64_t from = rq.read_to;
            if (!feed_marked(rq, to)) return false;
            if (rq.read_to > from) pp_line(rq.read_to);
            if (rq.track && mark && rq.read_to == to) pcache->checkpoint(to);
            return true;
        };
        if (!feed_to(mp.split, mp.split == rq.plan.q) || !feed_to(mp.merge_from, true)) return failed(err);
    }
    if (rq.read_to == rq.merge_from) rq.read_to = rq.n;   // (the first decode window's prompt tokens)
    pp_total = 0;
    rq.prompt_ms = lamina::core::ms_since(rq.r0);
    return 0;
}

void ServeLoop::begin(Request& rq) {
    DecodeRound& dr = rq.dr;
    // the verify windows: the first holds the prompt's tokens from merge_from on (its last alone when the last
    // feed window was full, or none ran)
    rq.finish = rq.poison_at >= 0 ? proto::kFinishNonfinite : proto::kFinishLength;
    rq.d0 = Clock::now();
    if (rq.hist_n > 0)
        for (int64_t i = 0; i < rq.merge_from; ++i)   // (the text alone, as every path's: penalty_history)
            if (rq.row_ptr.empty() || rq.row_ptr[(size_t) i] == nullptr)
                rq.consumed.push_back((int32_t) rq.ids[(size_t) i]);
    if (o.spec_lookup > 0) {
        ids32.resize((size_t) rq.n);
        for (int64_t i = 0; i < rq.n; ++i) ids32[(size_t) i] = (int32_t) rq.ids[(size_t) i];
        lookups[place(rq.slot)]->assign(ids32.data(), ids32.size());
    }
    // the client's next turn continues from the committed cells: the windows stop at max_new and at a drafted
    // end-of-turn token, and at the context's end the decode does
    dr.begin(rq.merge_from, (int32_t) rq.ids[(size_t) rq.merge_from], rq.max_new,
             {.first_T = (int) (rq.n - rq.merge_from),
              .first = rq.ids.data() + rq.merge_from,
              .cut = true,
              .nonfinite = true,
              .dprob = rq.dprob.data(),
              .min_p = (float) rq.spec_min_p});
    ver.set_logits_wanted(!rq.score.empty() || ddump.on());   // score=: a split head's first row whole
    rq.dd_logits.resize(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
    dr.before_run = [this, &rq](int T, std::string& e) {
        return vram_check(e, false, !drive.lent) && make_window(rq, T, 0, e);   // (Windows' VRAM budget first)
    };
    dr.after_run = [this, &rq, &dr](int, std::string& e) {
        // score=: the first window's row is the distribution right after the prompt; the candidates'
        // log-probabilities go out as one `LP id:logprob ...` line before the first `T` (an `LP` alone when
        // the row cannot be read: the request fails, the engine goes on)
        if (dr.first_window && !rq.score.empty()) {
            std::vector<float> row((size_t) n_vocab);
            const bool read = ver.copy_logits(1, row.data(), e);
            if (!read) std::fprintf(stderr, "lamina serve: score=: %s\n", e.c_str());
            lamina::program::print_logprobs(rq.score, read ? row.data() : nullptr, n_vocab);
            ver.set_logits_wanted(false);
        }
        return true;
    };
    dr.on_commit = [this, &rq, &dr](int T, int a) {
        for (int i = 0; rq.track && i <= a; ++i)   // the committed cells p .. p + a
            pcache->append(rq.session, dr.window[(size_t) i]);
        if (rq.hist_n > 0) rq.consumed.insert(rq.consumed.end(), dr.window.begin(), dr.window.begin() + a + 1);
        if (!dr.first_window) {
            rq.draft_offered += T - 1;
            rq.draft_accepted += a;
        }
    };
    dr.on_token = [&rq](int, int32_t t) { print_token(rq.admitted ? rq.slot : -1, t); };
    dr.after_drafts = [this, &rq, &dr](int T, int a, bool eos, std::string& e) {
        if (!ddump.on()) return true;
        std::vector<float>& dd_logits = rq.dd_logits;
        // the window's committed positions: rows, logits, and the drafts made after them
        if (!ver.copy_logits(a + 1, dd_logits.data(), e)) return false;
        ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
        for (int i = 0; i <= a; ++i)
            ddump.put_meta((int32_t) (dr.p + i), dr.window[(size_t) i], dr.outv[(size_t) i],
                           dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
        const bool none = eos || dr.produced >= rq.max_new;
        const float* ch = mtp.chances();
        const int32_t d3[3] = {none ? -1 : dr.drafts[0], none || W < 3 ? -1 : dr.drafts[1],
                               none || W < 4 ? -1 : dr.drafts[2]};
        const float p3[3] = {none ? 0.0f : rq.dprob[0], none || W < 3 ? 0.0f : rq.dprob[1],
                             none || W < 4 ? 0.0f : rq.dprob[2]};
        const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1], none || W < 4 ? 0.0f : ch[2]};
        ddump.put_round((int32_t) dr.p, T, a, d3, p3, c3, none ? 0 : dr.kept);
        return ddump.whole(e);
    };
    rq.going = rq.poison_at < 0 && rq.max_new > 0;
    if (!rq.going) end(rq);
}

bool ServeLoop::make_window(Request& rq, int T, int first, std::string& e) {
    // the elastic K/V: the window's cells and the drafter's beyond them
    const int64_t p = rq.dr.p;
    if (kvg.on && p + T + 64 > kvg.cells) {
        if (!kvg.ensure(p + T + 64)) {
            e = "the K/V cannot grow: no VRAM is left";
            return false;
        }
        if (!put_positions(rq.session)) {
            e = err;
            return false;
        }
    }
    if (rq.hist_n > 0)   // row t counts what plain decode would have: the state's tokens, then window[0..t]
        lamina::kernels::penalty_rows(rq.consumed.data(), (int64_t) rq.consumed.size(), rq.dr.window.data(), T,
                                      rq.hist_n, hist_rows.h + (size_t) first * kPenaltyWindow);
    tr("window", p, T);
    return true;
}

// (its next window's cells, taken now: another answer of its pass asks for its own after them; an idle session's room
// where the others' have taken it; none: the answer ends as at the context's end)
bool ServeLoop::has_room(Request& rq) {
    const int64_t cells = std::min<int64_t>(rq.dr.p + W, rv.max_context) + 64;
    return !slots.on() || pcache->make_room(rq.session, cells, slots.in_use());
}

/// The routed entries counted so far: those a GPU's VRAM held, all of them, those read over PCIe
struct Entries {
    int64_t hits, all, pcie;
    explicit Entries(const Drive& drive)
        : hits(drive.d.vram_entries()), all(drive.d.routed_entries()), pcie(drive.d.pcie_entries) {}
};

int ServeLoop::turn(Request& rq) {
    if (!take_up(rq)) {
        report(err);
        return 1;
    }
    if (rq.admitted ? rq.stop : in->stop.load()) {   // the client went away
        rq.finish = proto::kFinishCancel;
    } else if (has_room(rq)) {
        const Entries before(drive);
        const DecodeRound::Step s = rq.dr.step(err);
        const Entries after(drive);
        rq.hits += after.hits - before.hits;
        rq.lookups += after.all - before.all;
        rq.pcie += after.pcie - before.pcie;
        return settled(rq, s);
    }
    end(rq);
    return 0;
}

int ServeLoop::settled(Request& rq, DecodeRound::Step s) {
    const DecodeRound& dr = rq.dr;
    rq.decode_ms = lamina::core::ms_since(rq.d0);
    if (s == DecodeRound::Step::Failed) {
        using Fail = DecodeRound::Fail;
        if (dr.fail == Fail::Adapt) report("an adaptive refill failed: " + drive.adapt_err);
        else if ((dr.fail == Fail::Run || dr.fail == Fail::Pool) && drive.d.failed && drive.d.fail)
            report(drive.d.fail);
        else report(err);
        return 1;
    }
    if (s == DecodeRound::Step::Go && dr.produced < rq.max_new) return 0;
    if (s == DecodeRound::Step::Nonfinite) {
        rq.poison_at = dr.nonfinite_at;
        rq.finish = proto::kFinishNonfinite;
    } else if (s == DecodeRound::Step::Eos) {
        rq.finish = proto::kFinishStop;
    } else if (rq.admitted ? rq.stop : in->stop.load()) {
        // max_new (or the context's end) reached where the client stopped too: "cancel", as finish_of has it on
        // the other paths (a stop is looked at a window's start)
        rq.finish = proto::kFinishCancel;
    }
    end(rq);
    return 0;
}

int ServeLoop::shared_turn(std::vector<Request*>& pass) {
    std::stable_sort(pass.begin(), pass.end(), [](const Request* a, const Request* b) { return a->rows > b->rows; });
    std::vector<lamina::core::WindowShare> of;
    std::vector<int32_t> tokens;
    bool ok = put_positions(pass.front()->session) && vram_check(err, false, !drive.lent);
    for (Request* const r : pass) {
        const int first = (int) tokens.size();
        kvg.select(r->session);
        ok = ok && make_window(*r, r->rows, first, err);
        const size_t history = (size_t) first * kPenaltyWindow;
        of.push_back({first, r->rows, r->dr.p, r->session, r->sp, r->hist_n > 0 ? hist_rows.d + history : nullptr,
                      r->hist_n > 0 ? d_hist + history : nullptr, r->hist_n});
        tokens.insert(tokens.end(), r->dr.window.begin(), r->dr.window.begin() + r->rows);
    }
    kvg.select(bank.selected());
    const int T = (int) tokens.size();
    std::vector<int32_t> picks((size_t) T);
    const Entries before(drive);
    if (ok) {
        DecodeRound& any = pass.front()->dr;
        any.fail = any.run_shared(of, tokens.data(), picks.data(), err);
        ok = any.fail == DecodeRound::Fail::None;
    }
    if (!ok) return settled(*pass.front(), pass.front()->dr.close(DecodeRound::Step::Failed, err));
    const Entries after(drive);
    // the drafts a chain can bring into the next pass (TurnSlots::next_pass)
    const int busy = std::min(slots.count([this](const Request& rq) { return is_text(rq); }), W),
              drafts = std::min(o.spec, (W + busy - 1) / busy) - 1;
    placed = nullptr;   // (the drafter's sampling: each answer's in turn)
    std::vector<DecodeRound::Step> steps;
    for (size_t i = 0; i < pass.size(); ++i) {
        Request& rq = *pass[i];
        const auto part = [&](int64_t n) { return n * rq.rows / T; };   // (by its rows)
        rq.hits += part(after.hits - before.hits);
        rq.lookups += part(after.all - before.all);
        rq.pcie += part(after.pcie - before.pcie);
        bank.select_draft(rq.session);
        if (use_dflash) dflash.select(rq.session);
        if (drafter != nullptr) drafter->set_sampling(rq.sp);
        std::copy_n(picks.begin() + of[i].first, rq.rows, rq.dr.outv.begin());
        steps.push_back(rq.dr.settle({rq.rows, of[i].first, (int) i}, drafts, err));
        if (steps.back() == DecodeRound::Step::Failed) return settled(rq, rq.dr.close(steps.back(), err));
    }
    for (size_t i = 0; i < pass.size(); ++i)
        if (const int rc = settled(*pass[i], pass[i]->dr.close(steps[i], err)); rc != 0) return rc;
    return 0;
}

void ServeLoop::end(Request& rq) {
    rq.going = false;
    ver.set_logits_wanted(false);
    if (ddump.on()) {
        prefill.on_final = nullptr;
        ddump.close();
        if (std::string e; !ddump.whole(e)) std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
        if (ddump.overflow > 0)
            std::fprintf(stderr, "lamina serve: --dump-draft-data: %lld values past FP16's range so far\n",
                         (long long) ddump.overflow);
    }
    if (rq.poison_at >= 0) {
        std::fprintf(stderr,
                     "lamina serve: non-finite logits at position %lld: the request ends, and the next "
                     "one reads its prompt from the start\n",
                     (long long) rq.poison_at);
        pcache->poison(rq.session);
    }
}

void ServeLoop::print_tiers(Request& rq) {
    const TierCounters t1 = tier_counters(), &t0 = rq.tiers;
    std::string per_tier;
    for (int t = 0; t < std::max(n_tiers, 1); ++t) {   // the first tier's fields even without one
        const TierCounters::Gpu &a = t0.gpu[t], &b = t1.gpu[t];
        const std::string nm = kTierName[t];
        auto field = [&](const char* key, int64_t v) { per_tier += " " + nm + "_" + key + "=" + std::to_string(v); };
        field("entries", b.entries - a.entries);
        field("experts", b.experts - a.experts);
        field("layers", b.layers - a.layers);
        if (t == 0) per_tier += " second_cpu_layers=" + std::to_string(t1.cpu_layers - t0.cpu_layers);
        field("swaps", b.swaps - a.swaps);
        field("fills", b.fills - a.fills);
        field("dropped", b.dropped - a.dropped);
        field("empty_slots", tiers[(size_t) t].adapt.free_slots());
        field("prefetched", b.prefetched - a.prefetched);
        field("prefetch_used", b.prefetch_used - a.prefetch_used);
        if (drive.power[t].sleep_us > 0) {   // a card's sleep=: the rounds it slept through
            field("rounds", b.rounds - a.rounds);
            field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
            field("sleeps", b.sleeps - a.sleeps);
            // the measure its threshold is held against, the pool's us a layer without the tier: predicted
            // over the request's rounds awake, measured over its rounds asleep (no rounds: no field)
            const int64_t asleep = b.rounds_asleep - a.rounds_asleep, awake = b.rounds - a.rounds - asleep;
            if (awake > 0) field("awake_us", std::llround((b.us_awake - a.us_awake) / (double) awake));
            if (asleep > 0) field("asleep_us", std::llround((b.us_asleep - a.us_asleep) / (double) asleep));
        }
    }
    serve_print("TIERS main_swaps=%lld main_fills=%lld main_dropped=%lld%s deterministic_adapt=%d\n",
                (long long) (t1.main_swaps - t0.main_swaps), (long long) (t1.main_fills - t0.main_fills),
                (long long) (t1.main_dropped - t0.main_dropped), per_tier.c_str(), o.deterministic_adapt ? 1 : 0);
}

void ServeLoop::print_done(Request& rq) {
    print_tiers(rq);
    pcache->shed();
    print_cache();
    lamina::program::print_done({(long long) rq.dr.produced, (size_t) rq.n, rq.prompt_ms, rq.decode_ms, rq.finish,
                                 (long long) rq.draft_accepted, (long long) rq.draft_offered, (size_t) rq.reuse,
                                 (long long) rq.hits, (long long) rq.lookups, (long long) (rq.read_to - rq.reuse),
                                 (long long) rq.pcie});
}

void ServeLoop::rest(Request& rq, const std::string& where) {
    placed = nullptr;
    if (!slots.decoding()) clocks.release_after(o.clocks_hold);
    lamina::program::print_request_line((size_t) rq.read_to, (size_t) rq.reuse, rq.prompt_ms,
                                        (long long) rq.dr.produced, rq.decode_ms, rq.finish, where);
    pcache->touch(rq.session);
    if (pcache->enabled()) pcache->log_summary();
    check_stack_limit(rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d);
    replan_due = replace;
    profile_dirty = true;
}

void ServeLoop::answer(Request& rq) {
    print_done(rq);
    rest(rq, "");
    pcache->spare();   // (the next run's checkpoint buffers, pinned, after the answer)
}

void ServeLoop::admit(std::unique_ptr<Request> r) {
    print_done(*r);
    print_admitted(r->slot, r->going);
    pcache->spare();
    r->admitted = true;
    const Request& in_slot = slots.put(std::move(r));
    if (!in_slot.going) slot_ended(in_slot.slot);
}

void ServeLoop::slot_ended(int slot) {
    const std::unique_ptr<Request> r = slots.take(slot);
    rest(*r, "; slot " + std::to_string(r->slot) + ", session " + std::to_string(r->session));
    if (reading) return;   // (its checkpoints may still be on their way into the cache's buffers)
    pcache->shed();
    pcache->spare();
}

bool ServeLoop::slot_turn() {
    in->take_slot_stops([this](int slot) { slots.stop(slot); });
    const auto text = [this](const Request& rq) { return is_text(rq); };
    std::vector<Request*> next;
    if (ver.shares() && !ddump.on() && slots.count(text) > 1) {
        next = slots.next_pass(
            W, slots.count(),
            [&](Request& rq, int most, int chain) {
                kvg.select(rq.session);
                rq.rows = !rq.stop && has_room(rq) ? rq.dr.propose(most, chain) : 0;
                return rq.rows;
            },
            text);
        kvg.select(bank.selected());
        // (an answer about pictures has positions of its own: a window alone, after the pass)
        for (Request* const r : slots.those([&](const Request& rq) { return !text(rq); })) next.push_back(r);
    } else if (Request* const r = slots.next()) {
        next.push_back(r);
    }
    std::vector<Request*> together;
    std::copy_if(next.begin(), next.end(), std::back_inserter(together), [](const Request* r) { return r->rows > 0; });
    const bool shared = together.size() > 1;
    if (shared && shared_turn(together) != 0) throw Failed{};
    for (Request* const r : next) {
        const bool passed = shared && std::exchange(r->rows, 0) > 0;
        if (!passed && turn(*r) != 0) throw Failed{};
        if (r->going) continue;
        print_slot_done(r->slot, r->dr.produced, r->finish, r->decode_ms, r->draft_accepted, r->draft_offered);
        slot_ended(r->slot);
    }
    return !next.empty();
}

}   // namespace lamina::program
