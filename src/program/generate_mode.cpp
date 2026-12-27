// src/program/generate_mode.cpp - Flash-Next's generate mode (generate_mode.hpp): the prompt, the decode, the report.

#include "generate_mode.hpp"

#include "decode_round.hpp"

#include "lamina/core/hash.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

namespace lamina::program {

int GenerateMode::run() {
    if (const int rc = prompt(); rc != 0) return rc;
    if (o.max_new > 0)
        if (const int rc = decode(); rc != 0) return rc;
    report();
    return 0;
}

/// The buffers for a prompt of n_batched tokens, the drafter's part of them; false: err
bool GenerateMode::take_buffers(int64_t n_batched) {
    // the DFlash2 drafter's rows before the buffers are sized: a split's later stages hold those of their layers
    if (!rv.dflash.empty()) prefill.taps = &dflash.prompt_taps();
    if (!pp.setup(o, rv, eng.prompt_inputs(), err) || !pp.take_for(n_batched, n_batched, err)) return false;
    if (pbuf.lend || pbuf.lend2)
        std::fprintf(stderr,
                     "lamina: prompt path borrows %lld cache slots (%.2f GiB), %lld (%.2f GiB) on the "
                     "second GPU\n",
                     (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / kGiB, (long long) pbuf.loan2.slots(),
                     (double) pbuf.loan2.bytes() / kGiB);
    else std::fprintf(stderr, "lamina: prompt path allocates its own buffers (no cache slots to borrow)\n");
    if (!rv.mtp.empty()) {
        if (!mtp.bind(wt, native_embed, &native_head, nullptr, err)) return false;
        prefill.draft = &mtp;   // cell i pairs R_i with the token at i + 1 (every such token is in the prompt)
    }
    prefill.profile = o.prefill_profile;
    if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
    return true;
}

/// The prompt's first n_batched tokens read; false: err
bool GenerateMode::read_batched(int64_t n_batched) {
    const int64_t chunk = pp.chunk;
    const bool split_on = !pbuf.split_regions.empty();
    // LAMINA_PREFILL_CUT=n (tests): the prompt in two runs split at position n, as a follow-up turn continues a
    // cached prefix (the split's second stage copies that prefix's state in)
    const char* cut_env = std::getenv("LAMINA_PREFILL_CUT");
    const int64_t cut =
        cut_env != nullptr ? std::min<int64_t>(std::max<int64_t>(std::atoll(cut_env), 0), n_batched) : 0;
    int64_t run_at = 0, run_chunks = 0;   // --second-gpu-clocks: held from the prompt's last chunk on
    prefill.should_stop = [&] {
        if (pbuf.helping || (split_on && pbuf.mid) || run_at + run_chunks++ * chunk >= n_batched - chunk) clocks.hold();
        return false;
    };
    for (int64_t a = 0; a < n_batched;) {
        const int64_t b = a < cut ? cut : n_batched;
        run_at = a;
        run_chunks = 0;
        if ((split_on && !psplit.begin(pbuf.split_regions, chunk, a, n_batched, false, err)) ||
            !prefill.run(o.tokens.data() + a, b - a, a, err) || (split_on && !psplit.finish(err)))
            return false;
        a = b;
    }
    prefill.should_stop = nullptr;
    return rv.dflash.empty() || dflash.inject_prompt(n_batched, err);
}

/// The lent slots refilled from the arena and given back to the decode tiers; false: err
bool GenerateMode::give_back() {
    const size_t n_lent[3] = {pbuf.loan.lent.size(), pbuf.loan2.lent.size(), pbuf.loan3.lent.size()};
    const Clock::time_point tr = Clock::now();
    const bool through_tiers = pp.through_tiers();
    if (!pp.give_back(err)) {
        err = "refilling a lent slot failed: " + err;
        return false;
    }
    if (n_lent[0] + n_lent[1] + n_lent[2] > 0) {
        char third[48] = "";   // (the tier after the first: PromptBuffers::loan3)
        if (n_tiers >= 2) std::snprintf(third, sizeof third, ", %zu on the %s", n_lent[2], kTierName[1]);
        std::fprintf(stderr, "lamina: lent slots %s (%zu, %zu on the second GPU%s) in %.1f ms\n",
                     through_tiers ? "given back to the tiers" : "refilled", n_lent[0], n_lent[1], third,
                     core::ms_since(tr));
    }
    return true;
}

void GenerateMode::print_prompt() {
    const bool split_on = !pbuf.split_regions.empty();
    const lamina::prefill::PrefillStats& ps = prefill.stats();
    std::fprintf(stderr,
                 "lamina: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                 "streamed %lld (%lld ahead), host %.1f ms, resident %lld; PLE %.1f ms\n",
                 (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                 ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                 (long long) ps.experts_prefetched, ps.ms_experts_host, (long long) ps.experts_resident, ps.ms_ple);
    if (pbuf.offload != nullptr)
        std::fprintf(stderr,
                     "lamina: prefill on the second GPU: experts streamed %lld (%lld ahead), "
                     "resident %lld; %.1f ms queuing, %.1f ms GPU\n",
                     (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                     (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
    if (pbuf.helping)
        std::fprintf(stderr, "lamina: prefill on the %s GPU: resident %lld; %.1f ms queuing, %.1f ms GPU\n",
                     kTierName[1], (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
    if (split_on) {
        const lamina::prefill::PrefillStats& s2 = psplit.stats();
        std::fprintf(stderr,
                     "lamina: prefill split at layer %lld: the second stage %.1f ms (its experts "
                     "streamed %lld (%lld ahead), resident %lld, host %.1f ms), the first waited %.1f ms to "
                     "hand a chunk on, the end %.1f ms, the state's copy in %.1f ms\n",
                     (long long) psplit.at(), s2.ms_total, (long long) s2.experts_streamed,
                     (long long) s2.experts_prefetched, (long long) s2.experts_resident, s2.ms_experts_host,
                     psplit.ms_first_waited, psplit.ms_finish, psplit.ms_copy_in);
        if (pbuf.mid) {
            const lamina::prefill::PrefillStats& s3 = psplit.stats(1);
            std::fprintf(stderr,
                         "lamina: prefill split at layer %lld: the third stage %.1f ms (its experts streamed "
                         "%lld (%lld ahead), resident %lld, host %.1f ms); the second stage's share on the "
                         "second GPU: experts streamed %lld (%lld ahead), resident %lld; %.1f ms queuing, "
                         "%.1f ms GPU\n",
                         (long long) psplit.at(1), s3.ms_total, (long long) s3.experts_streamed,
                         (long long) s3.experts_prefetched, (long long) s3.experts_resident, s3.ms_experts_host,
                         (long long) pbuf.offload_mid.experts_streamed, (long long) pbuf.offload_mid.experts_prefetched,
                         (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                         pbuf.offload_mid.ms_gpu);
        }
    }
    if (o.prefill_profile) {
        const int n_st = split_on ? 1 + psplit.stages() : 1;
        for (int st = 0; st < n_st; ++st)
            print_sections(st == 0   ? ""
                           : st == 1 ? " (the second stage)"
                                     : " (the third stage)",
                           st == 0 ? ps : psplit.stats(st - 1), nullptr);
    }
}

int GenerateMode::prompt() {
    if (rv.prefill_chunk <= 0 || n_prompt <= 1) return 0;
    const int64_t n_batched = n_prompt - 1;
    if (!take_buffers(n_batched)) return failed(err);
    const Clock::time_point t0 = Clock::now();
    if (!read_batched(n_batched) || !give_back()) return failed(err);
    prefill_ms += core::ms_since(t0);
    pos_start = n_batched;
    tok = o.tokens[(size_t) pos_start];
    // the PLE window of the token path: the two tokens before `pos_start`
    ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
    ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
    print_prompt();
    return 0;
}

/// --spec-follow's token ids; false: the file cannot be read
static bool read_ids(const std::string& path, std::vector<int64_t>& ids) {
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string e;
    return (bool) in && parse_i64_list(text.c_str(), ids, e);
}

/// The verifier and the drafter ready, every window's graph captured before the decode's clock runs; false: err
bool GenerateMode::start_windows(lamina::core::Verifier& ver, lamina::core::Drafter* drafter) {
    if (!eng.make_verifier(ver)) return false;
    ver.set_logits_wanted(!o.window_logits.empty());
    if (o.temperature > 0.0) {   // a sampled run: its windows draw as a request with these settings does
        lamina::program::Sampling run_smp;
        run_smp.temperature = (float) o.temperature;
        run_smp.top_p = (float) o.top_p;
        run_smp.top_k = o.top_k;
        run_smp.min_p = (float) o.min_p;
        run_smp.seed = o.seed;
        const lamina::kernels::SamplerParams sp = lamina::program::sampler_params(run_smp);
        ver.set_sampling(sp);
        if (drafter != nullptr) drafter->set_sampling(sp);
    }
    mem_mark("the verifier and the drafter's binding");
    ver.set_host_rows(!o.window_hashes.empty());
    eng.hook_verifier(ver);
    return ver.capture_all(err) && (drafter == nullptr || drafter->capture_all(err));
}

/// --window-hashes' and --window-logits' files
struct GenerateMode::WindowLogs {
    OwnedFile hashes, logits;
    std::vector<float> rows;   ///< the window's logits, where they are logged

    static bool open(const std::string& path, OwnedFile& f) {
        if (path.empty()) return true;
        f.reset(std::fopen(path.c_str(), "w"));
        if (f == nullptr) std::fprintf(stderr, "lamina: cannot write %s\n", path.c_str());
        return f != nullptr;
    }
    /// A window's line: FNV-1a over its final residual rows (`floats` a row), its tokens
    void put_hash(const float* residual, size_t floats, int64_t round, const DecodeRound& dr, int T) const {
        const uint64_t h = core::fnv1a(residual, (size_t) T * floats * sizeof(float));
        std::fprintf(hashes.get(), "%lld %lld %d %016llx", (long long) round, (long long) dr.p, T,
                     (unsigned long long) h);
        for (int i = 0; i < T; ++i) std::fprintf(hashes.get(), " %d", (int) dr.outv[(size_t) i]);
        std::fprintf(hashes.get(), "\n");
    }
    /// Generated token k's line, from row i of the window
    void put_logits(int64_t k, int32_t emitted, int i, int64_t n_vocab) const {
        constexpr int kLogged = 64;
        std::fprintf(logits.get(), "%lld %d", (long long) k, (int) emitted);
        for (const auto& [id, lp] : top_logprobs(rows.data() + (size_t) i * (size_t) n_vocab, n_vocab, kLogged))
            std::fprintf(logits.get(), " %d:%.6f", (int) id, lp);
        std::fprintf(logits.get(), "\n");
    }
};

/// What a decode counts, and the readings it started from
struct GenerateMode::DecodeCounts {
    std::vector<int64_t> windows, accepted;   ///< rounds by the window's rows, by the drafts accepted
    int64_t rounds = 0, drafts = 0, drafts_ok = 0;
    int64_t lookup_rounds = 0, lookup_drafts = 0, lookup_ok = 0;
    int64_t follow_differ = 0, follow_emitted = 0;
    int64_t pcie0 = 0, misses0 = 0, entries0 = 0;
    double pool_ms0 = 0;
    uint32_t sleeps0 = 0;
};

int GenerateMode::decode() {
    std::vector<int64_t> follow;
    if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow))
        return refused("cannot read --spec-follow " + o.spec_follow);
    // --spec-follow: the run ends with the continuation
    const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
    if (thits.d_res == nullptr)
        return refused(
            "--spec needs the device residency table (--expert-profile, --expert-cache and the token graph)");
    mem_mark("the head and the prompt path");
    lamina::core::Verifier ver;
    lamina::core::Drafter* const drafter = eng.drafter();
    if (!start_windows(ver, drafter)) return failed(err);
    if (rv.prefill_chunk > 0 && n_prompt > 1) add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
    const size_t W = (size_t) o.max_window();
    WindowLogs logs;
    if (!WindowLogs::open(o.window_hashes, logs.hashes) || !WindowLogs::open(o.window_logits, logs.logits)) return 1;
    if (logs.logits != nullptr) logs.rows.resize(W * (size_t) n_vocab);
    DecodeCounts c;
    c.windows.assign(W + 1, 0);
    c.accepted.assign(W, 0);
    c.pcie0 = drive.d.pcie_experts;
    c.pool_ms0 = drive.cpu_ms;
    c.misses0 = drive.d.multi_misses;
    c.entries0 = drive.d.multi_entries;
    c.sleeps0 = pool.sleeps();
    clocks.hold();
    // prompt lookup: the text so far, the prompt and then each emitted token
    lamina::spec::SuffixDrafter lookup =
        lamina::spec::SuffixDrafter::for_context(o.spec_lookup, o.spec_lookup > 0 ? n_prompt + max_new : 0);
    if (o.spec_lookup > 0)
        for (int64_t t : o.tokens) lookup.append((int32_t) t);
    DecodeRound dr(ver, drafter, drive, lookup, c.rounds, o, rv.eos_ids, rv.max_context, rv.adapt_every);
    if (o.stats) drive.d.routed.assign((size_t) (g.n_layers * g.n_expert), 0);
    // the first window is the last prompt token alone (it produces the first generated token and the MTP's first
    // cell); without a draft layer the windows are --spec wide, their drafts zeros (a measurement arm); at the
    // context's end the rows that fit
    dr.begin(pos_start, (int32_t) tok, max_new,
             {.bare_T = o.spec, .clamp = true, .eos = o.stop_eos, .min_p = (float) o.spec_min_p});
    std::vector<uint8_t> differs(W, 0);   // the window's rows whose token is not the continuation's
    dr.before_run = [&](int T, std::string&) {
        ++c.windows[(size_t) T];
        return true;
    };
    dr.after_run = [&](int T, std::string& e) {
        if (logs.logits != nullptr && !ver.copy_logits(T, logs.rows.data(), e)) return false;
        if (logs.hashes != nullptr) logs.put_hash(ver.final_R_host(), (size_t) (g.hc * g.n_embd), c.rounds, dr, T);
        const size_t k0 = produced.size();   // (--spec-follow: the continuation stands in for the argmax)
        for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
            const int32_t want = (int32_t) follow[k0 + (size_t) i];
            differs[(size_t) i] = dr.outv[(size_t) i] != want;
            dr.outv[(size_t) i] = want;
        }
        return true;
    };
    dr.on_accept = [&](int, int a) {
        if (dr.lk > 0) {
            ++c.lookup_rounds;
            c.lookup_drafts += dr.lk;
            c.lookup_ok += a;
        }
        if (dr.first_window) ttft_ms = core::ms_since(t_start);
    };
    dr.on_commit = [&](int T, int a) {
        c.drafts += T - 1;
        c.drafts_ok += a;
        ++c.accepted[(size_t) a];
    };
    dr.on_token = [&](int i, int32_t t) {
        if (logs.logits != nullptr) logs.put_logits((int64_t) produced.size(), t, i, n_vocab);
        produced.push_back(t);
        if (!follow.empty()) {
            c.follow_differ += differs[(size_t) i];
            ++c.follow_emitted;
        }
    };
    while ((int64_t) produced.size() < max_new) {
        const Clock::time_point t0 = Clock::now();
        const DecodeRound::Step s = dr.step(err);
        if (s == DecodeRound::Step::Failed) {
            if (dr.fail != DecodeRound::Fail::Pool)
                return failed(dr.fail == DecodeRound::Fail::Adapt ? adapt_err : err);
            return failed("the expert pool failed at layer " + std::to_string(drive.d.fail_layer) + " expert " +
                          std::to_string(drive.d.fail_expert) + ": " + (drive.d.fail ? drive.d.fail : "(no message)"));
        }
        total_ms += core::ms_since(t0);
        if (s != DecodeRound::Step::Go) break;   // (an end of turn)
        if (c.rounds % 64 == 0)
            std::fprintf(stderr, "lamina: position %lld, %lld tokens, %lld rounds\n", (long long) dr.p,
                         (long long) produced.size(), (long long) c.rounds);
    }
    print_decode(c, ver, drafter);
    drive.d.host_res = host_res.data();   // the verifier's snapshot goes with it
    return 0;
}

/// The decode's lines of the report
void GenerateMode::print_decode(const DecodeCounts& c, lamina::core::Verifier& ver,
                                const lamina::core::Drafter* drafter) {
    serve_print("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n", "speculation",
                (long long) c.rounds, o.spec, (long long) c.drafts_ok, (long long) c.drafts,
                c.drafts > 0 ? (double) c.drafts_ok / (double) c.drafts : 0.0,
                c.rounds > 0 ? (double) (c.drafts_ok + c.rounds) / (double) c.rounds : 0.0);
    if (c.follow_emitted > 0)
        serve_print("%-24s %lld of %lld emitted tokens differ from the %s\n", "follow", (long long) c.follow_differ,
                    (long long) c.follow_emitted, o.temperature > 0.0 ? "draw" : "argmax");
    if (o.spec_min_p > 0.0) {
        serve_print("%-24s", "window sizes");
        for (size_t i = 1; i < c.windows.size(); ++i) serve_print(" T%zu:%lld", i, (long long) c.windows[i]);
        serve_print("  (min draft probability %.2f)\n", o.spec_min_p);
    }
    serve_print("%-24s", "accepted per round");
    for (size_t i = 0; i < c.accepted.size(); ++i) serve_print(" %zu:%lld", i, (long long) c.accepted[i]);
    serve_print("\n");
    if (o.spec_lookup > 0)
        serve_print("%-24s %lld windows of its drafts, %lld of %lld accepted\n", "prompt lookup",
                    (long long) c.lookup_rounds, (long long) c.lookup_ok, (long long) c.lookup_drafts);
    if (c.rounds > 0)
        serve_print("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                    "distinct / %.2f routed per layer\n",
                    "verify window", ver.ms_wait / c.rounds, ver.ms_pool / c.rounds, ver.ms_host / c.rounds,
                    ver.ms_commit / c.rounds,
                    (double) (drive.d.multi_misses - c.misses0) / (double) (c.rounds * g.n_layers),
                    (double) (drive.d.multi_entries - c.entries0) / (double) (c.rounds * g.n_layers));
    if (c.rounds > 0)
        serve_print("%-24s gate/up %.3f  quantize %.3f  down %.3f  fused %.3f ms/round; %.1f GB/s over the rows "
                    "phases; CPU pool call %.3f ms/round; %u worker sleeps; %lld thread moves\n",
                    "pool multi", pool.ms_multi_gu / c.rounds, pool.ms_multi_q / c.rounds,
                    pool.ms_multi_down / c.rounds, pool.ms_multi_fused / c.rounds,
                    (double) pool.multi_bytes / 1e6 /
                        std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down + pool.ms_multi_fused),
                    (drive.cpu_ms - c.pool_ms0) / c.rounds, pool.sleeps() - c.sleeps0, (long long) placement.moves);
    if (c.rounds > 0)
        serve_print("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                    drive.d.ms_plan / c.rounds, drive.d.ms_actq / c.rounds, drive.d.ms_jobs / c.rounds,
                    drive.d.ms_run / c.rounds);
    ver.print_profile();
    if (c.rounds > 0 && !drive.d.usage.empty())
        serve_print("%-24s %lld experts swapped in and %lld into empty slots (every %d rounds, %.3f ms/round), "
                    "%lld moves dropped; %.1f MB/round copied\n",
                    "adaptive tier", (long long) tier.swaps, (long long) tier.fills, rv.adapt_every, tier.ms / c.rounds,
                    (long long) tier.dropped, (double) tier.sent_bytes / 1e6 / (double) c.rounds);
    for (int i = 0; c.rounds > 0 && i < n_tiers; ++i) print_tier(i, c.rounds, ver);
    if (c.rounds > 0 && !drive.d.routed.empty()) print_concentration();
    if (c.rounds > 0 && drive.d.pcie_num > 0)
        serve_print("%-24s %.2f distinct experts per layer read over PCIe (share %d/%d of the misses)\n",
                    "pcie experts", (double) (drive.d.pcie_experts - c.pcie0) / (double) (c.rounds * g.n_layers),
                    drive.d.pcie_num, lamina::core::kPcieShareOne);
    if (drafter != nullptr && drafter->rounds > 0)
        serve_print("%-24s %.3f ms/round drafting (%lld rounds), %.0f MiB of VRAM\n",
                    rv.dflash.empty() ? "mtp" : "dflash", drafter->ms_draft / (double) drafter->rounds,
                    (long long) drafter->rounds, (double) drafter->vram_bytes() / kMiB);
}

/// GPU tier t's: the layers left to the CPU and the predictions are all tiers'
void GenerateMode::print_tier(int t, int64_t rounds, const lamina::core::Verifier& ver) {
    const lamina::core::TierGpu& gp = tiers[(size_t) t].gpu;
    const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
    serve_print("%-24s %.2f routed entries and %.2f experts per round in %.2f layers (%.2f left to the CPU), "
                "its rows after the CPU's in %.2f layers, %.3f ms/round; %lld experts swapped in and %lld into "
                "empty slots (%lld still empty, %lld moves dropped; its copies between windows, %.2f ms, at "
                "%.1f GB/s); %.2f experts per round prefetched, %.2f of them used (%.3f ms/round of host "
                "time, %lld predictions waited for)\n",
                (std::string(kTierName[t]) + " GPU").c_str(), (double) gp.entries_done / (double) rounds,
                (double) gp.experts / (double) rounds, (double) gp.layers / (double) rounds,
                (double) drive.d.tier_skipped / (double) rounds, (double) ver.late2[t] / (double) rounds,
                ver.ms_late2[t] / (double) rounds, (long long) ad.swaps, (long long) ad.fills,
                (long long) ad.free_slots(), (long long) ad.dropped, drive.gap_ms, ad.copy_rate() / 1e6,
                (double) gp.prefetch_copied / (double) rounds, (double) gp.prefetch_used / (double) rounds,
                ver.ms_predict / (double) rounds, (long long) ver.predict_late);
    if (const Drive::TierPower& pw = drive.power[t]; pw.sleep_us > 0)
        serve_print("%-24s asleep in %lld of %lld rounds, %lld sleeps (below %.0f us a layer of the pool without "
                    "it: %.0f predicted over the rounds awake, %.0f measured over the rounds asleep; %.1f of "
                    "its experts a round left to others)\n",
                    (std::string(kTierName[t]) + " GPU").c_str(), (long long) pw.rounds_asleep, (long long) pw.rounds,
                    (long long) pw.sleeps, pw.sleep_us,
                    pw.us_awake / (double) std::max<int64_t>(1, pw.rounds - pw.rounds_asleep),
                    pw.us_asleep / (double) std::max<int64_t>(1, pw.rounds_asleep),
                    (double) drive.d.tiers[t].slept / (double) rounds);
}

/// The share of the routed entries the N most-routed experts of this run take
void GenerateMode::print_concentration() {
    std::vector<uint32_t> c = drive.d.routed;
    std::sort(c.begin(), c.end(), std::greater<uint32_t>());
    double total = 0;
    for (uint32_t v : c) total += v;
    serve_print("%-24s", "routing concentration");
    double acc = 0;
    size_t at = 0;
    for (size_t n : {1000, 2000, 4000, 6000, 8000, 10000, 12000, 16000, 20000}) {
        for (; at < n && at < c.size(); ++at) acc += c[at];
        serve_print(" %zu:%.3f", n, total > 0 ? acc / total : 0.0);
    }
    serve_print("  (top-N experts' share of %.0f routed entries)\n", total);
}

void GenerateMode::report() {
    if (routing != nullptr) {
        routing.reset();
        drive.routing = nullptr;
        serve_print("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped", o.dump_routing.c_str(),
                    (long long) drive.records);
    }

    const int64_t decoded = (int64_t) produced.size();
    serve_print("prompt  :");
    for (int64_t t : o.tokens) serve_print(" %lld", (long long) t);
    serve_print("\noutput  :");
    for (int64_t t : produced) serve_print(" %lld", (long long) t);
    serve_print("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);

    if (o.stats) {
        serve_print("%-24s %.3f ms/token (wall clock)\n", "  per token", decode_ms);
        if (const std::string io = ple_table.io_report(); !io.empty()) serve_print("  %s\n", io.c_str());
        // over the positions the pool ran on, not the decoded tokens: drive_pool_multi runs once a layer of a
        // window, the prompt's windows too
        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        serve_print("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n", "  the CPU expert pool",
                    pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0, (long long) g.n_layers, pool_positions,
                    (long long) drive.calls);
        // and the pool's own share of it: its phases and the host's work between them
        if (pool_positions > 0.0)
            serve_print("%-24s   drain %.3f  ms/token\n", "  pool phases", pool.drain_ms() / pool_positions);
        serve_print("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        // the run's routed entries a GPU's VRAM held (the main GPU's cache, the tiers'), of all of them (a DONE's hits
        // and lookups)
        if (rv.expert_cache > 0) {
            const int64_t hits = drive.d.vram_entries(), look = drive.d.routed_entries();
            serve_print("%-24s %lld of %lld = %.4f\n", "  expert-cache hits", (long long) hits, (long long) look,
                        look > 0 ? (double) hits / (double) look : 0.0);
        }
    }

    check_stack_limit(rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d);
}

}   // namespace lamina::program
