// include/lamina/program/split_serve.hpp - what the engine paths that split their layers over GPUs (Gemma 4, NemoChonk)
// share beyond their forwards: the layer split's command line (SplitArgs), an answer's windows (Answer), the
// conversation cache over the engine's sessions (SplitCache) and the engine protocol's loop with its batch slots
// (SplitServe). Header-only: templates over the path's Engine, which provides
//   kFamily, kWindow (a decode or verify window's rows), kRewind (cells its state goes back without a checkpoint),
//   kDrafts (it verifies windows of drafts: window(), whose rows' logits stay, and keep_rows(); its drafter's chain
//   draft(), none without one), kShares (a window's rows can be several sessions': window() of their SessionRows, where
//   shares()), kOverlaps (such windows in two parts, window_ahead() and window_end(), where overlaps()),
//   kPictures (it reads pictures: vision, img), kWholePictures (a picture's rows in one forward: they see each other);
//   m (its Model: g.n_vocab, end_ids, image_pad), ctx, tmax, ram, pos, seq, st, logits, sampler, drafts, logits_held,
//   held_logits, end_logits;
//   reset(), feed(), host_logits(), pick_next(), step(), state_bytes(), state_out(), state_in(), states_copy() (the
//   state's copy queued on the cards' streams, not waited for: the end of it), kv_bytes() and kv_range() (a card's
//   share too: SplitCache's park in VRAM), kv_pack(); n_cards(), use_card() and free_vram()
//   (lamina/core/split_cards.hpp); session, n_sessions(), select() and session_of() (lamina/core/sessions.hpp).
#pragma once

#include "lamina/artifact/model_family.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/kv_spans.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/ram_experts.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/sessions.hpp"
#include "lamina/core/shared_pass.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/core/warm_up.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/encoder_loan.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/passes.hpp"
#include "lamina/program/ram_flags.hpp"
#include "lamina/program/read_share.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "lamina/spec/accept_drafts.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

// ------------------------------------------------------------------------------------------------ the command line
/// A layer split's flags: the context, the GPUs (CUDA ordinals, the model's first: the family switch's --gpu cards;
/// none: the current one), the layers each takes (none: the fewest that hold the model, each its share), the VRAM each
/// leaves free (the first's --vram-reserve-mib, else its --stage-reserve-mib, else its default), the clocks each is
/// locked at while a request runs (--stage-clocks: its card's clocks=, none by default) and how long after it, and
/// the warm-up after a pause (--warm-ms), the batch slots' sessions (--batch), parked conversations kept on the cards
/// (--park-vram), who runs the experts
/// the cards do not hold (--ram-experts, --pool-workers), whether those they hold follow the text (--ram-moves) and
/// whether a prompt's others may stream (--ram-stream)
struct SplitArgs {
    /// a lock's seconds past a request: a follow-up finds the cards' clocks up
    static constexpr double kClocksHold = 1.0;
    int64_t max_ctx = 0;   // (0: what the free VRAM holds, up to the trained context)
    std::optional<uint64_t> reserve;
    std::vector<int> stage_gpus, layer_split;
    std::vector<std::optional<uint64_t>> stage_reserve;
    std::vector<std::string> stage_clocks;   // ("": the driver's clocks)
    double clocks_hold = kClocksHold;
    int warm_ms = lamina::core::WarmUp::kDefaultMs;
    int sessions = 1;
    bool park_vram = true;
    lamina::core::RamOptions ram;

    /// flag `a` read (its value by next()), or false for another
    template <class Next> bool parse(const std::string& a, Next next) {
        if (a == "--max-context") max_ctx = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--vram-reserve-mib") reserve = (uint64_t) std::max(0, std::atoi(next())) << 20;
        else if (a == "--stage-gpus") stage_gpus = number_list_flag(a, next());
        else if (a == "--layer-split") layer_split = number_list_flag(a, next());
        else if (a == "--stage-reserve-mib") stage_reserve = mib_list_flag(a, next());
        else if (a == "--stage-clocks") stage_clocks = clocks_list(next());
        else if (a == "--clocks-hold") clocks_hold = seconds_flag(a, next());
        else if (a == "--warm-ms") warm_ms = std::max(0, std::atoi(next()));
        else if (a == "--batch" || a == "--slots") sessions = lamina::core::session_count(next());
        else if (a == "--park-vram") park_vram = std::atoi(next()) != 0;
        else return parse_ram_flag(ram, a, next);
        return true;
    }
    /// The locks of the cards the plan took (`devs`, by stage) that --stage-clocks gives one, in `gc` (each tried
    /// once now: one the driver refuses leaves its card at the driver's clocks, said on the console).  A card that
    /// runs part of each token clocks down between its parts without one.
    void add_clocks(lamina::core::GpuClocks& gc, const std::vector<int>& devs) const {
        for (const int d : devs) {
            const auto at = std::find(stage_gpus.begin(), stage_gpus.end(), d);
            const size_t i = stage_gpus.empty() ? 0 : (size_t) (at - stage_gpus.begin());
            if (i >= stage_clocks.size() || stage_clocks[i].empty()) continue;
            std::string why;
            if (!gc.add(d, stage_clocks[i], why))
                std::fprintf(stderr, "lamina: --stage-clocks: %s: GPU %d keeps the driver's clocks\n", why.c_str(), d);
        }
    }
    /// The warm-up of the split's cards (`devs`) whose clocks `gc` leaves to the driver, in `w`: each card works a part
    /// of every token, too little to bring its clocks up after a pause (an RTX 3090 may stay at half its memory clock
    /// through a whole answer).  One card alone brings its own up by its work: none then.
    void add_warm_up(lamina::core::WarmUp& w, const std::vector<int>& devs, const lamina::core::GpuClocks& gc) const {
        if (devs.size() < 2) return;
        std::vector<int> free;
        for (const int d : devs)
            if (!gc.locks(d)) free.push_back(d);
        w.init(free, warm_ms);
    }
    /// where the layers go, the plan keeping room for prompt chunks of `chunk` rows (`ram_chunk`: Placement's)
    lamina::core::Placement placement(int chunk, int ram_chunk) const {
        lamina::core::Placement where;
        where.devs = stage_gpus;
        if (where.devs.empty()) {
            int dev = 0;
            LAMINA_CK(cudaGetDevice(&dev));
            where.devs = {dev};
        }
        for (size_t i = 0; i < where.devs.size(); ++i) {
            const std::optional<uint64_t> r = i == 0 && reserve          ? reserve
                                              : i < stage_reserve.size() ? stage_reserve[i]
                                                                         : std::nullopt;
            where.reserve.push_back((r ? *r : lamina::core::gpu_default_reserve(where.devs[i])) +
                                    lamina::core::loan_keep(where.devs[i]));
            where.speed.push_back(lamina::core::gpu_speed(where.devs[i]));
        }
        where.split = layer_split;
        where.ctx = max_ctx;
        where.sessions = sessions;
        where.chunk = chunk;
        where.ram_chunk = ram_chunk;
        where.ram_stream = ram.stream;
        return where;
    }
};

/// The drafts' flags beside the drafter's own: prompt lookup's shortest match (--spec-lookup, 0: none) and the
/// drafter's floor (--spec-min-p: its chain ends where the drafts' joint probability under its head falls below it)
struct DraftArgs {
    static constexpr int kLookupMin = 16;   // (matches of 8 tokens drafted wrongly on thinking text, of 16 never)
    int lookup = kLookupMin;
    template <class Next> bool parse(const std::string& a, Next next) {
        if (a == "--spec-lookup") lookup = std::max(0, std::atoi(next()));
        else return false;
        return true;
    }
};

/// Prompt lookup (lamina/spec/suffix_drafter.hpp): where the text's last N tokens or more occurred before, the tokens
/// that followed them there are a window's drafts
struct Lookup {
    std::optional<lamina::spec::SuffixDrafter> sfx;   // (none: off)
    size_t ok = 0;                                    // its history is the state's tokens, the first `ok` of them right
    Lookup(int min_match, int64_t ctx) {
        if (min_match > 0) sfx.emplace(lamina::spec::SuffixDrafter::for_context(min_match, ctx));
    }
    /// Up to n drafts after x, which follows `seq` (the state's tokens)
    std::vector<int32_t> propose(const std::vector<int32_t>& seq, int32_t x, int n) {
        std::vector<int32_t> out((size_t) n);
        out.resize((size_t) std::max(0, sfx->propose_after(seq.data(), seq.size(), ok, x, n, out.data())));
        return out;
    }
    /// The state's tokens are another text from `from` on (a request's start)
    void rewound(size_t from) { ok = std::min(ok, from); }
    /// This, or null where it is off
    Lookup* used() { return sfx ? this : nullptr; }
};

// ------------------------------------------------------------------------------------------------ an answer
struct Answered {
    long long windows = 0, offered = 0, kept = 0;
    long long looked = 0;   // windows of the prompt lookup's drafts
    bool nonfinite = false;
};
/// The request line's note of the windows the prompt lookup drafted ("" for none)
inline std::string looked_tail(long long looked) {
    return looked > 0 ? " (" + std::to_string(looked) + " windows from the prompt lookup)" : std::string();
}
/// A window's drafts after x, `room` at most: the lookup's where it has at least as many as the drafter's chain may
/// give, `chain` (the drafter reads x alone then: draft(x, 0)), else the chain's
template <class E>
std::vector<int32_t> window_drafts(E& e, int32_t x, int room, int chain, int n_drafts, Lookup* lookup, Answered& a) {
    if (lookup != nullptr && room > 0) {
        std::vector<int32_t> d = lookup->propose(e.seq, x, room);
        if (!d.empty() && (int) d.size() >= chain) {
            if (n_drafts > 0) (void) e.draft(x, 0);
            ++a.looked;
            return d;
        }
    }
    return n_drafts > 0 ? e.draft(x, chain) : std::vector<int32_t>();
}
/// An answer's tokens after a prompt, a window at a time, up to `max_new`: each appended to the penalties' history (the
/// drafts' tail too) and passed to emit(t, row), its logits' row (false: the answer ends after it).  A turn is a window
/// of drafts (window_drafts) by the chain `sp` where the engine drafts (n_drafts > 0) or the lookup (null: none) has
/// drafts, else a forward of a token (forced[i] through the model in the i-th token's place where given), the next
/// token pick(history); a non-finite pick ends it.  A window whose rows share a forward with other answers': propose(),
/// queue() after the forward, then settle().
template <class E> class Answer {
public:
    Answer(E& e, long long max_new, int n_drafts, Lookup* lookup, const lamina::kernels::SamplerParams& sp,
           std::vector<int32_t> hist, std::vector<int32_t> forced = {})
        : e_(e), max_new_(max_new), n_drafts_(n_drafts), lookup_(lookup), sp_(sp), hist_(std::move(hist)),
          forced_(std::move(forced)) {}

    const Answered& tally() const { return a_; }
    /// The proposed window's rows
    const std::vector<int32_t>& rows() const { return rows_; }
    const lamina::kernels::SamplerParams& chain() const { return sp_; }
    const std::vector<int32_t>& history() const { return hist_; }

    /// The token after the prompt (decided, not processed): false, the answer over
    template <class Emit> bool start(int32_t x, Emit emit) { return take(x, 0, emit); }
    /// The next window: false, the answer over
    template <class Emit, class Pick> bool turn(Emit emit, Pick pick) {
        propose();
        return run(emit, pick);
    }
    /// The next window's rows, `most` at most: x and its drafts, the drafter's `chain` at most
    const std::vector<int32_t>& propose(int most = E::kWindow, int chain = E::kWindow) {
        rows_.assign(1, x_);
        if constexpr (E::kDrafts) {
            const int room = (int) std::min<long long>(most - 1, max_new_ - emitted_);
            if (n_drafts_ > 0 || lookup_ != nullptr) {
                const std::vector<int32_t> drafts = window_drafts(
                    e_, x_, room, std::clamp(chain, 0, std::min(n_drafts_, room)), n_drafts_, lookup_, a_);
                rows_.insert(rows_.end(), drafts.begin(), drafts.end());
            }
        }
        return rows_;
    }
    /// The proposed window in a forward of its own: false, the answer over
    template <class Emit, class Pick> bool run(Emit emit, Pick pick) {
        if constexpr (E::kDrafts) {
            if (n_drafts_ > 0 || rows_.size() > 1) {
                e_.window(rows_);
                queue(0);
                int32_t picks[E::kWindow];
                e_.sampler.take((int) rows_.size(), picks, e_.st);
                return settle(picks, 0, emit);
            }
        }
        const size_t i = (size_t) emitted_ - 1;
        e_.step(i < forced_.size() ? forced_[i] : x_);
        return take(pick(hist_), 0, emit);
    }
    /// The picks of the window's rows, from logits row `first` on, by the answer's chain: the sampler's at `first`. The
    /// answer's session is selected.
    void queue(int first) {
        const auto V = (int) e_.m->g.n_vocab;
        e_.sampler.queue(sp_, e_.logits + (size_t) first * V, (int) rows_.size(), V, e_.pos + 1, hist_.data(),
                         (int64_t) hist_.size() - 1, rows_.data(), e_.st, first);
    }
    /// The window's `picks`: its drafts kept as far as they match and emitted, the state after them, then the next
    /// token (false: the answer over).  Its rows began at the forward's row `first`.
    template <class Emit> bool settle(const int32_t* picks, int first, Emit emit) {
        bool going = true;
        const std::vector<int32_t> drafts(rows_.begin() + 1, rows_.end());
        const lamina::spec::Accepted w = lamina::spec::accept_drafts(picks, drafts, [&](int32_t t, int k) {
            hist_.push_back(t);
            ++emitted_;
            return going = emit(t, first + k);
        });
        e_.keep_rows(rows_, w.kept + 1, first);
        ++a_.windows;
        a_.offered += (long long) drafts.size();
        a_.kept += w.kept;
        return going && take(w.next, first + w.kept, emit);
    }

private:
    template <class Emit> bool take(int32_t x, int row, Emit emit) {
        if (x < 0) {
            a_.nonfinite = true;
            return false;
        }
        x_ = x;
        hist_.push_back(x);
        ++emitted_;
        return emit(x, row);
    }

    E& e_;
    long long max_new_, emitted_ = 0;
    int n_drafts_;
    Lookup* lookup_;
    lamina::kernels::SamplerParams sp_;
    std::vector<int32_t> hist_, forced_;
    int32_t x_ = -1;              // the last token emitted, not processed
    std::vector<int32_t> rows_;   // the window's: x_ and its drafts
    Answered a_;
};

/// "" where each picture's rows fit a prompt chunk (they see each other in one forward), else why not
template <class E> std::string picture_fits(const E& e, const ImageCells& ir) {
    for (const auto& pc : ir.pictures)
        if (pc.n > e.tmax)
            return "a picture of " + std::to_string(pc.n) + " rows is more than a prompt chunk's " +
                   std::to_string(e.tmax) + ": --prefill " + std::to_string(pc.n) + " or more takes it";
    return {};
}

/// The pictures of `emb` (a file of the encoder's rows: serve_io.hpp's record) in the pad cells of `ids` into `ir`:
/// "" or why not (an engine of kWholePictures: a picture a prompt chunk does not hold)
template <class E>
std::string prompt_pictures(const E& e, const std::string& emb, std::vector<int32_t>& ids,
                            const std::vector<uint64_t>& keys, ImageCells& ir) {
    std::string bad = image_cells(emb, ids, {e.m->image_pad}, e.m->g.n_embd, keys, ir);
    if (bad.empty() && E::kWholePictures) bad = picture_fits(e, ir);
    return bad;
}

// ------------------------------------------------------------------------------------------------ generate mode
/// Generate mode: --tokens read, --n tokens greedy (--force's ids fed in their place; otherwise windows of the
/// drafter's or the prompt lookup's drafts), the full logits (--dump-full-logits) and the run's numbers
template <class E> int generate(E& e, const GenModeArgs& gen, const DraftArgs& da) {
    std::vector<int32_t> prompt, forced;
    int n_gen = gen.n_gen;
    if (const std::string bad =
            gen_inputs(gen.tokens, gen.force, e.m->g.n_vocab, e.ctx - E::kWindow, prompt, forced, n_gen);
        !bad.empty()) {
        std::fprintf(stderr, "lamina: %s\n", bad.c_str());
        return 2;
    }
    ImageCells ir;
    if (!gen.emb.empty()) {
        if (const std::string bad = prompt_pictures(e, gen.emb, prompt, {}, ir); !bad.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", bad.c_str());
            return 2;
        }
        e.img = &ir;
    }
    FILE* ff = gen.dump_full.empty() ? nullptr : std::fopen(gen.dump_full.c_str(), "wb");
    const auto t0 = std::chrono::steady_clock::now();
    e.feed(prompt.data(), (int64_t) prompt.size());
    e.img = nullptr;
    std::vector<float> lg;
    e.host_logits(0, lg);
    const double pp_ms = lamina::core::ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int32_t> out;
    auto emit = [&](int32_t t, int row) {
        out.push_back(t);
        if (ff) {
            e.host_logits(row, lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        return (int) out.size() < n_gen;
    };
    auto greedy_pick = [&] {
        int32_t x = -1;
        e.host_picks(1, &x);
        return x;
    };
    Lookup lookup(forced.empty() ? da.lookup : 0, e.ctx);
    Answered a;
    if (n_gen > 0) {
        Answer<E> answer(e, n_gen, forced.empty() ? e.drafts : 0, lookup.used(), sampler_params({}),
                         penalty_history(prompt), forced);
        const auto pick = [&](const std::vector<int32_t>&) { return greedy_pick(); };
        for (bool going = answer.start(greedy_pick(), emit); going;) going = answer.turn(emit, pick);
        a = answer.tally();
    }
    const double tg_ms = lamina::core::ms_since(t1);
    if (ff) std::fclose(ff);
    if (a.windows > 0)
        std::fprintf(stderr,
                     "lamina: %lld windows (%lld from the prompt lookup), %lld drafts offered, %lld kept (%.1f%%), "
                     "%.2f tokens a window\n",
                     a.windows, a.looked, a.offered, a.kept,
                     a.offered > 0 ? 100.0 * (double) a.kept / (double) a.offered : 0.0,
                     (double) out.size() / (double) a.windows);
    print_gen(out);
    print_gen_times(prompt.size(), pp_ms, out.size(), tg_ms);
    return 0;
}

// ------------------------------------------------------------------------------------------------ serve
/// --serve's conversation cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the live conversation's end or up to E::kRewind cells before it, one
/// of its checkpoints (the state the cells do not hold), or a conversation another request replaced, parked in RAM or
/// on the disk tier with its cells.
template <class E> struct SplitCache final : lamina::core::SequenceCache {
    E& e;
    lamina::core::WarmUp* warm = nullptr;   // (null: none)
    /// --park-vram: a parked conversation's share of a card's cells copied on that card where its free VRAM above its
    /// reserve (the placement's, a card each; empty: parked copies in RAM alone) holds it with kParkSpare to spare,
    /// the others' in the RAM buffer: those cross no link at the park or the return; the buffer gets them when the
    /// cache reads it (kv_complete: the disk tier, an eviction)
    std::vector<uint64_t> reserve;
    static constexpr uint64_t kParkSpare = 256ull << 20;
    SplitCache(E& engine, const lamina::core::CacheOptions& o)
        : SequenceCache(o, engine.state_bytes(), engine.n_sessions()), e(engine) {}

protected:
    void session_select(int s) override { e.select(s); }
    bool kv_from(int from, int64_t cells) override {
        const int to = e.session;
        e.select(from);
        if constexpr (requires { e.mtp_settle(); }) e.mtp_settle();
        const std::vector<lamina::core::KvSpan> theirs = e.kv_spans(0, cells, cells, nullptr);
        e.select(to);
        const bool ok = lamina::core::kv_spans_copy(theirs, e.kv_spans(0, cells, cells, nullptr));
        return e.sync_cards() && ok;
    }
    void kv_settle() override {   // (the device's sync, the warm-up paused: it would wait for the warm-up's rest)
        const lamina::core::WarmUp::Pause wp(warm);
        SequenceCache::kv_settle();
    }
    bool state_save(int64_t, void* host, bool filled) override {
        return filled || e.state_out(static_cast<uint8_t*>(host));
    }
    bool state_load(int64_t pos, const void* host) override {
        if (!e.state_in(pos, static_cast<const uint8_t*>(host))) return false;
        e.seq.resize((size_t) pos);   // (the cache sets the tokens: begin() returns where the state continues)
        return true;
    }
    void state_zero() override { e.reset(); }
    bool state_rewind(int64_t pos) override {
        e.pos = pos;
        e.seq.resize((size_t) pos);
        return true;
    }
    uint64_t kv_bytes(int64_t cells) const override { return e.kv_bytes(cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        if (to_host) {
            kv_drop(host);
            if (cells == held && keep_on_cards(held, host)) return true;
            return e.kv_range(0, cells, held, host, true);
        }
        const auto it = on_cards.find(host);
        if (it == on_cards.end()) return e.kv_range(0, cells, held, host, false);
        bool ok = true;
        uint8_t* at = host;   // (a card's share in RAM: its place in the copy's layout)
        for (int s = 0; s < e.n_cards(); ++s) {
            uint8_t* const mine = it->second[(size_t) s];
            ok = e.kv_range(0, cells, held, mine != nullptr ? mine : at, false, s) && ok;
            at += e.kv_bytes(held, s);
        }
        return ok;
    }
    /// None where a share of the copy stays, or lies, on its card (--park-vram)
    std::vector<lamina::core::KvSpan> kv_spans(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        if (to_host) {
            const std::vector<bool> stay = shares_that_fit(held);
            if (std::find(stay.begin(), stay.end(), true) != stay.end()) return {};
        } else if (on_cards.count(host) != 0) {
            return {};
        }
        if constexpr (requires { e.mtp_settle(); })
            if (to_host) e.mtp_settle();
        return e.kv_spans(0, cells, held, host);
    }
    void kv_drop(const uint8_t* host) override {
        const auto it = on_cards.find(host);
        if (it == on_cards.end()) return;
        const lamina::core::WarmUp::Pause wp(warm);   // (cudaFree waits for every card's work)
        free_on_cards(it->second);
        on_cards.erase(it);
    }
    bool kv_complete(const uint8_t* host) override {
        const auto it = on_cards.find(host);
        if (it == on_cards.end()) return true;
        auto* out = const_cast<uint8_t*>(host);   // (the cache's own buffer, which it hands over to be filled)
        bool ok = true;
        for (int s = 0; s < e.n_cards(); ++s) {
            const uint64_t b = e.kv_bytes(it->second.held, s);
            if (it->second[(size_t) s] != nullptr) {
                e.use_card(s);
                ok = lamina::core::soft(cudaMemcpy(out, it->second[(size_t) s], b, cudaMemcpyDeviceToHost)) && ok;
            }
            out += b;
        }
        kv_drop(host);
        return ok;
    }
    uint64_t kv_in_ram(const uint8_t* host, uint64_t bytes) const override {
        const auto it = on_cards.find(host);
        return it != on_cards.end() ? it->second.ram : bytes;
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        return e.kv_range(lo, hi, held, host, to_host);
    }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return e.kv_bytes(held - lo); }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        e.kv_pack(lo, hi, copy, held, out);
    }

private:
    /// a parked copy's shares on the cards (null: a card whose share is in the RAM buffer), its cells, the bytes of
    /// the shares in RAM
    struct OnCards : std::vector<uint8_t*> {
        int64_t held = 0;
        uint64_t ram = 0;
    };
    std::map<const uint8_t*, OnCards> on_cards;   // by the copy's RAM buffer

    /// The cards whose free VRAM holds their share of a copy of `held` cells (empty: parked copies in RAM alone)
    std::vector<bool> shares_that_fit(int64_t held) {
        if (held <= 0 || reserve.size() != (size_t) e.n_cards()) return {};
        const lamina::core::WarmUp::Pause wp(warm);   // (free_vram waits for each card's work)
        const std::vector<uint64_t> free = e.free_vram();
        std::vector<bool> fit((size_t) e.n_cards(), false);
        for (int s = 0; s < e.n_cards(); ++s) {
            const uint64_t b = e.kv_bytes(held, s);
            fit[(size_t) s] = b != 0 && free[(size_t) s] >= b + reserve[(size_t) s] + kParkSpare;
        }
        return fit;
    }
    /// `held` cells, the live sequence's, into a parked copy whose shares stay on the cards whose VRAM holds them, the
    /// others' in `host`: false, nothing copied, where no card holds its share
    bool keep_on_cards(int64_t held, uint8_t* host) {
        const std::vector<bool> fit = shares_that_fit(held);
        if (fit.empty()) return false;
        OnCards c;
        c.held = held;
        c.assign((size_t) e.n_cards(), nullptr);
        bool any = false;
        for (int s = 0; s < e.n_cards(); ++s) {
            if (!fit[(size_t) s]) continue;
            const uint64_t b = e.kv_bytes(held, s);
            e.use_card(s);
            if (cudaMalloc(&c[(size_t) s], b) != cudaSuccess) {
                (void) cudaGetLastError();   // (a failed allocation's error, not the next call's)
                c[(size_t) s] = nullptr;
                continue;
            }
            any = true;
        }
        if (!any) return false;
        bool ok = true;
        uint8_t* at = host;
        for (int s = 0; s < e.n_cards(); ++s) {
            const uint64_t b = e.kv_bytes(held, s);
            ok = e.kv_range(0, held, held, c[(size_t) s] != nullptr ? c[(size_t) s] : at, true, s) && ok;
            if (c[(size_t) s] == nullptr) c.ram += b;
            at += b;
        }
        if (!ok) {
            const lamina::core::WarmUp::Pause wp(warm);
            free_on_cards(c);
            return false;
        }
        on_cards.emplace(host, std::move(c));
        return true;
    }
    void free_on_cards(OnCards& c) {
        for (int s = 0; s < (int) c.size(); ++s)
            if (c[(size_t) s] != nullptr) {
                e.use_card(s);
                (void) lamina::core::soft(cudaFree(c[(size_t) s]));
            }
    }
};

/// lamina's engine protocol: GEN <max_new> [key=value ...] <ids>, or with --vision GENI <max_new> [keys] <file> <ids>
/// -> RESUME (the tokens the state already held), PP lines while the prompt is read, a T line a token, DONE; STOP ends
/// a request at its next step, QUIT the loop.  With several sessions (--batch N) also BGEN and BGENI <slot>: the prompt
/// is read and its first token sent the same way, then the answer goes on in the slot (BT lines, BDONE; BSTOP <slot>
/// ends it) while others are read or decode.  The slots decode in turns, a window each: the window the request alone
/// would run, its drafts among them.  Where the engine shares passes (kShares), the windows that fit a forward's rows
/// together run in one.  Where it overlaps them (kOverlaps: a layer split), the answers divide into as many passes as
/// there are cards, each on the card behind the one before it.
template <class E> struct SplitServe {
    using Clock = std::chrono::steady_clock;
    E& e;
    ServeInput* in = nullptr;
    lamina::core::CacheOptions copt;
    std::unique_ptr<SplitCache<E>> cache;           // null: off
    lamina::core::GpuClocks* clocks = nullptr;      // the cards' locks, held while a request runs (null: none) ...
    double clocks_hold = SplitArgs::kClocksHold;    // ... and this long after the last one
    bool at_request = false;                        // (one runs on the control lines)
    lamina::core::WarmUp* warm = nullptr;           // the cards' warm-up after a pause (null: none)
    std::vector<Lookup> lookups;                    // a session each
    std::vector<std::unique_ptr<BiasRow>> biases;   // a slot each, the last a request's without one
    std::vector<int32_t> prev_prompt;   // the request before's, for the marks of where the next parts from it
    ReadShare share;                    // a prompt's read beside the slots
    bool shared_passes = shared_passes_on();
    EncoderLoan loan;

    struct Request {
        bool geni = false;
        int slot = -1;           // BGEN's (-1: GEN)
        bool admitted = false;   // it decodes in its slot
        bool stop = false;       // BSTOP
        int session = 0;
        GenRequest rq;
        ImageCells ir;
        const float* bias = nullptr;
        size_t reuse = 0;
        std::vector<float> lg;
        int64_t fresh = 0, noted = 0;   // the prompt's tokens to read; the cache has the session's up to `noted`
        double prompt_ms = 0, decode_ms = 0;
        Clock::time_point decode_from;
        std::optional<Answer<E>> answer;
        bool going = false;
        long long produced = 0;
        const char* finish = proto::kFinishLength;
    };
    TurnSlots<Request> slots;
    using SharedPass = Pass<Request>;
    std::optional<OverlappedPasses<Request>> overlapped;   // (a layer split whose engine overlaps them)

    SplitServe(E& engine, const lamina::core::CacheOptions& co, const DraftArgs& da, lamina::core::WarmUp* w)
        : e(engine), copt(co), warm(w), share(engine.m->g.n_expert > 0, engine.ram.on()),
          loan(engine.m->weights, engine.m->devs(), w), slots(engine.n_sessions()) {
        for (int s = 0; s < e.n_sessions(); ++s) lookups.emplace_back(da.lookup, e.ctx);
        for (int b = 0; b <= slots.count(); ++b) biases.push_back(std::make_unique<BiasRow>());
        if (copt.chain <= 0) {
            lamina::core::log_cache_off();
            return;
        }
        cache = std::make_unique<SplitCache<E>>(e, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->keep_ends = e.m->chat.on() && !e.m->chat.gen_prompt;   // (and a turn's end where a prompt ends)
        cache->free_rewind = E::kRewind;
        cache->open(copt, ", one at each " + std::to_string(copt.every) + " cells of a read",
                    lamina::core::kib_a_token((double) e.kv_bytes(1)));
    }
    /// Parked conversations' cells kept on the cards above each one's `reserve` (SplitCache::reserve)
    void park_vram(std::vector<uint64_t> reserve) {
        if (cache) cache->reserve = std::move(reserve);
    }
    void print_cache() {
        if (cache) serve_print("%s\n", cache->cache_line().c_str());
    }

    void request(const std::string& line) {
        struct Held {   // the locks from the first request's start to clocks_hold past the last one's end
            SplitServe& s;
            explicit Held(SplitServe& serve) : s(serve) {
                s.at_request = true;
                if (s.clocks) s.clocks->hold();
                if (s.warm) s.warm->begin();   // a request after a pause: the cards brought up beside its first work
            }
            ~Held() {
                s.at_request = false;
                s.rest();
            }
        } held(*this);
        auto r = std::make_unique<Request>();
        loan.await(*in, [this] { return slot_turn(); });
        end_passes();
        if (!parse(line, *r) || !resume(*r) || !read(*r)) return;
        begin(*r);
        if (r->slot >= 0) {
            admit(std::move(r));
            return;
        }
        while (r->going) {
            turn(*r);
            (void) slot_turn();
            end_passes();
        }
        answer_done(*r);
    }
    /// A request's end: the next pause counts from now, and the locks go once none runs
    void rest() {
        if (warm) warm->end();
        if (clocks && !at_request && !slots.decoding()) clocks->release_after(clocks_hold);
    }

    /// "" where the request's pictures go into the prompt, else why not
    std::string pictures(Request& r) {
        if constexpr (E::kPictures) {
            if (!e.vision) return "this engine was started without --vision";
            return prompt_pictures(e, r.rq.emb, r.rq.ids, r.rq.img_keys, r.ir);
        } else {
            return std::string(lamina::model_family_title(E::kFamily)) + "'s engine reads no pictures";
        }
    }

    bool parse(const std::string& line, Request& r) {
        const int64_t n_vocab = e.m->g.n_vocab;
        const GenHead head = *gen_head(line);   // (serve_lines sends no other line)
        r.geni = head.geni;
        r.slot = head.slot;
        if (head.batch && !slots.free(r.slot)) {
            print_no_slot(slots.count());
            return false;
        }
        std::string bad = parse_gen(head.rest, r.geni, r.rq);
        if (bad.empty()) bad = gen_fits(r.rq, n_vocab, e.ctx - E::kWindow);
        BiasRow& bias = head.batch ? *biases[(size_t) r.slot] : *biases.back();
        if (bad.empty()) (void) bias.set(r.rq.smp.bias, n_vocab, r.bias, bad);
        if (bad.empty() && r.geni) bad = pictures(r);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        in->start_request();
        return true;
    }

    /// The session and the cells the request continues from.  False, the ERR line sent: every session decodes in a slot
    bool resume(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        const uint64_t busy = slots.sessions();
        int64_t held = 0;
        if (cache) {
            std::vector<lamina::core::ImgKey> keys;
            for (const auto& pc : r.ir.pictures) keys.push_back({pc.cell, lamina::core::picture_key(pc.key, pc.n)});
            held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), keys, 0, busy, &r.session);
        } else {
            r.session = idle_session(e, ids, busy);
            held = r.session;   // (-1: none)
        }
        if (held < 0) {
            print_sessions_busy();
            return false;
        }
        e.select(r.session);
        if (cache) {
            r.reuse = (size_t) held;
            if (r.reuse == ids.size() && !e.logits_held) {   // a whole prompt without its logits: read again
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                e.reset();
                r.reuse = 0;
            }
        } else {
            r.reuse = held_extends(e.seq, ids);
            if (r.reuse == 0) e.reset();
        }
        e.pos = (int64_t) r.reuse;
        e.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        lookups[(size_t) r.session].rewound(r.reuse);
        if (r.reuse == ids.size()) r.lg = e.held_logits;
        e.logits_held = false;
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
        return true;
    }

    /// The checkpoints a read of the request's prompt takes besides each `every` cells' and its end
    /// (lamina/core/prompt_marks.hpp's read_marks over the model's chat grammar), none inside a picture
    std::vector<int64_t> read_marks(const Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        if (!cache || !e.m->chat.on()) return {};
        int64_t optional = 0;   // (taken too: every checkpoint has a buffer or is copied in place)
        std::vector<int64_t> marks = lamina::core::read_marks(e.m->chat, prev_prompt, ids, (int64_t) r.reuse, optional);
        std::erase_if(marks, [&](int64_t c) { return ids[(size_t) c] < 0 && ids[(size_t) c - 1] < 0; });
        return marks;
    }

    /// Where the read's piece from cell `at` ends, `to` at most: there while no slot decodes, else after the share's
    /// rows, no picture cut that the engine reads whole
    int64_t piece_end(const Request& r, int64_t at, int64_t to) const {
        if (!slots.decoding()) return to;
        int64_t end = std::min<int64_t>(to, at + share.rows(e.tmax));
        if constexpr (E::kPictures && E::kWholePictures)
            for (const auto& pc : r.ir.pictures)
                if (pc.cell < end && end < pc.cell + pc.n) end = pc.cell > at ? pc.cell : std::min(to, pc.cell + pc.n);
        return end;
    }

    /// The prompt's tokens past the start, a checkpoint at each mark and each `every` cells, the slots' windows between
    /// its pieces: false, DONE sent, where a STOP ended it
    bool read(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        const auto n = (int64_t) ids.size();
        int64_t at = (int64_t) r.reuse;
        r.fresh = n - at;
        r.noted = at;
        auto note = [&](int64_t upto) {
            if (!cache || upto <= r.noted) return;
            cache->set(r.noted, ids.data() + r.noted, upto - r.noted);
            r.noted = upto;
        };
        // a checkpoint's copies queued behind the chunk into a pinned buffer, which the read's end waits for: the cards
        // go on with the next chunks (none to give: copied now, every card's work done first)
        auto checkpoint = [&](int64_t cell) {
            note(cell);
            auto* buf = static_cast<uint8_t*>(cache->prepare());
            if (buf != nullptr) lamina::core::end_logits_out(e.states_copy(buf, true), nullptr, e.m->g.n_vocab);
            cache->checkpoint(cell, buf);
        };
        ProgressLines pp(r.fresh, t0);
        const std::vector<int64_t> marks = read_marks(r);
        auto mark = marks.begin();
        int64_t chunk_at = at;   // the cell the chunk under way starts at
        share.start();
        while (at < n) {
            const int64_t to = mark != marks.end() ? *mark : n, from = at, end = piece_end(r, at, to);
            const auto piece_from = Clock::now();
            if constexpr (E::kPictures) e.img = r.geni ? &r.ir : nullptr;
            at += e.feed(ids.data() + from, end - from, [&](int64_t d) {
                const int64_t c = from + d;
                pp.at(c - (int64_t) r.reuse);
                const bool periodic = c / copt.every > chunk_at / copt.every;
                chunk_at = c;
                if (cache && c < to && periodic) checkpoint(c);
                return !in->stop.load();
            });
            if constexpr (E::kPictures) e.img = nullptr;
            if (at == to && at < n) {
                checkpoint(at);
                ++mark;
            }
            if (at < n && in->stop.load()) break;
            if (at < n && slots.decoding()) {
                share.beside(lamina::core::ms_since(piece_from), [this] { return slot_turn(); });
                end_passes();
                e.select(r.session);
            }
        }
        note(at);
        r.prompt_ms = lamina::core::ms_since(t0);
        if (at < n) {
            if (cache) cache->shed();
            print_cache();
            print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) (at - (int64_t) r.reuse));
            if (r.slot >= 0) print_admitted(r.slot, false);
            if (cache) cache->spare();
            return false;
        }
        if (r.fresh > 0) {
            e.host_logits(0, r.lg);
            if (cache && r.fresh > 1) {   // the prompt's end with its logits
                e.end_logits = &r.lg;
                cache->checkpoint((int64_t) ids.size(), nullptr, true);
                e.end_logits = nullptr;
            }
        } else {
            LAMINA_CK(
                cudaMemcpyAsync(e.logits, r.lg.data(), r.lg.size() * sizeof(float), cudaMemcpyHostToDevice, e.st));
        }
        return true;
    }

    /// The answer's start: score='s line and the first token
    void begin(Request& r) {
        lamina::kernels::SamplerParams sp = sampler_params(r.rq.smp);
        sp.logit_bias = r.bias;
        r.decode_from = Clock::now();
        if (!r.rq.score.empty())
            print_logprobs(r.rq.score, r.lg.empty() ? nullptr : r.lg.data(), (int64_t) r.lg.size());
        r.answer.emplace(e, r.rq.max_new, e.drafts, lookups[(size_t) r.session].used(), sp, penalty_history(r.rq.ids));
        r.going = r.answer->start(e.pick_next(sp, 0, r.answer->history()), [&](int32_t t, int) { return emit(r, t); });
        settle(r);
    }

    /// A token of the answer sent: false, `finish` said, where the answer ends after it
    bool emit(Request& r, int32_t t) {
        print_token(r.admitted ? r.slot : -1, t);
        ++r.produced;
        const std::vector<int32_t>& ends = e.m->end_ids;
        const bool eos = std::find(ends.begin(), ends.end(), t) != ends.end();
        const bool stopped = r.admitted ? r.stop : in->stop.load();
        const char* const f = finish_of(eos, stopped, r.produced >= r.rq.max_new || e.pos + 2 * E::kWindow >= e.ctx);
        if (f) r.finish = f;
        return f == nullptr;
    }

    /// The rows of the answer's next window, `most` at most, `chain` of them the drafter's, its session selected
    int propose(Request& r, int most = E::kWindow, int chain = E::kWindow) {
        e.select(r.session);
        // a greedy request keeps a draft wherever it is the model's pick, which the drafter's probability foretells
        // less than a draw's: its chain runs to the count (Mistral 5 Nano at a floor of 0.5: sampled +2-7%, greedy -4%)
        if constexpr (requires { e.spec_min_p; }) e.draft_min_p = r.answer->chain().greedy ? 0.f : e.spec_min_p;
        return (int) r.answer->propose(most, chain).size();
    }
    /// The proposed window
    void run(Request& r) {
        r.going =
            r.answer->run([&](int32_t t, int) { return emit(r, t); },
                          [&](const std::vector<int32_t>& hist) { return e.pick_next(r.answer->chain(), 0, hist); });
        settle(r);
    }
    /// The answer's next window
    void turn(Request& r) {
        propose(r);
        run(r);
    }
    /// The pass's picks queued behind its forward
    void queue_picks(const SharedPass& p) {
        for (size_t i = 0; i < p.answers.size(); ++i) {
            e.select(p.answers[i]->session);
            p.answers[i]->answer->queue(p.of[i].first);
        }
    }
    /// ... waited for: each answer's rows kept and emitted
    void settle(const SharedPass& p) {
        int32_t picks[E::kWindow];
        e.sampler.take((int) p.rows.size(), picks, e.st);
        for (size_t i = 0; i < p.answers.size(); ++i) {
            Request& r = *p.answers[i];
            const int first = p.of[i].first;
            e.select(r.session);
            r.going = r.answer->settle(picks + first, first, [&](int32_t t, int) { return emit(r, t); });
            settle(r);
        }
    }
    int64_t pos_of(int session) const { return e.session_of(session).pos; }
    void run_shared(const std::vector<Request*>& answers) {
        if constexpr (E::kShares) {
            const SharedPass p = joined_pass(answers, [this](int s) { return pos_of(s); });
            e.window(p.rows, p.of);
            queue_picks(p);
            settle(p);
        }
    }
    bool shares() const {
        if constexpr (E::kShares) return shared_passes && e.shares();
        else return false;
    }

    void overlap_passes() {
        if constexpr (E::kOverlaps) {
            if (!slots.on() || !shares() || !e.overlaps() || !overlapped_passes_on()) return;
            typename OverlappedPasses<Request>::Steps steps;
            steps.propose = [this](Request& r, int most, int chain) { return propose(r, most, chain); };
            steps.pos = [this](int s) { return pos_of(s); };
            steps.begin = [this](const SharedPass& p) { e.window_ahead(p.rows, p.of); };
            steps.end = [this](const SharedPass& p) {
                e.window_end(p.rows, p.of);
                queue_picks(p);
            };
            steps.land = [this](const SharedPass& p) { settle(p); };
            overlapped.emplace(slots, E::kWindow, e.n_cards(), std::move(steps));
        }
    }
    /// The passes under way to their ends, before the cards serve anything else
    void end_passes() {
        while (overlapped && overlapped->under_way()) end_answers(overlapped->wind_down());
    }
    void end_answers(const std::vector<Request*>& answers) {
        for (const Request* r : answers)
            if (!r->going) slot_done(*r);
    }

    /// After a window: the cache told the tokens the state took, or a non-finite answer's state dropped
    void settle(Request& r) {
        if (r.answer->tally().nonfinite) {
            r.finish = proto::kFinishNonfinite;
            e.reset();
            if (cache) cache->poison(r.session);
            log_nonfinite();
        }
        for (; cache && r.noted < e.pos; ++r.noted) cache->append(r.session, e.seq[(size_t) r.noted]);
        r.decode_ms = lamina::core::ms_since(r.decode_from);
    }

    /// A window of the slot whose turn it is, in a shared pass those after it too.  False: none decodes.
    bool slot_turn() {
        if (!slots.decoding()) return false;
        loan.await_weights(*in);
        in->take_slot_stops([this](int b) { slots.stop(b); });
        if (overlapped && (overlapped->under_way() || slots.busy() > 1)) end_answers(overlapped->turn());
        else one_pass();
        if (warm) warm->end();   // (no pause while a slot decodes)
        return true;
    }
    void one_pass() {
        const std::vector<Request*> pass =
            slots.next_pass(E::kWindow, shares() ? slots.count() : 1,
                            [this](Request& r, int most, int chain) { return propose(r, most, chain); });
        if (pass.size() > 1) run_shared(pass);
        else run(*pass.front());
        end_answers(pass);
    }

    void print_done_line(const Request& r) {
        const Answered& a = r.answer->tally();
        print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, a.kept, a.offered, r.reuse, 0, 0,
                    (long long) r.fresh, 0});
    }
    void log_request(const Request& r, const std::string& where) {
        const Answered& a = r.answer->tally();
        print_request_line(r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                           drafts_tail(a.kept, a.offered) + looked_tail(a.looked) + where);
    }

    /// A BGEN request's prompt is read and its first token out: it goes on in its slot, unless that token ended it
    void admit(std::unique_ptr<Request> r) {
        if (cache) cache->shed();
        print_cache();
        print_done_line(*r);
        print_admitted(r->slot, r->going);
        if (cache) cache->spare();
        r->admitted = true;
        const Request& in_slot = slots.put(std::move(r));
        if (!in_slot.going) slot_ended(in_slot.slot);
    }
    void slot_done(const Request& r) {
        const Answered& a = r.answer->tally();
        print_slot_done(r.slot, r.produced, r.finish, r.decode_ms, a.kept, a.offered);
        slot_ended(r.slot);
    }
    /// The slot is free, its session's conversation the cache's.  Beside a prompt's read, whose checkpoints may still
    /// be on their way into the cache's buffers, those wait for that request's end.
    void slot_ended(int b) {
        const std::unique_ptr<Request> r = slots.take(b);
        log_request(*r, "; slot " + std::to_string(r->slot) + ", session " + std::to_string(r->session));
        rest();
        if (!cache) return;
        cache->touch(r->session);
        cache->log_summary();
        if (at_request) return;
        cache->shed();
        cache->spare();
    }

    void answer_done(const Request& r) {
        if (cache) {
            cache->touch(r.session);
            cache->shed();
        }
        print_cache();
        print_done_line(r);
        log_request(r, "");
        if (cache) {
            cache->log_summary();
            cache->spare();
        }
    }

    int run() {
        if (cache) cache->warm = warm;
        overlap_passes();
        std::string words;
        if (slots.on()) {
            print_turn_slots(slots.count(), cache != nullptr);
            words = slot_words(e.m->end_ids, e.m->chat.on() ? e.m->chat.starts.front() : -1);
        }
        serve_print("READY %lld stop%s\n", (long long) (e.ctx - E::kWindow), words.c_str());
        print_cache();
        ServeInput input(true);
        in = &input;
        ServeLines lines;
        lines.request = [this](const std::string& line, bool) { request(line); };
        lines.lend = [this](const std::string& line) {
            end_passes();
            loan.lend(line);
        };
        lines.unlend = [this] { loan.back(); };
        lines.idle = [this] { return cache && cache->write_ahead(); };
        if (slots.on()) {
            lines.turn = [this] { return slot_turn(); };
            lines.stop = [this](int b) { slots.stop(b); };
        }
        return serve_lines(input, lines);
    }
};

}   // namespace lamina::program
