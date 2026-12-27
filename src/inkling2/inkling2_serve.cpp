// src/inkling2/inkling2_serve.cpp - the Inkling 2 engine's drafts (Drafts) and windows (Windows), its protocol
// (--serve: Serve, its conversation cache) and its command line (run_engine: the parse, the load, the setup, generate
// mode); lamina::inkling2::run and check_args (lamina/inkling2/engine.hpp).
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/encoder_loan.hpp"
#include "lamina/program/passes.hpp"
#include "lamina/program/read_share.hpp"
#include "lamina/spec/accept_drafts.hpp"

#include <algorithm>

using lamina::program::serve_print;

namespace lamina::inkling2 {

/// A comma list's entries (an empty list: none)
std::vector<std::string> split_list(const std::string& list) {
    std::vector<std::string> v;
    if (list.empty()) return v;
    size_t a = 0;
    for (;;) {
        const size_t c = list.find(',', a);
        v.push_back(list.substr(a, c == std::string::npos ? std::string::npos : c - a));
        if (c == std::string::npos) break;
        a = c + 1;
    }
    return v;
}
/// Entry `at` of a comma list, taken out of it ("" where the list is shorter)
std::string list_take(std::string& list, size_t at) {
    std::vector<std::string> v = split_list(list);
    std::string its;
    if (at < v.size()) {
        its = v[at];
        v.erase(v.begin() + (std::ptrdiff_t) at);
    }
    list.clear();
    for (size_t i = 0; i < v.size(); ++i) list += (i ? "," : "") + v[i];
    return its;
}

using lamina::program::argmax_row;

// ------------------------------------------------------------------------------------------------ drafts
/// An answer's windows and drafts so far
struct DraftCount {
    long long windows = 0, drafted = 0, looked = 0;   // the windows, those with drafts, those from the lookup
    long long offered = 0, kept = 0;                  // drafts
    long long blocks = 0;                             // of the drafter
    double block_ms = 0;
    /// For a request's line ("": no window that could have had drafts)
    std::string summary() const {
        if (windows == 0) return {};
        char b[300];
        int at = std::snprintf(b, sizeof b,
                               "; %lld windows, %lld with drafts (%lld from the prompt lookup), %lld of %lld "
                               "drafts kept",
                               windows, drafted, looked, kept, offered);
        if (blocks > 0)
            std::snprintf(b + at, sizeof b - (size_t) at, ", %lld blocks of the drafter at %.2f ms", blocks,
                          block_ms / (double) blocks);
        return b;
    }
};

/// A window's drafts: the tokens that may follow x, the token the state does not hold yet.  Prompt lookup
/// (--spec-lookup N, lamina/spec/suffix_drafter.hpp): where the text's last N tokens or more occurred before, the
/// tokens that followed them there.
struct Drafts {
    Engine* E = nullptr;
    int per_step = 0;    // the drafter's drafts a window at most (--drafts-per-step), where the lookup has none
    float min_p = 0.f;   // while their joint probability under its head stays at or above this (--spec-min-p)
    int lookup = 0;      // prompt lookup's shortest match (0: none)
    // LAMINA_INK_WINDOW=N (a test's): every window N drafts that are the token itself, so a window of N + 1 rows is
    // timed at any context (its drafts stay only where the text repeats a token)
    int fake = std::getenv("LAMINA_INK_WINDOW") ? std::max(0, std::atoi(std::getenv("LAMINA_INK_WINDOW"))) : 0;
    bool spark = false;   // the last drafts are the drafter's
    bool on() const { return lookup > 0 || fake > 0 || per_step > 0; }
    void init(Engine& e, int lookup_min) {
        E = &e;
        lookup = lookup_min;
        if (lookup > 0)
            e.each_session([&](int) {
                e.sfx = std::make_unique<lamina::spec::SuffixDrafter>(
                    lamina::spec::SuffixDrafter::for_context(lookup, e.ctx));
            });
    }
    /// Up to `n` drafts after x, which follows the selected session's tokens; the drafter's `chain` at most
    std::vector<int32_t> propose(int32_t x, int n, int chain, DraftCount& c) {
        std::vector<int32_t> out;
        ++c.windows;
        spark = false;
        if (fake > 0) {
            out.assign((size_t) std::min(n, fake), x);
            c.offered += (long long) out.size();
            return out;
        }
        if (n <= 0) return out;
        if (E->sfx) {
            const std::vector<int32_t>& seq = E->seq;
            out.resize((size_t) n);
            out.resize(
                (size_t) std::max(0, E->sfx->propose_after(seq.data(), seq.size(), E->sfx_ok, x, n, out.data())));
            if (!out.empty()) {
                ++c.drafted;
                ++c.looked;
                c.offered += (long long) out.size();
                return out;
            }
        }
        if (per_step > 0) {
            const long long blocks = E->sp_blocks;
            const double ms = E->sp_ms;
            out = E->spark_draft(x, std::min({n, chain, per_step}), min_p);
            c.blocks += E->sp_blocks - blocks;
            c.block_ms += E->sp_ms - ms;
            if (!out.empty()) {
                ++c.drafted;
                c.offered += (long long) out.size();
                spark = true;
            }
        }
        return out;
    }
};

/// An answer after its prompt's read, a window at a time in the session selected: the first token from the logits the
/// read left, then each window the last token and its drafts, every row's token picked by the request's sampler and a
/// draft kept while it is the token picked.  The session's tokens (Session::seq) are appended to as rows stay.
class Windows {
public:
    using Emit = std::function<bool(int32_t)>;    // takes each token in order; false: it ends the answer (it stays out
                                                  // of the state)
    using Stays = std::function<void(int32_t)>;   // told each token of a row that stays (or null)
    /// `sp`: the request's chain; `text`: the penalties' history, the prompt's, every token emitted appended; `fixed`
    /// (a test's): the tokens are these whatever the sampler picks, so two settings' windows are timed along one text
    Windows(Engine& e, Drafts& d, const lamina::kernels::SamplerParams& sp, std::vector<int32_t> text, long long most,
            Emit on_token, Stays on_row, const std::vector<int32_t>* fixed = nullptr)
        : E(e), dr(d), chain_(sp), hist_(std::move(text)), max_new_(most), emit_(std::move(on_token)),
          stays_(std::move(on_row)), fixed_(fixed) {}
    DraftCount count;
    const char* why = "";   // the end's reason where emit did not end it: "nonfinite" (the state holds the row),
                            // "length" (no cells left, or the fixed text's end)
    /// The first token: false, the answer ended
    bool begin() {
        int32_t picks[kMaxT];
        E.smp = chain_;
        E.pick(1, E.pos(), hist_.data(), (int64_t) hist_.size(), nullptr, picks);
        along(picks, 1);
        return take(picks[0]);
    }
    /// The next window, the last token and the drafts the answer has room for: false, the answer ended
    bool step() {
        propose();
        return run();
    }
    /// Its rows, `most` at most, the drafter's drafts `chain` at most
    const std::vector<int32_t>& propose(int most = kMaxT, int chain = kMaxT) {
        E.smp = chain_;   // (the drafter stops by the request's draws)
        const int room =
            (int) std::min<long long>({(long long) most - 1, max_new_ - produced_, (long long) (E.ctx - E.pos() - 1)});
        rows_.assign(1, x_);
        if (dr.on()) {
            const std::vector<int32_t> drafts = dr.propose(x_, room, chain, count);
            rows_.insert(rows_.end(), drafts.begin(), drafts.end());
        }
        return rows_;
    }
    const std::vector<int32_t>& rows() const { return rows_; }
    /// The proposed window in a forward of its own: false, the answer ended
    bool run() {
        E.smp = chain_;
        const int T = (int) rows_.size();
        const int64_t p0 = E.pos();
        if (!E.forward(rows_.data(), T, T, true)) return end(proto::kFinishLength);
        int32_t picks[kMaxT];
        E.pick(T, p0 + 1, hist_.data(), (int64_t) hist_.size() - 1, rows_.data(), picks);   // (the tail: the text
                                                                                            // before the window)
        along(picks, T);
        if (dr.spark && !E.smp.greedy && fixed_ == nullptr) dump(picks, p0);
        return settle(picks, [&](int a) { E.keep(a); });
    }
    /// ... in a shared pass, whose rows from `first` on are the window's: their picks queued
    void queue(int first) {
        E.smp = chain_;
        E.pick_queue((int) rows_.size(), E.pos() + 1, hist_.data(), (int64_t) hist_.size() - 1, rows_.data(), first);
    }
    /// The window's rows as far as their picks bear the drafts out, kept by keep(rows): false, the answer ended.  A
    /// draft that is its row's pick is emitted, and its row gives the next one (a non-finite row's -1 is next: the
    /// answer ends on it).
    template <class Keep> bool settle(const int32_t* picks, Keep keep) {
        stay(x_);
        const std::vector<int32_t> drafts(rows_.begin() + 1, rows_.end());
        const lamina::spec::Accepted a = lamina::spec::accept_drafts(picks, drafts, [&](int32_t t, int) {
            if (!said(t)) return false;
            stay(t);
            return true;
        });
        count.kept += a.kept;
        keep(1 + a.kept - (a.stopped ? 1 : 0));   // (x's row, and the kept drafts' but one that ended the answer)
        return a.stopped ? end("") : take(a.next);
    }

private:
    Engine& E;
    Drafts& dr;
    lamina::kernels::SamplerParams chain_;
    std::vector<int32_t> hist_;
    long long max_new_ = 0, produced_ = 0;
    Emit emit_;
    Stays stays_;
    const std::vector<int32_t>* fixed_ = nullptr;
    int32_t x_ = -1;              // the token after the last window
    std::vector<int32_t> rows_;   // the window's
    bool end(const char* reason) {
        why = reason;
        return false;
    }
    bool said(int32_t t) {
        ++produced_;
        hist_.push_back(t);
        return emit_(t);
    }
    void stay(int32_t t) {
        E.seq.push_back(t);
        if (stays_) stays_(t);
    }
    /// The token after a window: sent, it is the next one's first row
    bool take(int32_t x) {
        x_ = x;
        if (x < 0) return end(x == kTextEnd ? proto::kFinishLength : proto::kFinishNonfinite);
        return said(x) || end("");
    }
    static constexpr int32_t kTextEnd = -2;
    /// With a fixed text row t's token is its next one
    void along(int32_t* picks, int rows) const {
        for (int t = 0; fixed_ != nullptr && t < rows; ++t)
            picks[t] =
                produced_ + t < (long long) fixed_->size() ? (*fixed_)[(size_t) (produced_ + t)] : (int32_t) kTextEnd;
    }
    /// LAMINA_INK_DRAFT_DUMP=FILE (a test's): a sampled request's drafter drafts, one a line - its step, its
    /// probability under the drafter, the row's draw, the temperature, whether the row and those before it picked their
    /// draft
    void dump(const int32_t* picks, int64_t p0) const {
        static FILE* const to = [] {
            const char* f = std::getenv("LAMINA_INK_DRAFT_DUMP");
            return f != nullptr ? std::fopen(f, "a") : nullptr;
        }();
        if (to == nullptr) return;
        bool all = true;
        for (int k = 0; k + 1 < (int) rows_.size(); ++k) {
            all = all && picks[k] == rows_[(size_t) k + 1];
            std::fprintf(to, "%d %.6g %.6g %.4g %d\n", k, E.sp_q[k],
                         lamina::kernels::philox_uniform(E.smp.seed, (uint64_t) (p0 + 1 + k)), E.smp.temperature,
                         all ? 1 : 0);
        }
        std::fflush(to);
    }
};

// ------------------------------------------------------------------------------------------------ serve
/// --serve's prompt cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the conversation's end, one of its checkpoints, or a conversation
/// another request replaced, parked in RAM with the full visits' cells.
using CacheOpts = lamina::core::CacheOptions;   // (its tail_role unused: no turn checkpoint here)

/// The engine's state behind the cache's policy
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const CacheOpts& o) : SequenceCache(o, e.state_bytes(), e.n_sessions()), E(e) {}
    ~Cache() override { E.snap_wait(); }   // (no copy still on its way to a buffer the cache frees)

protected:
    void session_select(int s) override { E.select(s); }
    bool session_holds(int s) const override { return E.session_of(s).mapped > 0; }
    void session_emptied() override { E.empty_session(); }
    bool kv_from(int from, int64_t cells) override { return E.start_from(from, cells); }
    bool state_save(int64_t, void* host, bool filled) override {
        if (filled) return true;   // the engine's image is on its way (Engine::snap_state)
        E.snap_wait();             // (the buffer may be one an image's copy is still landing in)
        return E.state_copy(static_cast<uint8_t*>(host), true);
    }
    bool state_load(int64_t pos, const void* host) override {
        E.snap_wait();
        if (!E.live_cells(pos)) return false;   // (the live one, parked in its lot just now, goes on all the same)
        const auto t0 = Clock::now();
        const bool from_image = E.image_load(pos, static_cast<const uint8_t*>(host));
        if (!from_image && !E.state_copy(const_cast<uint8_t*>(static_cast<const uint8_t*>(host)), false)) return false;
        if (E.stage_log)
            std::fprintf(stderr, "lamina: the state at %lld from %s in %.1f ms\n", (long long) pos,
                         from_image ? "its lot's image" : "its buffer", ms_since(t0));
        if (!E.cards_rewind(pos)) return false;
        E.n_pos = pos;
        return true;
    }
    void state_zero() override { E.reset(); }
    uint64_t kv_bytes(int64_t cells) const override { return E.kv_bytes(cells); }
    void kv_drop(const uint8_t* host) override { E.parked_drop(host); }
    void kv_take(const uint8_t* host) override { E.taking = host; }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return E.kv_copy(cells, held, host, to_host);
    }
    // the disk tier: the live sequence's cells a range at a time, from the cell cards and the layers' cards
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        E.snap_wait();
        return E.kv_range(lo, hi, held, host, to_host);
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.kv_pack(lo, hi, copy, held, out);
    }
    void kv_settle() override {
        E.snap_wait();   // (an image's copy into a checkpoint buffer)
        E.homes_sync();
    }
    bool kv_complete(const uint8_t* host) override {
        E.parked_settle(host);   // (a parked copy's cells still in its lot or on the cell cards)
        return true;
    }
    uint64_t kv_in_ram(const uint8_t* host, uint64_t bytes) const override { return E.parked_in_ram(host, bytes); }
};

/// lamina's engine protocol: GEN <max_new> [key=value ...] <ids> -> RESUME (the tokens the state already held), PP
/// lines while the prompt is read, a T line a token, CACHE (the cache's state), DONE; STOP ends a request at its next
/// step, QUIT the loop.  With several sessions (--batch N) also BGEN <slot>: the answer goes on in the slot after its
/// first token (lamina/program/batch_slots.hpp), a window in turn with the others' or in one pass with theirs.
struct Serve {
    Engine& E;
    int32_t eos = -1;
    lamina::program::ServeInput* in = nullptr;   // run()'s input lines, while it runs
    CacheOpts copt;
    std::unique_ptr<Cache> cache;       // null: off
    std::vector<int32_t> prev_prompt;   // the last request's prompt: where the next one leaves it

    Drafts& dr;
    struct Request;
    lamina::program::TurnSlots<Request> slots;
    using SharedPass = lamina::program::Pass<Request>;
    std::optional<lamina::program::OverlappedPasses<Request>> overlapped;   // (on a layer split)
    lamina::program::ReadShare share;                                       // a prompt's read beside the slots
    std::vector<std::unique_ptr<lamina::program::BiasRow>> biases;   // a slot each, the last a request's without one
    bool running = false;                                            // a request runs that is in no slot (yet)
    const bool shared_passes = lamina::program::shared_passes_on();
    // a layer split's cards kept running from a request's start after a pause (--warm-ms): each works a part of every
    // token, too little to bring its clocks up again; a locked card holds its own
    lamina::core::WarmUp warm;

    Serve(Engine& e, int32_t eos_id, const CacheOpts& co, Drafts& d, int warm_ms)
        : E(e), eos(eos_id), copt(co), dr(d), slots(e.n_sessions()), share(true, e.m->in_ram) {
        for (int b = 0; b <= slots.count(); ++b) biases.push_back(std::make_unique<lamina::program::BiasRow>());
        if (slots.on()) E.give_session = [this] { return give_session(); };
        if (E.sat) {
            std::vector<int> devs;
            for (const int dev : {E.main_dev, E.sat->dev})
                if (!E.clocks.locks(dev)) devs.push_back(dev);
            warm.init(devs, warm_ms);
            E.warm = &warm;
        }
        if (E.snap == nullptr) {
            lamina::core::log_cache_off();
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->keep_ends = true;      // (and a turn's end: it stays when the next prompt's comes)
        // (a conversation that comes back finds its memory in Engine::kv_copy: its own lot's, or the live lot's as it
        // is written - mapped here it would be the lot's the live sequence is in before the return, but for a
        // session's, whose lot stays its own; with cell cards its cells find theirs a unit at a time)
        cache->ensure_kv = [this](int64_t cells) {
            return cells <= E.ctx && (!slots.on() || !E.cards.empty() || E.ensure(cells));
        };
        cache->open(copt, "", lamina::core::kib_a_token((double) E.kv_bytes(1)));
    }

    /// The cells of another session no request runs in go for the selected one's, its conversation parked.  False:
    /// none holds any
    bool give_session() {
        if (cache) return cache->empty_idle(E.session, slots.in_use());
        const int here = E.session;
        for (int s = 0; s < E.n_sessions(); ++s) {
            if (s == here || (slots.in_use() >> s & 1) != 0 || E.session_of(s).mapped == 0) continue;
            E.select(s);
            E.empty_session();
            E.select(here);
            return true;
        }
        return false;
    }

    // The server's image encoder runs in this process and, where the server has it borrow (its "vision" section's
    // "lend"), holds no VRAM of its own between pictures: for a new picture it asks for memory of the engine's card,
    // mapped here from the spare chunks and the VRAM free above the reserve - on a card that holds every expert, from
    // the part of the reserve kept for it (Engine::loan) - else from the experts (those in RAM give way, as to the
    // cells); given back, the experts take it again.
    std::unique_ptr<lamina::core::VmmRange> enc_vm;
    size_t enc_kept = 0;   // what the loan has of the reserve while it is out
    void enc_back() {
        if (!enc_vm) return;
        const lamina::core::WarmUp::Pause wp(&warm);
        CK(cudaDeviceSynchronize());   // the encoder's last kernels
        give_back(*enc_vm);
        enc_vm.reset();
    }
    /// The chunks of `vm` can be mapped, the reserve less by what is kept in it for the loan from here (keep_loan)
    bool loan_room(const lamina::core::VmmRange& vm) {
        enc_kept = std::min(E.loan, (size_t) vm.chunks() * (size_t) lamina::core::vmm_granularity());
        E.reserve -= enc_kept;
        return E.chunks_room(vm.chunks());
    }
    void keep_loan() { E.reserve += std::exchange(enc_kept, 0); }
    /// A loan's chunks to the experts (in RAM: they take what they find), the rest to the driver
    void give_back(lamina::core::VmmRange& vm) {
        keep_loan();
        E.spare.unmap_from(vm, 0, vm.chunks());
        E.place();
        E.spare.release_all();
    }
    void lend(const std::string& line, bool in_process) {
        long long dev = -1;
        unsigned long long bytes = 0;
        const int64_t before = E.n_held;
        std::string why = lamina::program::lend_refusal(line, in_process, enc_vm != nullptr, dev, bytes);
        if (!why.empty()) {
        } else if (dev != E.main_dev) {
            why = "Inkling 2's engine lends on its own GPU alone (GPU " + std::to_string(E.main_dev) + ")";
        } else if (!lamina::core::vmm_available()) {
            why = "this driver has no CUDA virtual memory";
        } else {
            CK(cudaStreamSynchronize(E.st));
            auto vm = std::make_unique<lamina::core::VmmRange>();
            if (!vm->reserve(bytes)) {
                why = "no address range of " + std::to_string(bytes >> 20) + " MiB";
            } else if (!loan_room(*vm)) {
                keep_loan();
                why = "the GPU cannot spare " + std::to_string(bytes >> 20) + " MiB";
            } else if (vm->map_range(0, vm->chunks(), [&] { return E.spare.take(); })) {
                enc_vm = std::move(vm);
            } else {
                give_back(*vm);
                why = "the GPU has no " + std::to_string(bytes >> 20) + " MiB to map";
            }
        }
        if (why.empty()) {
            const long long out = (long long) (before - E.n_held);
            lamina::program::print_lent(
                enc_vm->base(), (unsigned long long) enc_vm->chunks() * lamina::core::vmm_granularity(), out, out);
        } else {
            lamina::program::print_no_loan(why);
        }
    }

    /// The CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (!cache) return;
        serve_print("%s\n", cache->cache_line().c_str());
    }

    /// A request through its steps: what it asked (the ids, the sampler, the pictures' rows), where its state continues
    /// from, its prompt's read, the answer a window at a time, its counts
    struct Request {
        int slot = -1;           // BGEN's (-1: GEN)
        bool admitted = false;   // it decodes in its slot
        bool stop = false;       // BSTOP
        int session = 0;
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        bool geni = false;
        lamina::kernels::SamplerParams sp;
        size_t reuse = 0;
        double begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back (the prompt's time has it)
        int64_t fresh = 0;       // the prompt's tokens past `reuse`
        int64_t done = 0;        // of them read
        double prompt_ms = 0.0;
        std::optional<Windows> answer;
        bool going = false;
        long long produced = 0;
        const char* finish = proto::kFinishLength;
        Clock::time_point decode_from;
        double decode_ms = 0.0;
    };

    void request(const std::string& line) {
        if (enc_vm) {   // the encoder may still work in the chunks: the slots' windows meanwhile
            const bool came = lamina::program::await_unlend(*in, [this] { return slot_turn(); });
            enc_back();
            if (came) lamina::program::print_unlent();
        }
        end_passes();
        warm.begin();    // a request after a pause: the cards brought up beside its first work
        struct Ended {   // the request's end, for the next one's pause
            lamina::core::WarmUp& w;
            ~Ended() { w.end(); }
        } ended{warm};
        auto r = std::make_unique<Request>();
        if (!parse(line, *r)) return;
        struct Running {
            Serve& s;
            explicit Running(Serve& serve) : s(serve) { s.running = true; }
            ~Running() {
                s.running = false;
                s.slots.under_way = -1;
                s.release_clocks();
            }
        } run_(*this);
        if (!resume(*r) || !read(*r)) return;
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
        end_answer(*r);
    }

    /// The cards' clocks, held from a request's start, go once no answer runs
    void release_clocks() {
        if (!running && !slots.decoding()) E.clocks.release_after(E.clocks_hold);
    }

    /// The line into `r` and its pictures' rows: false, the ERR line sent, where the request does not run
    bool parse(const std::string& line, Request& r) {
        const Geometry& g = E.m->g;
        const lamina::program::GenHead head = *lamina::program::gen_head(line);   // (serve_lines sends no other line)
        r.geni = head.geni;
        r.slot = head.slot;
        if (head.batch && !slots.free(r.slot)) {
            lamina::program::print_no_slot(slots.count());
            return false;
        }
        std::string bad = lamina::program::parse_gen(head.rest, r.geni, r.rq);
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, g.n_vocab, E.ctx);
        r.sp = lamina::program::sampler_params(r.rq.smp);
        CK(cudaSetDevice(E.main_dev));   // (the head's)
        lamina::program::BiasRow& bias = head.batch ? *biases[(size_t) r.slot] : *biases.back();
        if (bad.empty()) (void) bias.set(r.rq.smp.bias, g.n_vocab, r.sp.logit_bias, bad);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        if (r.geni) {
            if (!E.vision) {
                serve_print("ERR this engine was started without --vision\n");
                return false;
            }
            if (const std::string ve =
                    lamina::program::image_cells(r.rq.emb, r.rq.ids, {E.m->image_pad}, g.n_embd, r.rq.img_keys, r.ir);
                !ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        in->start_request();
        return true;
    }

    /// The session it runs in and what that continues from: with the cache the longest start of the prompt it holds (a
    /// session's conversation, its end or a checkpoint of it, a conversation parked in RAM), the engine's state set
    /// there; without it the held sequence where the prompt extends it (the windows' state cannot step back).  False,
    /// the ERR line sent: every session decodes in a slot
    bool resume(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        int64_t held = 0;
        const auto tb = Clock::now();
        if (cache) {
            E.snap_wait();   // (the last request's checkpoints are in their
                             // buffers before the cache moves or frees any)
            ++E.req_n;       // (a parked conversation's age: what it gives way to)
            // (nothing else is parked for room while the cache is at work on the parked ones)
            const std::function<bool()> give = std::exchange(E.give_session, nullptr);
            held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), {}, 0, slots.sessions(), &r.session);
            E.give_session = give;
        } else {
            r.session = lamina::program::idle_session(E, ids, slots.sessions());
            held = r.session;   // (-1: none)
        }
        if (held < 0) {
            lamina::program::print_sessions_busy();
            return false;
        }
        slots.under_way = r.session;
        E.select(r.session);
        if (cache) {
            r.reuse = (size_t) held;
            if (r.reuse == ids.size() && !E.logits_held) {   // (a whole prompt without its logits: read again)
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                E.reset();
                r.reuse = 0;
            }
            r.begin_ms = ms_since(tb);
        } else {
            r.reuse = lamina::program::held_extends(E.seq, ids);
            if (r.reuse == 0) E.reset();
        }
        {   // (the lookup's history follows the state's tokens: right as far as the last ones go on in these)
            const size_t same = lamina::program::same_start(E.seq, ids, r.reuse);
            E.sfx_ok = std::min(E.sfx_ok, same);
            if (same != E.seq.size() || r.reuse != E.seq.size())
                E.spark_cut((int64_t) same);   // (else the state goes on as it is)
        }
        E.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        // (cells on cards, a split's card, the first card's own lock: their clocks, where locked for a request, until
        // it ends - a cell card that holds none sleeps meanwhile: card_lock)
        if (E.lo > 0 || E.sat || E.main_locked) E.clocks.hold();
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
        return true;
    }

    /// The prompt past `r.reuse` with the cache's checkpoints (its marks, a long prompt's periodic ones, its end's):
    /// false where the read ended the request (a STOP, or no VRAM for the cells), DONE sent
    bool read(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        // The cache's checkpoints are taken as the read passes them: at its marks, and in a long prompt at a chunk's
        // end once --prompt-cache-every cells came since the last; the prompt's end is one with the logits its read
        // left. A mark is taken inside its chunk into a pinned buffer of its own (Engine::MarkTake: the visits write
        // their parts as the chunk passes it), else a chunk ends there and it is an image on the device as a chunk's
        // end is (sent to the cache's buffer behind the run) - but the one before the last message, which is left out
        // then: a chunk that ends there costs an appending client's ~2K-token turn ~80 ms.  The ones inside chunks go
        // into the cache in order as the read passes them.
        int64_t optional = 0;
        std::vector<int64_t> marks, part_marks;
        if (cache) marks = checkpoint_marks(*E.m, prev_prompt, ids, (int64_t) r.reuse, optional);
        if (E.stage_log) {
            std::string at;
            for (const int64_t mk : marks) at += " " + std::to_string(mk) + (mk == optional ? "?" : "");
            std::fprintf(stderr, "lamina: marks: %zu of a prompt of %zu tokens, %zu held:%s\n", marks.size(),
                         ids.size(), r.reuse, at.empty() ? " none" : at.c_str());
        }
        for (const int64_t at : marks) part_marks.push_back(at - (int64_t) r.reuse);
        const int64_t rows = E.prefill > 0 ? E.prefill : kMaxT;
        const int64_t every = std::max<int64_t>(1, copt.every / rows) * rows;
        int64_t noted = (int64_t) r.reuse, saved = (int64_t) r.reuse;   // the cache has the tokens up to `noted`
        auto note = [&](int64_t upto) {
            if (!cache || upto <= noted) return;
            cache->set(noted, ids.data() + noted, upto - noted);
            noted = upto;
        };
        // beside answers in other slots: chunks of the share's rows, one card after the other in a split, the slots'
        // windows after each
        const auto rows_beside = [&] { return slots.decoding() ? share.rows(E.chunk_most()) : 0; };
        struct Inside {   // a checkpoint inside a chunk: its place, its buffer
            int64_t pos;
            void* host;
        };
        std::vector<Inside> inside;   // those the cache does not hold yet
        std::vector<int64_t> off;     // the marks no chunk ends at: inside one, or left out
        const Engine::MarkTake take = [&](int64_t d, uint8_t*& host) {
            const int64_t here = (int64_t) r.reuse + d;
            void* const h = cache->prepare_more();
            if (h == nullptr && here != optional) return 0;
            off.push_back(here);
            if (h == nullptr) return -1;
            inside.push_back({here, h});
            host = static_cast<uint8_t*>(h);
            return 1;
        };
        auto take_inside = [&](int64_t upto) {   // the ones the read has passed, into the cache
            while (!inside.empty() && inside.front().pos <= upto) {
                const Inside k = inside.front();
                inside.erase(inside.begin());
                if (E.mark_lost(k.host)) continue;   // (its buffer goes back with prepare()'s)
                note(k.pos);
                saved = k.pos;
                cache->checkpoint(k.pos, k.host);
            }
        };
        auto checkpoint = [&](int64_t here, bool end) {   // of the state the queued work leaves
            note(here);
            saved = here;
            bool pageable = false;
            // (a pinned one beside those of the checkpoints inside chunks still to come: prepare() would take theirs)
            void* const h = inside.empty() ? cache->prepare(&pageable, end) : cache->prepare_more();
            if (h == nullptr) {
                if (!end) cache->checkpoint(here);   // (copied now; an end without a buffer keeps no logits: none)
            } else if (E.snap_state(static_cast<uint8_t*>(h), !pageable, end, here)) {
                cache->checkpoint(here, h, end);
            }
        };
        lamina::program::ProgressLines pp(r.fresh, t0);
        // (a checkpoint follows the part's first d tokens at a chunk's end: at a mark no chunk takes, or `every` tokens
        // past the last one where no mark comes within a chunk)
        const std::function<bool(int64_t)> settles = [&](int64_t d) {
            if (!cache || d >= (int64_t) r.fresh) return false;
            const int64_t here = (int64_t) r.reuse + d;
            const auto next = std::lower_bound(marks.begin(), marks.end(), here);
            const bool mark =
                next != marks.end() && *next == here && std::find(off.begin(), off.end(), here) == off.end();
            return mark ||
                   (here - saved >= every && (next != marks.end() ? *next : (int64_t) ids.size()) - here >= rows);
        };
        const ImgReq* const pictures = r.geni ? &r.ir : nullptr;
        auto from = Clock::now();
        share.start();
        E.beside_rows = rows_beside();
        E.img = pictures;
        const int fed = E.feed(
            ids.data() + r.reuse, r.fresh,
            [&](int64_t d) {
                r.done = d;
                if (cache) take_inside((int64_t) r.reuse + r.done);
                if (settles(r.done)) checkpoint((int64_t) r.reuse + r.done, false);
                pp.at(r.done);
                if (E.beside_rows > 0 && r.done < r.fresh) {
                    E.img = nullptr;
                    share.beside(ms_since(from), [this] { return slot_turn(); });
                    end_passes();
                    E.select(r.session);
                    E.img = pictures;
                    E.beside_rows = rows_beside();
                    from = Clock::now();
                }
                return !in->stop.load();
            },
            &part_marks, cache ? &take : nullptr, &settles);
        E.img = nullptr;
        E.beside_rows = 0;
        E.prof_print("the prompt");
        note((int64_t) r.reuse + r.done);
        E.seq.insert(E.seq.end(), ids.begin() + (ptrdiff_t) r.reuse, ids.begin() + (ptrdiff_t) (r.reuse + r.done));
        r.prompt_ms = r.begin_ms + ms_since(t0);
        if (fed < 0) {
            if (fed == -2)
                std::fprintf(stderr, "lamina: no VRAM for the prompt's cells past %lld tokens\n", (long long) E.pos());
            shed();
            print_cache();
            lamina::program::print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) r.done,
                                              fed == -1 ? proto::kFinishCancel : proto::kFinishLength);
            if (r.slot >= 0) lamina::program::print_admitted(r.slot, false);
            if (cache) cache->spare();
            E.relax();
            return false;
        }
        // the prompt's end, before the first decode step moves the state (not after a read of one token - a stopped
        // answer going on: the conversation keeps the end of the prompt it was asked with); its logits are the read's,
        // or the ones a prompt's end brought back
        if (cache && r.fresh > 1) checkpoint((int64_t) ids.size(), true);
        return true;
    }

    /// The answer's start: score='s line and the first token, picked from the logits the read left
    void begin(Request& r) {
        if (!r.rq.score.empty()) {   // score=: the ids' log-probabilities from those (row 0)
            std::vector<float> row;
            E.host_logits(0, row);
            lamina::program::print_logprobs(r.rq.score, row.data(), (int64_t) row.size());
        }
        r.decode_from = Clock::now();
        Request* const p = &r;
        r.answer.emplace(
            E, dr, r.sp, lamina::program::penalty_history(r.rq.ids), r.rq.max_new,
            [this, p](int32_t t) { return emit(*p, t); },
            [this, p](int32_t t) {
                if (cache) cache->append(p->session, t);
            });
        r.going = r.answer->begin();
        settle(r);
    }

    /// A token of the answer sent: false, `finish` said, where the answer ends after it
    bool emit(Request& r, int32_t t) {
        lamina::program::print_token(r.admitted ? r.slot : -1, t);
        ++r.produced;
        const char* const f =
            lamina::program::finish_of(t == eos, r.admitted ? r.stop : in->stop.load(), r.produced >= r.rq.max_new);
        if (f != nullptr) r.finish = f;
        return f == nullptr;
    }

    /// The answer's next window, in its session
    void turn(Request& r) {
        E.select(r.session);
        (void) r.answer->propose();
        run(r);
    }
    /// ... as proposed
    void run(Request& r) {
        E.select(r.session);
        r.going = r.answer->run();
        settle(r);
    }
    /// The proposed windows of several answers in one pass; one after another where the engine cannot
    void run_shared(const std::vector<Request*>& answers) {
        const SharedPass p = lamina::program::joined_pass(answers, [this](int s) { return E.session_of(s).n_pos; });
        if (!E.forward(p.rows, p.of)) {
            for (Request* const r : answers) run(*r);
            return;
        }
        queue_picks(p);
        settle(p);
    }
    /// A pass's picks queued behind its forward
    void queue_picks(const SharedPass& p) {
        for (size_t i = 0; i < p.answers.size(); ++i) {
            E.select(p.answers[i]->session);
            p.answers[i]->answer->queue(p.of[i].first);
        }
    }
    /// ... waited for: each answer's rows kept and emitted
    void settle(const SharedPass& p) {
        int32_t picks[kMaxT];
        E.sampler.take((int) p.rows.size(), picks, E.st);
        for (size_t i = 0; i < p.answers.size(); ++i) {
            Request& r = *p.answers[i];
            E.select(r.session);
            r.going = r.answer->settle(picks + p.of[i].first, [&](int a) { E.keep(a, p.of[i]); });
            settle(r);
        }
    }
    int propose(Request& r, int most, int chain) {
        E.select(r.session);
        return (int) r.answer->propose(most, chain).size();
    }
    void overlap_passes() {
        if (!slots.on() || !shared_passes || !E.overlaps() || !lamina::program::overlapped_passes_on()) return;
        lamina::program::OverlappedPasses<Request>::Steps steps;
        steps.propose = [this](Request& r, int most, int chain) { return propose(r, most, chain); };
        steps.pos = [this](int s) { return E.session_of(s).n_pos; };
        steps.begin = [this](const SharedPass& p) { E.window_ahead(p.rows, p.of); };
        steps.end = [this](const SharedPass& p) {
            E.window_end(p.of);
            queue_picks(p);
        };
        steps.land = [this](const SharedPass& p) { settle(p); };
        overlapped.emplace(slots, kMaxT, 2, std::move(steps));
    }
    /// The passes under way to their ends, before the cards serve anything else
    void end_passes() {
        while (overlapped && overlapped->under_way()) end_answers(overlapped->wind_down());
    }
    /// The next of several passes under way landed; false, none run: an answer alone, or cells that are not all on the
    /// layers' cards
    bool overlapped_turn() {
        if (!overlapped || (!overlapped->under_way() && slots.busy() < 2)) return false;
        if (!E.passes_fit(slots.sessions())) {
            end_passes();
            if (slots.busy() < 2 || !E.fit_passes(slots.sessions())) return false;
        }
        end_answers(overlapped->turn());
        return true;
    }

    /// After a window: an end the engine made (a non-finite row, the context's end, no VRAM for more cells)
    void settle(Request& r) {
        r.decode_ms = ms_since(r.decode_from);
        if (r.going || *r.answer->why == 0) return;
        r.finish = r.answer->why;
        if (std::strcmp(r.finish, proto::kFinishNonfinite) != 0) return;
        E.seq.clear();   // the state holds the non-finite rows: not continued, nor is anything else the cache holds
        if (cache) cache->poison(r.session);
        lamina::program::log_nonfinite();
    }

    /// A window of the slot whose turn it is, in a shared pass those after it too: false, none decodes
    bool slot_turn() {
        if (!slots.decoding()) return false;
        in->take_slot_stops([this](int b) { slots.stop(b); });
        if (!overlapped_turn()) one_pass();
        warm.end();   // (no pause while a slot decodes)
        return true;
    }
    void one_pass() {
        const std::vector<Request*> pass =
            slots.next_pass(kMaxT, shared_passes && E.shares(slots.sessions()) ? slots.count() : 1,
                            [this](Request& r, int most, int chain) { return propose(r, most, chain); });
        if (pass.size() > 1) run_shared(pass);
        else if (!pass.empty()) run(*pass.front());
        end_answers(pass);
    }
    void end_answers(const std::vector<Request*>& answers) {
        for (const Request* r : answers) {
            if (r->going) continue;
            const DraftCount& c = r->answer->count;
            lamina::program::print_slot_done(r->slot, r->produced, r->finish, r->decode_ms, c.kept, c.offered);
            slot_ended(r->slot);
        }
    }

    /// A BGEN request's prompt is read and its first token out: it goes on in its slot, unless that token ended it
    void admit(std::unique_ptr<Request> r) {
        shed();
        print_cache();
        print_done(*r);
        lamina::program::print_admitted(r->slot, r->going);
        if (cache) cache->spare();
        r->admitted = true;
        running = false;
        const Request& in_slot = slots.put(std::move(r));
        if (!in_slot.going) slot_ended(in_slot.slot);
    }

    /// The slot is free, its session's conversation the cache's.  Beside another request the rest waits for its end: a
    /// prompt's read may still have checkpoints on their way into the cache's buffers.
    void slot_ended(int b) {
        const std::unique_ptr<Request> r = slots.take(b);
        say_line(*r, "; slot " + std::to_string(r->slot) + ", session " + std::to_string(r->session));
        if (cache) {
            cache->touch(r->session);
            cache->log_summary();
        }
        if (running) return;
        shed();
        if (cache) cache->spare();
        E.relax();
        release_clocks();
    }

    void shed() {
        if (!cache) return;
        E.snap_wait();   // (shed may free a buffer)
        cache->shed();
    }

    void print_done(const Request& r) {
        const DraftCount& c = r.answer->count;
        lamina::program::print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, c.kept, c.offered,
                                     r.reuse, 0, 0, (long long) r.fresh, 0});
    }
    void say_line(const Request& r, const std::string& where) {
        lamina::program::print_request_line(r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                                            r.answer->count.summary() + where + E.ram_summary() +
                                                "; MiB of VRAM free: " + E.vram_free());
    }

    /// CACHE and DONE, the request's line, the cache's summary
    void end_answer(const Request& r) {
        E.prof_print("generation");
        E.select(r.session);
        if (cache) cache->touch(r.session);
        shed();
        print_cache();
        print_done(r);
        say_line(r, "");
        if (cache) {
            cache->log_summary();
            cache->spare();
        }
        E.relax();
    }

    int run() {
        overlap_passes();
        print_cache();
        if (slots.on()) lamina::program::print_slots(slots.count());
        const std::string words = slots.on() ? lamina::program::slot_words({eos}, -1) : std::string();
        serve_print("READY %lld stop%s\n", (long long) E.ctx, words.c_str());
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        // Ctrl+C in the console ends the engine as QUIT does, before any request queued (the running one stops at its
        // next token).  In-process the host handles it.
        lamina::program::ServeInput input(true);
        in = &input;
        lamina::program::ServeLines on;
        on.request = [this](const std::string& line, bool) { request(line); };
        on.lend = [&](const std::string& line) {
            end_passes();
            lend(line, io.in_process);
        };
        on.unlend = [this] { enc_back(); };
        on.idle = [this] { return cache && cache->write_ahead(); };
        if (slots.on()) {
            on.turn = [this] { return slot_turn(); };
            on.stop = [this](int b) { slots.stop(b); };
        }
        return lamina::program::serve_lines(input, on);
    }
};

/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model, kv = "fp16";
    lamina::program::GenModeArgs gen;
    bool vision = false;
    int64_t max_ctx = 0;
    int threads = 8;
    int sessions = 1;   // --batch: the sessions, each with a conversation
    bool serve = false, file_cache = true, kv_grow = true, graphs = true;
    int prefill = 1024, prefill_max = -1, park_vram = -1;
    std::optional<uint64_t> reserve;
    std::string cell_gpus, cell_clocks, cell_keep, layer_split, split_clocks, main_clocks;
    int expert_gpu = -1;
    int64_t split_keep = -1;
    double clocks_hold = 1.0;
    int warm_ms = lamina::core::WarmUp::kDefaultMs;   // --warm-ms: a layer split's cards after a pause (0: none)
    int64_t main_cells = 0, cell_spread = 0;
    int64_t split_back = 0;
    int lookup = 16, drafts = -1, cpu_threads = 0;
    uint64_t expert_vram = 0;
    std::string expert_profile, expert_save;
    double expert_save_every = 1.0;
    float spec_min_p = 0.5f;
    std::string dspark, dspark_flag = "--drafter";   // (the name the line gave it: --drafter or an earlier one)
    int64_t dspark_reach = -1;                       // (not set: 131,072 cells, 32,768 with
                                                     // experts in RAM, no more than a set context)
    lamina::program::Sampling gen_smp;               // generate mode's sampling (greedy)
    CacheOpts copt;
    int split_dev = -1, split_a = 0, split_b = -1;   // --layer-split DEV:A-B
};

/// The command line into `o`: 0, else the exit code with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (a == "--no-graph") o.graphs = false;   // every launch issued each forward
        else if (a == "--prefill")
            o.prefill = std::max(0, std::atoi(next()));   // rows a prompt chunk (0: the decode's forwards)
        else if (a == "--prefill-max")
            o.prefill_max = std::max(0, std::atoi(next()));   // rows it grows to while VRAM is free
        else if (a == "--park-vram")
            o.park_vram = std::atoi(next()) != 0;   // a parked conversation's cells left in place
        else if (a == "--max-context") o.max_ctx = std::atoll(next());
        else if (o.gen.parse(a, next)) {
        } else if (a == "--serve") o.serve = true;
        else if (a == "--batch" || a == "--slots") o.sessions = lamina::core::session_count(next());
        else if (a == "--vision") o.vision = true;   // pictures: GENI requests (their rows the image encoder's)
        else if (a == "--kv") o.kv = next();         // the cells: fp16 or q8_0
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--no-kv-grow") o.kv_grow = false;   // the full visits' cells allocated whole at the start
        else if (a == "--file-cache") o.file_cache = true;
        else if (a == "--no-file-cache") o.file_cache = false;   // the model file read past the OS file cache
        else if (a == "--load-threads") o.threads = std::max(1, std::atoi(next()));
        else if (a == "--vram-reserve-mib") o.reserve = (uint64_t) std::max(0, std::atoi(next())) << 20;
        else if (a == "--cell-gpus") o.cell_gpus = next();   // cards for the full visits' cells (CUDA ordinals)
        else if (a == "--expert-gpu")
            o.expert_gpu = std::atoi(next());                    // a card for the RAM experts' entries (a CUDA ordinal)
        else if (a == "--layer-split") o.layer_split = next();   // DEV:A-B: the layers A .. B on card DEV
        else if (a == "--layer-split-back")
            o.split_back = std::max<int64_t>(0, std::atoll(next()));   // the loop's last applications here
        else if (a == "--layer-split-clocks")
            o.split_clocks = next();   // that card's clocks locked while a request runs
        else if (a == "--layer-split-reserve-mib")
            o.split_keep = std::max(0, std::atoi(next()));           // the VRAM it leaves free
        else if (a == "--main-gpu-clocks") o.main_clocks = next();   // this card's clocks locked while a request runs
        else if (a == "--cell-gpu-clocks") o.cell_clocks = next();   // their clocks locked while a request runs
        else if (a == "--cell-gpu-reserve-mib") o.cell_keep = next();   // the VRAM each leaves free ("-": by its use)
        else if (a == "--warm-ms") o.warm_ms = std::max(0, std::atoi(next()));
        else if (a == "--clocks-hold") {   // a time with its unit (1s, 500ms)
            std::string e;
            if (!lamina::program::parse_seconds(next(), o.clocks_hold, e)) {
                std::fprintf(stderr, "lamina: --clocks-hold %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--main-cells")
            o.main_cells = std::max<int64_t>(0, std::atoll(next()));   // (tests: fewer on this card)
        else if (a == "--cell-spread") o.cell_spread = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--spec-lookup") o.lookup = std::max(0, std::atoi(next()));   // prompt lookup's match (0: none)
        else if (a == "--drafter" || a == "--dspark" || a == "--mtp" || a == "--dfly") {
            // the model's block drafter (dspark-*.gguf or mtp.safetensors)
            o.dspark_flag = a;
            o.dspark = next();
            if (!lamina::is_drafter_flag(a, o.dspark)) {   // --mtp N: another path's earlier draft count
                std::fprintf(stderr, "lamina: %s %s is no file: Inkling 2's drafts a window are --drafts-per-step N\n",
                             a.c_str(), o.dspark.c_str());
                return 2;
            }
        } else if (a == "--expert-vram")
            o.expert_vram = (uint64_t) (std::max(0.0, std::atof(next())) * kGiB);   // (in GiB, as the hy4 path's)
        else if (a == "--expert-cache") {                                           // the experts' VRAM at most:
                                                                                    // auto (what the card has),
                                                                                    // or a size (6G, 9500M)
            const std::string v = next();
            std::string e;
            if (v != "auto" && (!lamina::program::parse_size(v, o.expert_vram, e) || o.expert_vram == 0)) {
                std::fprintf(stderr, "lamina: --expert-cache takes auto or a size above 0 (6G, 9500M) on this path\n");
                return 2;
            }
        } else if (a == "--expert-profile") o.expert_profile = next();   // the ranking the experts are placed by
        else if (a == "--expert-profile-save") o.expert_save = next();   // what the routing made of it, written there
        else if (a == "--expert-profile-save-every")
            o.expert_save_every = std::max(0.0, std::atof(next()));   // minutes (0: at the end)
        else if (a == "--cpu-threads" || a == "--pool-workers") o.cpu_threads = std::max(0, std::atoi(next()));
        else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (a == "--spec-min-p") o.spec_min_p = (float) std::atof(next());
        else if (a == "--dspark-reach")
            o.dspark_reach = std::max<int64_t>(0, std::atoll(next()));   // context cells the
                                                                         // drafter's layer
                                                                         // without a window
                                                                         // keeps
        else if (a == "--temperature") o.gen_smp.temperature = (float) std::atof(next());
        else if (a == "--top-p") o.gen_smp.top_p = (float) std::atof(next());
        else if (a == "--top-k") o.gen_smp.top_k = std::atoi(next());
        else if (a == "--min-p") o.gen_smp.min_p = (float) std::atof(next());
        else if (a == "--seed") o.gen_smp.seed = std::strtoull(next(), nullptr, 10);
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {   // the prompt cache's flags
        } else {
            std::fprintf(stderr, "lamina: Inkling 2's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    if (o.max_ctx < 0) {
        std::fprintf(stderr, "lamina: --max-context takes a number of tokens\n");
        return 2;
    }
    if (!o.dspark.empty() && o.drafts != 0)   // a file that is not there, or another model's drafter: said as that
        if (const std::string e =
                lamina::drafter_mismatch(o.dspark_flag, o.dspark, lamina::DrafterKind::DSpark, "Inkling 2",
                                         "DSpark, a dspark-*.gguf or the checkpoint's mtp.safetensors");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
    if (!o.layer_split.empty() && o.layer_split != "0" &&
        (std::sscanf(o.layer_split.c_str(), "%d:%d-%d", &o.split_dev, &o.split_a, &o.split_b) != 3 ||
         o.split_dev < 0)) {
        std::fprintf(stderr, "lamina: --layer-split takes DEV:A-B, a card's CUDA ordinal and its layers\n");
        return 2;
    }
    return 0;
}

/// What the load leaves the engine's setup: the loader's options (the split card's reserve among them), the VRAM
/// this card keeps free for the image encoder's loan, the drafter's reach
struct Loaded {
    LoadOpts lo;
    uint64_t loan = 0;
    int64_t reach = 0;
};

/// The cards' checks, the model's load over them (the cell cards a split may take one of) and the drafter's, where
/// this card has room for it: 0, else the exit code with the reason on stderr
int load_all(Args& o, Model& m, Spark& spark, Loaded& ld) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess) n_dev = 0;
    if (o.split_dev >= n_dev) {
        std::fprintf(stderr,
                     "lamina: --layer-split takes DEV:A-B, a card's CUDA ordinal (this PC has %d) and its layers\n",
                     n_dev);
        return 2;
    }
    if (o.expert_gpu >= n_dev) {
        std::fprintf(stderr, "lamina: --expert-gpu takes a card's CUDA ordinal (this PC has %d)\n", n_dev);
        return 2;
    }
    int main_dev = 0;
    CK(cudaGetDevice(&main_dev));
    CK(cudaSetDevice(main_dev));   // (chosen: OnDevice's scopes go back to it, not to none)
    if (!o.reserve)
        o.reserve = lamina::core::gpu_default_reserve(main_dev);   // (a card the desktop draws on keeps more free)
    std::string err;
    ld.lo.threads = o.threads;
    ld.lo.file_cache = o.file_cache;
    // (what the server's image encoder will borrow on this card for a picture: experts in RAM give way to it; a card
    // that holds every expert keeps it free of cells)
    for (;;) {   // (a card that runs the model's layers - this one, the split's - is no cell card of theirs)
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        const auto it =
            std::find_if(ids.begin(), ids.end(), [&](int32_t d) { return d == main_dev || d == o.split_dev; });
        if (it == ids.end()) break;
        std::fprintf(stderr, "lamina: --cell-gpus: GPU %d runs the model's layers: left out\n", (int) *it);
        const size_t at = (size_t) (it - ids.begin());
        list_take(o.cell_gpus, at);
        list_take(o.cell_keep, at);
        if (o.cell_clocks.find(',') != std::string::npos) list_take(o.cell_clocks, at);   // (one spec: every card's)
    }
    if (o.expert_gpu == main_dev) {
        std::fprintf(stderr, "lamina: --expert-gpu %d is the card that runs the model: left out\n", o.expert_gpu);
        o.expert_gpu = -1;
    }
    ld.loan = lamina::core::gpu_loan_asked(main_dev);   // (lent in whole chunks)
    if (const uint64_t G = lamina::core::vmm_granularity(); G > 0) ld.loan = (ld.loan + G - 1) / G * G;
    ld.lo.reserve = (size_t) (*o.reserve + ld.loan);
    ld.lo.expert_vram = o.expert_vram;
    ld.lo.profile = o.expert_profile;
    ld.lo.max_ctx = o.max_ctx;
    ld.lo.q8 = o.kv == "q8_0";
    ld.lo.cache = o.serve && o.copt.chain > 0;
    ld.lo.sessions = o.serve ? o.sessions : 1;
    ld.lo.cell_cards = !o.cell_gpus.empty();
    ld.lo.sat_back = o.split_back;
    if (o.layer_split.empty() && !o.cell_gpus.empty()) {
        // the next card: the loader's own split, where it comes to one (the card's clocks= and reserve= are then its)
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        if (!ids.empty()) ld.lo.split_try = ids.front();
        ld.lo.more_cards = ids.size() > 1;
        if (ids.size() > 1) {   // (the candidates in turn, the fastest link first: the split's crossings are its)
            const std::vector<int> devs(ids.begin(), ids.end());
            const std::vector<lamina::core::GpuProbe> pr = lamina::core::probe_gpus(devs, main_dev);
            std::vector<size_t> order(ids.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return pr[a].h2d_gbps > pr[b].h2d_gbps; });
            const std::vector<std::string> keeps = split_list(o.cell_keep);
            for (const size_t i : order) {
                ld.lo.split_cands.push_back(ids[i]);
                const bool set = i < keeps.size() && !keeps[i].empty() && std::isdigit((unsigned char) keeps[i][0]);
                ld.lo.split_reserves.push_back(o.split_keep >= 0 ? (uint64_t) o.split_keep << 20
                                               : set             ? (uint64_t) std::atoll(keeps[i].c_str()) << 20
                                                                 : lamina::core::gpu_default_reserve(ids[i]));
            }
            std::string said;
            for (const size_t i : order)
                said +=
                    " GPU " + std::to_string(ids[i]) + " " + std::to_string((int) (pr[i].h2d_gbps + 0.5)) + " GB/s,";
            said.pop_back();
            std::fprintf(stderr, "lamina: a split's card by the links:%s\n", said.c_str());
        }
        if (o.split_keep < 0 && !o.cell_keep.empty() && std::isdigit((unsigned char) o.cell_keep[0]))
            o.split_keep = std::atoi(o.cell_keep.c_str());
    }
    if (o.split_dev >= 0) {
        ld.lo.sat_dev = o.split_dev;
        ld.lo.sat_lo = o.split_a;
        ld.lo.sat_hi = o.split_b;
        ld.lo.more_cards = !o.cell_gpus.empty();
    }
    if (const int card = ld.lo.sat_dev >= 0 ? ld.lo.sat_dev : ld.lo.split_try; card >= 0)
        ld.lo.sat_reserve = o.split_keep >= 0 ? (uint64_t) o.split_keep << 20 : lamina::core::gpu_default_reserve(card);
    ld.lo.prefill = o.prefill;
    ld.lo.ram_reserve = (uint64_t) o.copt.ram_reserve_mib << 20;
    const bool own_split = ld.lo.sat_dev < 0;
    // the split's card's and the cell cards' peer copies with this one, checked before the model fills them (a
    // process of its own)
    {
        std::vector<int> devs{main_dev};
        if (const int card = ld.lo.sat_dev >= 0 ? ld.lo.sat_dev : ld.lo.split_try; card >= 0 && card != main_dev)
            devs.push_back(card);
        for (const int32_t d : lamina::program::parse_ids(o.cell_gpus.c_str()))
            if (d >= 0 && std::find(devs.begin(), devs.end(), (int) d) == devs.end()) devs.push_back((int) d);
        if (devs.size() > 1) lamina::core::PeerLinks::get().check(devs);
    }
    if (!load(o.model, m, ld.lo, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    if (own_split && m.sat_dev >= 0) {
        // the loader's own split: that cell card runs layers (its clocks= and reserve= the split's), the others hold
        // cells as before
        const std::vector<int32_t> ids = lamina::program::parse_ids(o.cell_gpus.c_str());
        const size_t at = (size_t) (std::find(ids.begin(), ids.end(), m.sat_dev) - ids.begin());
        list_take(o.cell_gpus, at);
        list_take(o.cell_keep, at);
        if (o.cell_clocks.find(',') == std::string::npos) {   // (one lock for every card)
            if (o.split_clocks.empty()) o.split_clocks = o.cell_clocks;
        } else if (const std::string its = list_take(o.cell_clocks, at); o.split_clocks.empty()) {
            o.split_clocks = its;
        }
        if (m.sat_reserve > 0) ld.lo.sat_reserve = m.sat_reserve;
    }
    ld.reach = lamina::inkling2::drafter_reach(o.dspark_reach, m.in_ram, o.max_ctx, ld.lo.sessions);
    if (!o.dspark.empty() && o.drafts != 0) {
        // The drafter is VRAM the cells do not get (its file, its rings at that reach, ~0.16 GiB of its head's tables
        // and buffers): where this card alone holds the context and would hold under the floor with it, it is left out.
        bool room = true;
        if (o.cell_gpus.empty()) {
            size_t fr = 0, tot = 0;
            CK(lamina::core::device_mem_info(&fr, &tot));
            std::error_code ec;
            const std::filesystem::path ds(std::u8string(o.dspark.begin(), o.dspark.end()));
            const uint64_t file = (uint64_t) std::filesystem::file_size(ds, ec);
            const Geometry& g = m.g;
            const uint64_t cell = (uint64_t) g.cell_bytes(o.kv == "q8_0");
            const uint64_t ring = (uint64_t) (g.n_visits() - g.n_full_visits()) * 2 * cell * (uint64_t) ring_cells(g);
            const uint64_t want =
                (uint64_t) (o.max_ctx > 0 ? std::min<int64_t>(o.max_ctx, kContextFloor) : kContextFloor) *
                (uint64_t) g.n_full_visits() * 2 * cell;
            // (a chunk of 128 rows at least, the rings and the cache's image of them, the graphs)
            const uint64_t rest = ring * (uint64_t) (ld.lo.sessions + (ld.lo.cache ? 1 : 0)) +
                                  (o.prefill > 0 ? 230ull << 20 : 0) + (64ull << 20);
            const uint64_t its = ec ? 0
                                    : lamina::inkling2::drafter_weights_bytes(o.dspark, file) +
                                          (uint64_t) ld.lo.sessions * lamina::inkling2::drafter_file_rings_bytes(
                                                                          o.dspark, ld.reach, o.kv == "q8_0") +
                                          (160ull << 20);
            room = ec || its + want + rest + *o.reserve <= fr;
            if (!room)
                std::fprintf(stderr,
                             "lamina: the drafter is left out: beside it this GPU's VRAM would hold a context under "
                             "%lld tokens\n",
                             (long long) (want / ((uint64_t) g.n_full_visits() * 2 * cell)));
        }
        if (room) {
            if (!load_spark(o.dspark, m, spark, err)) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr,
                         "lamina: the drafter (%d layers, a block of %d rows): %.2f GiB on the GPU, loaded in %.1f s\n",
                         spark.n_layer, spark.block, spark.gib, spark.load_s);
        }
    }
    return 0;
}

/// The engine's settings from the command line and the load, its start (init) and the drafts': 0, else the exit
/// code with the reason on stderr
int configure(const Args& o, const Model& m, Spark& spark, const Loaded& ld, Engine& E, Drafts& dr) {
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr,
                     "lamina: the model's chat template names no token for a picture's rows, so --vision has no "
                     "cells to fill\n");
        return 2;
    }
    E.cpu_threads = o.cpu_threads;
    E.expert_gpu = m.in_ram ? o.expert_gpu : -1;
    E.profile_save = o.expert_save;
    E.profile_every = o.expert_save_every > 0 ? o.expert_save_every * 60.0 : 1e18;
    if (!spark.layers.empty()) E.sp = &spark;
    E.sp_reach = ld.reach;
    E.use_graphs = o.graphs;
    E.cache_on = ld.lo.cache;
    E.sessions_asked = ld.lo.sessions;
    for (const int d : lamina::program::parse_ids(o.cell_gpus.c_str())) E.cell_devs.push_back(d);
    E.main_limit = o.main_cells;
    E.spread = o.cell_spread;
    E.clocks_hold = o.clocks_hold;
    E.sat_clocks = o.split_clocks;
    E.main_clocks = o.main_clocks;
    E.sat_keep = ld.lo.sat_reserve;
    E.cell_clocks = split_list(o.cell_clocks);
    for (const std::string& v : split_list(o.cell_keep))
        E.cell_keep.push_back(v.empty() || v == "-" ? -1 : std::max<int64_t>(0, std::atoll(v.c_str())));
    E.prefill = o.prefill;
    if (o.prefill_max >= 0) E.prefill_max = o.prefill_max;
    if (o.park_vram >= 0) E.park_here = o.park_vram != 0;
    E.loan = m.in_ram ? 0 : (size_t) ld.loan;
    if (E.loan > 0)
        std::fprintf(stderr, "lamina: %llu MiB of this GPU stay free of cells for the image encoder's loan\n",
                     (unsigned long long) (E.loan >> 20));
    E.init(m, o.max_ctx, o.kv == "q8_0", o.kv_grow, (size_t) *o.reserve + E.loan);
    std::vector<float>().swap(spark.w2);   // (a folded head's floats: on the card as bytes now)
    std::vector<float>().swap(spark.w2_bias);
    dr.init(E, o.lookup);
    if (E.sp != nullptr) {
        dr.per_step = o.drafts < 0 ? kMaxT - 1 : o.drafts;
        dr.min_p = o.spec_min_p;
    }
    return 0;
}

/// Generate mode: --tokens (with --emb's pictures), --n tokens greedy, sampled or drafted, --force's ids fed in
/// their place, --dump-full-logits
int generate(Engine& E, Drafts& dr, const Model& m, Args& o) {
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;
    if (const std::string e =
            lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx, prompt, forced, o.gen.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    ImgReq ir;
    if (!o.gen.emb.empty()) {
        if (const std::string ve = lamina::program::image_cells(o.gen.emb, prompt, {m.image_pad}, m.g.n_embd, {}, ir);
            !ve.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", ve.c_str());
            return 2;
        }
        E.img = &ir;
    }
    FILE* ff = o.gen.dump_full.empty() ? nullptr : std::fopen(o.gen.dump_full.c_str(), "wb");
    if (E.sat || E.main_locked) E.clocks.hold();   // (the run is one request)
    const auto t0 = Clock::now();
    if (E.feed(prompt.data(), (int64_t) prompt.size(), nullptr) != 0) {
        std::fprintf(stderr, "lamina: no VRAM for the prompt's cells\n");
        return 1;
    }
    CK(cudaStreamSynchronize(E.st));
    const double pp_ms = ms_since(t0);
    E.prof_print("the prompt");
    const auto t1 = Clock::now();
    std::vector<int32_t> gen;
    DraftCount drafts;
    const bool along = !forced.empty() && ff == nullptr && dr.on();   // the windows timed along a fixed text
    if (!along && (ff != nullptr || !forced.empty())) {               // a reference's run: its tokens a row
                                                                      // at a time, each row's logits kept
        std::vector<float> lg;
        E.host_logits(0, lg);
        for (int i = 0; i < o.gen.n_gen; ++i) {
            const int a = argmax_row(lg);
            gen.push_back(a);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if (i + 1 == o.gen.n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
            if (nx < 0) break;
            if (dr.fake > 0) {   // (a test's: the token as a window's first row, its drafts dropped)
                const std::vector<int32_t> win((size_t) std::min<int64_t>(dr.fake + 1, E.ctx - E.pos()), nx);
                if (win.empty() || !E.forward(win.data(), (int) win.size(), (int) win.size(), true)) break;
                E.host_logits(0, lg);
                E.keep(1);
                continue;
            }
            if (!E.forward(&nx, 1, 1)) break;
            E.host_logits(0, lg);
        }
    } else {   // as a request's: the sampler's tokens (greedy unless --temperature), windows of a token and its drafts
        E.seq = prompt;
        Windows answer(
            E, dr, lamina::program::sampler_params(o.gen_smp), lamina::program::penalty_history(prompt),
            along ? (long long) forced.size() : o.gen.n_gen,
            [&](int32_t t) {
                gen.push_back(t);
                return (int) gen.size() < (along ? (int) forced.size() : o.gen.n_gen);
            },
            nullptr, along ? &forced : nullptr);
        for (bool on = answer.begin(); on; on = answer.step()) {}
        drafts = answer.count;
    }
    const double tg_ms = ms_since(t1);
    E.prof_print("generation");
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), tg_ms,
                                     drafts.summary() + E.ram_summary() + "; MiB of VRAM free: " + E.vram_free());
    E.profile_write(true);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    // (the cards' count is the run's: check_args makes no CUDA call, which would fix CUDA's cards before lamina
    // narrows them)
    if (check_only) return 0;
    Model m;
    Spark spark;
    Loaded ld;
    if (const int rc = load_all(o, m, spark, ld); rc != 0) return rc;
    Engine E;
    Drafts dr;
    if (const int rc = configure(o, m, spark, ld, E, dr); rc != 0) return rc;
    if (o.serve) {
        Serve sv(E, m.eos, o.copt, dr, o.warm_ms);
        const int rc = sv.run();
        E.profile_write(true);
        return rc;
    }
    return generate(E, dr, m, o);
}

}   // namespace lamina::inkling2

int lamina::inkling2::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::inkling2::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
