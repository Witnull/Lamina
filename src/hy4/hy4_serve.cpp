// src/hy4/hy4_serve.cpp - the Hy4-flash engine's protocol (--serve: Serve, its conversation cache) and its command
// line (run_engine: the parse, the setup, generate mode); lamina::hy4::run and check_args (lamina/hy4/engine.hpp).
#include "hy4_dfly_file.hpp"
#include "hy4_engine.hpp"
#include "hy4_stage.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/encoder_loan.hpp"
#include "lamina/program/read_share.hpp"

using lamina::program::serve_print;

namespace lamina::hy4 {

// ------------------------------------------------------------------------------------------------ serve
/// lamina's engine protocol: GEN <max_new> [key=value ...] <ids>, or with --vision GENI <max_new> [keys] <file> <ids>
/// (the file lamina-vision's rows of the prompt's pictures) -> RESUME (the tokens the state already held), PP lines
/// while the prompt is read, a T line a token, DONE; STOP ends a request at its next step, QUIT the loop.  With several
/// sessions (--batch N) also BGEN and BGENI <slot>: the answer goes on in the slot after its first token
/// (lamina/program/batch_slots.hpp), a window in turn with the others'.
/// --serve's conversation cache (lamina/core/prompt_cache.hpp, the other paths' options): a request continues from the
/// longest start of its prompt the engine holds - the live conversation's end or a few cells before it (kRewind: its
/// rings keep them), one of its checkpoints, or a conversation another request replaced, parked in RAM or on the disk
/// tier with its sparse layers' cells and pooled keys.
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const lamina::core::CacheOptions& o) : SequenceCache(o, e.ckpt_bytes(), e.n_sessions()), E(e) {}

protected:
    void session_select(int s) override { E.select(s); }
    bool session_holds(int s) const override { return E.session_of(s).kv_mapped > 0; }
    void session_emptied() override { E.empty_session(); }
    bool kv_from(int from, int64_t cells) override {
        const int to = E.session;
        if (!ensure_kv(cells)) return false;
        E.select(from);
        const std::vector<lamina::core::KvSpan> theirs = E.cells_spans(0, cells, cells, nullptr);
        E.select(to);
        const bool ok = lamina::core::kv_spans_copy(theirs, E.cells_spans(0, cells, cells, nullptr));
        return soft(cudaStreamSynchronize(E.st)) && ok;
    }
    bool state_save(int64_t pos, void* host, bool filled) override {
        (void) pos;   // (at the live length: the state now, or a buffer the run filled there)
        return filled || E.state_out(static_cast<uint8_t*>(host));
    }
    bool state_load(int64_t pos, const void* host) override {
        return E.state_in(pos, static_cast<const uint8_t*>(host));
    }
    void state_zero() override { E.state_reset(); }
    bool state_rewind(int64_t pos) override {
        E.cut(pos);
        return true;
    }
    uint64_t kv_bytes(int64_t cells) const override { return E.cells_bytes(0, cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        return E.cells_range(0, cells, held, host, to_host);
    }
    std::vector<lamina::core::KvSpan> kv_spans(int64_t cells, int64_t held, uint8_t* host, bool) override {
        return E.cells_spans(0, cells, held, host);
    }
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        return E.cells_range(lo, hi, held, host, to_host);
    }
    uint64_t kv_range_bytes(int64_t lo, int64_t held) const override { return E.cells_bytes(lo, held); }
    void kv_settle() override {   // (the device's sync, the warm-up paused: it would wait for the warm-up's rest)
        const lamina::core::WarmUp::Pause wp(&E.warm);
        SequenceCache::kv_settle();
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.cells_pack(lo, hi, copy, held, out);
    }
    int64_t kv_unit() const override { return E.m->g.idx_pool; }
};

struct Serve {
    /// A request through its steps: its line parsed (parse), where the state continues from (resume), the prompt's
    /// read, the answer a window at a time (begin, turn), its end
    struct Request {
        bool geni = false;
        int slot = -1;           // BGEN's (-1: GEN)
        bool admitted = false;   // it decodes in its slot
        bool stop = false;       // BSTOP
        int session = 0;
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        const float* bias = nullptr;   // its logit_bias row
        size_t reuse = 0;
        std::vector<float> lg;
        int64_t fresh = 0;   // the prompt's tokens past `reuse`
        int64_t noted = 0;   // the cache has the session's tokens up to `noted`
        int last = 0;        // the logits row of the read's last token (host_logits)
        double prompt_ms = 0;
        int64_t landed0 = 0;      // the slots' copies landed before the answer
        int moved_at_start = 0;   // the slots' copies planned at its start
        lamina::kernels::SamplerParams sp;
        std::vector<int32_t> hist;   // the text, for the penalties
        std::vector<int32_t> rows;   // drafted: the tokens the MTP block has not caught up with
        int32_t next = -1;           // the token after the last window
        bool going = false;
        long long hits = 0, lookups = 0;   // of its windows' routed entries
        long long produced = 0;
        const char* finish = proto::kFinishLength;
        long long offered = 0, kept = 0;
        Clock::time_point decode_from;
        double decode_ms = 0;
    };

    Engine& E;
    int32_t eos = -1;
    lamina::program::ServeInput* in = nullptr;   // run()'s input lines, while it runs

    Serve(Engine& e, int32_t eos_id, int drafts_, const lamina::core::CacheOptions& co)
        : E(e), eos(eos_id), slots(e.n_sessions()), share(true, true), drafts(drafts_) {
        copt = co;
        for (int b = 0; b <= slots.count(); ++b) biases.push_back(std::make_unique<lamina::program::BiasRow>());
        if (copt.chain <= 0) {
            lamina::core::log_cache_off();
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        cache->whole_prompt = true;   // (a prompt's end is a checkpoint with its logits)
        cache->free_rewind = kRewind;
        cache->room_ahead = kMaxT;
        cache->ensure_kv = [this](int64_t cells) {
            if (!E.room(cells)) return false;
            E.ensure(cells);
            return true;
        };
        cache->open(copt, ", one at each " + std::to_string(copt.every) + " cells of a read",
                    lamina::core::kib_a_token((double) E.cells_bytes(0, E.m->g.idx_pool) / E.m->g.idx_pool));
    }
    lamina::program::TurnSlots<Request> slots;
    lamina::program::ReadShare share;                                // a prompt's read beside the slots
    std::vector<std::unique_ptr<lamina::program::BiasRow>> biases;   // a slot each, the last a request's without one
    bool reading = false;                                            // a prompt's read is under way
    int drafts = 0;                                                  // the drafter's drafts a window (E.drafts_on)
    std::vector<int32_t> prev_prompt;   // the request before's prompt: where the next one leaves it
    lamina::core::CacheOptions copt;
    std::unique_ptr<Cache> cache;   // null: off
    /// The CACHE line (the server's conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (cache) serve_print("%s\n", cache->cache_line().c_str());
    }

    // The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    // server has it borrow (its "vision" section's "lend"): for a new picture it asks for memory of the main GPU,
    // mapped here from the chunks its last expert slots give up (and the free VRAM above the reserve), as the prompt
    // path's pass buffers are; given back, the slots grow again and the residents they displaced are queued back.
    std::unique_ptr<lamina::core::VmmRange> enc_vm;
    void enc_back() {
        if (!enc_vm) return;
        {
            const lamina::core::WarmUp::Pause wp(&E.warm);
            CK(cudaDeviceSynchronize());   // the encoder's last kernels
        }
        E.spare.unmap_from(*enc_vm, 0, enc_vm->chunks());
        enc_vm.reset();
        E.slots_back(0);
        const int q = E.queue_restore(0);
        std::fprintf(stderr,
                     "lamina: the image encoder's loan back to the main GPU's slots (%d residents queued back)\n", q);
    }
    void lend(const std::string& line, bool in_process) {
        long long dev = -1;
        unsigned long long bytes = 0;
        const int s0 = E.gpus.empty() ? 0 : E.gpus[0].S;
        std::string why = lamina::program::lend_refusal(line, in_process, enc_vm != nullptr, dev, bytes);
        if (!why.empty()) {
        } else if (dev != E.main_dev) {
            why = "Hy4-flash's engine lends on its main GPU alone (GPU " + std::to_string(E.main_dev) + ")";
        } else if (!E.elastic) {
            why = "the main GPU's slots are not mapped in chunks (--no-kv-grow, or no VMM)";
        } else {
            auto vm = std::make_unique<lamina::core::VmmRange>();
            if (!vm->reserve(bytes)) {
                why = "no address range of " + std::to_string(bytes >> 20) + " MiB";
            } else if (!E.lend_chunks(0, vm->chunks())) {
                why = "the main GPU's slots cannot spare " + std::to_string(bytes >> 20) + " MiB";
            } else {
                auto take = [&] { return E.spare.take(); };
                if (vm->map_range(0, vm->chunks(), take)) {
                    enc_vm = std::move(vm);
                } else {
                    E.spare.unmap_from(*vm, 0, vm->chunks());
                    E.slots_back(0);
                    E.queue_restore(0);
                    why = "the main GPU has no " + std::to_string(bytes >> 20) + " MiB to map";
                }
            }
        }
        if (why.empty()) {
            const long long out = (long long) (s0 - E.gpus[0].S) * (long long) E.lent_layers();
            lamina::program::print_lent(
                enc_vm->base(), (unsigned long long) enc_vm->chunks() * lamina::core::vmm_granularity(), out, out);
        } else {
            lamina::program::print_no_loan(why);
        }
    }

    void request(const std::string& line) {
        if (enc_vm) {   // the encoder may still work in the chunks: the slots' windows meanwhile
            const bool came = lamina::program::await_unlend(*in, [this] { return slot_turn(); });
            enc_back();
            if (came) lamina::program::print_unlent();
        }
        E.warm.begin();   // a request after a pause: the cards brought up beside its first work
        struct Ended {    // the request's end, for the next one's pause
            lamina::core::WarmUp& w;
            ~Ended() { w.end(); }
        } ended{E.warm};
        const lamina::program::TurnSlots<Request>::UnderWay under_way{slots};
        auto r = std::make_unique<Request>();
        if (!parse(line, *r) || !resume(*r) || !read(*r)) return;
        begin(*r);
        if (r->slot >= 0) {
            admit(std::move(r));
            return;
        }
        while (r->going) {
            turn(*r);
            (void) slot_turn();
        }
        answer(*r);
    }

    /// The line into `r` and its pictures: false, the ERR line sent, where the request does not run
    bool parse(const std::string& line, Request& r) {
        const auto& g = E.m->g;
        const lamina::program::GenHead head = *lamina::program::gen_head(line);   // (serve_lines sends no other line)
        r.geni = head.geni;
        r.slot = head.slot;
        if (head.batch && !slots.free(r.slot)) {
            lamina::program::print_no_slot(slots.count());
            return false;
        }
        std::string bad = lamina::program::parse_gen(head.rest, r.geni, r.rq);
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, g.n_vocab, E.ctx - kMaxT);
        lamina::program::BiasRow& bias = head.batch ? *biases[(size_t) r.slot] : *biases.back();
        if (bad.empty()) (void) bias.set(r.rq.smp.bias, g.n_vocab, r.bias, bad);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        std::vector<int32_t>& ids = r.rq.ids;
        const std::vector<uint64_t>& img_keys = r.rq.img_keys;
        const std::string& emb = r.rq.emb;
        if (r.geni) {
            if (!E.vision) {
                serve_print("ERR this engine was started without --vision\n");
                return false;
            }
            if (const std::string ve =
                    lamina::program::image_cells(emb, ids, {E.m->image_pad, E.m->video_pad}, g.n_embd, img_keys, r.ir);
                !ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        in->start_request();
        return true;
    }

    /// Room for `cells` cells in the selected session: where the main GPU's slots do not hold them, the cells of the
    /// other sessions no request runs in go, their conversations parked
    bool make_room(int64_t cells) {
        if (cache) return cache->make_room(E.session, cells, slots.in_use());
        const int here = E.session;
        for (int s = 0; !E.room(cells) && s < E.n_sessions(); ++s) {
            if (s == here || (slots.in_use() >> s & 1) != 0) continue;
            E.select(s);
            E.empty_session();
            E.select(here);
        }
        return E.room(cells);
    }

    /// The start's choice: with the cache the longest start of the prompt it holds, else the held sequence where the
    /// prompt extends it; the state set there (RESUME).  False, the ERR line sent: every session decodes in a slot, or
    /// the main GPU has no room for the prompt's cells beside theirs
    bool resume(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        // what the state continues from: with the cache the longest start of the prompt it holds (a session's
        // conversation, its end or a few cells before it, a checkpoint of it, a conversation parked in RAM or on the
        // disk tier), the engine's state set there; without it the held sequence where the prompt extends it
        int64_t held = 0;
        if (cache) {
            std::vector<lamina::core::ImgKey> keys;   // each picture's first cell, its key and its cells
            for (const auto& pc : r.ir.pictures) keys.push_back({pc.cell, lamina::core::picture_key(pc.key, pc.n)});
            held = cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), keys, 0, slots.sessions(), &r.session);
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
        if (!make_room((int64_t) ids.size() + kMaxT)) {
            serve_print("ERR no VRAM for the prompt's %zu tokens of context\n", ids.size());
            return false;
        }
        if (slots.on()) E.ensure((int64_t) ids.size() + kMaxT);   // (before another session's growth takes it)
        const std::vector<int32_t> was = E.seq;   // (the suffix drafter's history follows the tokens kept)
        if (cache) {
            r.reuse = (size_t) held;
            if (r.reuse == ids.size() && !E.logits_held) {   // (a whole prompt without its logits: read again)
                cache->set(0, static_cast<const int32_t*>(nullptr), 0);
                E.state_reset();
                r.reuse = 0;
            }
        } else {
            r.reuse = lamina::program::held_extends(E.seq, ids);
            if (r.reuse == 0) E.state_reset();
        }
        E.seq.assign(ids.begin(), ids.begin() + (ptrdiff_t) r.reuse);
        E.sfx_ok = std::min(E.sfx_ok, lamina::program::same_start(was, ids, r.reuse));
        if (r.reuse == ids.size()) r.lg = E.held_logits;   // the held prompt again: its checkpoint has the first pick's
        E.logits_held = false;
        E.mrope_set(r.geni ? &r.ir : nullptr);
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
        return true;
    }

    /// The tokens the read's next piece takes of the `left` ones: all of them while no slot decodes, else a chunk, cut
    /// as Engine::feed cuts them
    int64_t piece(int64_t left) const {
        if (!slots.decoding()) return left;
        const int64_t chunk = E.chunk_cap > 0 ? E.chunk_cap : lamina::program::ReadShare::kDenseRows;
        const int64_t most = share.rows((int) chunk), pieces = (left + most - 1) / most;
        return (left + pieces - 1) / pieces;
    }

    /// The prompt's tokens past the start through the engine, the read's checkpoints on the way and at its end:
    /// false, DONE sent, where a STOP ended it
    bool read(Request& r) {
        const auto& g = E.m->g;
        std::vector<int32_t>& ids = r.rq.ids;
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        int64_t done = 0;
        lamina::program::ProgressLines pp(r.fresh, t0);
        // the read's checkpoints besides the multiples of snap_every, each at the last multiple of the indexer's pool
        // at or before its place (and `past` cells or more past the start it resumes from): behind the prompt's last
        // picture or video; where it leaves the request before (its pictures compared: their cells' ids are their
        // keys') and a few cells before the end of a last message the request before held 256 tokens or more of, a
        // message that grows between requests; before the last message, its turn's first token (a client that sends
        // that message again after each new turn leaves the prompt there); a place where the prompt leaves the request
        // before up to kNearStart cells into that message (a sibling's: its role, the words the two share) taken at the
        // message's start instead, which serves both
        Engine::Snaps snaps;
        {
            const int64_t n = (int64_t) ids.size();
            auto want = [&](int64_t place, int64_t past) {
                const int64_t at = place / g.idx_pool * g.idx_pool;
                if (cache && at > (int64_t) r.reuse + past && at < n && at % E.snap_every != 0 &&
                    !cache->has_checkpoint(at) && !snaps.wants(at))
                    snaps.wanted.push_back(at);
            };
            for (int64_t i = r.geni ? n : 0; i-- > 0;)
                if (r.ir.cell_row[(size_t) i] >= 0) {
                    want(i + 1, 0);
                    break;
                }
            const int64_t d =
                (int64_t) lamina::program::same_start(prev_prompt, ids, (size_t) std::max<int64_t>(0, n - 1));
            const Model& md = *E.m;
            const bool tags = md.turn_start >= 0 && md.turn_middle >= 0 && md.turn_end >= 0;
            int64_t q = n;   // the last message's turn (the answer's: the generation prompt)
            for (int64_t i = n - 1; tags && i > (int64_t) r.reuse; --i)
                if (ids[(size_t) i] == md.turn_start) {
                    q = i;
                    break;
                }
            // the message before it: its turn's first token (before its role), its text's first cell
            const lamina::core::LastMessage lm =
                tags ? lamina::core::last_message(
                           q, (int64_t) r.reuse, [&](int64_t i) { return ids[(size_t) i] == md.turn_end; },
                           [&](int64_t i) {
                               int64_t body = i;
                               while (body > 0 && ids[(size_t) body - 1] != md.turn_middle) --body;
                               int64_t open = body;
                               while (open > 0 && ids[(size_t) open] != md.turn_start) --open;
                               return std::pair<int64_t, int64_t>(open, body);
                           })
                     : lamina::core::LastMessage{};
            const lamina::core::MessageMarks mm = lamina::core::message_marks(lm, d, (int64_t) r.reuse, d, q < n);
            int64_t fork = d, last_msg = mm.last_msg;
            lamina::core::near_start(fork, last_msg);
            want(fork, lamina::core::kMarkReach);
            if (mm.msg_end > 0) want(mm.msg_end, lamina::core::kMarkReach);
            if (last_msg > 0) want(last_msg, lamina::core::kMarkReach);
            std::sort(snaps.wanted.begin(), snaps.wanted.end());
            prev_prompt = ids;
        }
        r.noted = (int64_t) r.reuse;
        auto note = [&](int64_t upto) {
            if (!cache || upto <= r.noted) return;
            cache->set(r.noted, ids.data() + r.noted, upto - r.noted);
            r.noted = upto;
        };
        if (cache) {
            snaps.take = [&](int64_t at, void* filled) {
                note(at);
                cache->checkpoint(at, filled);
            };
            snaps.buffer = [&] { return cache->prepare_more(); };
        }
        E.dump_route(2, 0, 0, nullptr);
        share.start();
        bool stopped = false;
        reading = true;
        while (done < r.fresh && !stopped) {   // whole, or beside the slots' windows a piece at a time
            const int64_t from = done, n = piece(r.fresh - from), left = r.fresh - from - n;
            const auto piece_from = Clock::now();
            E.img = r.geni ? &r.ir : nullptr;
            r.last = E.feed(
                ids.data() + r.reuse + from, n,
                [&](int64_t d) {
                    done = from + d;
                    pp.at(done);
                    return !in->stop.load();
                },
                cache ? &snaps : nullptr, left > 0 ? piece(left) : 0);
            E.img = nullptr;
            if (done == r.fresh) break;
            stopped = r.last < 0 || in->stop.load();
            if (stopped) break;
            if (cache && E.snap_due(snaps)) snaps.take(E.pos(), nullptr);
            share.beside(ms_since(piece_from), [this] { return slot_turn(); });
            E.select(r.session);
        }
        reading = false;
        note((int64_t) r.reuse + done);
        E.trace_print("the prompt");
        r.prompt_ms = ms_since(t0);
        if (stopped) {
            if (cache) cache->shed();
            print_cache();
            lamina::program::print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) done);
            if (r.slot >= 0) lamina::program::print_admitted(r.slot, false);
            if (cache) cache->spare();
            return false;
        }
        if (r.fresh > 0) {
            E.host_logits(r.last, r.lg);
            if (cache && r.fresh > 1) {   // the prompt's end with its logits (not a stopped answer's one token going
                                          // on)
                E.end_logits = &r.lg;
                cache->checkpoint((int64_t) ids.size(), nullptr, true);
                E.end_logits = nullptr;
            }
        } else {   // (the checkpoint's logits: the first pick's, back on the device)
            E.logits_in(r.lg);
        }
        return true;
    }

    /// The answer's start: score='s line and the first token, the prompt's last row's pick
    void begin(Request& r) {
        E.settle(false);
        r.landed0 = E.moves_landed;
        // the slots toward the prompt's routing, beside the answer
        r.moved_at_start = E.move_at_start > 0 ? E.plan_moves(E.move_at_start, false) : 0;
        r.sp = lamina::program::sampler_params(r.rq.smp);
        r.sp.logit_bias = r.bias;
        r.hist = lamina::program::penalty_history(r.rq.ids);
        E.dump_route(3, 0, 0, nullptr);
        r.decode_from = Clock::now();
        // score=: the ids' log-probabilities from the logits the read left (or the checkpoint brought back)
        if (!r.rq.score.empty())
            lamina::program::print_logprobs(r.rq.score, r.lg.empty() ? nullptr : r.lg.data(), (int64_t) r.lg.size());
        // (the read's logits row, or row 0 for a snapshot's)
        r.next = E.pick_next(r.sp, r.fresh > 0 ? r.last : 0, r.hist);
        take_next(r);
    }

    /// A token of the answer sent: false, `finish` said, where the answer ends after it
    bool emit(Request& r, int32_t t) {
        lamina::program::print_token(r.admitted ? r.slot : -1, t);
        ++r.produced;
        r.hist.push_back(t);
        const int64_t after = E.pos() + kMaxT + 1;   // a window's cells
        const bool full = r.produced >= r.rq.max_new || after >= E.ctx - kMaxT || !E.room(after);
        const char* const f = lamina::program::finish_of(t == eos, r.admitted ? r.stop : in->stop.load(), full);
        if (f != nullptr) r.finish = f;
        return f == nullptr;
    }

    /// The token after the last window sent; the answer ends there or goes on
    void take_next(Request& r) {
        E.step_moves();
        if (r.next < 0) {   // the state holds the non-finite rows: not continued, nor is anything else the cache holds
            r.finish = proto::kFinishNonfinite;
            r.going = false;
            E.state_reset();
            if (cache) cache->poison(r.session);
            lamina::program::log_nonfinite();
        } else {
            r.going = emit(r, r.next);
        }
        settle(r);
    }

    /// The answer's next window, in its session: the last token sent and its drafts
    void turn(Request& r) {
        E.select(r.session);
        // (this window's cells and the next one's, which emit looks for: an idle session's where the others' have
        // taken the room; none: the answer ends as at the context's end)
        if (slots.on() && !make_room((int64_t) E.seq.size() + 2 * (kMaxT + 1))) {
            r.going = false;
            settle(r);
            return;
        }
        const int64_t hits = E.hits, lookups = E.lookups;
        const long long before = r.produced;
        bool stopped = false;
        if (E.windows_on()) {
            r.rows.push_back(r.next);
            const int n = (int) std::min<long long>(drafts, r.rq.max_new - r.produced);
            // (the window's history: the text before the last token, its first row's)
            const Engine::Window w = E.drafted(r.rows, n, r.sp, r.hist.data(), (int64_t) r.hist.size() - 1,
                                               [&](int32_t t, int) { return !(stopped = !emit(r, t)); });
            r.offered += (long long) w.drafts.size();
            r.kept += w.kept;
            r.next = w.next;
        } else {
            const int32_t one = r.next;
            E.forward(&one, 1);
            r.next = E.pick_next(r.sp, 0, r.hist);
        }
        r.hits += E.hits - hits;
        r.lookups += E.lookups - lookups;
        if (stopped) {
            r.going = false;
            settle(r);
            return;
        }
        E.rebalance(before, r.produced);
        if (!reading) E.maybe_lend(r.produced);
        take_next(r);
    }

    /// After a window: the cache told the tokens the state took; at the answer's end the MTP block caught up
    void settle(Request& r) {
        if (!r.going && r.next != -1 && E.drafts_on && E.m->has_mtp && !r.rows.empty() &&
            E.pos() >= (int64_t) r.rows.size())
            E.mtp_catch_up(r.rows.data(), (int64_t) r.rows.size(), E.pos() - (int64_t) r.rows.size());
        for (; cache && r.noted < E.pos(); ++r.noted) cache->append(r.session, E.seq[(size_t) r.noted]);
        r.decode_ms = ms_since(r.decode_from);
    }

    /// A window of the slot whose turn it is: false, none decodes
    bool slot_turn() {
        in->take_slot_stops([this](int b) { slots.stop(b); });
        Request* const r = slots.next();
        if (r == nullptr) return false;
        turn(*r);
        if (!r->going) {
            lamina::program::print_slot_done(r->slot, r->produced, r->finish, r->decode_ms, r->kept, r->offered);
            slot_ended(r->slot);
        }
        E.warm.end();   // (no pause while a slot decodes)
        return true;
    }

    /// A BGEN request's prompt is read and its first token out: it goes on in its slot, unless that token ended it
    void admit(std::unique_ptr<Request> r) {
        if (cache) cache->shed();
        print_cache();
        print_done(*r);
        lamina::program::print_admitted(r->slot, r->going);
        if (cache) cache->spare();
        r->admitted = true;
        const Request& in_slot = slots.put(std::move(r));
        if (!in_slot.going) slot_ended(in_slot.slot);
    }

    /// The slot is free, its session's conversation the cache's.  Beside a prompt's read, whose checkpoints may still
    /// be on their way into the cache's buffers, those wait for that request's end.
    void slot_ended(int b) {
        const std::unique_ptr<Request> r = slots.take(b);
        rest(*r, "; slot " + std::to_string(r->slot) + ", session " + std::to_string(r->session));
        if (!cache) return;
        cache->touch(r->session);
        cache->log_summary();
        if (reading) return;
        cache->shed();
        cache->spare();
    }

    void print_done(const Request& r) {
        lamina::program::print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, r.kept, r.offered,
                                     r.reuse, r.hits, r.lookups, (long long) r.fresh, 0});
    }

    /// CACHE and DONE, then the work between requests: the slots' copies, the profile, the cache's spare
    void answer(const Request& r) {
        E.trace_print("generation");
        if (cache) {
            cache->touch(r.session);
            cache->shed();
        }
        print_cache();
        print_done(r);
        rest(r, "");
        if (cache) {
            cache->log_summary();
            cache->spare();
        }
    }

    /// After an answer: its session's cells past what it needs back, the slots' copies planned, the profile, the log
    void rest(const Request& r, const std::string& where) {
        E.select(r.session);
        E.settle(false);
        const long long landed = (long long) (E.moves_landed - r.landed0);
        E.relax();
        const int queued = E.adapt ? E.plan_moves(Engine::kManyMoves, true) : 0;
        E.save_profile(false);
        std::fprintf(stderr,
                     "lamina: expert copies: %d planned at the answer's start, %lld landed during it, %d planned "
                     "after it; MiB of VRAM free: %s\n",
                     r.moved_at_start, landed, queued, E.vram_free().c_str());
        lamina::program::print_request_line(r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
                                            lamina::program::drafts_tail(r.kept, r.offered) + where);
    }

    int run() {
        std::string words;
        if (slots.on()) {
            lamina::program::print_slots(slots.count());
            words = lamina::program::slot_words({eos}, E.m->turn_start);
        }
        serve_print("READY %lld stop%s\n", (long long) (E.ctx - kMaxT), words.c_str());
        print_cache();
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        // Ctrl+C in the console ends the engine as QUIT does, before any request queued (the running one stops at its
        // next token), then the exit work runs (the learned profile).  In-process the host handles it.
        lamina::program::ServeInput input(true);
        in = &input;
        lamina::program::ServeLines lines;
        lines.request = [this](const std::string& line, bool) { request(line); };
        lines.lend = [&](const std::string& line) { lend(line, io.in_process); };
        lines.unlend = [this] { enc_back(); };
        lines.idle = [this] { return cache && cache->write_ahead(); };
        if (slots.on()) {
            lines.turn = [this] { return slot_turn(); };
            lines.stop = [this](int b) { slots.stop(b); };
        }
        return lamina::program::serve_lines(input, lines);
    }
};

/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model;
    lamina::program::GenModeArgs gen;
    bool vision = false;
    int64_t max_ctx = 8192;
    int threads = 0;
    bool serve = false;
    int sessions = 1;   // --batch: the batch slots', each with a session
    double expert_vram = -1;
    std::string table_file;   // --ple-gguf: the Engram table's GGUF ("": the model's)
    std::string profile, profile_save;
    double save_every = 1.0;
    bool graphs = true;
    int prefill = 4096, prefill_min = 24, prefill_pass = 16384;
    double arena_pin = -1;             // --arena-pin: GiB pinned at most (-1: by the RAM, run())
    lamina::core::CacheOptions copt;   // the conversation cache's flags (the other paths')
    bool kv_grow = true;
    bool file_cache = true;   // the model file read through the OS file cache (--no-file-cache: past it)
    bool arena_place = false;
    bool ssd_keepalive = false;   // --ssd-keepalive: the Engram table's drive kept awake (PleReader::set_keepalive)
    std::string kv = "fp16";
    bool use_mtp = true;
    std::string dfly_path, dfly_flag = "--drafter";   // (the name the line gave it: --drafter or an earlier one)
    int drafts = 0;
    float spec_min_p = 0.f;
    int lookup = 16;
    int warm_ms = lamina::core::WarmUp::kDefaultMs;
    int prefill_lend = 0;
    bool adapt = true;
    bool tier_doorbell = false;
    std::vector<int> tier_devs;
    int split = 0;            // --prompt-split: the second stage's first layer (0: one stage)
    int64_t split_from = 0;   // --prompt-split-from (0: kSplitFrom)
};

/// A part of fewer tokens reads slower in two stages: the weights' way across, and one stage idle at each end
constexpr int64_t kSplitFrom = 40960;

/// The command line into `o`, DFly's file read now (its config and the shard's header): 0, else the exit code
/// with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = 8192;   // (this path's read: a checkpoint at each multiple of 8,192 cells)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (a == "--ple-gguf") o.table_file = next();
        else if (a == "--max-context") o.max_ctx = std::atoll(next());
        else if (o.gen.parse(a, next)) {
        } else if (a == "--cpu-threads" || a == "--pool-workers") o.threads = std::atoi(next());
        else if (a == "--serve") o.serve = true;
        else if (a == "--batch" || a == "--slots") o.sessions = lamina::core::session_count(next());
        else if (a == "--expert-vram") o.expert_vram = std::atof(next());
        else if (a == "--expert-profile") o.profile = next();
        else if (a == "--expert-profile-save") o.profile_save = next();
        else if (a == "--expert-profile-save-every") o.save_every = std::atof(next());
        else if (a == "--no-graph") o.graphs = false;
        else if (a == "--prefill") o.prefill = std::atoi(next());   // rows a prompt chunk (0: the decode's forwards)
        else if (a == "--prefill-min")
            o.prefill_min = std::atoi(next());                                // a shorter prompt part:
                                                                              // the decode's forwards
        else if (a == "--prefill-pass") o.prefill_pass = std::atoi(next());   // rows of a long part's chunks (0: none)
        else if (a == "--arena-pin") {   // GiB of the arena in pinned memory at most (auto: by the RAM)
            const std::string v = next();
            o.arena_pin = v == "auto" ? -1.0 : std::max(0.0, std::atof(v.c_str()));
        } else if (a == "--park-mib") o.copt.park_mib = std::max<int64_t>(0, std::atoll(next()));   // (its older name)
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else if (a == "--no-kv-grow") o.kv_grow = false;
        else if (a == "--file-cache") o.file_cache = true;
        else if (a == "--arena-place")
            o.arena_place = true;   // the pinned places timed, the CPU's experts in the fast ones
        else if (a == "--no-arena-place") o.arena_place = false;
        else if (a == "--no-file-cache") o.file_cache = false;
        else if (a == "--ssd-keepalive") o.ssd_keepalive = true;
        else if (a == "--no-ssd-keepalive") o.ssd_keepalive = false;
        else if (a == "--kv") o.kv = next();           // the sparse layers' K / V: fp16 or q8_0
        else if (a == "--no-mtp") o.use_mtp = false;   // the MTP block not loaded (no drafts)
        else if (a == "--drafter" || a == "--dfly" || a == "--mtp" || a == "--dspark") {
            // DFly's drafts (the checkpoint's last shard) in place of the MTP block; --mtp N, a number, is the earlier
            // releases' --drafts-per-step, taken with a warning so their configs still start
            const std::string v = next();
            if (!lamina::is_drafter_flag(a, v)) {
                o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(v.c_str())));
                std::fprintf(stderr,
                             "lamina: --mtp %s is --drafts-per-step %s on this path (--drafter names a drafter "
                             "file)\n",
                             v.c_str(), v.c_str());
            } else {
                o.dfly_flag = a;
                o.dfly_path = v;
            }
        } else if (a == "--drafts-per-step") o.drafts = std::max(0, std::min(kMaxT - 1, std::atoi(next())));
        else if (a == "--spec-min-p") o.spec_min_p = (float) std::atof(next());
        else if (a == "--spec-lookup") o.lookup = std::max(0, std::atoi(next()));   // prompt lookup's match (0: none)
        else if (a == "--warm-ms")
            o.warm_ms = std::max(0, std::atoi(next()));   // a request after a pause: the cards kept running
        else if (a == "--prefill-lend")
            o.prefill_lend = std::max(0, std::atoi(next()));   // the prompt buffers lent after N tokens
        else if (a == "--adapt-every")
            o.adapt = std::atoi(next()) != 0;   // 0: the start's placement stays (Engine::adapt)
        else if (a == "--prompt-split") {       // prompts in two stages, from this layer on a tier
            const std::string v = next();
            if (v.find(',') != std::string::npos) {
                std::fprintf(stderr, "lamina: --prompt-split takes one layer on Hy4-flash's path (two stages)\n");
                return 2;
            }
            o.split = std::atoi(v.c_str());
        } else if (a == "--prompt-split-from") o.split_from = std::max<int64_t>(0, std::atoll(next()));
        else if (a == "--tier-doorbell") o.tier_doorbell = true;   // the tiers' shares queued behind doorbells
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--vision") o.vision = true;   // pictures: GENI requests, --emb (the rows lamina-vision's)
        else if (a == "--tier-gpus") {               // the expert tiers' GPUs (CUDA ordinals, the family switch's)
            for (const int32_t d : lamina::program::parse_ids(next())) o.tier_devs.push_back((int) d);
        } else {
            std::fprintf(stderr, "lamina: Hy4-flash's path does not take %s\n", a.c_str());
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
    // --serve starts from the ranking built into the programs where none is named (a learned one still comes first)
    if (o.serve && o.profile.empty()) o.profile = lamina::core::kBuiltinExpertProfile;
    std::string err;
    if (!o.dfly_path.empty()) {   // DFly's file read now: its config and the shard's header
        if (const std::string e = lamina::drafter_mismatch(
                o.dfly_flag, o.dfly_path, lamina::DrafterKind::DFly2, "Hy4-flash",
                "DFly2 or DFly2.1, the last shard of the tencent/Hy4-flash or Hy4.1-flash checkpoint with its config.json "
                "beside it (the model file's MTP block without one)");
            !e.empty()) {
            std::fprintf(stderr, "lamina: %s\n", e.c_str());
            return 2;
        }
        lamina::hy4::DFlyConfig c;
        lamina::SafeTensors st;
        if (!lamina::hy4::read_dfly_config(std::filesystem::path(o.dfly_path).parent_path().string(), c, err) ||
            !st.open(o.dfly_path, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 2;
        }
    }
    return 0;
}

/// The engine's settings from the command line, then its buffers and caches (Engine::init): 0, else the exit
/// code with the reason on stderr
int configure(Engine& E, Model& m, const Args& o) {
    E.profile_path = o.profile;
    E.save_path = o.profile_save;
    E.save_every_min = o.save_every;
    E.use_graphs = o.graphs && E.trace < 3;
    E.elastic = o.kv_grow;
    E.kv_q8 = o.kv == "q8_0";
    E.drafts_on = (m.has_mtp || m.dfly.on) && o.drafts > 0;
    E.spec_min_p = o.spec_min_p;
    E.lookup_min = o.lookup;
    E.ssd_keepalive = o.ssd_keepalive;
    E.lend_after = o.prefill_lend;
    E.adapt = o.adapt;
    if (!o.adapt) E.move_at_start = E.move_budget = 0;
    E.tier_doorbell = o.tier_doorbell;
    E.vision = o.vision || !o.gen.emb.empty();
    if (E.vision && m.image_pad < 0) {
        std::fprintf(stderr,
                     "lamina: the model's vocabulary has no image pad token, so --vision has no cells to fill\n");
        return 2;
    }
    E.make_sessions(o.serve ? o.sessions : 1);
    E.init(m, o.max_ctx, o.threads);
    E.snap_every = o.copt.every;
    E.snaps_kept = o.serve ? std::max(0, o.copt.chain) : 0;
    return 0;
}

/// Generate mode: --tokens (with --emb's pictures) read, --n tokens greedy (--force's ids fed in their place),
/// the full logits (--dump-full-logits) and the run's numbers
int generate(Engine& E, const Model& m, Args& o) {
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;
    if (const std::string e = lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx - kMaxT, prompt,
                                                          forced, o.gen.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    ImgReq ir;
    if (!o.gen.emb.empty()) {
        if (const std::string ve =
                lamina::program::image_cells(o.gen.emb, prompt, {m.image_pad, m.video_pad}, m.g.n_embd, {}, ir);
            !ve.empty()) {
            std::fprintf(stderr, "lamina: --emb: %s\n", ve.c_str());
            return 2;
        }
        E.img = &ir;
        E.mrope_set(&ir);
    }
    const lamina::program::OwnedFile dump = o.gen.open_dump();
    std::FILE* const ff = dump.get();
    const auto t0 = Clock::now();
    const double tab_p = E.table_ms;
    const lamina::ngram::ReaderStats rs0 = E.reader.snapshot();
    E.dump_route(2, 0, 0, nullptr);
    const int last = E.feed(prompt.data(), (int64_t) prompt.size(), nullptr);
    E.img = nullptr;
    std::vector<float> lg;
    E.host_logits(last, lg);
    const double pp_ms = ms_since(t0);
    E.trace_print("the prompt");
    const double cpu0 = E.cpu_ms, tab0 = E.table_ms;
    {   // the Engram table's part of the prompt: its rows, those the row cache held, the drive's reads
        const lamina::ngram::ReaderStats rs = E.reader.snapshot();
        const uint64_t rows = rs.requests - rs0.requests, hits = rs.cache_hits - rs0.cache_hits;
        std::fprintf(stderr,
                     "lamina: the prompt's Engram table: %.1f ms, %llu rows (%.1f%% from the row cache), %llu reads "
                     "of the drive\n",
                     tab0 - tab_p, (unsigned long long) rows, rows ? 100.0 * (double) hits / (double) rows : 0.0,
                     (unsigned long long) (rs.reads - rs0.reads));
    }
    E.dump_route(3, 0, 0, nullptr);
    E.settle(false);
    if (E.move_at_start > 0) {
        const int q = E.plan_moves(E.move_at_start, false);
        std::fprintf(stderr, "lamina: %d expert copies queued at the answer's start\n", q);
    }
    const auto t1 = Clock::now();
    std::vector<int32_t> gen;
    int64_t offered = 0, kept = 0, windows = 0;
    if (E.windows_on() && forced.empty()) {   // windows of the token and its drafts, greedy
        const lamina::kernels::SamplerParams greedy = lamina::program::sampler_params({});
        std::vector<int32_t> rows;
        int32_t x = argmax_row(lg);
        while (true) {
            E.step_moves();
            if (x < 0) {
                std::fprintf(stderr, "lamina: non-finite logits after %zu tokens: generation ends\n", gen.size());
                break;
            }
            gen.push_back(x);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if ((int) gen.size() >= o.gen.n_gen) break;
            rows.push_back(x);
            const int n = std::min(o.drafts, o.gen.n_gen - (int) gen.size());
            const size_t before = gen.size();
            const Engine::Window w = E.drafted(rows, n, greedy, nullptr, 0, [&](int32_t t, int k) {
                gen.push_back(t);
                if (ff) {
                    E.host_logits(k, lg);
                    std::fwrite(lg.data(), 4, lg.size(), ff);
                }
                return (int) gen.size() < o.gen.n_gen;
            });
            ++windows;
            offered += (int64_t) w.drafts.size();
            kept += w.kept;
            if ((int) gen.size() >= o.gen.n_gen) break;
            x = w.next;
            if (ff) E.host_logits(w.kept, lg);   // (the row x came from)
            E.rebalance((int64_t) before, (int64_t) gen.size());
            E.maybe_lend((int64_t) gen.size());
        }
    } else {
        for (int i = 0; i < o.gen.n_gen; ++i) {
            const int a = argmax_row(lg);
            gen.push_back(a);
            if (ff) std::fwrite(lg.data(), 4, lg.size(), ff);
            if (i + 1 == o.gen.n_gen) break;
            const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
            E.step_moves();
            E.forward(&nx, 1);
            E.host_logits(0, lg);
            E.rebalance(i, i + 1);
        }
    }
    const double tg_ms = ms_since(t1);
    E.trace_print("generation");
    lamina::program::print_gen(gen);
    char tail[128];
    std::snprintf(tail, sizeof tail,
                  "; the CPU's experts %.1f ms, the table %.1f ms while generating; VRAM hits %.1f%%", E.cpu_ms - cpu0,
                  E.table_ms - tab0, E.lookups ? 100.0 * (double) E.hits / (double) E.lookups : 0.0);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), tg_ms, tail);
    for (const Engine::Gpu& gp : E.gpus)
        std::fprintf(stderr, "lamina: GPU %d, %s: %.1f%% of the routed entries\n", gp.dev, gp.name.c_str(),
                     E.lookups ? 100.0 * (double) gp.hits / (double) E.lookups : 0.0);
    std::fprintf(stderr, "lamina: MiB of VRAM free: %s\n", E.vram_free().c_str());
    if (windows > 0)
        std::fprintf(stderr,
                     "lamina: %lld windows (%lld looked up), %lld drafts offered, %lld kept (%.1f%%), %.2f tokens "
                     "a window\n",
                     (long long) windows, (long long) E.looked_windows, (long long) offered, (long long) kept,
                     offered ? 100.0 * (double) kept / (double) offered : 0.0, (double) gen.size() / (double) windows);
    E.save_profile(true);
    return 0;
}

constexpr int kLoadThreads = 8;   // that read the experts from the file

/// --arena-pin auto, in GiB: where a driver caps the pinned memory - Windows: WDDM gives each GPU half the RAM as
/// shared memory, and cudaHostAlloc stops a few GiB short of it - half the RAM less those, in whole GiB (0 where the
/// RAM cannot be read: the experts pageable); elsewhere no cap (every block pinned)
double pin_budget() {
#if defined(_WIN32)
    constexpr double kShortOf = 7.0;
    uint64_t total = 0;
    if (!lamina::platform::total_ram(total)) return 0.0;
    return std::max(0.0, std::floor((double) total / kGiB / 2.0) - kShortOf);
#else
    return 1e6;
#endif
}

/// The rows of a prompt chunk (`rows` at most) whose buffers `room` bytes of the main GPU hold, by halves; 0: not even
/// kLeast rows' (prompts then go through the decode's forwards).  The buffers are taken as a fixed part (the products'
/// scratch, the staging of the experts no GPU holds) and a part a row, a little over what the published quants take.
int chunk_that_fits(int rows, size_t room) {
    constexpr size_t kFixed = (size_t) 768 << 20, kRow = (size_t) 368 << 10;
    constexpr int kLeast = 512;
    while (rows > 0 && kFixed + (size_t) rows * kRow > room) rows = rows > kLeast ? rows / 2 : 0;
    return rows;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    std::string err;
    Model m;
    if (o.arena_pin < 0) o.arena_pin = pin_budget();
    int main_dev = 0;
    CK(cudaGetDevice(&main_dev));
    CK(cudaSetDevice(main_dev));   // (chosen: OnDevice's scopes go back to it, not to none)
    // the tiers' peer copies with the main GPU, checked before the model fills them (a process of its own)
    if (!o.tier_devs.empty()) {
        std::vector<int> devs{main_dev};
        devs.insert(devs.end(), o.tier_devs.begin(), o.tier_devs.end());
        lamina::core::PeerLinks::get().check(devs);
    }
    if (!load(o.model, o.table_file, m, kLoadThreads, o.arena_pin, o.use_mtp && o.dfly_path.empty(), o.file_cache,
              {o.profile_save, o.profile}, o.serve, err) ||
        (!o.dfly_path.empty() && !load_dfly(o.dfly_path, m, err))) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    Engine E;
    if (const int rc = configure(E, m, o); rc != 0) return rc;
    Prompt P(E);   // its buffers before the slots take the GPUs' free memory
    // the MTP block kept up catches up over a chunk's rows at once: no passes past --prefill's
    const bool mtp_kept = E.drafts_on && m.has_mtp;
    size_t free0 = 0, free1 = 0, total = 0;
    CK(lamina::core::device_mem_info(&free0, &total));
    int prefill = o.prefill;
    {
        const size_t room = free0 > E.kReserve ? free0 - E.kReserve : 0;
        prefill = chunk_that_fits(prefill, room);
        if (prefill != o.prefill)
            std::fprintf(
                stderr, "lamina: prompts %s: the main GPU has %.0f MiB past its reserve\n",
                prefill > 0
                    ? ("in chunks of " + std::to_string(prefill) + " rows, not " + std::to_string(o.prefill)).c_str()
                    : "through the decode's forwards",
                (double) room / lamina::kMiB);
    }
    if (prefill > 0 && P.init(prefill, o.tier_devs, mtp_kept ? 0 : o.prefill_pass)) {
        E.prompt = &P;
        E.chunk_cap = P.cap;
        E.pass_cap = P.pass;
        E.chunk_min = std::max(1, o.prefill_min);
        CK(lamina::core::device_mem_info(&free1, &total));
        std::fprintf(stderr, "lamina: the prompt path's buffers take %.0f MiB of the main GPU\n",
                     (double) (free0 > free1 ? free0 - free1 : 0) / lamina::kMiB);
    }
    Stage second(E, P);
    if (o.split > 0 && E.prompt != nullptr &&
        second.init(o.split, o.tier_devs, o.split_from > 0 ? o.split_from : kSplitFrom))
        E.stage = &second;
    E.place_slots(o.expert_vram, o.tier_devs);
    {
        std::vector<int> devs;
        for (const auto& g : E.gpus) devs.push_back(g.dev);
        E.warm.init(devs, o.warm_ms);
    }
    if (o.arena_place) {
        const char* dry = std::getenv("LAMINA_ARENA_PLACE_DRY");
        E.place_arena(dry != nullptr && std::atoi(dry) != 0);
    }
    if (o.serve) {
        Serve sv(E, m.eos, o.drafts, o.copt);
        const int rc = sv.run();
        E.save_profile(true);
        return rc;
    }
    return generate(E, m, o);
}

}   // namespace lamina::hy4

int lamina::hy4::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::hy4::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
