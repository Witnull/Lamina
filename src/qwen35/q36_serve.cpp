// src/qwen35/q36_serve.cpp - the qwen35 engine's protocol (--serve: Serve, its batch slots and its conversation
// cache, the pictures) and its command line (run_engine: the parse, the stages' setup, generate and bench modes);
// lamina::qwen35::run and check_args (lamina/qwen35/engine.hpp).
#include "lamina/core/device_memory.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/sessions.hpp"
#include "lamina/core/warm_up.hpp"
#include "lamina/core/weight_loan.hpp"
#include "lamina/program/answer.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/encoder_loan.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/passes.hpp"
#include "lamina/program/ram_flags.hpp"
#include "lamina/program/read_share.hpp"
#include "q36_engine.hpp"

using lamina::program::serve_print;   // the --serve protocol's replies (serve_io.hpp)

namespace lamina::qwen35 {

// ------------------------------------------------------------------------------------------------ sampling
using lamina::program::parse_ids;
using lamina::program::plain_argmax;
using lamina::program::sampler_params;
using lamina::program::Sampling;

// ---------------------------------------------------------------------------------------------- the conversation cache
/// --serve's prompt cache (lamina/core/prompt_cache.hpp, Flash-Next's options): a request continues from the longest
/// start of its prompt the engine holds - a session's conversation, one of its checkpoints, or a conversation another
/// request replaced, parked in RAM with its K / V cells.  With batch slots every session holds a conversation, each
/// with checkpoints of its own, and the park takes the ones the sessions do not hold.
using CacheOpts = lamina::core::CacheOptions;
// (a session a batch row: each a bit of cache_begin's busy mask)
static_assert(Engine::kVerify <= lamina::core::kMaxSessions);

/// The engine's state behind the cache's policy: the current session's (Engine::state_copy, kv_copy), which the
/// policy selects for each request (session_select).
struct Cache final : lamina::core::SequenceCache {
    Engine& E;
    Cache(Engine& e, const CacheOpts& o) : SequenceCache(o, e.state_bytes(), e.n_sess), E(e) {}
    ~Cache() override {   // (no copy still on its way to a buffer the cache frees)
        for (Engine* e = &E; e != nullptr; e = e->nxt) {
            if (e->split) (void) cudaSetDevice(e->dev);
            (void) cudaStreamSynchronize(e->st);
        }
        E.snap_wait();
    }

protected:
    bool state_save(int64_t, void* host, bool filled) override {
        if (filled) return true;   // the engine's image is on its way (Engine::snap_send)
        E.sync_all();
        E.snap_wait();   // (the buffer may be one an image's copy is still landing in)
        return E.state_copy(static_cast<uint8_t*>(host), true);
    }
    bool state_load(int64_t pos, const void* host) override {
        E.sync_all();
        E.snap_wait();
        if (!E.state_copy(const_cast<uint8_t*>(static_cast<const uint8_t*>(host)), false)) return false;
        E.set_cells(pos);
        return true;
    }
    void state_zero() override { E.reset(); }
    uint64_t kv_bytes(int64_t cells) const override { return E.kv_bytes(cells); }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        E.sync_all();
        return E.kv_copy(cells, held, host, to_host);
    }
    std::vector<lamina::core::KvSpan> kv_spans(int64_t cells, int64_t held, uint8_t* host, bool) override {
        E.sync_all();
        return E.kv_spans(0, cells, held, host);
    }
    void session_select(int s) override {
        E.sync_all();
        E.select(s);
    }
    bool kv_from(int from, int64_t cells) override {
        E.sync_all();
        return E.kv_from(from, cells);
    }
    // the disk tier: the current session's cells a range at a time, from every GPU of a split
    bool disk_ready() const override { return true; }
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) override {
        E.sync_all();
        return E.kv_range(lo, hi, held, host, to_host);
    }
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const override {
        E.kv_pack(lo, hi, copy, held, out);
    }
    void kv_settle() override {
        E.sync_all();
        E.snap_wait();   // (an image's copy into a checkpoint buffer)
    }
};

// ------------------------------------------------------------------------------------------------ pictures
/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a lamina-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order; or a list of such files: read_vision_records) and lays the pictures over the prompt's <|image_pad|> runs (a
/// video's groups over its <|video_pad|> runs, a record each).  Positions as mtmd's: text counts up by one; a picture's
/// cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or the
/// error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, const lamina::ChatTokens& chat, ImgReq& r) {
    lamina::program::ImageCells c;
    if (std::string ve = lamina::program::picture_cells(path, ids, {(int32_t) chat.image_pad, (int32_t) chat.video_pad},
                                                        n_embd, keys, c);
        !ve.empty())
        return ve;
    r.rows = std::move(c.rows);
    r.cell_row = std::move(c.cell_row);
    r.mrope = std::move(c.mrope);
    for (const auto& pic : c.pictures) r.imgs.push_back({pic.cell, pic.n, pic.key});
    r.delta = (int32_t) (c.next - (int64_t) ids.size());
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// s as the inside of a JSON string
std::string json_escape(const std::string& s) {
    std::string o;
    for (const unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char) c;
        } else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else {
            o += (char) c;
        }
    }
    return o;
}

/// A session of the engine as an answer's windows take it (lamina/program/answer.hpp)
struct Decoder {
    static constexpr int kWindow = Engine::kVerify;
    static constexpr bool kDrafts = true;
    Engine& E;
    const int session;
    const Model* const m;
    int64_t& pos;
    std::vector<int32_t>& seq;
    const cudaStream_t st;   // the head's stage
    float* const logits;
    lamina::program::HeadSampler& sampler;
    std::vector<Engine::Chain>* const chains;   // where draft() leaves the chains to run together (null: it runs each)

    Decoder(Engine& e, int s, std::vector<Engine::Chain>* together = nullptr)
        : E(e), session(s), m(e.m), pos(e.sess[(size_t) s].pos), seq(e.sess[(size_t) s].live), st(e.lst->st),
          logits(e.lst->logits), sampler(e.lst->sampler), chains(together) {}
    void window(const std::vector<int32_t>& rows) { E.window(rows, {{session, 0, (int) rows.size(), pos}}); }
    /// (Engine::commit once each answer of the pass has said its rows)
    void keep_rows(const std::vector<int32_t>& rows, int n, int first) {
        E.keep_rows({rows.begin(), rows.begin() + n}, {session, first, n, pos});
    }
    std::vector<int32_t> draft(int32_t x, int n) {
        if (chains != nullptr) {
            chains->push_back({session, x, n, {}});
            return std::vector<int32_t>((size_t) n);
        }
        std::vector<Engine::Chain> chain{{session, x, n, {}}};
        E.draft(chain);
        return chain.front().drafts;
    }
    void step(int32_t t) {
        E.select(session);
        E.process(&t, 1, [](int64_t) {});
        seq.push_back(t);
    }
};
using Answer = lamina::program::Answer<Decoder>;

/// The GPUs of the engine's stages
std::vector<int> stage_cards(const Engine& e) {
    std::vector<int> devs;
    for (const Engine* s = &e; s != nullptr; s = s->nxt) devs.push_back(s->dev);
    return devs;
}

/// The engine protocol (lamina's).  One request at a time on the control lines: GEN / GENI, or with --batch N BGEN /
/// BGENI <slot>, whose answer goes on in the slot (BT lines until BDONE) beside the next requests' reads, between the
/// chunks of which the slots' windows run.  The windows that fit a forward's rows together share it, each answer's with
/// its drafts.  On a layer split the answers divide into as many such passes as there are GPUs, each on the GPU behind
/// the one before it.  BSTOP <slot> ends a slot at its next window; STOP the request on the control lines.  A request's
/// score=ID:ID:... (the server's /v1/choose) puts an LP line of those ids' log-probabilities after the prompt before
/// its first token.  A slot is the server's name for a request's stream.  Its session is the one that holds the
/// request's conversation, else one for a new conversation.
struct Serve {
    Engine& E;
    bool is_eos(int t) const {
        return std::find(E.m->end_ids.begin(), E.m->end_ids.end(), (int64_t) t) != E.m->end_ids.end();
    }
    lamina::program::ServeInput* in = nullptr;                       // run()'s input lines, while it runs
    std::vector<Engine::Chain> chains;                               // the drafts to make for the next pass
    std::deque<Decoder> decoders;                                    // a session each ...
    std::vector<lamina::program::Lookup> lookups;                    // ... and its text's
    std::vector<std::unique_ptr<lamina::program::BiasRow>> biases;   // a slot each, the last a request's without one
    struct Request;
    lamina::program::TurnSlots<Request> slots;
    using SharedPass = lamina::program::Pass<Request>;
    std::optional<lamina::program::OverlappedPasses<Request>> overlapped;   // (on a layer split)
    lamina::program::ReadShare share;                                       // a prompt's read beside the slots
    // the conversation cache (null: off)
    CacheOpts copt;
    std::unique_ptr<Cache> cache;
    std::vector<int32_t> prev_prompt;              // the last request's prompt: where the next one leaves it
    std::vector<lamina::core::ImgKey> prev_keys;   // and its pictures (cache_keys)
    std::vector<std::vector<float>> scale_sets;    // the adapters' scales requests came with: a conversation's tag
    // LAMINA_Q36_CKPT_CUT=1 (A/B): every checkpoint at a chunk's end, as where the cache has no buffer to give - a
    // turn's read is then two chunks - and none of a prompt's end: the same request again reads its last tokens
    const bool ckpt_cut =
        std::getenv("LAMINA_Q36_CKPT_CUT") != nullptr && std::string(std::getenv("LAMINA_Q36_CKPT_CUT")) != "0";
    // LAMINA_Q36_CKPT_VIA=1 (a test's): every checkpoint through the engine's pinned buffer, as into a pageable one
    const bool ckpt_via =
        std::getenv("LAMINA_Q36_CKPT_VIA") != nullptr && std::string(std::getenv("LAMINA_Q36_CKPT_VIA")) != "0";

    /// A buffer of the cache's for a checkpoint the engine brings there itself (`end`: a prompt's end), and whether it
    /// is pinned; null: none.
    void* checkpoint_buffer(bool& pinned, bool end = false) {
        bool pageable = false;
        void* const h = E.snap != nullptr ? cache->prepare(&pageable, end) : nullptr;
        pinned = !pageable && !ckpt_via;
        return h;
    }
    /// After a request's answer: what its checkpoints still owe a pageable buffer, and the cache's next pinned one.
    void cache_idle() {
        if (!cache) return;
        E.snap_flush();
        cache->spare();
    }

    // the layer split's cards kept running from a request's start after a pause (--warm-ms): each works a part of
    // every token, too little to bring its clocks up again (an RTX 3090 at half its memory clock for whole answers)
    lamina::core::WarmUp warm;
    lamina::program::EncoderLoan loan;

    Serve(Engine& e, const CacheOpts& co, int lookup, int warm_ms)
        : E(e), slots(e.n_sess), share(e.m->g.n_expert > 0, e.ram.on()), copt(co),
          loan(e.m->weights, stage_cards(e), &warm) {
        for (int s = 0; s < E.n_sess; ++s) {
            decoders.emplace_back(E, s, &chains);
            lookups.emplace_back(lookup, E.ctx);
        }
        for (int b = 0; b <= slots.count(); ++b) biases.push_back(std::make_unique<lamina::program::BiasRow>());
        overlap_passes();
        if (E.split) warm.init(stage_cards(e), warm_ms);
        if (copt.chain <= 0) {
            if (E.n_sess > 1)
                std::fprintf(stderr,
                             "lamina serve: prompt cache: off (each slot keeps its conversation, which a request "
                             "continues when it extends it)\n");
            return;
        }
        cache = std::make_unique<Cache>(E, copt);
        for (int i = 0; i < 2 && E.snap != nullptr; ++i)
            CK(hmalloc(&E.snap_via[i], (size_t) E.state_bytes(), cudaHostAllocDefault));
        cache->whole_prompt = E.snap != nullptr && !ckpt_cut;   // (a prompt's end is a checkpoint with its output)
        cache->open(copt, E.n_sess > 1 ? ", one in each of the " + std::to_string(E.n_sess) + " sessions" : "");
    }

    /// The CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE.
    void print_cache() {
        if (!cache) return;
        serve_print("%s\n", cache->cache_line().c_str());
    }
    /// The cells a request's prompt continues from and the session it runs in, the engine's state set there: the end
    /// of the conversation a session holds, a checkpoint of it, a parked conversation taken back, or a start borrowed
    /// from another conversation (a session's, also one that decodes: copied from its K / V; or a parked one's); 0: an
    /// empty sequence.  A new conversation takes the session that holds nothing, else the one whose conversation is
    /// the smallest, which is parked.  -1: every session decodes.  A conversation is continued by requests with its
    /// adapters' scales only.
    int64_t cache_begin(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<float>& lora, int& session) {
        E.snap_wait();   // (the last request's checkpoints are in their buffers before the cache moves or frees any)
        size_t tag = 0;
        while (tag < scale_sets.size() && scale_sets[tag] != lora) ++tag;
        if (tag == scale_sets.size()) scale_sets.push_back(lora);
        return cache->begin(std::vector<int64_t>(ids.begin(), ids.end()), cache_keys(imgs), (uint64_t) tag,
                            slots.sessions(), &session);
    }

    /// The pictures as the conversation cache compares them: a picture is its rows' hash and their count.
    static std::vector<lamina::core::ImgKey> cache_keys(const std::vector<ImgKey>& imgs) {
        std::vector<lamina::core::ImgKey> keys;
        for (const ImgKey& k : imgs) keys.push_back({k.cell, lamina::core::picture_key(k.hash, k.n)});
        return keys;
    }

    /// Where a prompt's read takes a checkpoint besides its chunks' ends, ascending, each in (reuse, n) with two cells
    /// or more to its neighbours and the ends (a read of one token goes through the decode graph, past the MTP block's
    /// K / V), none inside a picture.  The recurrent state cannot step back, so the places a later prompt may part from
    /// this one are saved as the read passes them: before the prompt's last <|im_start|> (the next turn's prompt
    /// re-renders what follows: the answer without its reasoning, or without the empty block a request with thinking
    /// off ends its prompt with), where this prompt leaves the one before (agents send one long start again with
    /// another tail; their pictures compared too), a few cells before the end of a last message that grows between
    /// requests (the request before held 256 tokens or more of it), behind the prompt's last picture or video (its
    /// <|vision_end|>: another question about it starts there).  And `optional`, before its last message 256 cells or
    /// more past the reuse (a client that sends that message again after each new turn leaves the prompt there, a
    /// sibling with another first message after one system prompt too), which the read drops where the cache has no
    /// buffer for it, where another one would end the chunk (0: none); a place where this prompt leaves the one before
    /// up to kNearStart cells into that message (the sibling's: its role, and the words the two share) is taken at the
    /// message's start instead, which serves both.  A long prompt's checkpoints every --prompt-cache-every cells are
    /// the read's own, at its chunks' ends, and the prompt's end is one with the engine's output (request): the same
    /// prompt again reads nothing.  (LAMINA_Q36_CKPT_CUT: none of the end, and one two cells before it where the turn's
    /// is not near.)  A message starts at an <|im_start|> right after the one before ends (its <|im_end|> and a
    /// newline), or at the prompt's first token: that token inside a message's text (code that quotes a chat template,
    /// which the server's tokenizer reads as the token) starts none.
    std::vector<int64_t> checkpoint_marks(const std::vector<int32_t>& ids, int64_t reuse,
                                          const std::vector<ImgKey>& imgs, int64_t& optional) {
        const int64_t n = (int64_t) ids.size();
        const lamina::ChatTokens& tk = E.m->chat;
        const auto opens = [&](int64_t i) {
            return ids[(size_t) i] == tk.im_start && (i == 0 || (i >= 2 && ids[(size_t) i - 2] == tk.im_end));
        };
        // (a trailing effort turn stays out of the checkpoint)
        const int64_t q = lamina::core::turn_mark(ids, reuse, opens, copt.tail_role);
        int64_t fork = 0, msg_end = 0, last_msg = 0;
        const std::vector<lamina::core::ImgKey> keys = cache_keys(imgs);
        {
            const int64_t d = lamina::core::shared_start(prev_prompt, prev_keys, ids, keys, n - 1);
            fork = lamina::core::fork_mark(d, reuse, n, q);
            const lamina::core::LastMessage lm = lamina::core::last_message(
                q > 0 ? q : n - 1, reuse, [&](int64_t i) { return ids[(size_t) i] == tk.im_end; },
                [&](int64_t i) {
                    int64_t start = i;   // the message's <|im_start|>; then its role and a newline
                    while (start > 0 && !opens(start)) --start;
                    return std::pair<int64_t, int64_t>(start, start + 3);
                });
            const lamina::core::MessageMarks mm = lamina::core::message_marks(lm, d, reuse, fork, q > 0);
            msg_end = mm.msg_end;
            last_msg = mm.last_msg;
        }
        prev_prompt = ids;
        prev_keys = keys;
        lamina::core::near_start(fork, last_msg);
        int64_t pic = 0;
        for (const ImgKey& k : imgs) pic = std::max(pic, k.cell + k.n + 1);
        std::vector<int64_t> want{q, fork, msg_end, pic};
        if (ckpt_cut && n - 2 - std::max(q, reuse) > kEndNear) want.push_back(n - 2);
        auto fits = [&](int64_t p) {
            if (p < reuse + 2 || p > n - 2) return false;
            for (const ImgKey& k : imgs)
                if (k.cell < p && p < k.cell + k.n) return false;
            return true;
        };
        std::vector<int64_t> marks = lamina::core::fit_marks(std::move(want), last_msg, fits, optional);
        if (ckpt_cut) optional = 0;   // (LAMINA_Q36_CKPT_CUT: at a chunk's end, as the others)
        return marks;
    }
    static constexpr int64_t kEndNear = 64;   // a turn's checkpoint this near the prompt's end serves as its end's too

    /// The answers' windows.  The rows of an answer's next one, `most` at most, `chain` of them the drafter's
    int propose(Request& r, int most, int chain) {
        return (int) r.answer->propose(std::min(most, E.window_room()), chain).size();
    }
    /// The drafts of the answers just proposed, all chains together
    void draft(const std::vector<Request*>& answers) {
        E.draft(chains);
        for (const Engine::Chain& c : chains) {
            if (c.most == 0) continue;   // (a lookup's drafts are the window's)
            for (Request* const r : answers)
                if (r->session == c.session) r->answer->drafted(c.drafts);
        }
        chains.clear();
    }
    /// The proposed window in a forward of its own
    void run(Request& r) {
        r.going = r.answer->run([&](int32_t t, int) { return emit(r, t); },
                                [&](const std::vector<int32_t>& hist) { return pick_next(r.answer->chain(), hist); });
        E.commit();
        settle(r);
    }
    /// Several answers' proposed windows as one pass
    void run_shared(const std::vector<Request*>& answers) {
        const SharedPass p = lamina::program::joined_pass(answers, [this](int s) { return decoder(s).pos; });
        E.window(p.rows, p.of);
        queue_picks(p);
        settle(p);
    }
    /// A pass's picks queued behind its forward (the head's GPU is current)
    static void queue_picks(const SharedPass& p) {
        for (size_t i = 0; i < p.answers.size(); ++i) p.answers[i]->answer->queue(p.of[i].first);
    }
    /// ... waited for: each answer's rows kept and emitted
    void settle(const SharedPass& p) {
        int32_t picks[Engine::kVerify];
        E.lst->on();
        E.lst->sampler.take((int) p.rows.size(), picks, E.lst->st);
        for (size_t i = 0; i < p.answers.size(); ++i) {
            Request& r = *p.answers[i];
            const int first = p.of[i].first;
            r.going = r.answer->settle(picks + first, first, [&](int32_t t, int) { return emit(r, t); });
        }
        E.commit();
        for (Request* const r : p.answers) settle(*r);
    }
    bool shares() const { return lamina::program::shared_passes_on(); }
    void overlap_passes() {
        if (!slots.on() || !E.split || !shares() || !lamina::program::overlapped_passes_on()) return;
        lamina::program::OverlappedPasses<Request>::Steps steps;
        steps.propose = [this](Request& r, int most, int chain) { return propose(r, most, chain); };
        steps.draft = [this](const std::vector<Request*>& answers) { draft(answers); };
        if (!E.m->moe) steps.wants = [](const Request& r) { return r.answer->wants(); };
        steps.pos = [this](int s) { return decoder(s).pos; };
        steps.begin = [this](const SharedPass& p) { E.window_ahead(p.rows, p.of); };
        steps.end = [this](const SharedPass& p) {
            E.window_end(p.rows, p.of);
            queue_picks(p);
        };
        steps.land = [this](const SharedPass& p) { settle(p); };
        overlapped.emplace(slots, Engine::kVerify, (int) E.m->stage_dev.size(), std::move(steps));
    }
    /// The passes under way to their ends, before the GPUs serve anything else
    void end_passes() {
        while (overlapped && overlapped->under_way()) end_answers(overlapped->wind_down());
    }
    /// A window of the slot whose turn it is, in a shared pass those after it too: false, none decodes
    bool slot_turn() {
        if (!slots.decoding()) return false;
        loan.await_weights(*in);
        in->take_slot_stops([this](int b) { slots.stop(b); });
        if (overlapped && (overlapped->under_way() || slots.busy() > 1)) end_answers(overlapped->turn());
        else one_pass();
        warm.end();   // (the slots decoding keep the cards busy: no pause to warm them after)
        return true;
    }
    void one_pass() {
        const std::vector<Request*> pass =
            slots.next_pass(E.window_room(), shares() ? slots.count() : 1,
                            [this](Request& r, int most, int chain) { return propose(r, most, chain); });
        draft(pass);
        if (pass.size() > 1) run_shared(pass);
        else run(*pass.front());
        end_answers(pass);
    }
    Decoder& decoder(int session) { return decoders[(size_t) session]; }
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, const std::vector<int32_t>& hist) {
        return plain_argmax(sp) ? E.greedy() : E.sampled(sp, hist);
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, read with
    /// the same adapters' scales (`lora`), else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                     const std::vector<float>& lora) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || ss.lora != lora || !std::equal(ss.live.begin(), ss.live.end(), ids.begin()))
            return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// Without the cache, the session a request takes: the one holding the longest start of its prompt, else an empty
    /// one, else the least recently used of those no slot decodes in (-1: none)
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                     const std::vector<float>& lora) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (slots.sessions() >> i & 1) continue;
            const size_t l = match_len(ss, ids, imgs, lora);
            if (l > bl) {
                bl = l;
                best = i;
            }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    /// A GEN, GENI or BGEN request through its steps (request()): its line parsed (BGEN's slot, the adapters'
    /// scales, the pictures), its session and where its state continues from, its answer, a window at a time
    struct Request {
        bool geni = false;       // with pictures
        int slot = -1;           // BGEN's (-1: GEN)
        bool admitted = false;   // it decodes in its slot
        bool stop = false;       // BSTOP
        int session = -1;
        std::vector<float> lsc;           // the adapters' scales (lora=: the request's, in their order)
        lamina::program::GenRequest rq;   // max_new, the sampler's keys, img_keys, GENI's file, the ids
        ImgReq ir;
        size_t reuse = 0;
        double begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back
        int64_t fresh = 0;       // the prompt's tokens past `reuse`
        int64_t noted = 0;       // the cache has the session's tokens up to here
        double prompt_ms = 0, decode_ms = 0;
        const float* bias = nullptr;   // its logit_bias row
        std::optional<Answer> answer;
        bool going = false;
        Clock::time_point decode_from;
        long long produced = 0;
        const char* finish = proto::kFinishLength;
    };

    void request(const std::string& line) {
        loan.await(*in, [this] { return slot_turn(); });
        end_passes();
        warm.begin();    // a request after a pause: the cards brought up beside its first work
        struct Ended {   // the request's end, for the next one's pause (a slot's: its windows')
            lamina::core::WarmUp& w;
            ~Ended() { w.end(); }
        } ended{warm};
        auto r = std::make_unique<Request>();
        if (!parse(line, *r) || !resume(*r) || !read(*r)) return;
        begin(*r);
        if (r->slot >= 0) {
            admit(std::move(r));
            return;
        }
        while (r->going) {
            loan.poll(*in);   // (the encoder's loan beside this request's decoding: its prompt is read)
            loan.await_weights(*in);
            (void) propose(*r, Engine::kVerify, Engine::kVerify);
            draft({r.get()});
            run(*r);
            (void) slot_turn();
            end_passes();
        }
        answer_done(*r);
    }

    /// The line into `r` (BGEN's slot, the adapters' scales) and its pictures: false, the ERR line sent, where the
    /// request does not run
    bool parse(const std::string& line, Request& r) {
        in->start_request();   // a STOP that came between requests is stale; one after the line is this request's
        const lamina::program::GenHead head = *lamina::program::gen_head(line);   // (serve_lines sends no other line)
        r.geni = head.geni;
        r.slot = head.slot;
        if (head.batch && !slots.free(r.slot)) {
            lamina::program::print_no_slot(slots.count());
            return false;
        }
        r.lsc = E.lora_default;   // the adapters' scales (lora=: the request's, in their order)
        bool bad_lora = false;
        std::string bad =
            lamina::program::parse_gen(head.rest, r.geni, r.rq, [&](const std::string& key, const char* v) {
                if (key != "lora")
                    return;   // every adapter's scale, comma-separated in --lora's order (the ones left out: 0)
                r.lsc.assign((size_t) E.n_ad, 0.f);
                size_t k = 0;
                for (const char* q = v; *q;) {
                    char* qe = nullptr;
                    const float s_ = std::strtof(q, &qe);
                    if (qe == q || k >= r.lsc.size() || !std::isfinite(s_)) {
                        bad_lora = true;
                        break;
                    }
                    r.lsc[k++] = s_;
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') {
                        bad_lora = true;
                        break;
                    }
                }
            });
        if (bad.empty()) bad = lamina::program::gen_fits(r.rq, E.m->g.n_vocab, E.ctx);
        if (!bad.empty()) {
            serve_print("ERR %s\n", bad.c_str());
            return false;
        }
        if (r.geni && !E.vision) {
            serve_print("ERR this engine was started without --vision\n");
            return false;
        }
        if (bad_lora) {
            serve_print("ERR lora=: a scale for each of the %d LoRA adapters at most, comma-separated\n", E.n_ad);
            return false;
        }
        E.lst->on();   // (the head's GPU)
        std::string why;
        const bool biased =
            biases[head.batch ? (size_t) r.slot : biases.size() - 1]->set(r.rq.smp.bias, E.m->g.n_vocab, r.bias, why);
        E.on();
        if (!biased) {
            serve_print("ERR %s\n", why.c_str());
            return false;
        }
        const std::vector<int32_t>& ids = r.rq.ids;
        const std::vector<uint64_t>& img_keys = r.rq.img_keys;
        const std::string& emb = r.rq.emb;
        if (r.geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, E.m->chat, r.ir);
            if (!ve.empty()) {
                serve_print("ERR %s\n", ve.c_str());
                return false;
            }
        }
        return true;
    }

    /// The session and where its state continues from: the held state where the request extends it, with the
    /// conversation cache a checkpoint or a parked conversation (the session the cache's choice); the pictures'
    /// rows.  False, ERR sent: every session decodes in a slot
    bool resume(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step
        // back); with the conversation cache also from a checkpoint of it, or from a conversation parked in RAM - and
        // the session is then the cache's choice, whichever slot the server named: the one that holds the conversation
        r.begin_ms = 0.0;   // the cache's own work: a conversation parked or taken back (the prompt's time has it)
        int64_t held = 0;
        if (cache) {
            const auto tb = Clock::now();
            held = cache_begin(ids, r.ir.imgs, r.lsc, r.session);
            r.begin_ms = ms_since(tb);
        } else {
            held = r.session = pick_session(ids, r.ir.imgs, r.lsc);   // (-1: none)
        }
        if (held < 0) {
            lamina::program::print_sessions_busy();
            return false;
        }
        Engine::Sess& ss = E.sess[(size_t) r.session];
        r.reuse = cache ? (size_t) held : match_len(ss, ids, r.ir.imgs, r.lsc);
        if (cache) {
            ss.live.assign(ids.begin(), ids.begin() + (long) r.reuse);
            ss.imgs.clear();
        }
        lookups[(size_t) r.session].rewound(r.reuse);
        E.select(r.session);
        if (r.reuse == 0 && !cache) {   // (the cache has set the state: an empty sequence where it found none)
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
        }
        E.set_scales(r.lsc);   // the scales its state is read with from here (the same ones when it continues)
        if (r.geni) {
            const lamina::core::WarmUp::Pause wp(&warm);   // (a larger buffer for the rows: the device's sync)
            E.set_images(r.ir.rows, r.ir.cell_row, r.ir.mrope, (int64_t) ids.size(), r.ir.delta);
        } else E.clear_images();
        if (r.reuse > 0) serve_print("RESUME %zu\n", r.reuse);
        return true;
    }

    /// The prompt's tokens past the start through the engine, the cache's checkpoints on the way and at its end:
    /// false, DONE sent, where a STOP ended it
    bool read(Request& r) {
        const std::vector<int32_t>& ids = r.rq.ids;
        Engine::Sess& ss = E.sess[(size_t) r.session];
        const auto t0 = Clock::now();
        r.fresh = (int64_t) (ids.size() - r.reuse);
        bool cancelled = false;
        // The cache's checkpoints are taken as the read passes them: at its marks, and in a long prompt at a chunk's
        // end once --prompt-cache-every cells came since the last (not where a mark follows within a chunk, nor inside
        // a picture).  A mark inside a chunk is the state after the rows before it, which the chunk writes as it
        // passes (Engine::Chunk: the first into the engine's image, copied to a buffer of the cache's once the chunk is
        // done, the later ones layer by layer through its ring), on a stream of its own: the turn's read stays one
        // chunk, however many marks it holds, and nothing waits for the copies.  Where the cache has no buffer to give,
        // the chunk ends at the mark and the state is copied as it leaves it, as a long prompt's are (the optional
        // one, checkpoint_marks, is dropped instead).
        std::vector<int64_t> marks;
        int64_t optional = 0;
        if (cache) marks = checkpoint_marks(ids, (int64_t) r.reuse, r.ir.imgs, optional);
        const int64_t every = std::max<int64_t>(1, copt.every / E.tmax) * E.tmax;
        int64_t noted = (int64_t) r.reuse, saved = (int64_t) r.reuse;   // the cache has the tokens up to `noted`
        auto note = [&](int64_t upto) {
            if (!cache || upto <= noted) return;
            cache->set(noted, ids.data() + noted, upto - noted);
            noted = upto;
        };
        auto checkpoint = [&](int64_t here) {   // of the state the queued chunk leaves
            note(here);
            saved = here;
            bool pinned = true;
            void* const h = checkpoint_buffer(pinned);
            if (h == nullptr) cache->checkpoint(here);
            else if (E.snap_state(static_cast<uint8_t*>(h), pinned)) cache->checkpoint(here, h);
        };
        share.start();
        auto chunk_from = Clock::now();
        // the checkpoints inside the chunks: the cache's once their chunk is queued with their copies, each one a copy
        // of which could not be queued left out (its buffer goes back with prepare()'s)
        std::vector<std::pair<int64_t, void*>> inside;
        auto settle_inside = [&](int64_t upto) {
            while (!inside.empty() && inside.front().first <= upto) {
                const auto [at, h] = inside.front();
                inside.erase(inside.begin());
                if (E.mark_lost(h)) continue;
                note(at);
                cache->checkpoint(at, h);
            }
        };
        const std::function<Engine::Chunk(int64_t, int)> plan = [&](int64_t i, int most) -> Engine::Chunk {
            const int64_t c0 = (int64_t) r.reuse + i;
            Engine::Chunk c;
            c.T = slots.decoding() ? share.rows(most) : most;
            // the marks inside it (one at its end is the callback's): the first into the engine's image, the later
            // ones through its ring, into pinned buffers alone
            for (auto mark = std::upper_bound(marks.begin(), marks.end(), c0);
                 mark != marks.end() && *mark < c0 + c.T;) {
                bool pinned = true;
                void* const h = ckpt_cut                                                   ? nullptr
                                : c.snap == 0                                              ? checkpoint_buffer(pinned)
                                : ckpt_via || c.marks.size() == (size_t) Engine::kMaxMarks ? nullptr
                                                                                           : cache->prepare_more();
                if (h != nullptr) {
                    inside.emplace_back(*mark, h);   // (its buffer fills as the chunk runs)
                    saved = *mark;
                    if (c.snap == 0) {
                        c.snap = (int) (*mark - c0);
                        c.host = static_cast<uint8_t*>(h);
                        c.pinned = pinned;
                    } else {
                        c.marks.push_back({(int) (*mark - c0), static_cast<uint8_t*>(h)});
                    }
                    ++mark;
                } else if (*mark == optional) {
                    mark = marks.erase(mark);
                    optional = 0;
                } else {
                    c.T = (int) (*mark - c0);
                    break;
                }
            }
            return c;
        };
        // (a prompt whose end the cache held: nothing to read, the engine's output there is back with its state)
        const int64_t got =
            r.fresh == 0 ? 0
                         : E.process(
                               ids.data() + r.reuse, r.fresh,
                               [&](int64_t done) -> bool {
                                   if (cache) settle_inside((int64_t) r.reuse + done);
                                   if (cache && done < r.fresh) {
                                       const int64_t here = (int64_t) r.reuse + done;
                                       const auto next = std::lower_bound(marks.begin(), marks.end(), here);
                                       bool take = next != marks.end() && *next == here;
                                       if (!take && here - saved >= every &&
                                           (next != marks.end() ? *next : (int64_t) ids.size()) - here >= E.tmax) {
                                           take = true;
                                           for (const ImgKey& k : r.ir.imgs)
                                               take = take && !(k.cell < here && here < k.cell + k.n);
                                       }
                                       if (take) checkpoint(here);
                                   }
                                   lamina::program::print_progress(done, r.fresh, ms_since(t0));
                                   // the slots decoding go on between a read's chunks (the last chunk's logits
                                   // must stay for the first token)
                                   if (slots.decoding() && done < r.fresh) {
                                       share.beside(ms_since(chunk_from), [this] { return slot_turn(); });
                                       end_passes();
                                       E.select(r.session);
                                   }
                                   chunk_from = Clock::now();
                                   if (in->stop.load() && done < r.fresh) {
                                       cancelled = true;
                                       return false;
                                   }
                                   return true;
                               },
                               &plan);
        if (cache) settle_inside((int64_t) r.reuse + got);
        inside.clear();
        note((int64_t) r.reuse + got);
        if (cache && cache->whole_prompt && r.fresh > 1 && got == r.fresh && !cancelled) {
            // the prompt's end: its state and the logits the read left, before the first decode step moves them (not
            // after a read of one token - a stopped answer going on, as the server hands a request to a slot and
            // back: the conversation keeps the end of the prompt it was asked with)
            bool pinned = true;
            void* const h = checkpoint_buffer(pinned, true);
            if (h != nullptr && E.snap_state(static_cast<uint8_t*>(h), pinned, true))
                cache->checkpoint((int64_t) ids.size(), h, true);
        }
        ss.live.insert(ss.live.end(), ids.begin() + (long) r.reuse, ids.begin() + (long) r.reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : r.ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
            if (cache) cache->set(0, static_cast<const int32_t*>(nullptr), 0);
        }
        r.prompt_ms = r.begin_ms + ms_since(t0);
        if (cancelled) {
            if (cache) {
                E.snap_wait();
                cache->shed();
            }
            print_cache();
            lamina::program::print_read_ended(ids.size(), r.reuse, r.prompt_ms, (long long) got);
            if (r.slot >= 0) lamina::program::print_admitted(r.slot, false);
            cache_idle();
            return false;
        }
        r.noted = (int64_t) ids.size();
        return true;
    }

    /// The answer's start: score='s line and the first token
    void begin(Request& r) {
        std::vector<int32_t>& ids = r.rq.ids;
        lamina::kernels::SamplerParams sp = sampler_params(r.rq.smp);
        sp.logit_bias = r.bias;
        // the penalties' history: the prompt's text (as llama.cpp's sampler counts it: no picture's cells), then each
        // token emitted
        std::vector<int32_t> hist;
        size_t at = 0;
        for (const ImgKey& k : r.ir.imgs) {
            hist.insert(hist.end(), ids.begin() + (std::ptrdiff_t) at, ids.begin() + (std::ptrdiff_t) k.cell);
            at = (size_t) (k.cell + k.n);
        }
        hist.insert(hist.end(), ids.begin() + (std::ptrdiff_t) at, ids.end());
        r.decode_from = Clock::now();
        E.sess[(size_t) r.session].vocab.note_text(hist);   // (the draft head's subset or the whole vocabulary)
        if (!r.rq.score.empty()) {   // score=: the ids' log-probabilities from the logits the prompt left
            std::vector<float> row;
            E.host_logits(row);
            lamina::program::print_logprobs(r.rq.score, row.data(), E.m->g.n_vocab);
        }
        r.rq.max_new = std::max<long long>(1, std::min<long long>(r.rq.max_new, E.ctx - (long long) ids.size()));
        const int32_t x = pick_next(sp, hist);
        r.answer.emplace(decoder(r.session), r.rq.max_new, E.mtp_d, lookups[(size_t) r.session].used(), sp,
                         std::move(hist));
        r.going = r.answer->start(x, [&](int32_t t, int) { return emit(r, t); });
        settle(r);
    }

    /// A token of the answer sent: false, `finish` said, where the answer ends after it
    bool emit(Request& r, int32_t t) {
        lamina::program::print_token(r.admitted ? r.slot : -1, t);
        ++r.produced;
        const char* const f =
            lamina::program::finish_of(is_eos(t), r.admitted ? r.stop : in->stop.load(), r.produced >= r.rq.max_new);
        if (f != nullptr) r.finish = f;
        return f == nullptr;
    }

    /// After a window: the cache told the tokens the state took, or a non-finite answer's state dropped
    void settle(Request& r) {
        Engine::Sess& ss = E.sess[(size_t) r.session];
        r.decode_ms = ms_since(r.decode_from);
        if (r.answer->tally().nonfinite) {   // the state holds the non-finite rows: not continued, nor is anything
                                             // else the cache holds (forgotten at the next request)
            r.finish = proto::kFinishNonfinite;
            ss.live.clear();
            ss.imgs.clear();
            if (cache) cache->poison(r.session);
            lamina::program::log_nonfinite();
            return;
        }
        for (; cache && r.noted < (int64_t) ss.live.size(); ++r.noted)
            cache->append(r.session, ss.live[(size_t) r.noted]);
    }

    /// A BGEN request's prompt is read and its first token out: it goes on in its slot, unless that token ended it
    void admit(std::unique_ptr<Request> r) {
        print_cache();
        print_done(*r);
        lamina::program::print_admitted(r->slot, r->going);
        cache_idle();
        r->admitted = true;
        const Request& in_slot = slots.put(std::move(r));
        if (!in_slot.going) slot_ended(in_slot.slot);
    }
    void end_answers(const std::vector<Request*>& answers) {
        for (const Request* r : answers) {
            if (r->going) continue;
            const lamina::program::Answered& a = r->answer->tally();
            lamina::program::print_slot_done(r->slot, r->produced, r->finish, r->decode_ms, a.kept, a.offered);
            slot_ended(r->slot);
        }
    }
    /// The slot is free, its session's conversation the cache's
    void slot_ended(int slot) {
        const std::unique_ptr<Request> r = slots.take(slot);
        say_line(*r, "slot " + std::to_string(slot) + ", ");
        if (cache) {
            cache->touch(r->session);
            cache->log_summary();
        }
    }

    void print_done(const Request& r) {
        const lamina::program::Answered& a = r.answer->tally();
        lamina::program::print_done({r.produced, r.rq.ids.size(), r.prompt_ms, r.decode_ms, r.finish, a.kept, a.offered,
                                     r.reuse, 0, 0, (long long) r.fresh, 0});
    }
    void say_line(const Request& r, const std::string& where) {
        const lamina::program::Answered& a = r.answer->tally();
        lamina::program::print_request_line(
            r.rq.ids.size(), r.reuse, r.prompt_ms, r.produced, r.decode_ms, r.finish,
            "; " + where + "session " + std::to_string(r.session) + ", drafts accepted " + std::to_string(a.kept) +
                " of " + std::to_string(a.offered) + ", " + std::to_string(a.looked) + " windows looked up");
    }
    /// CACHE and DONE, the request's line, the cache's work between requests
    void answer_done(const Request& r) {
        if (cache) {
            cache->touch(r.session);
            E.snap_wait();   // (shed may free a buffer)
            cache->shed();
        }
        print_cache();
        print_done(r);
        say_line(r, "");
        if (cache) cache->log_summary();
        cache_idle();
    }

    int run() {
        if (slots.on()) lamina::program::print_turn_slots(slots.count(), cache != nullptr);
        for (size_t a = 0; a < E.m->loras.size(); ++a) {   // the adapters, for the server's /lora-adapters
            const LoraAdapter& ad = E.m->loras[a];
            serve_print("ADAPTER {\"id\":%zu,\"path\":\"%s\",\"scale\":%.9g,\"alpha\":%.9g,\"rank\":%d,\"pairs\":%d,"
                        "\"task_name\":\"%s\",\"prompt_prefix\":\"%s\"}\n",
                        a, json_escape(ad.path).c_str(), (double) E.lora_default[a], (double) ad.alpha, ad.rank_max,
                        ad.pairs, json_escape(ad.task_name).c_str(), json_escape(ad.prompt_prefix).c_str());
        }
        print_cache();
        // the context, STOP honoured, the tokens an answer ends with and a turn's first (the server's batch slots')
        std::vector<int32_t> ends;
        for (const int64_t id : E.m->end_ids) ends.push_back((int32_t) id);
        serve_print("READY %d stop%s\n", E.ctx,
                    lamina::program::slot_words(ends, (int32_t) E.m->chat.im_start).c_str());
        lamina::program::ServeInput input(false);   // (no exit work: Ctrl+C ends the process)
        in = &input;
        lamina::program::ServeLines lines;
        lines.request = [this](const std::string& line, bool) { request(line); };
        lines.lend = [this](const std::string& line) { loan.lend(line); };
        lines.unlend = [this] { loan.back(); };
        lines.idle = [this] { return cache && cache->write_ahead(); };   // (between requests)
        if (slots.on()) {
            lines.turn = [this] { return slot_turn(); };
            lines.stop = [this](int b) { slots.stop(b); };
        }
        return lamina::program::serve_lines(input, lines);
    }
};

int serve(Engine& E, const CacheOpts& cache, int lookup, int warm_ms) {
    Serve sv(E, cache, lookup, warm_ms);
    return sv.run();
}

/// The engine's run, or with `check_only` its command line's parse alone (no CUDA call, nothing loaded).
/// The engine's command line (run_engine's parse: lamina-engine's flag names where they mean the same thing)
struct Args {
    std::string model, kv = "fp16";
    lamina::program::GenModeArgs gen;
    std::string follow;   // --spec-follow: generate mode's drafts judged against these ids (a file's text)
    int ctx = kCtxDefault, chunk = 0, bench_pp = 0, bench_tg = 0, mtp_d = 0;
    bool ctx_auto = false;   // --max-context auto: the trained context, or the longest the GPUs hold (plan_stages)
    ExpertOptions experts;
    bool warm = true;
    int warm_ms = lamina::core::WarmUp::kDefaultMs;   // --warm-ms: a layer split's cards after a pause (0: none)
    int sessions = 1, draft_vocab = 0;
    float spec_min_p = 0.f;
    lamina::program::DraftArgs draft;                     // prompt lookup's match
    std::vector<int> stage_gpus, layer_split;             // the layer split: the GPUs (the first
                                                          // the main one) and their layer counts
    std::vector<std::optional<uint64_t>> stage_reserve;   // --stage-reserve-mib: each GPU's reserve= (none: by its use)
    ModelExtras extras;                                   // the adapters and the control vector
    bool lora_no_apply = false;   // --lora-init-without-apply: every adapter at scale 0 to start
    bool serve_mode = false, graph = true, vision = false;
    CacheOpts cache_opts;
};

/// The command line into `o`, the adapters' headers read now: 0, else the exit code with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return lamina::program::flag_value(argc, argv, i); };
        // lamina-engine's names where they mean the same thing (the family switch passes its command line on)
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--max-new") o.gen.n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") o.graph = false;
        else if (lamina::program::parse_ram_flag(o.experts.ram, a, next)) {
        } else if (a == "--gpu")
            (void) next();   // applied by lamina-engine before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {
        }   // --tokens decodes greedily here anyway
        else if (a == "--serve")
            o.serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") {
            const std::string v = next();
            o.ctx_auto = v == "auto";
            o.ctx = o.ctx_auto ? kCtxDefault : std::atoi(v.c_str());
        } else if (a == "--chunk" || a == "--prefill") {
            const std::string v = next();
            o.chunk = v == "auto" ? 0 : std::atoi(v.c_str());
        } else if (o.gen.parse(a, next)) {
        } else if (a == "--spec-follow") {
            if (const std::string e = lamina::program::read_tokens_file(next(), o.follow); !e.empty()) {
                std::fprintf(stderr, "lamina: --spec-follow: %s\n", e.c_str());
                return 2;
            }
        } else if (a == "--bench-pp") o.bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") o.bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") o.graph = false;
        else if (a == "--no-warmup") o.warm = false;
        else if (a == "--warm-ms") o.warm_ms = std::max(0, std::atoi(next().c_str()));
        else if (a == "--drafts-per-step") o.mtp_d = std::atoi(next().c_str());   // the GGUF's own MTP block's drafts
        else if (a == "--drafter" || a == "--mtp" || a == "--dspark" || a == "--dfly") {
            // a drafter file, which this family has no use for; --mtp N, a number, is the earlier releases'
            // --drafts-per-step, taken with a warning so their configs still start
            const std::string v = next();
            if (!lamina::is_drafter_flag(a, v)) {
                o.mtp_d = std::atoi(v.c_str());
                std::fprintf(stderr,
                             "lamina: --mtp %s is --drafts-per-step %s on this path (--drafter names a drafter "
                             "file)\n",
                             v.c_str(), v.c_str());
            } else {
                std::fprintf(stderr,
                             "lamina: ignoring %s %s (this family drafts with the GGUF's own MTP block: "
                             "--drafts-per-step N)\n",
                             a.c_str(), v.c_str());
            }
        } else if (a == "--draft-vocab")
            o.draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--kv") o.kv = next();             // the K / V cache's format: fp16 or q8_0
        else if (a == "--spec-min-p")
            o.spec_min_p = (float) std::atof(next().c_str());   // drafts while this sure (0: all of them)
        else if (o.draft.parse(a, next)) {
        } else if (a == "--vision")
            o.vision = true;   // pictures (GENI): the
                               // encoder is lamina-vision's
        else if (a == "--batch" || a == "--slots")
            o.sessions = lamina::core::session_count(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") {   // (ignored: every slot's windows have its drafts)
        } else if (a == "--expert-vram") o.experts.vram_gib = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") o.experts.ram.workers = std::max(0, std::atoi(next().c_str()));
        else if (a == "--expert-slots") o.experts.slots = std::atoi(next().c_str());
        else if (a == "--stage-gpus")   // CUDA ordinals: the family switch's --second-gpu
            o.stage_gpus = lamina::program::number_list_flag(a, next());
        else if (a == "--layer-split")   // a layer count per GPU (default: fill the first)
            o.layer_split = lamina::program::number_list_flag(a, next());
        else if (a == "--stage-reserve-mib")   // the cards' reserve=, in --stage-gpus' order
            o.stage_reserve = lamina::program::mib_list_flag(a, next());
        else if (a == "--hybrid-rows") {   // (an earlier config's)
            (void) next();
            std::fprintf(stderr, "lamina: --hybrid-rows is ignored: every prompt chunk divides its experts in RAM "
                                 "between the CPU and the GPU by their speeds\n");
        } else if (a == "--lora" || a == "--lora-scaled") {
            // llama.cpp's: --lora F[,F] at scale 1, --lora-scaled F:S[,F:S] (the scale after the last ':', so that a
            // drive's colon stays the path's)
            const std::string v = next();
            for (size_t at = 0; at <= v.size();) {
                const size_t comma = std::min(v.find(',', at), v.size());
                const std::string item = v.substr(at, comma - at);
                at = comma + 1;
                if (item.empty()) continue;
                LoraSpec sp;
                sp.path = item;
                if (a == "--lora-scaled") {
                    const size_t c = item.rfind(':');
                    char* e = nullptr;
                    const float s_ = c == std::string::npos ? 0.f : std::strtof(item.c_str() + c + 1, &e);
                    if (c == std::string::npos || c == 0 || e == item.c_str() + c + 1 || *e != '\0' ||
                        !std::isfinite(s_)) {
                        std::fprintf(stderr, "lamina: --lora-scaled takes FNAME:SCALE[,FNAME:SCALE], not '%s'\n",
                                     item.c_str());
                        return 2;
                    }
                    sp.path = item.substr(0, c);
                    sp.scale = s_;
                }
                o.extras.loras.push_back(sp);
            }
        } else if (a == "--lora-init-without-apply")
            o.lora_no_apply = true;               // loaded at scale 0: a request names its own
        else if (o.cache_opts.parse(a, next)) {   // --serve's prompt cache (every path's flags)
        } else if (std::string e; lamina::core::parse_control_vector_flag(a, next, o.extras.cvec, e)) {
            if (!e.empty()) {
                std::fprintf(stderr, "lamina: %s\n", e.c_str());
                return 2;
            }
        } else {   // under --serve too: a flag this path does not have is refused, not skipped
            std::fprintf(stderr, "lamina: unknown argument for Qwen3.6-35B-A3B and Qwen3.8-27B: %s\n", a.c_str());
            std::fprintf(stderr,
                         "usage: lamina-q36 --model GGUF [--max-context 32768|auto] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --model is required\n");
        return 2;
    }
    if (o.mtp_d < 0 || o.mtp_d > 7) {
        std::fprintf(stderr, "lamina: --drafts-per-step takes 0 .. 7\n");
        return 2;
    }
    if (o.chunk < 0 || o.chunk > 4096 || o.ctx < 256) {
        std::fprintf(stderr, "lamina: bad --chunk / --max-context\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    for (const LoraSpec& sp : o.extras.loras) {   // the adapters' headers now (no GPU yet): a wrong file fails a check
                                                  // too
        try {
            const lamina::GgufFile f(sp.path);
            if (const std::string pe = lamina::core::lora_file_problem(f); !pe.empty()) {
                std::fprintf(stderr, "lamina: --lora %s: %s\n", sp.path.c_str(), pe.c_str());
                return 2;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "lamina: --lora %s: %s\n", sp.path.c_str(), ex.what());
            return 2;
        }
    }
    return 0;
}

/// The stages: the model's load over the GPUs, an engine a stage, the prompt chunk (--chunk auto: the largest that
/// fits), each stage's buffers and experts, the adapters' scales a request starts with: 0, else the exit code
/// with the reason on stderr
int setup(Args& o, Model& m, std::vector<std::unique_ptr<Engine>>& stages) {
    if (o.stage_gpus.empty()) {
        int cur = 0;
        CK(cudaGetDevice(&cur));
        o.stage_gpus.push_back(cur);
    }
    for (size_t i = 0; i < o.stage_reserve.size() && i < o.stage_gpus.size(); ++i)
        if (o.stage_reserve[i]) set_vram_reserve(o.stage_gpus[i], (size_t) *o.stage_reserve[i]);
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (o.stage_gpus.size() > 1) lamina::core::PeerLinks::get().check(o.stage_gpus);
    m.kv_q8 = o.kv == "q8_0";
    o.extras.sessions = o.sessions;
    std::string err;
    try {
        if (!load(o.model, m, err, o.stage_gpus, o.layer_split, o.ctx, o.ctx_auto, o.chunk, o.extras)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lamina: %s\n", e.what());
        return 1;
    }
    // a stage per GPU, chained; stage 0 drives them
    for (size_t i = 0; i < m.stage_dev.size(); ++i) stages.push_back(std::make_unique<Engine>());
    for (size_t i = 0; i < stages.size(); ++i) {
        Engine& S = *stages[i];
        S.dev = m.stage_dev[i];
        S.l0 = i == 0 ? 0 : m.stage_end[i - 1];
        S.l1 = m.stage_end[i];
        S.split = stages.size() > 1;
        S.nxt = i + 1 < stages.size() ? stages[i + 1].get() : nullptr;
        S.lst = stages.back().get();
        S.use_graph = o.graph;
    }
    Engine& E = *stages[0];
    if (E.split) {
        std::string where;
        for (size_t i = 0; i < stages.size(); ++i)
            where += std::string(i ? ", " : "") + "layers " + std::to_string(stages[i]->l0) + "-" +
                     std::to_string(stages[i]->l1 - 1) + " on GPU " + std::to_string(stages[i]->dev);
        std::fprintf(stderr, "lamina: the layer split: %s (the head%s on the last)\n", where.c_str(),
                     m.has_mtp ? " and the MTP block" : "");
    }
    if (o.chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit
        // (a prompt chunk brings a layer's experts in RAM over PCIe once, so a bigger chunk pays that once for more
        // tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.ex.stride * (size_t) L.ex.n;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve,
        // and what the sessions' K / V take past 8K cells: per cell
        // a session's K / V and the decode attention's partials
        const double GiB = (double) (1ull << 30);
        const int ns = o.sessions;
        int kv_layers = m.has_mtp ? 1 : 0;   // the attention layers' K / V and the MTP block's
        for (const Layer& L : m.layers) kv_layers += L.attn ? 1 : 0;
        const double kv_one = (double) kv_layers * (double) m.g.n_head_kv * (double) m.kv_row() * 2.0,
                     kv_shared = 512.0;
        const double sess_extra =
            std::max(0.0, (double) o.ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
        // (the main card's reserve past kVramReserve: the desktop's share, or its reserve=)
        const double past = (double) reserve_past(E.dev);
        const double want = std::max(0.0, (double) experts + 1.1 * GiB + sess_extra + past);
        const bool fits = o.experts.slots <= 0 &&
                          (o.experts.vram_gib < 0 ? want <= (double) fr : (double) experts <= o.experts.vram_gib * GiB);
        o.chunk = fits ? 512 : 2048;
        if (fits && o.experts.vram_gib < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512
            // 3390, 1024 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow
            // by about 0.5 MiB per token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches
            // by 50 KB per cell and session.  With several slots a long prompt would hold the other slots' windows for
            // a whole chunk: 1024 at most there. (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of
            // buffers + K / V; the free room after init must still hold every expert and the 0.77 GiB reserve, or
            // place_experts leaves some in RAM) (what a loan asked of the card takes stays free as well)
            const int cap = ns > 1 ? 1024 : 4096;
            const double loan_room = (double) lamina::core::loan_keep(E.dev);
            for (int c : {4096, 2048, 1024})
                if (c <= cap &&
                    (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * kMiB + sess_extra + loan_room + past <=
                        (double) fr) {
                    o.chunk = c;
                    break;
                }
        } else if (!fits) {
            // experts in RAM: 2048; a small card, where the chunk's buffers would take the experts' room, falls back to
            // less
            const double fr_gib = (double) fr / GiB;
            o.chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (std::getenv("LAMINA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "lamina: chunk rule: free %.2f GiB, main experts %.2f GiB, chunk %d\n", fr / kGiB,
                         experts / kGiB, o.chunk);
    }
    for (auto& S : stages) {
        S->init(m, o.ctx, o.chunk, o.sessions, o.vision, o.serve_mode && o.cache_opts.chain > 0);
        o.experts.serve = o.serve_mode;
        if (!place_experts(m, *S, o.experts, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        if (E.split && S->ram.on()) {
            std::fprintf(stderr,
                         "lamina: the layers of GPU %d do not fit its VRAM beside their K / V: --layer-split moves "
                         "layers, a shorter --max-context frees VRAM\n",
                         S->dev);
            return 1;
        }
    }
    // each stage's hand-off to the next (its x, by cudaMemcpyPeerAsync): the pair's peer access (core::PeerLinks)
    std::vector<std::pair<int, int>> crossings;
    for (size_t i = 0; i + 1 < stages.size(); ++i) crossings.emplace_back(stages[i]->dev, stages[i + 1]->dev);
    if (!crossings.empty()) lamina::core::PeerLinks::get().setup(crossings, "the layer split's hand-offs between them");
    E.on();
    // every tensor is in VRAM or the pinned arena: the file's mapping goes (its pages stay in the OS's file cache, out
    // of the process's working set)
    m.mtp.src_g = m.mtp.src_u = m.mtp.src_d = nullptr;
    for (Layer& L : m.layers) L.src_g = L.src_u = L.src_d = nullptr;
    m.file.reset();
    E.on();
    // the adapters' scales a request that names none takes (every session starts with them)
    E.lora_default.assign(o.extras.loras.size(), 0.f);
    for (size_t a = 0; a < o.extras.loras.size(); ++a)
        E.lora_default[a] = o.lora_no_apply ? 0.f : o.extras.loras[a].scale;
    for (auto& S : stages)
        for (Engine::Sess& ss : S->sess) ss.lora = E.lora_default;
    return 0;
}

/// The drafts' settings of every stage and session, the warm-up
void start(Args& o, const Model& m, std::vector<std::unique_ptr<Engine>>& stages) {
    Engine& E = *stages[0];
    E.reset();
    for (auto& S : stages) {
        S->mtp_d = m.has_mtp ? o.mtp_d : 0;
        S->vocab.set(o.draft_vocab, m.g.n_vocab, m.special_ids);
        S->draft_min_p = o.spec_min_p;
    }
    for (Engine::Sess& ss : E.sess) ss.vocab = E.vocab;
    if (E.mtp_d > 0) stages.back()->draft_subset();   // (the head's stage)
    if (o.warm) E.warmup();
}

/// The bench mode (--bench-pp, --bench-tg: llama-bench's shapes) or generate mode (--tokens with --emb's
/// pictures, --n tokens greedy or drafted, --force's ids fed in their place, --dump-full-logits)
int generate(Engine& E, const Model& m, Args& o) {
    if (o.bench_pp > 0 || o.bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        if (o.bench_tg < 0 || (int64_t) std::max(o.bench_pp, 1) + o.bench_tg + 8 > E.ctx) {
            std::fprintf(stderr, "lamina: --bench-pp %d and --bench-tg %d exceed the context (%d)\n", o.bench_pp,
                         o.bench_tg, E.ctx);
            return 2;
        }
        std::vector<int32_t> toks((size_t) std::max(o.bench_pp, 1));
        std::mt19937 rng(1234);
        constexpr uint32_t kBenchIds = 200000;   // the bench's random ids: under every vocabulary of this path
        for (auto& t : toks) t = (int32_t) (rng() % kBenchIds);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            E.sync_all();
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < o.bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            serve_print("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), o.bench_tg,
                        o.bench_tg > 0 ? (double) o.bench_tg / (tg_ms / 1000.0) : 0.0);
        }
        return 0;
    }
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    std::vector<int32_t> prompt, forced;   // (as a request's: the vocabulary's ids, the context)
    if (const std::string e =
            lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx - 8, prompt, forced, o.gen.n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    // --spec-follow: the text the drafted run emits (the model's picks left aside), the run as long as it at most
    std::vector<int32_t> follow;
    if (std::string e; !o.follow.empty() && (!lamina::program::parse_id_list(o.follow.c_str(), follow, e) ||
                                             follow.empty() || E.mtp_d <= 0 || !forced.empty())) {
        std::fprintf(stderr, "lamina: --spec-follow takes a list of ids, with --drafts-per-step and no --force%s%s\n",
                     e.empty() ? "" : ": ", e.c_str());
        return 2;
    }
    if (!follow.empty()) o.gen.n_gen = std::min(o.gen.n_gen, (int) follow.size());
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!o.gen.emb.empty()) {
        if (!o.vision) {
            std::fprintf(stderr, "lamina: --emb needs --vision\n");
            return 2;
        }
        ImgReq ir;
        const std::string ve = build_images(o.gen.emb, prompt, m.g.n_embd, {}, m.chat, ir);
        if (!ve.empty()) {
            std::fprintf(stderr, "lamina: %s\n", ve.c_str());
            return 2;
        }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "lamina: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    struct FileClose {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    std::unique_ptr<std::FILE, FileClose> ff;   // --dump-full-logits' file, closed at every return
    if (!o.gen.dump_full.empty()) {
        ff.reset(std::fopen(o.gen.dump_full.c_str(), "wb"));
        if (!ff) {
            std::fprintf(stderr, "lamina: --dump-full-logits: cannot write %s\n", o.gen.dump_full.c_str());
            return 2;
        }
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        Decoder at(E, 0);
        at.seq = prompt;
        lamina::program::Lookup lookup(o.draft.lookup, E.ctx);
        E.sess[0].vocab.note_text(prompt);
        Answer answer(at, o.gen.n_gen, E.mtp_d, lookup.used(), sampler_params({}), prompt);
        const auto emit = [&](int32_t t, int) {
            gen.push_back(t);
            return (int) gen.size() < o.gen.n_gen;
        };
        const auto pick = [&](const std::vector<int32_t>&) { return (int32_t) E.greedy(); };
        for (bool going = answer.start(follow.empty() ? E.greedy() : follow[0], emit); going;) {
            // following: the rows take the text's tokens after x, as many drafts as it has tokens left
            const size_t k = gen.size();
            const int left =
                follow.empty() ? Engine::kVerify : (int) std::min<size_t>(follow.size() - k, Engine::kVerify);
            answer.propose(std::min(left, E.window_room()));
            if (follow.empty()) {
                going = answer.run(emit, pick);
            } else {
                at.window(answer.rows());
                going = answer.settle(follow.data() + k, 0, emit);
            }
            E.commit();
        }
        const lamina::program::Answered& a = answer.tally();
        lamina::program::print_gen(gen);
        std::fprintf(stderr,
                     "lamina: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%), %lld windows looked up\n",
                     prompt.size(), pp_ms, gen.size(), ms_since(t1), gen.size() / (ms_since(t1) / 1000.0), E.mtp_d,
                     a.kept, a.offered, a.offered ? 100.0 * a.kept / a.offered : 0.0, a.looked);
        return 0;
    }
    for (int i = 0; i < o.gen.n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff.get());
        }
        if (i + 1 == o.gen.n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    ff.reset();
    lamina::program::print_gen(gen);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), ms_since(t1));
    return 0;
}

static int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    Model m;
    std::vector<std::unique_ptr<Engine>> stages;
    if (const int rc = setup(o, m, stages); rc != 0) return rc;
    Engine& E = *stages[0];
    start(o, m, stages);
    if (o.serve_mode) return serve(E, o.cache_opts, o.draft.lookup, o.warm_ms);
    return generate(E, m, o);
}

}   // namespace lamina::qwen35

int lamina::qwen35::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::qwen35::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
