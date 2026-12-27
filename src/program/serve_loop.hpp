// src/program/serve_loop.hpp - Flash-Next's persistent engine (--serve, ServeLoop): on the engine the start left
// (FlashEngine), requests arrive one per line on stdin or lamina's in-process channels, each a prompt through the
// batched prompt path and verify windows, its tokens written as they are decoded (serve_loop.cpp).
#pragma once

#include "decode_round.hpp"
#include "device_owners.hpp"
#include "draft_dump.hpp"
#include "flash_engine.hpp"
#include "kv_grow.hpp"
#include "prompt_buffers.hpp"
#include "prompt_path.hpp"

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/platform/vram_budget.hpp"
#include "lamina/program/batch_slots.hpp"
#include "lamina/program/head_sampler.hpp"
#include "lamina/program/prompt_plan.hpp"
#include "lamina/program/read_share.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// The protocol, on stdin (or lamina's channels): a request a line,
///
///     GEN <max_new> <id,id,...>
///
/// and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
///
///     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> ... (serve_io.hpp's print_done)
///
/// (`ERR <message>` instead when a request cannot run; `QUIT` ends the loop).  A request continues from the longest
/// prefix the prompt cache holds, or from an empty sequence: the rest of its prompt goes through the batched prompt
/// path, its last tokens through verify windows.  Decoding is greedy unless the request's keys sample.  With --batch a
/// request may name a slot (BGEN, batch_slots.hpp): the slots' answers take turns, a window each in its session, and
/// go on between the pieces of a prompt that is read beside them.
///
/// The members are the session's, kept across requests, each declared where the loop makes it (and given back in
/// reverse); the prompt cache, the input and prompt lookup, whose constructors work, are optionals made where they
/// were.  A request's state is a Request its steps share.
class ServeLoop {
public:
    explicit ServeLoop(FlashEngine& engine) : eng(engine) {}
    ServeLoop(const ServeLoop&) = delete;
    ServeLoop& operator=(const ServeLoop&) = delete;
    /// Until QUIT, Ctrl+C or the input's end: 0, or the run's exit code (its words said)
    int run();

private:
    using Clock = std::chrono::steady_clock;
    using TierSlot = FlashEngine::TierSlot;

    /// The expert tiers' counters over a request, as a TIERS line before its DONE (whose positional fields are
    /// upstream's protocol): the moves of every GPU's adaptive tier, the GPU tiers' work and prefetch (the first
    /// tier's fields are named second_*, the next ones' third_* and fourth_*; second_cpu_layers counts the layers
    /// the CPU took all the tiers' shares of).
    struct TierCounters {
        int64_t main_swaps, main_fills, main_dropped, cpu_layers;
        struct Gpu {
            int64_t entries, experts, layers, swaps, fills, dropped, prefetched, prefetch_used;
            int64_t rounds, rounds_asleep, sleeps;   // a card's sleep=
            double us_awake, us_asleep;              // its measure, summed over the rounds awake and asleep
        } gpu[lamina::core::kMaxGpuTiers];
    };
    /// One request, from its line to its DONE, or with a slot to its BDONE
    struct Request {
        Request(ServeLoop& s, int slot);
        const int slot;          // BGEN's (-1: GEN)
        bool admitted = false;   // it decodes in its slot
        bool stop = false;       // BSTOP
        bool going = false;      // its decode has windows left
        int rows = 0;            // its window's in the pass being made (0: it takes a turn of its own)
        int session = 0;
        lamina::kernels::SamplerParams sp;
        std::vector<int32_t> consumed;   // what the state has read, for the penalties
        std::vector<lamina::core::ImgKey> imgs;
        std::vector<int32_t> positions;      // a picture request's, of every cell it can reach
        std::vector<float> img_rows;         // its pictures' rows
        std::vector<const float*> row_ptr;   // ... by prompt cell (null: text)
        TierCounters tiers{};                // at its start
        std::vector<float> dd_logits;        // the draft dump's
        long long max_new = 0;
        double spec_min_p = 0;        // spec_min_p=: this request's draft floor
        std::vector<int32_t> score;   // score=ID:ID:...: see the first window
        std::vector<int64_t> ids;
        int64_t n = 0;
        int hist_n = 0;             // the penalties' history (kPenaltyWindow at most)
        Clock::time_point r0{};     // the request's start
        bool track = false;         // the prompt cache is on
        int64_t reuse = 0;          // the cells it continues from
        DecodeRound dr;             // the feed's windows too
        std::vector<float> dprob;   // the drafts' probabilities (the draft dump's)
        PromptPlan plan;            // the prompt's parts (prompt_plan.hpp)
        int64_t batched_end = 0;    // the batched part's end (a run cut short moves it)
        int64_t read_to = 0;        // the prompt's cells read: all of them, unless a STOP ended the read
        /// A window whose logits held a NaN or an infinity: nothing of it is used, the request
        /// ends with the finish "nonfinite", and the next one starts from an empty sequence.
        int64_t poison_at = -1;
        int64_t merge_from = 0;   // the first decode window's first position: [merge_from, n) are prompt tokens
        double prompt_ms = 0;
        const char* finish = proto::kFinishLength;
        Clock::time_point d0{};   // the decode's start
        double decode_ms = 0;     // ... to its last window's end
        int64_t draft_offered = 0, draft_accepted = 0;
        // of its windows' routed entries: those a GPU's VRAM held, all of them, those read over PCIe
        int64_t hits = 0, lookups = 0, pcie = 0;
    };
    /// A failed request, window of a slot or loan, said (report): the loop ends with it, from wherever it came
    struct Failed {};

    int start();   ///< up to READY: the prompt path, the elastic K/V, the verifier, the prompt cache, the input, the
    // start's steps (false: said why)
    bool start_kv();          ///< the elastic K/V, below every loan the prompt path can take
    void start_cache();       ///< the prompt cache, its conversations and the slots' sessions
    bool warm_prompt();       ///< a throw-away part through the prompt path
    void hook_prompt();       ///< a read's progress, its clocks and its stop
    bool capture_windows();   ///< every verify window's graph and the draft layer's
    void say_vram_left() const;
    void print_info() const;              ///< the INFO line
    void wait_for_ple();                  ///< --ple-io ram: until the table is there
                                          ///< warm-up, the windows' graphs, INFO
    void lend(const std::string& line);   ///< LEND: the image encoder's loan (enc_loan), or its refusal
    /// The last slots of GPU `dev`'s cache that hold `bytes` into enc_loan: "", or why not
    std::string lend_slots(int dev, uint64_t bytes);
    int unlend();                           ///< the loan's slots refilled: 0, or the run's exit code
    int request(const std::string& line);   ///< a GEN / GENI line, then its steps: 0, or the run's exit code
    /// What follows a request line's `head` into `rq`, its pictures' cells: false, the ERR sent, where it does not run
    bool parse(const GenHead& head, Request& rq);
    /// The session the request runs in, from the prompt cache's choice, with the cells, positions and sampling it
    /// needs: 0 with `rq.reuse` set, else the run's exit code; `runs` false: refused (the ERR sent)
    int resume(Request& rq, bool& runs);
    int prompt_part(Request& rq);   ///< the prompt's batched part, the checkpoints on the way
    /// --second-gpu-clocks for a batched part of `part` tokens: when its clocks are asked for (hold_from, lead_*)
    void lead_clocks(const Request& rq, int64_t part);
    /// The batched part from `read_to` on in runs of `step` tokens, the decoding slots' windows between them
    /// (`beside`): false, a failure (err); a STOP ends it early
    bool read_runs(Request& rq, int64_t step, bool beside);
    /// A run of it: its end, the pinned buffers of the checkpoints it fills there (null: none) and inside it
    struct Run {
        int64_t end = 0;
        void* at_end = nullptr;
        std::vector<std::pair<int64_t, void*>> marks{};
        bool cut = false;   // it ends short, at a checkpoint without a buffer
    };
    /// The run from `from` to `end` at most.  It fills the checkpoint at its end as it goes (Prefill::set_checkpoint;
    /// none unless `ends_step`), and the `wanted` ones inside it (Prefill::set_marks; a split prompt's stages theirs),
    /// each into a pinned buffer of its own: the run ends at one that gets none, or at the first if the marks' device
    /// buffers are not there (its checkpoint then the run's end); the `optional` one is left out there instead.
    Run plan_run(Request& rq, int64_t from, int64_t end, bool ends_step);
    /// The windows the decoding slots are owed after a piece of `rq`'s prompt begun at `piece_from`, then `rq` in place
    /// again: false, it could not be (err)
    bool share_with_slots(Request& rq, Clock::time_point piece_from);
    /// The prompt path's counts, the main GPU's and the split's stages'
    struct PartStats {
        lamina::prefill::PrefillStats main;
        std::vector<lamina::prefill::PrefillStats> stages;
    };
    PartStats part_stats() const;
    void print_part(const Request& rq, const PartStats& before) const;   ///< --prefill-profile: the part's sections
    void trace_experts() const;     ///< LAMINA_TRACE: the runners' experts since the start
    int feed_prompt(Request& rq);   ///< the rest of the prompt through verify windows, the turn's checkpoints
    /// The prompt from `read_to` to `to` through verify windows as wide as the verifier's: each window is committed
    /// whole, and the draft layer catches up on the same cells (its front alone: no draft, the prompt's tokens come
    /// next), the decoding slots' windows between them.  A STOP or a window's non-finite logits end it early; false: a
    /// failure (err).
    bool feed(Request& rq, int64_t to);
    bool feed_marked(Request& rq, int64_t to);   ///< feed with the `wanted` checkpoints on the way
    void begin(Request& rq);                     ///< the decode's start
    int turn(Request& rq);                       ///< its next verify window, in its session: 0, or the run's exit code
    /// The windows of `pass`'s answers, made (Request::rows), in one pass: 0, or the run's exit code
    int shared_turn(std::vector<Request*>& pass);
    /// Whether an answer's cells lie at the identity's positions, as every other such one's: they can share passes
    bool is_text(const Request& rq) const { return positions[(size_t) rq.session].empty(); }
    /// The selected session's cells for `rq`'s next window and its drafts: false, no room is left for them
    bool has_room(Request& rq);
    /// What a window of `T` rows reads, the first at row `first` of its pass, before it runs: the K/V's room, the
    /// penalties' rows
    bool make_window(Request& rq, int T, int first, std::string& e);
    int settled(Request& rq, DecodeRound::Step s);      ///< after a window: its answer goes on, or ends; an exit code
    void end(Request& rq);                              ///< the decode's end
    void print_tiers(Request& rq);                      ///< TIERS
    void print_done(Request& rq);                       ///< TIERS, CACHE and DONE
    void answer(Request& rq);                           ///< print_done, then the loop's work between requests
    void rest(Request& rq, const std::string& where);   ///< after an answer: its log line, the work it leaves
    void admit(std::unique_ptr<Request> r);   ///< a BGEN's prompt is read and its first window through: into its slot
    void slot_ended(int slot);                ///< the slot is free, its session's conversation the cache's
    /// A window of the slot whose turn it is, in a shared pass those after it too: false, none decodes.  Throws
    /// Failed.
    bool slot_turn();
    /// The seconds a prompt's chunk takes to bring the experts its GPUs lack from RAM, over the link of the GPU that
    /// computes them
    double stream_s() const;
    /// Session `s` into the engine: its state, its cells, the drafter's context; nothing may be running
    void select(int s);
    /// Session `s`'s positions in the GPUs' tables (--vision); false: they could not be uploaded
    bool put_positions(int s);
    /// `rq`'s session, positions and sampling, where another request's are in place
    bool take_up(Request& rq);
    void report(const std::string& e);   ///< a failed request: said, then ERR (the engine exits after it)
    int failed(const std::string& e);    ///< report, and the run's exit code
    /// --expert-profile-save: the counted routing blended with the profile the engine started from
    /// (blend_learned_profile), written through <P>.tmp
    void save_profile(const char* why);
    void print_cache();   ///< the CACHE line (the server's Conversation cache card): at READY, then before each DONE
    /// A step of the work while no line waits: the lent slots' refill the last answer did not finish, the arena's
    /// swaps, the disk tier's writes ahead, the profile's save.  False: none is left.
    bool idle_work();
    bool refill_step();   ///< a batch of each tier's: false, none was left
    void replan();        ///< --arena-place: the swaps for the residency the tiers left, planned once its refill is in
    void drop_replan();   ///< the swaps left given up: a plan is for the residency it was made at
    void pp_line(int64_t done);
    void tr(const char* what, long long a = -1, long long b = -1);
    /// Every tier's queued moves given up or, their residents gone, sent, landed and admitted: no copy may still land
    /// in a slot the prompt path borrows
    void land_moves();
    void lead_tick(double all);   ///< `all`: the share of the part read
    TierCounters tier_counters();
    bool enc_unlend(std::string& why);
    /// Windows' VRAM budget for the main GPU, before a request and each verify window: the elastic K/V's slots give
    /// VRAM back while it is short and take it back once it has room (KvGrow::give_vram, VramPolicy).  `settle`: the
    /// card idle until now (VramBudget::read_settled); `may_take` false while a loan is out (a take's refill would
    /// place experts the loan's slots get back).  False: a CUDA failure left the tier half-changed (`err` says it).
    bool vram_check(std::string& err, bool settle = false, bool may_take = true);

    FlashEngine& eng;
    // what the loop reads of the start
    const Options& o = eng.o;
    Resolved& rv = eng.rv;
    std::string& err = eng.err;
    lamina::kernels::cpu::ExpertLayout& xlay = eng.xlay;
    MropeTables& mrope = eng.mrope;
    const std::vector<int32_t>& mrope_host = eng.mrope_host;   // the identity
    lamina::core::SessionBank& bank = eng.bank;
    const lamina::core::ModelGeometry& g = eng.g;
    lamina::core::SessionState& ss = eng.ss;
    void*& main_cs = eng.main_cs;
    lamina::kernels::PleTable& ple_table = eng.ple_table;
    std::vector<std::pair<int32_t, int32_t>>& pin1 = eng.pin1;
    lamina::core::ArenaExpertSource& arena_src = eng.arena_src;
    lamina::core::ExpertSource*& srcp = eng.srcp;
    lamina::core::MtpDrafter& mtp = eng.mtp;
    lamina::core::DFlashDrafter& dflash = eng.dflash;
    lamina::kernels::cpu::ExpertPool& pool = *eng.pool;
    int64_t& n_vocab = eng.n_vocab;
    lamina::core::ExpertCache& xcache = eng.xcache;
    std::vector<std::pair<int32_t, int32_t>>& profile = eng.profile;
    Drive& drive = eng.drive;
    std::vector<int32_t>& host_res = eng.host_res;
    int32_t*& d_res = eng.d_res;
    lamina::core::TokenHits& thits = eng.thits;
    lamina::core::AdaptiveTier& tier = eng.tier;
    std::array<TierSlot, lamina::core::kMaxGpuTiers>& tiers = eng.tiers;
    std::array<std::vector<std::pair<int32_t, int32_t>>, lamina::core::kMaxGpuTiers>& work_pins = eng.work_pins;
    lamina::core::GpuClocks& clocks = eng.clocks;
    int& n_tiers = eng.n_tiers;
    std::vector<int32_t>& profile_rank = eng.profile_rank;

    // the session's, in the order the loop makes them
    /// without a drafter (said at its place in the start) the windows hold the last token alone, or prompt lookup's
    /// drafts: the same tokens, a window each
    lamina::core::Drafter* drafter = nullptr;
    bool use_mtp = false;      // the drafter is the MTP draft layer (its K/V the prompt cache's, the draft dump)
    bool use_dflash = false;   // a DFlash2 block drafter (the trunk's rows from the batched prompt path)
    PromptPath pp;
    lamina::prefill::Prefill& prefill = pp.prefill;
    lamina::prefill::ExpertRunner& offload = pp.offload;
    lamina::prefill::PromptSplit& psplit = pp.split;
    PromptBuffers& pbuf = pp.buf;
    DraftDump ddump;   // --dump-draft-data: every prompt position from the batched path, its final rows there
    KvGrow kvg;        // the elastic K/V (--kv-grow, kv_grow.hpp)
    lamina::platform::VramBudget vram;          // Windows' report of the main GPU's budget (none elsewhere: vram_check)
    lamina::platform::VramPolicy vram_policy;   // what to give and take back for it
    bool vram_floor_said = false;               // the cache at its floor, said once until it takes VRAM back
    lamina::core::Verifier ver;
    /// --expert-profile-save: the routing counted since the start (the verify windows' entries, and each
    /// prompt's as the tiers take it: kPromptUsage a layer), saved as a profile.  Off: nothing is counted or written.
    std::vector<double> prompt_heat;
    Clock::time_point profile_saved_at{};
    bool profile_dirty = false;                        // a request ran since the last save
    std::optional<lamina::core::PromptCache> pcache;   // the prompt cache (lamina/core/prompt_cache.hpp)
    /// stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    /// away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.  Ctrl+C in the
    /// console ends the engine as QUIT does, before any request queued: the running one stops at its next chunk or
    /// window, then the exit work runs (the learned profile).  In-process the host handles it.
    const ServeIo& io = serve_io();
    std::optional<ServeInput> in;
    TurnSlots<Request> slots{eng.bank.count()};
    ReadShare share{true};             // a prompt's read beside the slots
    bool reading = false;              // ... is under way, its slots lent
    const Request* placed = nullptr;   // the request whose sampling the verifier and the drafter have
    /// --arena-place: after a request, the arena's swaps for the residency the tiers left, a slice at a time while
    /// no request waits (the GPUs' copies from the arena are done first: nothing reads it meanwhile)
    bool replace = false, replan_due = false;
    size_t replace_left = 0, replace_planned = 0;
    Clock::time_point replace_t0{};
    /// PP <done> <total> <ms> <tok/s>: the prompt's progress, one line per chunk (the server's progress and
    /// keep-alives); `pp_at` is where the running segment starts, `pp_total` 0 outside a prompt
    int64_t pp_from = 0, pp_at = 0, pp_total = 0;
    Clock::time_point pp_t0{};
    bool trace = false;   // LAMINA_TRACE=1: one stderr line per step of a request (the log shows where it stops)
    Clock::time_point trace_t0{};
    /// --second-gpu-clocks: held from the batched part's last chunk on (a chunk takes seconds, a lock half of one);
    /// `hold_from` is where that chunk starts, `pp_chunks` the chunks begun since `pp_at`.  With
    /// --second-gpu-clocks-lead they are asked for that long before the part's end instead: the time since the
    /// part's first layer over the share of its layer-tokens queued tells how far the end is, on the path that
    /// ends the part (the main GPU's, or with --prompt-split the last stage's, on its thread).  And until
    /// --second-gpu-clocks-hold after a request.
    int64_t hold_from = 0, pp_chunk = 1, pp_chunks = 0;
    std::atomic<bool> lead_on{false};
    bool lead_split = false;
    int64_t lead_from = 0, lead_seg = 0, lead_total = 1;
    Clock::time_point lead_t0{};
    /// the penalty-history buffer: one row per window row (`penalty_rows`), allocated once for the widest window
    lamina::core::DeviceBuffer hist_buf;
    lamina::core::Mapped<int32_t> hist_rows;   // the windows' penalty rows, written here (Verifier::set_history)
    int32_t* d_hist = nullptr;
    /// a request's logit_bias, the row the verifier's sampling adds: a slot each, the last a request's without one
    std::vector<std::unique_ptr<lamina::program::BiasRow>> bias_rows;
    int64_t rounds = 0;
    const int W = o.max_window();   // the widest window: the draft layer's, or prompt lookup's
    /// prompt lookup: the text so far, kept across requests (a conversation's next request shares its prefix), as
    /// bias_rows
    std::vector<std::unique_ptr<lamina::spec::SuffixDrafter>> lookups;
    size_t place(int slot) const { return slot >= 0 ? (size_t) slot : lookups.size() - 1; }
    std::vector<int32_t> ids32;
    /// The previous request's prompt and its pictures: where a new one leaves it, it gets a checkpoint
    /// (prompt_plan.hpp's `fork`).
    std::vector<int64_t> prev_prompt;
    std::vector<lamina::core::ImgKey> prev_imgs;
    /// The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
    /// or more of the image encoder's records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
    /// order, or a list of such files (read_vision_records); each image's rows go to its run of <|image_pad|> tokens
    /// (a video's group: of <|video_pad|> tokens), whose M-RoPE positions are mtmd's: t = p, h = p + y, w = p + x,
    /// and the text after the image continues at p + max(nx, ny) (the pads: the model's ChatTokens).  `positions`: each
    /// session's, of its last request (empty: the identity, a text request's); `placed_positions`: the session whose
    /// first `placed_cells` the GPUs' tables hold; `written_cells`: those that may not hold the identity.
    static constexpr int kIdentity = -1, kUnknown = -2;
    std::vector<std::vector<int32_t>> positions{(size_t) eng.bank.count()};
    int placed_positions = kIdentity;
    int64_t placed_cells = 0, written_cells = 0;
    /// The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
    /// server has it borrow (its "vision" section's "lend"): for a new picture it asks for a GPU's last cache
    /// slots, as a prompt's buffers take them, loads its weights there, encodes and gives them back between two
    /// requests, or between the batch slots' windows.  LEND <device> <bytes> -> LENT <address> <bytes> <slots> <experts
    /// out> or ERR; UNLEND -> UNLENT, the slots' experts copied in again from the arena.
    SlotLoan enc_loan;
};

}   // namespace lamina::program
