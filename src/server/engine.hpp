// src/server/engine.hpp - the engine as the server sees it (LaminaEngine and MockEngine).
//
// LaminaEngine runs the engine (lamina::program::run) on a thread of this process and speaks its --serve line
// protocol through in-process channels: GEN / GENI requests (sampling keys between max_new and the ids), STOP, QUIT,
// and LEND / UNLEND (VRAM of the engine's for the image encoder: LENT, UNLENT; between requests, and with batch
// slots beside the requests that decode);
// T tokens, PP prompt progress, LP / TIERS notes, DONE figures, ERR, READY and INFO. A request runs through generate(),
// whose callbacks take each token and the heartbeats; a callback that returns false ends the request (STOP, then
// the rest of it is read to its DONE).
#pragma once

#include "config.hpp"
#include "fifo.hpp"
#include "json.hpp"
#include "process.hpp"
#include "sync.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace lamina {

/// A batch slot's state in slots_view(), the Monitor's live.slots and /metrics' lamina:live_slots
inline constexpr const char* kSlotIdle = "idle";
inline constexpr const char* kSlotReading = "reading";
inline constexpr const char* kSlotDecoding = "decoding";

/// What the engine does, the Monitor's live.state and /metrics' lamina:live_state
enum class LiveState { kUnloaded, kIdle, kReading, kGenerating };
inline constexpr LiveState kLiveStates[] = {LiveState::kUnloaded, LiveState::kIdle, LiveState::kReading,
                                            LiveState::kGenerating};
inline const char* live_state_name(LiveState s) {
    switch (s) {
        case LiveState::kUnloaded: return "unloaded";
        case LiveState::kIdle: return "idle";
        case LiveState::kReading: return "reading";
        case LiveState::kGenerating: break;
    }
    return "generating";
}

// The adapter's waits on the engine's lines
inline constexpr double kBeatS = 10.0;   ///< a request's heartbeat while the engine is silent, as its own wait's
inline constexpr double kPollS = 0.5;    ///< the control lines and a request's cancel, looked at this often
inline constexpr double kPopSliceS = 1.0, kPopFloorS = 0.1;   ///< a long wait for a line in slices of 0.1-1 s

/// A decode rate is taken over a span of this many seconds at least (at the first token it is no rate yet)...
inline constexpr double kRateFloorS = 0.25;
/// ...and over the last this many seconds where the request's token times reach that far
inline constexpr double kRateWindowS = 2.0;

/// A request's figures, as its DONE line (BDONE with batch slots) and the notes before it gave them: every field
/// unset where the line said nothing of it (an older engine's shorter line, BDONE's few fields, no DONE yet)
struct DoneFigures {
    std::optional<int64_t> generated, prompt_tokens;
    std::optional<double> prompt_ms, decode_ms;
    std::string finish;   ///< the finish word (serve_protocol.hpp's), "" before one came
    std::optional<int64_t> drafts_accepted, drafts_offered, reused;   ///< the speculative drafts, the reused prompt
    std::optional<int64_t> hits, lookups;           ///< the expert caches' hits, of every routed (token, expert) entry
    std::optional<int64_t> ram_blobs, file_blobs;   ///< the experts read from RAM and the file
    std::optional<double> file_mb;
    std::optional<int64_t> prompt_read;   ///< the prompt's tokens the engine read (a cancel's: in part)
    std::optional<int64_t> offloaded;     ///< of the lookups, those the GPU read over PCIe
    json scores = nullptr;                ///< LP's: a token's logprob by its id (null: no LP line)
    json expert_tiers = nullptr;          ///< TIERS' fields (null: no TIERS line)
};

/// a request waited longer than the queue's deadline for its first turn
struct QueueWaitExpired : std::runtime_error {
    QueueWaitExpired() : std::runtime_error("the inference queue wait deadline expired; retry later") {}
};
/// the request was cancelled: nobody waits for its answer
struct ClientGone : std::runtime_error {
    ClientGone() : std::runtime_error("the client left") {}
};
/// the GPU is in use by another program: a 503 with Retry-After
inline constexpr int kGpuBusyRetryS = 15;    ///< a 503's Retry-After when the GPU is not ours (another program)
inline constexpr int kSlotsBusyRetryS = 5;   ///< and when the engine's batch slots are not free
struct GpuBusy : std::runtime_error {
    GpuBusy(const std::string& m, int retry) : std::runtime_error(m), retry_after(retry) {}
    int retry_after;
};

/// the engine did not end when it was asked to (an unload or a restart): it keeps its GPU and RAM
struct EngineStuck : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// the engine ended in the middle of a request, or is unavailable (by default: this request was not sent)
struct EngineDied : std::runtime_error {
    using std::runtime_error::runtime_error;
    EngineDied() : std::runtime_error("the engine is unavailable; this request was not sent") {}
};
/// the engine said nothing for too long, or did not finish after a STOP: it was ended
struct EngineSilent : EngineDied {
    using EngineDied::EngineDied;
};
/// no request starts the engine again in this process (a CUDA fault lost a GPU's context): the server is restarted
struct EngineGivenUp : EngineDied {
    using EngineDied::EngineDied;
};
/// what a client is told of an engine that ended: what happened, and that the next request restarts it (not after
/// EngineGivenUp)
inline std::string died_text(const EngineDied& e) {
    return std::string(e.what()) + (dynamic_cast<const EngineGivenUp*>(&e) ? "" : "; the next request restarts it");
}
/// the engine is (re)starting and has not said READY yet: a 503
struct EngineStarting : std::runtime_error {
    using std::runtime_error::runtime_error;
};
/// the engine's logits became non-finite
struct EngineNonFinite : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
    EngineNonFinite() : std::invalid_argument("the engine's logits became non-finite") {}
};
/// the engine refused the request (its ERR line): a 400 with its words
struct EngineError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

/// what the engine held after the last text request: its prompt's length, and the prompt with every token it sent
struct Held {
    size_t prompt_len = 0;
    std::vector<int32_t> ids;
};

class Engine {
public:
    virtual ~Engine() = default;
    /// tokens one at a time through `on_token`; `on_beat` while the engine is quiet (every 10 s, and on each PP line);
    /// either returning false ends the request early. `embeddings`: GENI's file (empty: GEN).
    virtual void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                          const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                          const std::function<bool()>& on_beat) = 0;
    virtual bool alive() { return true; }
    /// it was unloaded (and loads again on use)
    virtual bool unloaded() const { return false; }
    /// it starts again by itself after an unload or a death (the scripted engine does not)
    virtual bool auto_load() const { return false; }
    virtual void unload() {}
    virtual void load() {}
    virtual void close() {}
    /// `bytes` of the VRAM the engine holds on its CUDA device `device`, lent until unlend(): the address, with
    /// what it is in `why` (its expert cache's last slots, its prompt path's staging buffers, VRAM it leaves free),
    /// or null with why not (a cache or a card that cannot spare it).  One loan at a
    /// time: the caller holds the service's turn, which without batch slots also keeps requests away; with them
    /// the engine lends beside the requests that decode, once no prompt is being read, and holds a request sent
    /// meanwhile until unlend().
    virtual void* lend(int device, uint64_t bytes, std::string& why) {
        (void) device, (void) bytes;
        why = "this engine lends no VRAM";
        return nullptr;
    }
    virtual void unlend() {}
    virtual int64_t max_context() const { return max_context_; }
    virtual int64_t known_ctx() const { return known_ctx_; }   ///< the last one an engine reported
    virtual bool starting() const { return starting_.load(); }
    /// the requests that run at once (the engine's batch slots, while it starts again its last run's; 0: one at a
    /// time, behind the service's turn)
    virtual int batch() const { return batch_; }
    /// the engine's own words on why it ended
    virtual std::string death_note() { return ""; }
    /// why no engine may start again in this process (a CUDA fault), else ""
    virtual std::string given_up() { return ""; }
    /// the tokens this thread's request got from the engine after a STOP (the engine holds them)
    virtual std::vector<int32_t> drained_tokens() const { return drained; }

    /// the figures of this thread's request's last DONE (with batch slots each request has its own)
    virtual DoneFigures last_figures() const { return last; }
    /// DONE lines this thread's request read so far (a request's own came when this moved)
    virtual uint64_t done_count() const { return dones.load(); }
    /// --batch: each slot - kSlotIdle (the tokens it holds), kSlotReading or kSlotDecoding (null without batch slots)
    virtual json slots_view() { return nullptr; }
    /// --batch: the requests waiting for the control lines, and those waiting for a free slot (the two lines' lengths)
    virtual std::pair<int, int> admission() { return {0, 0}; }
    /// the Monitor's Conversation cache card: the running engine's last CACHE line and `active` (null: the cache is
    /// off, or no engine runs)
    virtual json cache_view() { return nullptr; }

    // what the last request left (read by its own thread after generate returns)
    DoneFigures last;   ///< the DONE line's figures (and its LP / TIERS notes)
    std::atomic<uint64_t> dones{0};
    std::optional<Held> held;       ///< after a text request that ended with DONE
    std::vector<int32_t> drained;   ///< the tokens the engine sent after a STOP (it holds them)
    /// the prompt being read, from its RESUME and PP lines: its request's thread writes it while HTTP threads read it
    /// (/metrics, the keep-alives' prompt_progress), so a copy under a lock
    struct Progress {
        std::optional<std::pair<int64_t, int64_t>> read;   ///< (read, total) prompt tokens, the reused ones in both
        double ms = 0;                                     ///< the prompt's time so far
        double tok_s_mean = -1;                            ///< the engine's mean prompt rate (-1: none)
        int64_t reused = 0;                                ///< the prompt tokens it continues from
    };
    Progress progress() const {
        std::lock_guard<std::mutex> lk(progress_mu_);
        return progress_;
    }
    template <class F> void update_progress(F&& f) {
        std::lock_guard<std::mutex> lk(progress_mu_);
        f(progress_);
    }
    /// the INFO key=value facts (the Monitor), a copy: a start writes them while HTTP threads read
    json info() const {
        std::lock_guard<std::mutex> lk(info_mu_);
        return info_;
    }
    void set_info(json v) {
        std::lock_guard<std::mutex> lk(info_mu_);
        info_ = std::move(v);
    }
    std::atomic<double> silence_s{kEngineSilenceDefaultS};   ///< the config's engine_silence_s (0: wait for ever)
    /// the Settings view's engine_silence_s, for the requests from now on
    virtual void set_silence_s(double s) { silence_s = s; }
    std::string model_path;

protected:
    // (a start writes them while HTTP threads read)
    std::atomic<int64_t> max_context_{0}, known_ctx_{0};
    std::atomic<bool> starting_{false};
    std::atomic<int> batch_{0};

private:
    mutable std::mutex progress_mu_;
    Progress progress_;
    mutable std::mutex info_mu_;
    json info_ = json::object();
};

/// the engine's main, run on the engine's thread with the line protocol's channels set (lamina::program::run; a test's
/// scripted engine)
using EngineRunner = std::function<int(int argc, char** argv)>;

class LaminaEngine : public Engine {
public:
    /// the engine's command line (without --serve), its log file (empty: none); starts it unless `lazy`; `runner`: the
    /// engine's main (none: lamina::program::run)
    LaminaEngine(std::vector<std::string> args, std::string log, bool lazy = false, EngineRunner runner = {});
    ~LaminaEngine() override;
    void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                  const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                  const std::function<bool()>& on_beat) override;
    bool alive() override;
    void unload() override;
    void load() override;
    void close() override;
    void* lend(int device, uint64_t bytes, std::string& why) override;
    void unlend() override;
    bool unloaded() const override { return unloaded_; }
    bool auto_load() const override { return true; }
    /// the engine's own words on why it ended (its log's tail)
    std::string death_note() override;
    std::string given_up() override;
    static std::string sampling_keys(const json& sampling);
    /// the scheduler's own keys in a request's sampling, for sampling_keys: the pictures' keys, the LoRA
    /// adapters' scales and the chat route's logit_bias as it normalized it ({"<id>": bias})
    static constexpr const char* kImgKeysKey = "lamina_img_keys";
    static constexpr const char* kLoraKey = "lamina_lora";
    static constexpr const char* kBiasKey = "lamina_logit_bias";
    /// logit_bias's range; its least bans the token (OpenAI's meaning), the engine's -inf
    static constexpr double kBiasMax = 100.0;
    /// the engine's start: READY within this many seconds (0: no limit)
    static double ready_timeout_s;
    DoneFigures last_figures() const override;
    uint64_t done_count() const override;
    json slots_view() override;
    std::pair<int, int> admission() override;
    json cache_view() override;

protected:
    /// what has a batch slot: nothing, a request, the end of one that left it (its BDONE is read in the background), or
    /// the engine, which refused it
    enum class SlotUse { kFree, kRequest, kEnding, kParked };
    /// the request in a slot, for slots_view()
    struct SlotLive {
        size_t prompt_tokens = 0, generated = 0;
        double started = 0;
        std::optional<double> first_token;   ///< none: its prompt is read
    };
    /// a batch slot; all but its lines under slot_mu_
    struct Slot {
        LineChannel lines;   ///< its BT and BDONE
        SlotUse use = SlotUse::kFree;
        std::vector<int32_t> held;   ///< the tokens its session holds
        double used = 0;             ///< when its last request ended
        std::optional<SlotLive> live;
    };
    /// One run of the engine, from its thread's start: its lines, how it ended, its batch slots. A request keeps the
    /// run it was sent to, so one that outlives it (a client that holds its stream up) meets that run's end and never
    /// the next one's lines.
    struct Run {
        LineChannel in, out;                 ///< to the engine, from it
        std::atomic<bool> ready{false};      ///< READY came, and nothing has asked it to end since
        std::atomic<bool> ended{false};      ///< it takes no more lines: its input has ended, or it was given up
        std::atomic<bool> finished{false};   ///< its thread has returned
        std::atomic<int> rc{-1};
        // how long it may stay silent (engine_silence_s): since `heard`, the last line's time or what set it anew, for
        // `allow` seconds (0: no limit), not while it waits for a loan to come back
        std::atomic<double> heard{0}, allow{0};
        std::atomic<bool> lent{false};
        std::string end_note;   ///< why it was given up ("": it was not); under notes_mu_
        // READY's words, set before `ready`
        bool can_stop = false;
        std::set<int32_t> end_ids;   ///< eos=: the tokens an answer ends with (the batch slots read them)
        int32_t turn_id = -1;        ///< turn=: a turn's first token, where the engine's turn checkpoint sits
        // the batch slots, set before `ready` (none: one request at a time), and the lines the pump sorts out: a
        // slot's to it, the answers to LEND and UNLEND (LENT, UNLENT, ERR no loan) to `loan`, the rest to `ctl`
        std::deque<Slot> slots;
        LineChannel ctl, loan;
    };
    std::shared_ptr<Run> run() const {   ///< the current one, or the last (none yet: one that has ended)
        const std::lock_guard<std::mutex> lk(run_mu_);
        return run_;
    }

    // ---- --batch: a request's waits for the control lines and a slot, in their lines' order (engine_batch.cpp; the
    // tests drive them without an engine's requests)
    /// a batch slot claimed: its number, and the engine run it is of
    struct SlotClaim {
        int slot;
        std::shared_ptr<Run> run;
    };
    /// the control lines (one prompt read or admission at a time) into `ctl`, with heartbeats; false: the client left
    /// (or `beat` said so). `re_admission`: a request that had them before (admit_tier ranks it behind the first asks).
    /// An engine restarting as the lines come keeps them, and the request its place, until it is up; EngineDied when
    /// nobody starts it, QueueWaitExpired at the request's queue deadline
    bool take_control(Cancel& cancel, size_t plen, Hold& ctl, bool re_admission, const std::function<bool()>& beat);
    /// a free batch slot for `prompt`: the slot line's front claims the one pick_slot chooses. `ctl` is given back
    /// while it waits (the requests in slots read and admit through it); `re_entry`: a request that had a slot before;
    /// none: the client left; QueueWaitExpired at the request's queue deadline
    std::optional<SlotClaim> wait_for_slot(Cancel& cancel, Hold& ctl, const std::vector<int32_t>& prompt, bool re_entry,
                                           const std::function<bool()>& beat);
    /// slot `b` given back (or on to `use`), its request over; `holds`: what it holds now (none: what it held)
    void free_slot(Run& run, int b, std::optional<std::vector<int32_t>> holds = std::nullopt,
                   SlotUse use = SlotUse::kFree);
    DoneFigures& figures();   ///< where parse_done writes: `last`, or this thread's with batch slots
    void apply_bdone(const std::vector<std::string>& f);
    double queue_beat_s_ = kBeatS;   ///< a waiting request's heartbeat

private:
    void start();
    /// the engine's thread over `run`'s lines
    std::thread engine_thread(const std::shared_ptr<Run>& run);
    /// the start's lines up to READY into `run` and `info`: the context, or 0 where the engine ended or `limit_s`
    /// (0: none) passed first
    int64_t read_start(Run& run, json& info, double limit_s);
    static void push(Run& run, std::string_view verb, const std::string& fields = {});   ///< a line to the engine
    void send(Run& run, std::string_view verb, const std::string& fields = {});          ///< one that must reach it
    /// a loan's `verb` (LEND, UNLEND) to the engine and its answer, the first line that starts with `answer` or is
    /// its ERR ("": none within `timeout_s`, or the engine ended)
    std::string ask(Run& run, std::string_view verb, const std::string& fields, std::string_view answer,
                    double timeout_s);
    /// UNLEND and its answer: false when none came (the next lend() asks again before it borrows)
    bool unlend_now(Run& run);
    /// the words for a CUDA fault the engine reported (FAULT): the engine given up, the server to be restarted
    static std::string fault_note();
    /// a line after which the engine takes no request: the words for it (none: another line)
    static std::optional<std::string> lost_note(const std::string& line);
    /// `run` takes no more requests, for `note`
    void give_up(Run& run, const std::string& note);
    /// an engine that ended under a request: EngineGivenUp with the fault's words, else EngineDied with its exit code
    [[noreturn]] void throw_stopped(const Run& run);
    /// throws where `line` says the engine is lost: EngineGivenUp for a CUDA fault, else EngineDied
    void check_lost(Run& run, const std::string& line);
    /// `from`'s next line within `wait` seconds, as LineChannel::pop; EngineSilent once the engine has said nothing
    /// for longer than it may
    int next_line(Run& run, LineChannel& from, std::string& line, double wait);
    /// the seconds the engine may still stay silent
    static double patience(const Run& run);
    /// a request's lines begin: `n` prompt tokens, nothing of them read yet
    void begin_lines(Run& run, size_t n);
    /// a line beside the answer's: the prompt's RESUME, the prompt cache's CACHE, the notes LP and TIERS (others: left)
    void note_line(const std::string& line);
    /// a PP line (the prompt tokens read after the reused ones and all of those, the read's milliseconds, its mean
    /// rate) into the progress and the engine's time for its next chunk
    void progress_line(Run& run, const std::string& line);
    /// a CACHE line: the prompt cache's state at READY and after each request (the Conversation cache card)
    void cache_line(const std::string& line);
    void parse_done(const std::string& line);
    EngineSilent silent(Run& run, const std::string& what);   ///< `run` given up, for `what`
    void count_done();

    // ---- --batch (engine_batch.cpp): several requests at once in the engine's batch slots
    class BatchRequest;   ///< one request through the slots: its state and steps
    /// `fields`: the request's line after its verb and slot; `pictures`: a BGENI
    void generate_batched(const std::vector<int32_t>& ids, int64_t max_new, const std::string& fields, bool pictures,
                          Cancel& cancel, const std::function<bool(int32_t)>& on_token,
                          const std::function<bool()>& on_beat);
    void pump(Run& run);   ///< the engine's lines sorted out, until they end
    /// LAMINA_ADMIT_SHORT_FIRST's order of the two lines (none: the arrival order alone)
    static FifoGate::Tier admit_tier();
    static std::optional<int> pick_slot(const Run& run, const std::vector<int32_t>& prompt);
    void say_stalled(const Run& run) const;
    /// the control lines of the request on them (its prompt read, its admission) up to its BADM: whether its slot goes
    /// on
    bool control(Run& run, Cancel& cancel, const std::function<void(int32_t)>& on_token,
                 const std::function<void()>& beat);
    /// one of them: at the BADM whether the slot goes on, else none
    std::optional<bool> control_line(Run& run, const std::string& line, const std::function<void(int32_t)>& on_token);
    /// the admission of a consumer that left stopped, its lines read to the BADM: whether its slot goes on
    bool stop_admission(Run& run);
    /// a slot whose consumer left: stopped, and given back at its BDONE, read in the background
    void end_slot(const std::shared_ptr<Run>& run, int slot, std::optional<std::vector<int32_t>> stream);
    void park_slot(const std::shared_ptr<Run>& run, int slot);

    mutable std::mutex run_mu_;   ///< run_ alone
    std::shared_ptr<Run> run_;
    // the lock of the slots' state and of the admission's two lines, which are the server's, kept across restarts
    // (waiters keep their places)
    std::mutex slot_mu_;
    std::condition_variable slot_cv_;
    FifoGate ctl_{slot_mu_, slot_cv_, admit_tier()};     ///< the control lines: one prompt read or admission at a time
    FifoGate slots_{slot_mu_, slot_cv_, admit_tier()};   ///< the requests waiting for a free slot
    std::atomic<bool> loan_unanswered_{false};           ///< a LEND or UNLEND got no answer in time: it may still come
    std::atomic<int> bg_{0};   ///< the slots' background waits still running (close() waits for them)

    std::vector<std::string> args_;
    std::string log_;
    EngineRunner runner_;
    std::mutex start_mu_;         ///< a start or a close, one at a time: the threads
    std::thread thread_, pump_;   ///< the engine's, and its lines' (batch slots)
    std::atomic<bool> unloaded_{true};
    json pending_scores_ = nullptr, pending_tiers_ = nullptr;   ///< the request's LP / TIERS notes until its DONE
    std::mutex notes_mu_;                                       ///< cache_, a run's end_note
    json cache_ = json::object();   ///< the last CACHE line (the Monitor's Conversation cache card)
};

/// replays scripted completions as token ids, one per step, then the end-of-turn token (the tests' engine); with
/// several scripts each request gets the next and the last repeats (or `cycle`: by position)
class MockEngine : public Engine {
public:
    static constexpr int64_t kDefaultContext = 32768;
    MockEngine(const Tokenizer& tok, std::vector<std::string> scripts, int64_t max_context = kDefaultContext,
               double delay_s = 0, bool cycle = false);
    void generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                  const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                  const std::function<bool()>& on_beat) override;
    std::vector<int32_t> last_prompt;
    std::string last_embeddings;

private:
    std::vector<std::vector<int32_t>> scripts_;
    double delay_;
    bool cycle_;
    size_t turns_ = 0;
    std::mutex mu_;
};

}   // namespace lamina
