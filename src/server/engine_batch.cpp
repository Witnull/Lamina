// src/server/engine_batch.cpp - --batch: several requests at once in the engine's batch slots
// (LaminaEngine::generate_batched and its helpers).
//
// BGEN admits a request into a free slot, whose own BT lines follow until BDONE: a request alone takes one too, where
// it decodes as without slots. The control lines (prompt reading, admission) are one request's at a time, and a free
// slot one request's: each is a line in the order the requests came (fifo.hpp). A consumer that stops early leaves the
// engine in step: an admission is STOPped and read to its BADM, a slot is BSTOPped and freed at its BDONE.
#include "engine.hpp"

#include "lamina/program/serve_protocol.hpp"
#include "log.hpp"
#include "vision.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <tuple>

namespace lamina {
namespace {

namespace proto = program::proto;

double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

constexpr int kBgenRefusalsMax = 6;   // tries of other slots after the engine refused a BGEN
constexpr double kSlotParkS = 2.0;
constexpr double kDrainWaitS = 300.0;                         // a stopped admission's BADM
constexpr double kBdoneAfterEosS = 2.0;                       // a slot's BDONE right behind its stop token
constexpr double kReleaseWaitS = 600.0, kReleasePopS = 5.0;   // a left slot's BDONE, read in the background
constexpr double kSlotWaitS = 1.0;   // a request waiting for a slot looks at its cancel this often

const std::optional<double> kEngineStallS = timeout_env("LAMINA_ENGINE_STALL_S", 90.0);
const std::optional<double> kAdmitMaxWaitS = timeout_env("LAMINA_ADMIT_MAX_WAIT_S", 30.0);

int64_t admit_short_first() {
    const char* v = std::getenv("LAMINA_ADMIT_SHORT_FIRST");
    try {
        return v != nullptr && *v ? std::max<int64_t>(0, std::stoll(v)) : 0;
    } catch (const std::exception&) {
        return 0;
    }
}

/// the consumer stopped reading (a stop token, a stop string, a client that left): the request ends early
struct ConsumerLeft {};

/// an engine line's field of digits alone as a T: false for anything else, a number past T's range too (no throw:
/// these lines are read on threads where one would end the server)
template <class T> bool whole(const std::string& s, T& v) {
    return digits(s) && std::from_chars(s.data(), s.data() + s.size(), v).ec == std::errc();
}

thread_local DoneFigures tl_last;
thread_local uint64_t tl_dones = 0;

/// a BADM line's answer: the request is in its slot
bool admitted(const std::string& line) {
    const std::vector<std::string> f = split_ws(line);
    return f.size() > proto::kBadmAdmitted && f[proto::kBadmAdmitted] == "1";
}

/// a BDONE's finish
bool ended(const std::vector<std::string>& f, std::string_view finish) {
    return f.size() > proto::kBdoneFinish && f[proto::kBdoneFinish] == finish;
}

}   // namespace

DoneFigures& LaminaEngine::figures() { return batch_ ? tl_last : last; }
void LaminaEngine::count_done() {
    if (batch_) ++tl_dones;
    else ++dones;
}
DoneFigures LaminaEngine::last_figures() const { return batch_ ? tl_last : last; }
uint64_t LaminaEngine::done_count() const { return batch_ ? tl_dones : dones.load(); }

void LaminaEngine::pump(Run& run) {
    // the engine's lines: a slot's own (BT, BDONE) to it, the answers to the image encoder's LEND / UNLEND (which the
    // engine gives beside a request's lines) to theirs, the rest to the control lines
    std::string line;
    while (run.out.pop(line, -1) == 1) {
        run.heard = mono();
        if (proto::has_fields(line, proto::kBToken) || proto::has_fields(line, proto::kBDone)) {
            const std::vector<std::string> f = split_ws(line);
            if (size_t b = 0; f.size() > proto::kBtSlot && whole(f[proto::kBtSlot], b) && b < run.slots.size()) {
                run.slots[b].lines.push(std::move(line));
                continue;
            }
        }
        if (proto::has_fields(line, proto::kLent) || line == proto::kUnlent ||
            (proto::has_fields(line, proto::kErr) &&
             starts_with(proto::fields_of(line, proto::kErr), proto::kNoLoan))) {
            run.loan.push(std::move(line));
            continue;
        }
        if (const std::optional<std::string> note = lost_note(line)) {   // every slot's request ends with it
            give_up(run, *note);
            for (Slot& s : run.slots) s.lines.close();
        }
        run.ctl.push(std::move(line));
    }
    run.ctl.close();
    run.loan.close();
    for (Slot& s : run.slots) s.lines.close();
}

json LaminaEngine::slots_view() {
    const bool up = alive();   // (an engine that is not running holds nothing)
    const std::shared_ptr<Run> r = run();
    const double now = wall();
    const auto pp = progress().read;   // the slot's whose prompt is read (one at a time)
    const std::lock_guard<std::mutex> lk(slot_mu_);
    const int n = batch_;
    if (n == 0) return nullptr;
    json view = json::array();
    for (int b = 0; b < n; ++b) {
        const Slot* s = up && (size_t) b < r->slots.size() ? &r->slots[(size_t) b] : nullptr;
        if (s == nullptr || !s->live) {
            view.push_back(
                {{"slot", b}, {"state", kSlotIdle}, {"held_tokens", s == nullptr ? size_t(0) : s->held.size()}});
            continue;
        }
        const SlotLive& q = *s->live;
        const bool reading = !q.first_token;
        view.push_back(
            {{"slot", b},
             {"state", reading ? kSlotReading : kSlotDecoding},
             {"prompt_tokens", q.prompt_tokens},
             {"prompt_read", reading ? json(pp ? pp->first : 0) : json(nullptr)},
             {"generated", q.generated},
             {"elapsed_s", std::round((now - q.started) * 10) / 10},
             {"tok_s",
              reading
                  ? json(nullptr)
                  : json(std::round((double) q.generated / std::max(kRateFloorS, now - *q.first_token) * 10) / 10)}});
    }
    return view;
}

std::pair<int, int> LaminaEngine::admission() {
    std::lock_guard<std::mutex> lk(slot_mu_);
    return {(int) ctl_.depth(), (int) slots_.depth()};
}

FifoGate::Tier LaminaEngine::admit_tier() {
    // LAMINA_ADMIT_SHORT_FIRST=N: prompts of N tokens or fewer go first, a longer one with them once it has waited
    // LAMINA_ADMIT_MAX_WAIT_S, so the knob starves none it puts back; a re-admission waits behind every first ask
    // until that age, then at its own place (it passes nobody who waited when it joined). Unset: the arrival order
    const int64_t short_first = admit_short_first();
    if (short_first <= 0) return nullptr;
    return [short_first](const Ticket& t) {
        const bool aged = kAdmitMaxWaitS && mono() - t.since() >= *kAdmitMaxWaitS;
        if (!t.ranked()) return aged ? 0 : FifoGate::kUnrankedTier;
        return t.meta() <= short_first || aged ? 0 : 1;
    };
}

bool LaminaEngine::take_control(Cancel& cancel, size_t plen, Hold& ctl, bool re_admission,
                                const std::function<bool()>& beat) {
    // still waiting: the client is there (false: it left), and the engine runs or starts again (else this
    // request, not sent, ends now)
    auto waiting = [&] {
        if (!alive() && !starting()) throw EngineDied("the engine stopped while this request waited; it was not sent");
        return !cancel.is_set();
    };
    Ticket place{ctl_, cancel.queue_deadline, (int64_t) plen, !re_admission};
    auto [lines, why] = ctl_.acquire(place, {.tick_s = kPollS, .beat_s = queue_beat_s_, .tick = waiting, .beat = beat});
    if (why == Abort::kExpired) throw QueueWaitExpired();
    if (why == Abort::kGone) return false;
    // the engine (re)starting as the lines came: they are kept, and so this request's place, until it is up
    for (double beat_at = mono(); !alive();) {
        if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
        {
            std::unique_lock<std::mutex> lk(slot_mu_);
            slot_cv_.wait_for(lk, std::chrono::duration<double>(kPollS));
        }
        if (!waiting()) return false;
        if (mono() - beat_at >= queue_beat_s_) {
            beat_at = mono();
            if (!beat()) return false;
        }
    }
    ctl = std::move(lines);
    return true;
}

std::optional<bool> LaminaEngine::control_line(Run& run, const std::string& line,
                                               const std::function<void(int32_t)>& on_token) {
    check_lost(run, line);
    if (proto::has_fields(line, proto::kToken)) {
        on_token((int32_t) std::atoi(line.c_str() + proto::kToken.size() + 1));
    } else if (proto::has_fields(line, proto::kPrompt)) {
        progress_line(run, line);
    } else if (proto::is_line(line, proto::kDone)) {
        parse_done(line);
    } else if (proto::has_fields(line, proto::kBAdmit)) {
        run.allow = silence_s.load();
        return admitted(line);
    } else if (proto::is_line(line, proto::kErr)) {
        run.allow = silence_s.load();
        throw EngineError(std::string(strip(proto::fields_of(line, proto::kErr))));
    } else {
        note_line(line);
    }
    return std::nullopt;
}

bool LaminaEngine::control(Run& run, Cancel& cancel, const std::function<void(int32_t)>& on_token,
                           const std::function<void()>& beat) {
    bool stopped = false;
    for (double beat_at = mono();;) {
        std::string line;
        const int got = next_line(run, run.ctl, line, kPollS);
        if (got < 0) throw_stopped(run);
        if (got > 0)
            if (const std::optional<bool> goes_on = control_line(run, line, on_token)) return *goes_on;
        // a client can leave before the first PP or token: its cancel is looked at as often as take_control's
        if (cancel.is_set() && !stopped) {
            send(run, proto::kStop);
            stopped = true;
        }
        if (proto::has_fields(line, proto::kPrompt) || mono() - beat_at >= kBeatS) {
            beat_at = mono();
            beat();
        }
    }
}

bool LaminaEngine::stop_admission(Run& run) {
    // (the next request must not read this one's lines; the STOP: its read nobody waits for, read already: no effect)
    push(run, proto::kStop);
    try {
        for (const double end = mono() + kDrainWaitS; mono() < end && !run.ended;) {
            std::string line;
            const int got = run.ctl.pop(line, kPopSliceS);
            if (got < 0) return false;
            if (got > 0)
                if (const std::optional<bool> goes_on = control_line(run, line, [](int32_t) {})) return *goes_on;
        }
    } catch (const EngineError&) {
    } catch (const EngineDied&) {}
    return false;
}

void LaminaEngine::apply_bdone(const std::vector<std::string>& f) {
    // BDONE <slot> <produced> <finish> <ms> [<accepted> <offered>] into this request's figures; a count past int64
    // leaves its figure unset (no throw: the cleanup that reads it frees the slot after)
    if (f.size() <= proto::kBdoneMs) return;
    DoneFigures& l = figures();
    l.finish = f[proto::kBdoneFinish];
    l.decode_ms = std::atof(f[proto::kBdoneMs].c_str());
    if (int64_t produced = 0; whole(f[proto::kBdoneProduced], produced)) l.generated = produced;
    if (f.size() <= proto::kBdoneOffered) return;
    if (int64_t kept = 0; whole(f[proto::kBdoneAccepted], kept)) l.drafts_accepted = kept;
    if (int64_t offered = 0; whole(f[proto::kBdoneOffered], offered)) l.drafts_offered = offered;
}

void LaminaEngine::free_slot(Run& run, int b, std::optional<std::vector<int32_t>> holds, SlotUse use) {
    {
        const std::lock_guard<std::mutex> lk(slot_mu_);
        Slot& s = run.slots[(size_t) b];
        s.use = use;
        s.used = mono();
        s.live.reset();
        if (holds) s.held = std::move(*holds);
    }
    slot_cv_.notify_all();
}

void LaminaEngine::end_slot(const std::shared_ptr<Run>& run, int slot, std::optional<std::vector<int32_t>> stream) {
    // `stream` (the prompt and its tokens so far; none: not known) with the ones still to come, all but the last, are
    // what the slot holds then
    free_slot(*run, slot, std::vector<int32_t>{}, SlotUse::kEnding);
    push(*run, proto::kBStop, std::to_string(slot));
    ++bg_;
    std::thread([this, run, slot, stream]() mutable {
        std::string line;
        for (const double end = mono() + kReleaseWaitS; mono() < end && !run->ended;) {
            const int got = run->slots[(size_t) slot].lines.pop(line, kReleasePopS);
            if (got == 0) continue;
            const std::vector<std::string> f = got > 0 ? split_ws(line) : std::vector<std::string>{};
            if (got < 0 || ended(f, proto::kFinishNonfinite)) stream.reset();   // (the engine dropped its state)
            if (got < 0 || proto::has_fields(line, proto::kBDone)) break;
            if (!proto::has_fields(line, proto::kBToken)) continue;
            int32_t t = 0;
            if (f.size() <= proto::kBtToken || !whole(f[proto::kBtToken], t)) stream.reset();
            else if (stream) stream->push_back(t);
        }
        if (stream) stream->pop_back();
        free_slot(*run, slot, std::move(stream));
        --bg_;
    }).detach();
}

void LaminaEngine::park_slot(const std::shared_ptr<Run>& run, int slot) {
    // the engine refused a BGEN for this slot: nobody's for kSlotParkS, then given back
    free_slot(*run, slot, std::vector<int32_t>{}, SlotUse::kParked);
    ++bg_;
    std::thread([this, run, slot] {
        std::this_thread::sleep_for(std::chrono::duration<double>(kSlotParkS));
        free_slot(*run, slot);
        --bg_;
    }).detach();
}

std::optional<int> LaminaEngine::pick_slot(const Run& run, const std::vector<int32_t>& prompt) {
    // a free slot (the caller holds slot_mu_): the one whose held tokens are the longest start of the prompt, else an
    // empty one, else the one used longest ago - the conversations other slots hold stay for their next turns
    const auto held_prefix = [&](const Slot& s) -> size_t {
        // what of the prompt the slot's cache serves: its whole held stream when this prompt continues it, else its
        // turn checkpoint (the last <|im_start|>: the chat's next turn agrees with it up to there)
        const std::vector<int32_t>& h = s.held;
        if (h.empty()) return 0;
        if (h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin())) return h.size();
        const auto rit = std::find(h.rbegin(), h.rend(), run.turn_id);
        const size_t k = rit == h.rend() ? 0 : (size_t) (h.rend() - rit) - 1;
        return k > 0 && k < prompt.size() && std::equal(h.begin(), h.begin() + (ptrdiff_t) k, prompt.begin()) ? k : 0;
    };
    std::optional<int> best;
    std::tuple<size_t, bool, double> best_key;
    for (size_t b = 0; b < run.slots.size(); ++b) {
        const Slot& s = run.slots[b];
        if (s.use != SlotUse::kFree) continue;
        // (of slots that hold a start of it as long, the first)
        const size_t prefix = held_prefix(s);
        const std::tuple<size_t, bool, double> key(prefix, prefix == 0 && s.held.empty(), prefix == 0 ? -s.used : 0);
        if (!best || key > best_key) {
            best = (int) b;
            best_key = key;
        }
    }
    return best;
}

void LaminaEngine::say_stalled(const Run& run) const {
    // (the caller holds slot_mu_)
    const auto in = [&](const auto& has) {
        std::string list;
        for (size_t b = 0; b < run.slots.size(); ++b)
            if (has(run.slots[b].use)) list += (list.empty() ? "" : ", ") + std::to_string(b);
        return list;
    };
    const double now = mono(), front_s = slots_.front_wait_s(now), oldest_s = slots_.oldest_wait_s(now);
    char waited[96];
    if (oldest_s >= front_s + 1)
        std::snprintf(waited, sizeof waited, "%.0f s (the line's longest wait %.0f s)", front_s, oldest_s);
    else std::snprintf(waited, sizeof waited, "%.0f s", front_s);
    log_line(std::string("parallel: a request has waited ") + waited + " for a free slot (busy: [" +
             in([](SlotUse u) { return u != SlotUse::kFree; }) + "], in use: [" +
             in([](SlotUse u) { return u == SlotUse::kRequest; }) + "], ending: [" +
             in([](SlotUse u) { return u == SlotUse::kEnding; }) + "])");
}

std::optional<LaminaEngine::SlotClaim> LaminaEngine::wait_for_slot(Cancel& cancel, Hold& ctl,
                                                                   const std::vector<int32_t>& prompt, bool re_entry,
                                                                   const std::function<bool()>& beat) {
    // a slot frees itself at its BDONE, which needs no control lines. Only the line's front claims: everyone else
    // sleeps, a slot free or not, so a later arrival never takes one ahead of an earlier waiter
    Ticket place{slots_, std::nullopt, (int64_t) prompt.size(), !re_entry};   // (its deadline: the request's, below)
    bool said = false;
    double beat_at = mono();
    std::unique_lock<std::mutex> lk(slot_mu_);   // (given back before the place, which leaves its line under it)
    for (;;) {
        if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
        const std::shared_ptr<Run> now = run();
        const bool front = slots_.front(place);
        if (front)
            if (const std::optional<int> b = pick_slot(*now, prompt)) {
                now->slots[(size_t) *b].use = SlotUse::kRequest;
                return SlotClaim{*b, now};
            }
        if (ctl) {
            lk.unlock();
            ctl.release();
            lk.lock();
            continue;   // (a slot may have come free meanwhile)
        }
        if (now->ready && now->slots.empty())
            throw EngineDied("the engine started again without batch slots; this request was not sent");
        // said once by the line's front; LAMINA_ADMIT_SHORT_FIRST can put a younger place in front of a longer wait,
        // which it names too
        if (front && !said && kEngineStallS && slots_.front_wait_s(mono()) >= *kEngineStallS) {
            said = true;
            say_stalled(*now);
        }
        const double left = cancel.queue_deadline ? *cancel.queue_deadline - mono() : kSlotWaitS;
        slot_cv_.wait_for(lk, std::chrono::duration<double>(std::clamp(left, 0.0, kSlotWaitS)));
        lk.unlock();
        if (cancel.is_set()) return std::nullopt;
        if (mono() - beat_at >= queue_beat_s_) {
            beat_at = mono();
            if (!beat()) return std::nullopt;
        }
        lk.lock();
    }
}

/// One request through the batch slots: its state, and its steps - a free slot claimed, its admission (BGEN), the
/// slot's tokens up to its BDONE, and the cleanup that keeps the engine and this server in step when it ends early.
class LaminaEngine::BatchRequest {
public:
    BatchRequest(LaminaEngine& e, const std::vector<int32_t>& ids_, int64_t max_new_, const std::string& fields_,
                 bool pictures_, Cancel& cancel_, const std::function<bool(int32_t)>& on_token_,
                 const std::function<bool()>& on_beat_)
        : eng(e), ids(ids_), max_new(max_new_), fields(fields_), pictures(pictures_), cancel(cancel_),
          on_token(on_token_), on_beat(on_beat_) {}
    void generate();

private:
    enum class Phase { kNone, kAdmit, kSlot };   // (none: before the engine has this request, and after)
    LaminaEngine& eng;
    const std::vector<int32_t>& ids;
    const int64_t max_new;
    const std::string& fields;
    const bool pictures;
    Cancel& cancel;
    const std::function<bool(int32_t)>& on_token;
    const std::function<bool()>& on_beat;
    std::vector<int32_t> out;
    Hold ctl;                   // the control lines, while this request has them
    std::shared_ptr<Run> run;   // the engine run its slot is of
    std::optional<int> slot;
    std::optional<std::vector<int32_t>> holds;   // what its slot holds at its end (none: what it held)
    bool slot_rejoin = false;                    // it waited for a slot before: it comes back
    Phase phase = Phase::kNone;
    int refused = 0;

    Slot& at() const { return run->slots[(size_t) *slot]; }
    void beat();
    void emit(int32_t t);
    bool bdone(const std::string& line);
    void cleanup();
    bool claim_slot();   // false: it was cancelled while it waited
    bool admit();        // false: the engine refused the slot (parked), another one is tried
    void decode();
};

void LaminaEngine::BatchRequest::beat() {
    if (!on_beat()) throw ConsumerLeft();
}

void LaminaEngine::BatchRequest::emit(int32_t t) {
    out.push_back(t);
    if (!on_token(t)) throw ConsumerLeft();
}

/// Its slot's BDONE: the figures, and what the slot's session holds - the prompt and every token fed (all but the
/// last), or nothing where the logits were not finite (false): the engine dropped its state
bool LaminaEngine::BatchRequest::bdone(const std::string& line) {
    const std::vector<std::string> f = split_ws(line);
    eng.apply_bdone(f);
    phase = Phase::kNone;
    holds = std::vector<int32_t>{};
    if (ended(f, proto::kFinishNonfinite)) return false;
    if (!out.empty()) {
        holds = ids;
        holds->insert(holds->end(), out.begin(), out.end() - 1);
    }
    return true;
}

void LaminaEngine::BatchRequest::cleanup() {
    // a consumer that left early (or an error): the engine and this server stay in step
    if (phase == Phase::kAdmit) phase = eng.stop_admission(*run) ? Phase::kSlot : Phase::kNone;
    ctl.release();
    if (!slot) return;
    if (phase == Phase::kSlot && !out.empty() && run->end_ids.count(out.back())) {
        // it left at the stop token, right behind which its BDONE comes: the slot's figures, not the admission's
        const double end = mono() + kBdoneAfterEosS;
        for (std::string line; phase == Phase::kSlot && at().lines.pop(line, std::max(0.0, end - mono())) == 1;)
            if (proto::has_fields(line, proto::kBDone)) (void) bdone(line);
    }
    if (phase != Phase::kSlot) {
        eng.free_slot(*run, *slot, std::move(holds));
        return;
    }
    std::optional<std::vector<int32_t>> stream;
    if (!out.empty()) {
        stream = ids;
        stream->insert(stream->end(), out.begin(), out.end());
    }
    eng.end_slot(run, *slot, std::move(stream));
}

bool LaminaEngine::BatchRequest::claim_slot() {
    // a free slot in the slot line's order: the one that holds this prompt's start, else the one used longest ago. The
    // control lines are given back while it waits, for the others' prompt reads and admissions, and taken again for
    // the BGEN
    for (;;) {
        std::optional<SlotClaim> claim = eng.wait_for_slot(cancel, ctl, ids, slot_rejoin, on_beat);
        slot_rejoin = true;
        if (!claim) return false;
        slot = claim->slot;
        run = std::move(claim->run);
        if (!ctl && !eng.take_control(cancel, ids.size(), ctl, true, on_beat)) return false;
        if (run == eng.run()) return true;
        slot.reset();   // the engine started again meanwhile: the slot ended with its run
    }
}

bool LaminaEngine::BatchRequest::admit() {
    if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
    at().lines.clear();
    eng.begin_lines(*run, ids.size());
    {
        const std::lock_guard<std::mutex> lk(eng.slot_mu_);
        at().live = SlotLive{ids.size(), 0, wall(), std::nullopt};
        at().held.clear();   // the admission overwrites what the slot held
    }
    holds = std::vector<int32_t>{};
    eng.send(*run, pictures ? proto::kBGenI : proto::kBGen, std::to_string(*slot) + " " + fields);
    phase = Phase::kAdmit;
    cancel.queue_deadline.reset();
    if (cancel.queue_started) cancel.queue_started();
    try {
        const bool goes_on = eng.control(*run, cancel, [this](int32_t t) { emit(t); }, [this] { beat(); });
        phase = goes_on ? Phase::kSlot : Phase::kNone;
    } catch (const EngineError& e) {
        phase = Phase::kNone;   // the engine refused it and is idle: no DONE follows
        // the engine says the slot is not free (its view and ours differ for a moment): nothing was read, so
        // the slot is parked and another one tried - never a 400 for the conversation
        if (!starts_with(e.what(), proto::kNoSlot) || max_new < 1 || cancel.is_set()) throw;
        ++refused;
        log_line("parallel: the engine refused slot " + std::to_string(*slot) + " (" + e.what() +
                 "); trying another slot (" + std::to_string(refused) + "/" + std::to_string(kBgenRefusalsMax) + ")");
        if (refused > kBgenRefusalsMax)
            throw GpuBusy("the engine's batch slots are not free right now; try again in a moment", kSlotsBusyRetryS);
        eng.park_slot(run, *slot);
        slot.reset();
        return false;
    }
    if (phase == Phase::kNone && eng.figures().finish == proto::kFinishNonfinite) throw EngineNonFinite();
    return true;
}

void LaminaEngine::BatchRequest::decode() {
    {
        const std::lock_guard<std::mutex> lk(eng.slot_mu_);
        at().live->first_token = wall();
        at().live->generated = out.size();
    }
    for (bool stopped = false;;) {
        std::string line;
        const int got = eng.next_line(*run, at().lines, line, kBeatS);
        if (got < 0) {
            phase = Phase::kNone;
            eng.throw_stopped(*run);
        }
        if (proto::has_fields(line, proto::kBDone)) {
            if (!bdone(line)) throw EngineNonFinite();
            return;
        }
        if (cancel.is_set() && !stopped) {
            eng.send(*run, proto::kBStop, std::to_string(*slot));
            stopped = true;
        }
        if (got == 0) {
            beat();
        } else if (proto::has_fields(line, proto::kBToken)) {
            const std::vector<std::string> f = split_ws(line);
            const int32_t t = f.size() > proto::kBtToken ? (int32_t) std::atoi(f[proto::kBtToken].c_str()) : 0;
            {
                const std::lock_guard<std::mutex> lk(eng.slot_mu_);
                at().live->generated = out.size() + 1;
            }
            if (stopped) out.push_back(t);
            else emit(t);
        }
    }
}

void LaminaEngine::BatchRequest::generate() {
    if (!eng.take_control(cancel, ids.size(), ctl, false, on_beat)) return;
    try {
        bool sent = false;
        while (!sent && claim_slot()) sent = admit();
        ctl.release();
        if (phase == Phase::kSlot) decode();
    } catch (const ConsumerLeft&) {
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

void LaminaEngine::generate_batched(const std::vector<int32_t>& ids, int64_t max_new, const std::string& fields,
                                    bool pictures, Cancel& cancel, const std::function<bool(int32_t)>& on_token,
                                    const std::function<bool()>& on_beat) {
    tl_last = DoneFigures{};
    BatchRequest(*this, ids, max_new, fields, pictures, cancel, on_token, on_beat).generate();
}

}   // namespace lamina
