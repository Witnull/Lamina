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
#include <sstream>

namespace lamina {
namespace {

namespace proto = program::proto;

using Clock = std::chrono::steady_clock;

double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

constexpr int kBgenRefusalsMax = 6;   // #1994: tries of other slots after the engine refused a BGEN
constexpr double kSlotParkS = 2.0;
constexpr double kOrphanSlotS = 3.0;                          // #1603: a busy flag nobody owns this long is a leak
constexpr double kReleaseWaitS = 600.0, kReleasePopS = 5.0;   // a released slot's BDONE, read in the background
constexpr double kSlotWaitS = 1.0;   // a request waiting for a slot looks again this often (its cancel, orphans)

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

std::string join_ids(const std::vector<int32_t>& v) {
    std::string out;
    for (size_t k = 0; k < v.size(); ++k) {
        if (k) out += ',';
        out += std::to_string(v[k]);
    }
    return out;
}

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

void LaminaEngine::start_batch(int n) {
    // the count with the slots' state, under slot_mu_: a request waiting for a slot claims from the new run's state,
    // never half of it, and the slots' view reads the slots of the count it reads
    std::lock_guard<std::mutex> lk(slot_mu_);
    batch_ = n;
    if (!n) return;
    slot_order_.clear();
    for (int b = 0; b < batch_; ++b) slot_order_.push_back(b);
    slot_q_.clear();
    for (int b = 0; b < batch_; ++b) slot_q_.push_back(std::make_shared<LineChannel>());
    slot_busy_ = std::make_shared<std::vector<bool>>((size_t) batch_, false);
    // #1603: who owns a busy flag: slot_claims_ (picked, not given back), slot_releasing_ (the background
    // BDONE wait); a busy slot in neither has leaked
    slot_claims_.clear();
    slot_releasing_ = std::make_shared<std::set<int>>();
    orphan_seen_.clear();
    slot_held_ = std::make_shared<std::vector<std::vector<int32_t>>>((size_t) batch_);
    slot_used_.assign((size_t) batch_, 0.0);
    slot_live_.assign((size_t) batch_, nullptr);
    ++gen_;   // which engine run this is (a request notes its own)
    ctl_erred_ = false;
    ctl_lines_ = std::make_shared<LineChannel>();
    loan_lines_ = std::make_shared<LineChannel>();
}

void LaminaEngine::start_pump() {
    pump_ = std::thread([this] { pump(); });
    slot_cv_.notify_all();   // the engine is up and its slots free: the slot line's front claims one
}

void LaminaEngine::pump() {
    // the engine's lines: a slot's own (BT, BDONE) to its queue, the answers to the image encoder's LEND / UNLEND
    // (which the engine gives beside a request's lines) to theirs, the rest to the control lines
    std::shared_ptr<LineChannel> out = out_, ctl = ctl_lines_, loan = loan_lines_;
    std::vector<std::shared_ptr<LineChannel>> qs = slot_q_;
    std::string line;
    while (out->pop(line, -1) == 1) {
        if (proto::has_fields(line, proto::kBToken) || proto::has_fields(line, proto::kBDone)) {
            const std::vector<std::string> f = split_ws(line);
            if (size_t b = 0; f.size() > proto::kBtSlot && whole(f[proto::kBtSlot], b) && b < qs.size()) {
                qs[b]->push(line);
                continue;
            }
        }
        if (proto::has_fields(line, proto::kLent) || line == proto::kUnlent ||
            (proto::has_fields(line, proto::kErr) &&
             starts_with(proto::fields_of(line, proto::kErr), proto::kNoLoan))) {
            loan->push(line);
            continue;
        }
        if (proto::has_fields(line, proto::kFault)) {   // a CUDA fault: every slot's request ends with it
                                                        // (throw_stopped)
            ended_ = true;
            for (const auto& q : qs) q->close();
        }
        ctl->push(line);
    }
    ctl->close();
    loan->close();
    for (auto& q : qs) q->close();
}

json LaminaEngine::slots_view() {
    if (!batch_) return nullptr;
    const double now = wall();
    json view = json::array();
    std::lock_guard<std::mutex> lk(slot_mu_);
    for (int b = 0; b < batch_; ++b) {
        const json& r = slot_live_[(size_t) b];
        if (r.is_null()) {
            view.push_back({{"slot", b}, {"state", kSlotIdle}, {"held_tokens", (*slot_held_)[(size_t) b].size()}});
            continue;
        }
        const json& ft = r["first_token"];
        view.push_back({{"slot", b},
                        {"state", r["state"]},
                        {"prompt_tokens", r["prompt_tokens"]},
                        {"prompt_read", r["state"] == kSlotReading ? r["prompt_read"] : json(nullptr)},
                        {"generated", r["generated"]},
                        {"elapsed_s", std::round((now - r["started"].get<double>()) * 10) / 10},
                        {"tok_s", ft.is_number() ? json(std::round(r["generated"].get<double>() /
                                                                   std::max(kRateFloorS, now - ft.get<double>()) * 10) /
                                                        10)
                                                 : json(nullptr)}});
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
    // still waiting: the client is there (false: it left), and the engine runs or starts again (#1012: else this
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

bool LaminaEngine::control(Cancel& cancel, const std::function<void(int32_t)>& on_token,
                           const std::function<void()>& on_quiet, const std::function<void()>& beat) {
    // the control lines of the request on them (BGEN) up to its BADM: whether its slot goes on; `on_quiet` whenever the
    // engine has been quiet for half a second
    bool stopped = false;
    double beat_at = mono();
    for (;;) {
        std::string line;
        const int got = ctl_lines_->pop(line, kPollS);
        if (got == 0) {
            // a client can leave before the first PP or token: its cancel is polled as often as take_control's
            if (cancel.is_set() && !stopped) {
                send("STOP");
                stopped = true;
            }
            on_quiet();
            if (mono() - beat_at >= kBeatS) {
                beat_at = mono();
                beat();
            }
            continue;
        }
        beat_at = mono();
        if (got < 0) {
            ended_ = true;
            throw_stopped();
        }
        if (proto::has_fields(line, proto::kToken)) {
            on_token((int32_t) std::atoi(line.c_str() + proto::kToken.size() + 1));
            if (!stopped && cancel.is_set()) {
                send("STOP");
                stopped = true;
            }
        } else if (proto::has_fields(line, proto::kPrompt)) {
            progress_line(line);
            if (!stopped && cancel.is_set()) {   // #879: a Stop during the prompt read goes out at once
                send("STOP");
                stopped = true;
            }
            beat();
        } else if (proto::is_line(line, proto::kDone)) {
            parse_done(line);
            last_done_ = line;
        } else if (proto::has_fields(line, proto::kBAdmit)) {
            return admitted(line);
        } else if (proto::has_fields(line, proto::kCache)) {   // the prompt cache's state: the Monitor's Conversation
                                                               // cache card
            cache_line(line);
        } else if (proto::is_line(line, proto::kErr)) {
            ctl_erred_ = true;   // #1059: the engine refused it and is idle: no DONE follows
            throw EngineError(std::string(strip(line.substr(std::min<size_t>(4, line.size())))));
        } else {
            note_line(line);
        }
    }
}

std::string LaminaEngine::done_finish() const {
    const std::vector<std::string> f = split_ws(last_done_);
    return f.size() > proto::kDoneFinish ? f[proto::kDoneFinish] : "";
}

bool LaminaEngine::drain_admission(int born, double timeout_s) {
    // after a consumer left early: the control lines up to the BADM, so the next request does not read this one's
    // leftovers: whether the slot goes on (false too when the engine ended, is another one - #1012 - or never answered)
    const double end = mono() + timeout_s;
    while (mono() < end) {
        if (gen_ != born || !alive()) return false;
        std::string line;
        const int got = ctl_lines_->pop(line, std::max(kPopFloorS, std::min(kPopSliceS, end - mono())));
        if (got == 0) continue;
        if (got < 0 || proto::is_line(line, proto::kErr)) return false;
        if (proto::is_line(line, proto::kDone)) parse_done(line);
        if (proto::has_fields(line, proto::kCache))
            cache_line(line);   // the card keeps the state a left-early request left
        if (proto::has_fields(line, proto::kBAdmit)) return admitted(line);
    }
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

std::string LaminaEngine::bdone_after_eos(int slot, double wait_s) {
    // #1869: a slot whose consumer left at the stop token has its BDONE right behind it: read here, for the request's
    // figures; "" when it does not come in wait_s (the background wait takes over)
    if (slot >= (int) slot_q_.size()) return "";
    const double end = mono() + wait_s;
    while (mono() < end) {
        std::string line;
        const int got = slot_q_[(size_t) slot]->pop(line, std::max(0.05, end - mono()));
        if (got <= 0) return "";
        if (proto::has_fields(line, proto::kBDone)) return line;
    }
    return "";
}

void LaminaEngine::release_slot_when_done(int slot, std::optional<std::vector<int32_t>> stream) {
    // a slot whose consumer left: BSTOP it, and free it at its BDONE (in the background); `stream` (the prompt and its
    // tokens so far) with the ones still to come, all but the last, are what the slot holds then
    if (slot >= (int) slot_q_.size()) return;   // the engine restarted with fewer slots: this one is gone
    try {
        send("BSTOP " + std::to_string(slot));
    } catch (const EngineDied&) {}
    auto q = slot_q_[(size_t) slot];
    auto busy = slot_busy_;
    auto holds = slot_held_;
    auto releasing = slot_releasing_;
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        releasing->insert(slot);
    }
    ++bg_;
    std::thread([this, slot, q, busy, holds, releasing, stream] {
        const double end = mono() + kReleaseWaitS;
        std::vector<int32_t> tail = stream.value_or(std::vector<int32_t>{});
        while (mono() < end) {
            std::string line;
            const int got = q->pop(line, kReleasePopS);
            if (got == 0) continue;
            if (got < 0) {
                tail.clear();
                break;
            }
            if (proto::has_fields(line, proto::kBToken)) {
                const std::vector<std::string> f = split_ws(line);
                if (int32_t t = 0; f.size() > proto::kBtToken && whole(f[proto::kBtToken], t)) tail.push_back(t);
                else tail.clear();   // (what the slot holds is not known)
            }
            if (proto::has_fields(line, proto::kBDone)) {
                const std::vector<std::string> f = split_ws(line);
                if (ended(f, proto::kFinishNonfinite)) tail.clear();   // #879: the engine dropped the slot's state
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            (*holds)[(size_t) slot] =
                stream && !tail.empty() ? std::vector<int32_t>(tail.begin(), tail.end() - 1) : std::vector<int32_t>{};
            (*busy)[(size_t) slot] = false;
            releasing->erase(slot);
        }
        slot_cv_.notify_all();
        --bg_;
    }).detach();
}

void LaminaEngine::park_slot(int slot) {
    // #1994: the engine refused a BGEN for this slot: busy here (owned by nobody) for kSlotParkS, then given back
    auto busy = slot_busy_;
    auto releasing = slot_releasing_;
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        slot_claims_.erase(slot);
        (*busy)[(size_t) slot] = true;
    }
    ++bg_;
    std::thread([this, slot, busy, releasing] {
        std::this_thread::sleep_for(std::chrono::duration<double>(kSlotParkS));
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            if (!slot_claims_.count(slot) && !releasing->count(slot)) (*busy)[(size_t) slot] = false;
        }
        slot_cv_.notify_all();
        --bg_;
    }).detach();
}

std::vector<int> LaminaEngine::reap_orphan_slots() {
    // #1603 (the caller holds slot_mu_): a busy flag nobody owns for kOrphanSlotS is given back
    const double now = mono();
    std::vector<int> freed;
    for (int b = 0; b < batch_; ++b) {
        if ((*slot_busy_)[(size_t) b] && !slot_claims_.count(b) && !slot_releasing_->count(b)) {
            const double first = orphan_seen_.emplace(b, now).first->second;
            if (now - first >= kOrphanSlotS) {
                (*slot_busy_)[(size_t) b] = false;
                orphan_seen_.erase(b);
                freed.push_back(b);
            }
        } else {
            orphan_seen_.erase(b);
        }
    }
    if (!freed.empty()) {
        std::string list;
        for (const int b : freed) list += (list.empty() ? "" : ", ") + std::to_string(b);
        log_line("parallel: slot(s) " + list +
                 " were marked busy with no request using them (issue #1603); freed, the "
                 "waiting request goes on");
        slot_cv_.notify_all();
    }
    return freed;
}

std::optional<int> LaminaEngine::pick_slot(const std::vector<int32_t>& prompt) {
    // a free slot (the caller holds slot_mu_): the one whose held tokens are the longest start of the prompt, else an
    // empty one, else the one used longest ago - the conversations other slots hold stay for their next turns
    std::vector<int> free;
    for (const int b : slot_order_)
        if (!(*slot_busy_)[(size_t) b]) free.push_back(b);
    if (free.empty()) return std::nullopt;
    auto held_prefix = [&](int b) -> size_t {
        // what of the prompt the slot's cache serves: its whole held stream when this prompt continues it, else its
        // turn checkpoint (the last <|im_start|>: the chat's next turn agrees with it up to there, #2518)
        const std::vector<int32_t>& h = (*slot_held_)[(size_t) b];
        if (h.empty()) return 0;
        if (h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin())) return h.size();
        const auto rit = std::find(h.rbegin(), h.rend(), turn_id_);
        const size_t k = rit == h.rend() ? 0 : (size_t) (h.rend() - rit) - 1;
        return k > 0 && k < prompt.size() && std::equal(h.begin(), h.begin() + (ptrdiff_t) k, prompt.begin()) ? k : 0;
    };
    int best = free[0];
    for (const int b : free)
        if (held_prefix(b) > held_prefix(best)) best = b;
    if (held_prefix(best) >= 1) return best;
    auto key = [&](int b) {
        return std::make_pair(!(*slot_held_)[(size_t) b].empty(), slot_used_[(size_t) b]);
    };   // empty, then least recent
    return *std::min_element(free.begin(), free.end(), [&](int a, int b) { return key(a) < key(b); });
}

std::optional<LaminaEngine::SlotClaim> LaminaEngine::wait_for_slot(Cancel& cancel, Hold& ctl,
                                                                   const std::vector<int32_t>& prompt, bool re_entry,
                                                                   const std::function<bool()>& beat) {
    // a slot frees itself at its BDONE, which needs no control lines. Only the line's front claims: everyone else
    // sleeps, a slot free or not, so a later arrival never takes one ahead of an earlier waiter
    Ticket place{slots_, std::nullopt, (int64_t) prompt.size(), !re_entry};   // (its deadline: the request's, below)
    bool said = false;
    double beat_at = mono();
    for (;;) {
        if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
        {
            std::lock_guard<std::mutex> lk(slot_mu_);
            if (slots_.front(place))
                if (const std::optional<int> b = pick_slot(prompt)) {
                    (*slot_busy_)[(size_t) *b] = true;
                    slot_claims_.insert(*b);
                    return SlotClaim{*b, gen_};
                }
        }
        ctl.release();   // (outside slot_mu_, which the release takes)
        {
            std::unique_lock<std::mutex> lk(slot_mu_);
            if (!pick_slot(prompt)) {
                if (kEngineStallS && !said && slots_.front(place) && slots_.front_wait_s(mono()) >= *kEngineStallS) {
                    // #1603, said once by the line's front; LAMINA_ADMIT_SHORT_FIRST can put a younger place in front
                    // of a longer wait, which it names too
                    said = true;
                    std::string busy, claims, ending;
                    for (int b = 0; b < batch_; ++b)
                        if ((*slot_busy_)[(size_t) b]) busy += (busy.empty() ? "" : ", ") + std::to_string(b);
                    for (const int b : slot_claims_) claims += (claims.empty() ? "" : ", ") + std::to_string(b);
                    for (const int b : *slot_releasing_) ending += (ending.empty() ? "" : ", ") + std::to_string(b);
                    const double now = mono(), front_s = slots_.front_wait_s(now), oldest_s = slots_.oldest_wait_s(now);
                    char buf[96];
                    if (oldest_s >= front_s + 1)
                        std::snprintf(buf, sizeof buf, "%.0f s (the line's longest wait %.0f s)", front_s, oldest_s);
                    else std::snprintf(buf, sizeof buf, "%.0f s", front_s);
                    log_line(std::string("parallel: a request has waited ") + buf + " for a free slot (busy: [" + busy +
                             "], in use: [" + claims + "], ending: [" + ending + "]) (issue #1603)");
                }
                reap_orphan_slots();
            }
            const double left = cancel.queue_deadline ? *cancel.queue_deadline - mono() : kSlotWaitS;
            slot_cv_.wait_for(lk, std::chrono::duration<double>(std::clamp(left, 0.0, kSlotWaitS)));
        }
        if (cancel.is_set()) return std::nullopt;
        if (mono() - beat_at >= queue_beat_s_) {
            beat_at = mono();
            if (!beat()) return std::nullopt;
        }
    }
}

void LaminaEngine::free_slot(int b) {
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        (*slot_busy_)[(size_t) b] = false;
        slot_claims_.erase(b);
    }
    slot_cv_.notify_all();
}

/// One request through the batch slots: its state, and its steps - a free slot claimed, its admission (BGEN), the
/// slot's tokens up to its BDONE, and the cleanup that keeps the engine and this server in step when it ends early. The
/// engine's state it reads and changes is its LaminaEngine's (`eng`).
class LaminaEngine::BatchRequest {
public:
    BatchRequest(LaminaEngine& e, const std::vector<int32_t>& ids_, int64_t max_new_, const json& sampling,
                 Cancel& cancel_, const std::string& embeddings_, const std::function<bool(int32_t)>& on_token_,
                 const std::function<bool()>& on_beat_)
        : eng(e), ids(ids_), max_new(max_new_), cancel(cancel_), embeddings(embeddings_), on_token(on_token_),
          on_beat(on_beat_), born(e.gen_), keys(sampling_keys(sampling)) {}
    void run();

private:
    enum class Phase { kNone, kAdmit, kSlot };   // (none: before the engine has this request, and after)
    LaminaEngine& eng;
    const std::vector<int32_t>& ids;
    const int64_t max_new;
    Cancel& cancel;
    const std::string& embeddings;
    const std::function<bool(int32_t)>& on_token;
    const std::function<bool()>& on_beat;
    int born;
    const std::string keys;
    std::vector<int32_t> out;
    Hold ctl;   // the control lines, while this request has them
    std::optional<int> slot;
    int slot_run = 0;           // the engine run the slot is of (a restart's slots are new ones)
    bool slot_rejoin = false;   // it waited for a slot before: it comes back
    Phase phase = Phase::kNone;
    bool stop_sent = false;
    int refused = 0;
    json* live = nullptr;   // the slot's record (slot_live_) while this request has one

    void beat();
    void emit(int32_t t);
    void check_deadline();
    std::vector<int32_t> held() const;
    void cleanup();
    void body();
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

void LaminaEngine::BatchRequest::check_deadline() {
    if (cancel.queue_deadline && mono() >= *cancel.queue_deadline) throw QueueWaitExpired();
}

/// What its slot's session holds at its end: the prompt and every token fed (all but the last one)
std::vector<int32_t> LaminaEngine::BatchRequest::held() const {
    if (out.empty()) return {};
    std::vector<int32_t> h = ids;
    h.insert(h.end(), out.begin(), out.end() - 1);
    return h;
}

void LaminaEngine::BatchRequest::cleanup() {
    // a consumer that left early (or an error): the engine and this server stay in step
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (slot && slot_run != eng.gen_) slot.reset();   // #1012: its slot ended with the engine run it was of
    }
    if (phase == Phase::kAdmit) {   // (#1012: the engine is gone; #1059: no DONE follows an ERR)
        const bool answers = eng.gen_ == born && eng.alive() && !eng.ctl_erred_;
        phase = Phase::kNone;
        try {
            if (answers) eng.send("STOP");   // (its read, which nobody waits for; read already: no effect)
            if (answers && eng.drain_admission(born)) phase = Phase::kSlot;
        } catch (const EngineDied&) {}
    }
    bool bdone_in = false;
    if (phase == Phase::kSlot && slot && !out.empty() && eng.end_ids_.count(out.back()) && eng.gen_ == born) {
        const std::string bd = eng.bdone_after_eos(*slot);   // (#1869) the slot's figures, not the admission's
        if (!bd.empty()) {
            eng.apply_bdone(split_ws(bd));
            bdone_in = true;
        }
    }
    ctl.release();
    if (!slot) return;
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        eng.slot_live_[(size_t) *slot] = nullptr;
        eng.slot_used_[(size_t) *slot] = wall();
        if (phase == Phase::kSlot) {   // as the BDONE leaves it, here or in the background
            (*eng.slot_held_)[(size_t) *slot] = bdone_in ? held() : std::vector<int32_t>{};
            if (!bdone_in) eng.slot_claims_.erase(*slot);   // the BDONE wait owns it now
        }
    }
    if (phase != Phase::kSlot || bdone_in) {
        eng.free_slot(*slot);
        return;
    }
    std::optional<std::vector<int32_t>> stream;
    if (!out.empty()) {
        stream = ids;
        stream->insert(stream->end(), out.begin(), out.end());
    }
    eng.release_slot_when_done(*slot, std::move(stream));
}

void LaminaEngine::BatchRequest::body() {
    do {
        if (!claim_slot()) return;
    } while (!admit());
    ctl.release();
    if (phase == Phase::kSlot) decode();
}

bool LaminaEngine::BatchRequest::claim_slot() {
    // a free slot in the slot line's order: the one that holds this prompt's start, else the one used longest ago. The
    // control lines are given back while it waits, for the others' prompt reads and admissions, and taken again for
    // the BGEN
    for (;;) {
        const std::optional<SlotClaim> claim = eng.wait_for_slot(cancel, ctl, ids, slot_rejoin, on_beat);
        slot_rejoin = true;
        if (!claim) return false;
        slot = claim->slot;
        slot_run = claim->run;
        if (!ctl) {
            if (!eng.take_control(cancel, ids.size(), ctl, true, on_beat)) return false;
            born = eng.gen_;
        }
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (slot_run == eng.gen_) return true;
        slot.reset();   // the engine restarted meanwhile: the slot ended with its run (#1012)
    }
}

bool LaminaEngine::BatchRequest::admit() {
    eng.slot_q_[(size_t) *slot]->clear();
    const std::string head =
        embeddings.empty() ? "BGEN " + std::to_string(*slot) + " " + std::to_string(max_new) + keys
                           : "BGENI " + std::to_string(*slot) + " " + std::to_string(max_new) + keys + " " + embeddings;
    check_deadline();
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        eng.slot_live_[(size_t) *slot] = {{"slot", *slot},         {"request_id", cancel.request_id},
                                          {"state", kSlotReading}, {"prompt_tokens", ids.size()},
                                          {"prompt_read", 0},      {"generated", 0},
                                          {"started", wall()},     {"first_token", nullptr}};
        live = &eng.slot_live_[(size_t) *slot];
    }
    eng.last_done_.clear();   // (#879: this admission's DONE decides below)
    eng.send(head + " " + join_ids(ids));
    cancel.queue_deadline.reset();
    if (cancel.queue_started) cancel.queue_started();
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        (*eng.slot_held_)[(size_t) *slot].clear();   // the admission overwrites what the slot held
    }
    phase = Phase::kAdmit;
    eng.ctl_erred_ = false;
    auto note_progress = [&] {   // the live prompt counter of the admission
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        const auto read = eng.progress().read;
        if (read && live != nullptr && (*live)["state"] == kSlotReading) (*live)["prompt_read"] = read->first;
    };
    try {
        const bool goes_on = eng.control(
            cancel, [this](int32_t t) { emit(t); }, note_progress,
            [&] {
                note_progress();
                beat();
            });
        phase = goes_on ? Phase::kSlot : Phase::kNone;
    } catch (const EngineError& e) {
        // #1994: the engine says the slot is not free (its view and ours differ for a moment): nothing was read, so
        // the slot is parked and another one tried - never a 400 for the conversation
        if (!(eng.ctl_erred_ && starts_with(e.what(), "BGEN:") && max_new >= 1 && !cancel.is_set())) throw;
        ++refused;
        log_line("parallel: the engine refused slot " + std::to_string(*slot) + " (" + e.what() +
                 "); trying another slot (" + std::to_string(refused) + "/" + std::to_string(kBgenRefusalsMax) +
                 ") (issue #1994)");
        if (refused > kBgenRefusalsMax)
            throw GpuBusy("the engine's batch slots are not free right now; try again in a moment", kSlotsBusyRetryS);
        {
            std::lock_guard<std::mutex> lk(eng.slot_mu_);
            eng.slot_live_[(size_t) *slot] = nullptr;
            (*eng.slot_held_)[(size_t) *slot].clear();
        }
        live = nullptr;
        phase = Phase::kNone;
        eng.ctl_erred_ = false;
        eng.park_slot(*slot);
        slot.reset();
        return false;
    }
    if (phase == Phase::kNone && eng.done_finish() == proto::kFinishNonfinite) throw EngineNonFinite();
    return true;
}

void LaminaEngine::BatchRequest::decode() {
    {
        std::lock_guard<std::mutex> lk(eng.slot_mu_);
        if (live != nullptr) {
            (*live)["state"] = kSlotDecoding;
            (*live)["first_token"] = wall();
            (*live)["generated"] = out.size();
        }
    }
    for (;;) {
        std::string line;
        const int got = eng.slot_q_[(size_t) *slot]->pop(line, kBeatS);
        if (got == 0) {
            if (cancel.is_set() && !stop_sent) {
                eng.send("BSTOP " + std::to_string(*slot));
                stop_sent = true;
            }
            beat();
            continue;
        }
        if (got < 0) {
            phase = Phase::kNone;
            eng.ended_ = true;
            eng.throw_stopped();
        }
        if (proto::has_fields(line, proto::kBToken)) {
            const std::vector<std::string> f = split_ws(line);
            const int32_t t = f.size() > proto::kBtToken ? (int32_t) std::atoi(f[proto::kBtToken].c_str()) : 0;
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                if (live != nullptr) (*live)["generated"] = out.size() + 1;
            }
            if (cancel.is_set()) {
                out.push_back(t);
                if (!stop_sent) {
                    eng.send("BSTOP " + std::to_string(*slot));
                    stop_sent = true;
                }
                continue;
            }
            emit(t);
        } else if (proto::has_fields(line, proto::kBDone)) {
            phase = Phase::kNone;
            const std::vector<std::string> f = split_ws(line);
            eng.apply_bdone(f);
            const bool dropped = ended(f, proto::kFinishNonfinite);
            {
                std::lock_guard<std::mutex> lk(eng.slot_mu_);
                (*eng.slot_held_)[(size_t) *slot] = dropped ? std::vector<int32_t>{} : held();
            }
            if (dropped) throw EngineNonFinite();
            return;
        }
    }
}

void LaminaEngine::BatchRequest::run() {
    if (!eng.take_control(cancel, ids.size(), ctl, false, on_beat)) return;
    born = eng.gen_;
    try {
        body();
    } catch (const ConsumerLeft&) {
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    eng.held.reset();
}

void LaminaEngine::generate_batched(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling,
                                    Cancel& cancel, const std::string& embeddings,
                                    const std::function<bool(int32_t)>& on_token,
                                    const std::function<bool()>& on_beat) {
    if (!alive()) throw EngineDied();
    update_progress([](Progress& p) {
        p.read.reset();
        p.ms = 0;
        p.reused = 0;
    });
    tl_last = DoneFigures{};
    BatchRequest(*this, ids, max_new, sampling, cancel, embeddings, on_token, on_beat).run();
}

}   // namespace lamina
