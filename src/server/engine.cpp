#include "engine.hpp"
#include "frontend.hpp"

#include "lamina/core/cuda_fault.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "log.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>

namespace lamina {
namespace {

namespace proto = program::proto;

// a loan's answer: with batch slots it comes after the prompt a request is reading (as long as a read can take),
// without them between two requests; an UNLEND's, after every loan asked for
constexpr double kLendWaitBatchS = 1800.0, kLendWaitS = 120.0, kUnlendWaitS = 300.0;

/// the engine's words for a verifier that cannot go on (its ERR line): it may even print DONE, but must not take
/// another request
bool verify_lost(const std::string& line) {
    if (!proto::has_fields(line, proto::kErr)) return false;
    const std::string_view m = proto::fields_of(line, proto::kErr);
    return starts_with(m, lamina::core::kVerifyTimedOut) || starts_with(m, lamina::core::kVerifyNeverRang);
}

constexpr int64_t kPenaltyLastNDefault = 64;   // llama.cpp's penalty_last_n where a request names none
constexpr int64_t kPpChunkMax = 32768;         // the longest prompt chunk before the first PP line
constexpr double kPpFloorTokS = 50.0;          // ... read at the slowest PC's rate
constexpr double kPpSlack = 3.0;               // a chunk may take this many times the last one's time
constexpr int kQuitWaitS = 120;                // an engine's QUIT: the time to free its memory and save what it learned
constexpr double kBackgroundWaitS = 5.0;       // close(): the slots' background waits to end
constexpr int64_t kContextUntilReady = 4096;   // the context before READY says the engine's (no --max-context)

/// Python's repr of a float, as the keys of a GEN line write it
std::string fr(double v) { return py_repr(v); }

/// A logit_bias ({"<id>": bias}: http_openai.cpp's) as the bias key's value, "<id>:<bias>,..." with -100 the engine's
/// -inf; "" where an entry is not an id and a number (a client's own lamina_logit_bias: its keys reach the line only as
/// the integers they parse to)
std::string bias_list(const json& lb) {
    std::string list;
    if (!lb.is_object()) return list;
    for (auto it = lb.begin(); it != lb.end(); ++it) {
        const std::string& k = it.key();
        int32_t id = -1;
        const std::from_chars_result r = std::from_chars(k.data(), k.data() + k.size(), id);
        if (r.ec != std::errc{} || r.ptr != k.data() + k.size() || id < 0 || !it.value().is_number()) return "";
        const double b = it.value().get<double>();
        list += (list.empty() ? "" : ",") + std::to_string(id) + ":" +
                (b <= -LaminaEngine::kBiasMax ? std::string("-inf") : fr(b));
    }
    return list;
}

/// a GEN line's ids
std::string join_ids(const std::vector<int32_t>& ids) {
    std::string out;
    for (size_t k = 0; k < ids.size(); ++k) {
        if (k) out += ',';
        out += std::to_string(ids[k]);
    }
    return out;
}

/// a T line's token
int32_t token_of(const std::string& line) { return (int32_t) std::atoi(proto::fields_of(line, proto::kToken).data()); }

}   // namespace

// ---------------------------------------------------------------------------------------------- LaminaEngine
double LaminaEngine::ready_timeout_s = 900.0;

LaminaEngine::LaminaEngine(std::vector<std::string> args, std::string log, bool lazy, EngineRunner runner)
    : run_(std::make_shared<Run>()), args_(std::move(args)), log_(std::move(log)),
      runner_(runner ? std::move(runner) : EngineRunner(lamina::program::run)) {
    run_->ended = true;
    const EngineArgs ea(args_);
    model_path = ea.value("--native").value_or(model_path);
    if (const auto n = ea.value("--max-context")) max_context_ = std::atoll(n->c_str());
    if (max_context_ <= 0) max_context_ = kContextUntilReady;
    if (!lazy) {
        try {
            start();
        } catch (const EngineDied& e) {
            if (!thread_.joinable()) throw;
            // READY's deadline passed with the engine still running on its thread, which cannot be ended, and this
            // half-made object cannot go while it does: the start fails as the server's does, by ending the process
            log_err(e.what());
            std::fflush(nullptr);
            std::_Exit(1);
        }
    }
}

LaminaEngine::~LaminaEngine() {
    try {
        close();
    } catch (const EngineStuck&) {   // the process is ending: the engine's threads end with it
        if (thread_.joinable()) thread_.detach();
        if (pump_.joinable()) pump_.detach();
    }
}

void LaminaEngine::start() {
    const std::lock_guard<std::mutex> lk(start_mu_);
    // nothing of its predecessor's: a loan, the context, what it held, its cache's state (this one prints its own)
    unloaded_ = false;
    loan_unanswered_ = false;
    max_context_ = 0;
    held.reset();
    drained.clear();
    {
        const std::lock_guard<std::mutex> g(notes_mu_);
        cache_ = json::object();
    }
    const auto run = std::make_shared<Run>();
    {
        const std::lock_guard<std::mutex> g(run_mu_);
        run_ = run;
    }
    const std::string see_log = log_.empty() ? "" : " (see " + log_ + ")";
    if (!log_.empty()) {
        // a crash report has the time: when an engine started
        std::ofstream f(log_, std::ios::app);
        char when[32];
        const std::time_t t = std::time(nullptr);
        std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
        std::string cmd;
        for (const auto& a : args_) cmd += " " + a;
        f << "[lamina] " << when << " engine started: lamina-engine --serve" << cmd << "\n";
    }
    thread_ = engine_thread(run);
    json info = json::object();   // this start's INFO facts
    const int64_t context = read_start(*run, info, ready_timeout_s);
    if (context <= 0) {
        // (an engine thread cannot be ended from here: it keeps its GPU until it returns)
        if (!run->out.closed())
            throw EngineDied("the engine did not report READY within " + std::to_string((int) ready_timeout_s) + " s" +
                             see_log);
        thread_.join();
        throw EngineDied("the engine exited before it was ready (exit code " + std::to_string(run->rc) + ")" + see_log +
                         "\n" + death_note());
    }
    if (info.contains("engine"))
        info["version"] = info["engine"].is_string() ? info["engine"] : json(py_dumps(info["engine"]));
    const json& n_slots = jget(info, proto::kInfoSlots);
    const int slots = n_slots.is_number_integer() ? n_slots.get<int>() : 0;
    set_info(std::move(info));
    const EngineArgs ea(args_);
    for (const char* f : {"--batch", "--slots"})
        if (const auto n = ea.value(f); n && std::atoi(n->c_str()) != slots)
            log_line("parallel requests: " + *n + " asked, the engine runs " +
                     (slots ? std::to_string(slots) : std::string("one at a time")) + " (its log says why)");
    max_context_ = known_ctx_ = context;
    {   // the slots and their count together, before a request or /metrics can see either
        const std::lock_guard<std::mutex> g(slot_mu_);
        for (int b = 0; b < slots; ++b) run->slots.emplace_back();
        batch_ = slots;
    }
    if (slots) pump_ = std::thread([this, run] { pump(*run); });
    run->ready = true;       // alive from here
    slot_cv_.notify_all();   // the slot line's front claims one
}

std::thread LaminaEngine::engine_thread(const std::shared_ptr<Run>& run) {
    lamina::program::ServeIo io;
    io.read_line = [run](std::string& line) { return run->in.pop(line, -1) == 1; };
    io.write = [run, partial = std::make_shared<std::string>()](std::string_view text) {
        partial->append(text);
        size_t at;
        while ((at = partial->find('\n')) != std::string::npos) {
            std::string line = partial->substr(0, at);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            run->out.push(std::move(line));
            partial->erase(0, at + 1);
        }
    };
    io.in_process = true;
    io.end_input = [run] {   // (the serve loop's end: it frees its memory next, which takes a while)
        run->ended = true;
        run->in.close();
    };
    lamina::program::set_serve_io(std::move(io));
    std::vector<std::string> argv{"lamina-engine", "--serve"};
    argv.insert(argv.end(), args_.begin(), args_.end());
    return std::thread([this, run, own = std::move(argv)]() mutable {
        std::vector<char*> ptrs;
        for (auto& a : own) ptrs.push_back(a.data());
        ptrs.push_back(nullptr);
        try {   // an error the engine throws ends it, not the server
            run->rc = runner_((int) own.size(), ptrs.data());
        } catch (const std::exception& e) {
            std::fprintf(stderr, LAMINA_ENGINE_LOG "the engine failed: %s\n", e.what());
            run->rc = 1;
        } catch (...) {
            std::fprintf(stderr, LAMINA_ENGINE_LOG "the engine failed\n");
            run->rc = 1;
        }
        if (lamina::core::cuda_faulted()) run->rc = lamina::core::kCudaFault;
        run->ended = true;
        run->out.close();
        run->finished = true;
    });
}

int64_t LaminaEngine::read_start(Run& run, json& info, double limit_s) {
    json adapters = json::array();   // its LoRA adapters (ADAPTER lines), INFO's "adapters"
    const double end = mono() + limit_s;
    std::string line;
    for (;;) {
        const double left = limit_s > 0 ? end - mono() : kPopSliceS;
        if (left <= 0) return 0;
        const int got = run.out.pop(line, std::min(left, kPopSliceS));
        if (got == 0) continue;
        if (got < 0) return 0;
        if (proto::has_fields(line, proto::kInfo)) {
            for (size_t i = 1; const auto& kv : split_ws(line)) {
                if (i++ == 1) continue;
                const size_t eq = kv.find('=');
                const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
                info[k] = digits(v, true) ? json(std::atoll(v.c_str())) : json(v);
            }
        } else if (proto::has_fields(line, proto::kAdapter)) {   // a LoRA adapter it loaded (--lora), as JSON
            json a;
            if (py_loads(proto::fields_of(line, proto::kAdapter), a) && a.is_object()) adapters.push_back(std::move(a));
        } else if (proto::has_fields(line, proto::kCache)) {   // the prompt cache at rest
            cache_line(line);
        } else if (proto::has_fields(line, proto::kWarn)) {   // the engine's warning, as its start goes (RAM that is
                                                              // tight)
            log_warn(std::string(proto::fields_of(line, proto::kWarn)));
        } else if (proto::is_line(line, proto::kReady)) {
            break;
        }
    }
    if (!adapters.empty()) info["adapters"] = std::move(adapters);
    const std::vector<std::string> f = split_ws(line);
    for (size_t k = 2; k < f.size(); ++k) {   // stop; eos=ID,ID,... turn=ID
        run.can_stop |= f[k] == "stop";
        if (const auto ids = after_prefix(f[k], "eos="))
            for (const std::string& id : split(*ids, ","))
                if (digits(id)) run.end_ids.insert((int32_t) std::atoll(id.c_str()));
        if (const auto turn = after_prefix(f[k], "turn="); turn && digits(*turn))
            run.turn_id = std::atoi(std::string(*turn).c_str());
    }
    return f.size() > 1 ? std::atoll(f[1].c_str()) : 0;
}

bool LaminaEngine::alive() {
    const std::shared_ptr<Run> r = run();
    return r->ready && !r->ended;
}

void LaminaEngine::close() {
    // STOP first: a request still running ends at its next step instead of being waited for; then QUIT, and the
    // engine frees its memory itself (unpinning tens of GB takes a while). An engine thread cannot be ended from
    // outside: one that does not return is left running, and EngineStuck says the server must be restarted.
    const std::lock_guard<std::mutex> lk(start_mu_);
    if (!thread_.joinable()) return;
    const std::shared_ptr<Run> r = run();
    r->ready = false;
    if (!r->ended) {
        push(*r, proto::kStop);
        push(*r, proto::kQuit);
    }
    r->in.close();
    for (const double until = mono() + kQuitWaitS; !r->finished && mono() < until;)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (!r->finished)
        throw EngineStuck("the engine did not stop within " + std::to_string(kQuitWaitS) +
                          " s of QUIT: it still holds "
                          "its GPU and RAM; restart the server");
    thread_.join();
    if (pump_.joinable()) pump_.join();   // its output closed with the engine thread
    for (const double until = mono() + kBackgroundWaitS; bg_ > 0 && mono() < until;)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

void LaminaEngine::unload() {
    unloaded_ = true;
    close();
}

void LaminaEngine::load() {
    // a CUDA fault lost a GPU's context for this process: an engine started in it again would fail at its first call
    if (lamina::core::cuda_faulted()) throw EngineGivenUp(fault_note());
    if (alive()) return;
    struct Starting {   // from before the last one's end is waited for: the requests that wait for the engine stay
        std::atomic<bool>& on;
        explicit Starting(std::atomic<bool>& f) : on(f) { on = true; }
        ~Starting() { on = false; }
    } const starting(starting_);
    close();
    start();
}

std::string LaminaEngine::ask(Run& run, std::string_view verb, const std::string& fields, std::string_view answer,
                              double timeout_s) {
    // with batch slots the pump has the engine's lines, and a loan's answers come beside the requests' own
    LineChannel& from = run.slots.empty() ? run.out : run.loan;
    from.clear();   // nothing of an earlier request is left to read
    send(run, verb, fields);
    for (const double end = mono() + timeout_s; mono() < end;) {
        std::string l;
        const int got = from.pop(l, std::clamp(end - mono(), 0.0, kPopSliceS));
        if (got < 0 || (got == 0 && run.ended)) return "";
        if (got == 0) continue;
        if (proto::is_line(l, answer)) return l;
        // an ERR answers too - but a LEND's refusal is not the answer to an UNLEND sent after it
        if (proto::is_line(l, proto::kErr) &&
            (verb == proto::kLend || !starts_with(proto::fields_of(l, proto::kErr), proto::kNoLoan)))
            return l;
    }
    return "";
}

void* LaminaEngine::lend(int device, uint64_t bytes, std::string& why) {
    // the loan is memory of the engine's process.  Without batch slots it is handed over between two requests (the
    // caller holds the service's turn); with them the engine picks the moment: at once beside the requests that
    // decode, after the prompt one of them is reading, and a request sent meanwhile waits in the engine for UNLEND
    const std::shared_ptr<Run> r = run();
    if (!alive()) {
        why = "the engine is not running";
        return nullptr;
    }
    std::string l;
    try {
        // an earlier LEND that got no answer in time: its answer, and the UNLEND's sent after it, are read first, so
        // that this loan's answer is its own
        if (loan_unanswered_ && !unlend_now(*r)) {
            why = "the engine has not answered an earlier loan";
            return nullptr;
        }
        // (with batch slots the answer comes after the prompt a request is reading: as long as a read can take)
        l = ask(*r, proto::kLend, std::to_string(device) + " " + std::to_string(bytes), proto::kLent,
                r->slots.empty() ? kLendWaitS : kLendWaitBatchS);
        if (l.empty()) {   // a loan made after all comes straight back
            loan_unanswered_ = true;
            (void) unlend_now(*r);
        }
    } catch (const EngineDied& e) {
        why = e.what();
        return nullptr;
    }
    const std::vector<std::string> f = split_ws(l);
    if (f.size() < 3 || f[0] != proto::kLent) {
        why = l.empty() ? "the engine did not answer" : std::string(strip(proto::fields_of(l, proto::kErr)));
        if (starts_with(why, proto::kNoLoan))
            why.erase(0, proto::kNoLoan.size());   // (the caller says that it is none)
        return nullptr;
    }
    const unsigned long long at = std::strtoull(f[1].c_str(), nullptr, 10),
                             got = std::strtoull(f[2].c_str(), nullptr, 10);
    if (at == 0 || got < bytes) {   // (not what was asked for: handed back)
        unlend();
        why = "the engine lent " + f[2] + " bytes";
        return nullptr;
    }
    r->lent = true;
    // what it is: the engine's words after the counts, else its expert cache's slots
    why.clear();
    for (size_t i = 5; i < f.size(); ++i) why += (i > 5 ? " " : "") + f[i];
    if (why.empty())
        why =
            f.size() >= 5 ? "the engine's cache (" + f[3] + " slots, " + f[4] + " experts out)" : "the engine's memory";
    return (void*) (uintptr_t) at;
}

bool LaminaEngine::unlend_now(Run& run) {
    // UNLEND's answer is the last line of every loan asked for so far: once it is read none is out or to come
    if (run.ended) return false;
    if (ask(run, proto::kUnlend, "", proto::kUnlent, kUnlendWaitS).empty()) {
        loan_unanswered_ = !run.ended;   // (an engine that ended has no loan)
        return false;
    }
    loan_unanswered_ = false;
    return true;
}

void LaminaEngine::unlend() {
    const std::shared_ptr<Run> r = run();
    try {
        (void) unlend_now(*r);
    } catch (const EngineDied&) {   // (its memory went with it)
    }
    r->heard = mono();   // (a request that waited for it is read from here)
    r->lent = false;
}

void LaminaEngine::push(Run& run, std::string_view verb, const std::string& fields) {
    run.in.push(std::string(verb) + (fields.empty() ? "" : " ") + fields);
}

void LaminaEngine::send(Run& run, std::string_view verb, const std::string& fields) {
    if (run.ended) throw_stopped(run);
    push(run, verb, fields);
}

std::string LaminaEngine::fault_note() {
    return "a CUDA fault (" + lamina::core::cuda_fault_what() +
           ") lost the GPU's context for this process: the engine was given up (restart the server)";
}

void LaminaEngine::throw_stopped(const Run& run) {
    if (lamina::core::cuda_faulted()) throw EngineGivenUp(fault_note());
    const std::lock_guard<std::mutex> g(notes_mu_);
    if (!run.end_note.empty()) throw EngineDied(run.end_note);
    throw EngineDied("the engine stopped unexpectedly (exit code " + std::to_string(run.rc) + ")");
}

std::optional<std::string> LaminaEngine::lost_note(const std::string& line) {
    if (proto::has_fields(line, proto::kFault)) return fault_note();
    if (verify_lost(line))
        return "Unrecoverable native verification failure: " + std::string(proto::fields_of(line, proto::kErr));
    return std::nullopt;
}

void LaminaEngine::give_up(Run& run, const std::string& note) {
    {
        const std::lock_guard<std::mutex> g(notes_mu_);
        run.end_note = note;
    }
    run.ended = true;
}

void LaminaEngine::check_lost(Run& run, const std::string& line) {
    const std::optional<std::string> note = lost_note(line);
    if (!note) return;
    give_up(run, *note);
    if (proto::has_fields(line, proto::kFault)) throw EngineGivenUp(*note);
    throw EngineDied(*note);
}

std::string LaminaEngine::given_up() { return lamina::core::cuda_faulted() ? fault_note() : std::string(); }

std::string LaminaEngine::death_note() {
    if (lamina::core::cuda_faulted()) return fault_note();
    const std::shared_ptr<Run> r = run();
    {
        const std::lock_guard<std::mutex> g(notes_mu_);
        if (!r->end_note.empty()) return r->end_note;
    }
    std::string wide;
    if (!log_.empty()) {
        std::ifstream f(log_, std::ios::binary);
        if (f) {
            f.seekg(0, std::ios::end);
            const std::streamoff size = f.tellg();
            f.seekg(std::max<std::streamoff>(0, size - 262144));
            wide.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
    }
    const std::vector<std::string> lines = split(wide, "\n");
    static const std::regex message(R"(^lamina( [a-z0-9_-]+)?:)");   // not the usage's "lamina-engine --native ..."
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        const std::string_view s = strip(*it);
        if (starts_with(s, LAMINA_VISION_LOG)) continue;   // the image encoder's, in the server's process
        if (std::regex_search(s.begin(), s.end(), message) || proto::is_line(s, proto::kErr))
            return "The engine ended (code " + std::to_string(r->rc) + "). Its last log line: " + std::string(s) +
                   " - if that does not explain it, please report it at github.com/eddoursul/Lamina/issues with the log.";
    }
    return "The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | grep -i -E "
           "'killed process|out of memory'); Windows slows down instead. Close other programs or use a smaller model.";
}

EngineSilent LaminaEngine::silent(Run& run, const std::string& what) {
    // an engine thread cannot be ended from here: it is left running, and the next start waits for its end (close())
    const std::string note = what + "; the engine was given up";
    give_up(run, note);
    return EngineSilent(note);
}

double LaminaEngine::patience(const Run& run) {
    const double allow = run.allow;
    return allow > 0 && !run.lent ? allow - (mono() - run.heard) : HUGE_VAL;
}

int LaminaEngine::next_line(Run& run, LineChannel& from, std::string& line, double wait) {
    const double left = patience(run);
    if (left <= 0)
        throw silent(run, "the engine said nothing for " + std::to_string((int) (mono() - run.heard)) +
                              " s during the request");
    return from.pop(line, std::min(wait, left));
}

void LaminaEngine::begin_lines(Run& run, size_t n) {
    update_progress([](Progress& p) { p = Progress{}; });
    pending_scores_ = pending_tiers_ = nullptr;
    // until the first line, the prompt's first chunk at the slowest prompt reading on top of engine_silence_s; a PP
    // line sets it to its own chunk's time, the answer's first line to engine_silence_s
    const double silence = silence_s;
    run.allow = silence > 0 ? silence + (double) std::min<int64_t>((int64_t) n, kPpChunkMax) / kPpFloorTokS : 0;
    run.heard = mono();
}

void LaminaEngine::note_line(const std::string& line) {
    if (proto::has_fields(line, proto::kCache)) return cache_line(line);
    const std::vector<std::string> f = split_ws(line);
    if (f.empty()) return;
    if (f[0] == proto::kResume && f.size() > 1 && digits(f[1])) {
        update_progress([&](Progress& p) { p.reused = std::atoll(f[1].c_str()); });
    } else if (f[0] == proto::kLogprobs) {
        json scores = json::object();
        for (size_t i = 1; i < f.size(); ++i) {
            const size_t c = f[i].find(':');
            if (c == std::string::npos) continue;
            scores[f[i].substr(0, c)] = std::atof(f[i].c_str() + c + 1);
        }
        pending_scores_ = scores;
    } else if (f[0] == proto::kTiers) {
        json tiers = json::object();
        for (size_t i = 1; i < f.size(); ++i) {
            const size_t eq = f[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string v = f[i].substr(eq + 1);
            if (digits(v, true)) tiers[f[i].substr(0, eq)] = std::atoll(v.c_str());   // a malformed field is left out
        }
        pending_tiers_ = tiers;
    }
}

void LaminaEngine::progress_line(Run& run, const std::string& line) {
    const std::vector<std::string> f = split_ws(line);
    if (f.size() < 3 || !digits(f[1]) || !digits(f[2])) return;
    const int64_t read = std::atoll(f[1].c_str()), of = std::atoll(f[2].c_str());
    const double ms = f.size() >= 4 ? std::atof(f[3].c_str()) : 0.0,
                 mean = f.size() >= 5 ? std::atof(f[4].c_str()) : -1;
    int64_t chunk = 0;
    update_progress([&](Progress& p) {
        const int64_t before = p.read ? p.read->first : p.reused;
        p.read = {p.reused + read, p.reused + of};
        p.ms = ms;
        p.tok_s_mean = mean;
        chunk = p.read->first - before;
    });
    if (const double silence = silence_s; silence > 0 && mean > 0 && chunk > 0)
        run.allow = std::max(silence, kPpSlack * (double) chunk / mean);
}

void LaminaEngine::cache_line(const std::string& line) {
    json out = json::object();
    for (const auto& kv : split_ws(line)) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) continue;
        const std::string val = kv.substr(eq + 1);
        if (!digits(val, true)) continue;   // a malformed field is left out
        out[kv.substr(0, eq)] = std::atoll(val.c_str());
    }
    const std::lock_guard<std::mutex> g(notes_mu_);
    cache_ = std::move(out);
}

json LaminaEngine::cache_view() {
    if (!alive()) return nullptr;   // an engine that is not running holds no cache
    const std::lock_guard<std::mutex> g(notes_mu_);
    if (cache_.empty()) return nullptr;   // no CACHE line: the cache is off
    json v = cache_;
    // the conversations in the engine's sessions (`held`: an engine with batch slots says how many; else one session)
    v["active"] = v.contains("held") ? v["held"].get<int64_t>() : (v.value("live", (int64_t) 0) > 0 ? 1 : 0);
    return v;
}

void LaminaEngine::parse_done(const std::string& line) {
    const std::vector<std::string> f = split_ws(line);
    auto i = [&](size_t k) { return k < f.size() ? (int64_t) std::atoll(f[k].c_str()) : 0; };
    auto d = [&](size_t k) { return k < f.size() ? std::atof(f[k].c_str()) : 0.0; };
    DoneFigures& fig = figures();
    fig = DoneFigures{};
    fig.generated = i(proto::kDoneGenerated);
    fig.prompt_tokens = i(proto::kDonePrompt);
    fig.prompt_ms = d(proto::kDonePromptMs);
    fig.decode_ms = d(proto::kDoneDecodeMs);
    fig.finish = f.size() > proto::kDoneFinish ? f[proto::kDoneFinish] : "";
    fig.scores = std::move(pending_scores_);
    fig.expert_tiers = std::move(pending_tiers_);
    pending_scores_ = pending_tiers_ = nullptr;
    count_done();
    // the fields an older engine leaves out: each group where the line has it (its words name nothing the server reads)
    if (f.size() > proto::kDoneReused) {
        fig.drafts_accepted = i(proto::kDoneAccepted);
        fig.drafts_offered = i(proto::kDoneOffered);
        fig.reused = i(proto::kDoneReused);
    }
    if (f.size() > proto::kDoneLookups) {
        fig.hits = i(proto::kDoneHits);
        fig.lookups = i(proto::kDoneLookups);
    }
    if (f.size() > proto::kDoneFileMb) {
        fig.ram_blobs = i(proto::kDoneRamBlobs);
        fig.file_blobs = i(proto::kDoneFileBlobs);
        fig.file_mb = d(proto::kDoneFileMb);
    }
    if (f.size() > proto::kDonePromptRead) fig.prompt_read = i(proto::kDonePromptRead);
    if (f.size() > proto::kDoneOffloaded) fig.offloaded = i(proto::kDoneOffloaded);
}

std::string LaminaEngine::sampling_keys(const json& s) {
    std::string keys;
    auto num = [&](const char* k) -> std::optional<double> {
        const json& v = jget(s, k);
        if (v.is_number()) return v.get<double>();
        return std::nullopt;
    };
    if (auto t = num("temperature"); t && *t > 0.0) keys += " temperature=" + fr(*t);
    if (auto tp = num("top_p"); tp && *tp < 1.0) keys += " top_p=" + fr(*tp);
    if (const json& tk = jget(s, "top_k"); is_int(tk)) {
        // the engine's sampled path keeps at most kTopKMax candidates: 0 or -1 ("off": llama.cpp's, vLLM's) and wider
        // lists get all of them
        const int64_t k = tk.get<int64_t>();
        keys += " top_k=" + std::to_string(k >= 1 && k <= kernels::kTopKMax ? k : kernels::kTopKMax);
    }
    if (auto mp = num("min_p"); mp && *mp > 0.0 && *mp <= 1.0) keys += " min_p=" + fr(*mp);
    const auto rp = num("repetition_penalty"), pf = num("frequency_penalty"), pp = num("presence_penalty");
    const bool rp_on = rp && *rp != 1.0, pf_on = pf && *pf != 0.0, pp_on = pp && *pp != 0.0;
    if (rp_on) keys += " penalty_repeat=" + fr(*rp);
    if (pf_on) keys += " penalty_freq=" + fr(*pf);
    if (pp_on) keys += " penalty_present=" + fr(*pp);
    if (rp_on || pf_on || pp_on) {
        // llama.cpp's window: its 64 where the request names none, 0 the penalties off, -1 the whole history (the
        // widest the engine keeps); the engine takes none where it is not given
        const json& pln = jget(s, "penalty_last_n");
        const int64_t n = is_int(pln) ? pln.get<int64_t>() : kPenaltyLastNDefault;
        keys += " penalty_last_n=" + std::to_string(n < 0 ? lamina::program::kPenaltyWindow : n);
    }
    if (const json& seed = jget(s, "seed"); is_int(seed) && seed.get<int64_t>() > 0)
        keys += " seed=" + std::to_string(seed.get<int64_t>());
    if (const std::string lb = bias_list(jget(s, kBiasKey)); !lb.empty()) keys += " bias=" + lb;
    if (const json& score = jget(s, "score"); truthy(score)) {   // POST /v1/choose: the engine's LP line for these ids
        keys += " score=";
        for (size_t k = 0; k < score.size(); ++k) keys += (k ? ":" : "") + std::to_string(score[k].get<int64_t>());
    }
    // the LoRA adapters' scales, every adapter's in their order (the engine keeps a conversation's state per choice)
    if (const json& ls = jget(s, kLoraKey); ls.is_array() && !ls.empty()) {
        keys += " lora=";
        for (size_t k = 0; k < ls.size(); ++k)
            keys += (k ? "," : "") + fr(ls[k].is_number() ? ls[k].get<double>() : 0.0);
    }
    // "lamina_checkpoint": false - a one-shot call no later request extends: no conversation checkpoint for it
    if (const json& c = jget(s, "lamina_checkpoint"); c.is_boolean() && !c.get<bool>()) keys += " ckpt=0";
    // the pictures' keys (hex, in prompt order): the engine matches a picture by them
    if (const json& ik = jget(s, kImgKeysKey); ik.is_array() && !ik.empty()) {
        bool ok = true;
        for (const auto& k : ik)
            ok = ok && k.is_string() && !k.get_ref<const std::string&>().empty() &&
                 k.get_ref<const std::string&>().find_first_not_of("0123456789abcdef") == std::string::npos;
        if (ok) {
            keys += " img_keys=";
            for (size_t k = 0; k < ik.size(); ++k) keys += (k ? "," : "") + ik[k].get<std::string>();
        }
    }
    // "lamina_prefix" (resolved to {"tokens": N}): the engine pins the checkpoint after the first N prompt tokens
    if (const json& prefix = jget(s, "lamina_prefix"); prefix.is_object())
        if (const json& pn = jget(prefix, "tokens"); is_int(pn) && pn.get<int64_t>() > 0)
            keys += " pin=" + std::to_string(pn.get<int64_t>());
    return keys;
}

void LaminaEngine::generate(const std::vector<int32_t>& ids, int64_t max_new, const json& sampling, Cancel& cancel,
                            const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                            const std::function<bool()>& on_beat) {
    const std::shared_ptr<Run> run = this->run();
    if (!run->ready || run->ended) throw EngineDied();
    // an image request takes the same sampling keys as text
    const bool geni = !embeddings.empty(), slots = !run->slots.empty();
    const std::string head = std::to_string(max_new) + sampling_keys(sampling) + (geni ? " " + embeddings : "");
    if (std::getenv("LAMINA_DEBUG") != nullptr)   // its sampling, without the ids
        log_line("to the engine: " + std::string(geni ? proto::kGenI : proto::kGen) + " " + head);
    const std::string fields = head + " " + join_ids(ids);
    if (slots) {
        generate_batched(ids, max_new, fields, geni, cancel, on_token, on_beat);
        return;
    }
    held.reset();
    drained.clear();
    std::vector<int32_t> sent;   // every token of this request, the drained ones too
    const auto keep_held = [&] {
        if (geni) return;
        held = Held{ids.size(), ids};
        held->ids.insert(held->ids.end(), sent.begin(), sent.end());
    };
    // the consumer stopped early: STOP, and the rest of the request read to its DONE (never an untimed wait)
    const auto end_early = [&] {
        if (run->can_stop) push(*run, proto::kStop);
        run->heard = mono();
        for (;;) {
            const double left = patience(*run);
            if (left <= 0)
                throw silent(*run, "the engine did not finish the request after it was stopped (STOP) within " +
                                       std::to_string((int) run->allow) + " s");
            std::string l;
            const int got = run->out.pop(l, std::min(left, kPopSliceS));
            if (got == 0) continue;
            if (got < 0) return;
            check_lost(*run, l);
            if (proto::is_line(l, proto::kErr)) return;
            if (proto::has_fields(l, proto::kToken)) {
                sent.push_back(token_of(l));
                drained.push_back(sent.back());
            } else if (proto::is_line(l, proto::kDone)) {
                parse_done(l);
                if (last.finish != proto::kFinishNonfinite) keep_held();
                return;
            } else {
                note_line(l);   // (the cache's card keeps the state a stopped request left)
            }
            if (!run->can_stop) run->heard = mono();   // it runs on to max_new: each line must come in time
        }
    };
    // a callback that throws leaves the engine on this request: it is stopped and read to its DONE first, or the next
    // request would read this one's tokens as its own
    const auto calling = [&](const auto& f) {
        try {
            return f();
        } catch (...) {
            end_early();   // a silent engine's error replaces the callback's
            throw;
        }
    };
    begin_lines(*run, ids.size());
    run->out.clear();   // nothing of an earlier request is left to read
    send(*run, geni ? proto::kGenI : proto::kGen, fields);
    for (double beat = mono();;) {
        std::string l;
        const int got = next_line(*run, run->out, l, kPollS);
        if (got < 0) throw_stopped(*run);
        bool goes_on = !cancel.is_set();
        if (got == 0) {
            if (goes_on && mono() - beat >= kBeatS) {
                beat = mono();
                goes_on = calling(on_beat);
            }
        } else {
            check_lost(*run, l);
            run->heard = beat = mono();   // any line is output: T, PP, INFO ...
            if (proto::has_fields(l, proto::kToken)) {
                run->allow = silence_s.load();
                sent.push_back(token_of(l));
                goes_on = goes_on && calling([&] { return on_token(sent.back()); });
            } else if (proto::has_fields(l, proto::kPrompt)) {
                progress_line(*run, l);
                goes_on = goes_on && calling(on_beat);
            } else if (proto::is_line(l, proto::kDone)) {
                parse_done(l);
                if (last.finish == proto::kFinishNonfinite) throw EngineNonFinite();
                keep_held();
                return;
            } else if (proto::is_line(l, proto::kErr)) {
                throw EngineError(std::string(strip(proto::fields_of(l, proto::kErr))));
            } else {
                note_line(l);
            }
        }
        if (!goes_on) {
            end_early();
            return;
        }
    }
}

// ---------------------------------------------------------------------------------------------- MockEngine
MockEngine::MockEngine(const Tokenizer& tok, std::vector<std::string> scripts, int64_t max_context, double delay_s,
                       bool cycle)
    : delay_(delay_s), cycle_(cycle) {
    max_context_ = known_ctx_ = max_context;
    const std::vector<int32_t> end = tok.encode(kImEnd, true);
    for (const auto& s : scripts) {
        std::vector<int32_t> ids = tok.encode(s, true);
        ids.insert(ids.end(), end.begin(), end.end());
        scripts_.push_back(std::move(ids));
    }
    if (scripts_.empty()) scripts_.push_back(end);
}

void MockEngine::generate(const std::vector<int32_t>& ids, int64_t max_new, const json&, Cancel& cancel,
                          const std::string& embeddings, const std::function<bool(int32_t)>& on_token,
                          const std::function<bool()>&) {
    std::vector<int32_t> script;
    {
        std::lock_guard<std::mutex> lk(mu_);
        last_prompt = ids;
        last_embeddings = embeddings;
        script = scripts_.size() > 1
                     ? scripts_[cycle_ ? turns_ % scripts_.size() : std::min(turns_, scripts_.size() - 1)]
                     : scripts_[0];
        if (scripts_.size() > 1) ++turns_;
    }
    held.reset();
    drained.clear();
    for (int64_t k = 0; k < max_new && k < (int64_t) script.size(); ++k) {
        if (cancel.is_set()) return;
        if (delay_ > 0) std::this_thread::sleep_for(std::chrono::duration<double>(delay_));
        if (!on_token(script[(size_t) k])) return;
    }
}

}   // namespace lamina
