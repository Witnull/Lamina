// tests/core/prompt_cache_room_test.cpp - the prompt cache's sessions on an engine whose memory does not hold the cells
// of all (SequenceCache::make_room, prompt_cache.hpp), on an engine stand-in: a conversation that comes back from the
// park, or a start one lends, finds room in place of an idle session's, which is parked; a session that decodes keeps
// its cells (CPU only).
#include "lamina/core/prompt_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <utility>
#include <vector>

using lamina::core::SequenceCache;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int kSessions = 3;
constexpr int64_t kRoom = 2500;   // cells of memory, all sessions'

// An engine of kSessions sessions, a byte a cell: the token's
class Fake : public SequenceCache {
public:
    Fake() : SequenceCache(4, 4096, 1 << 20, 0, 100, kSessions) {
        ensure_kv = [this](int64_t cells) {
            asked.emplace_back(at, cells);
            return grow(cells);
        };
    }
    /// A request of `ids` in turn: what it continues from, the rest read, `decoding` the sessions busy meanwhile
    int64_t ask(const std::vector<int64_t>& ids, uint64_t decoding = 0) {
        const int64_t held = begin(ids, {}, 0, decoding, &session);
        if (held < 0) return held;
        fits = grow((int64_t) ids.size()) || (make_room((int64_t) ids.size()) && grow((int64_t) ids.size()));
        for (size_t i = (size_t) held; i < ids.size() && fits; ++i) dev[(size_t) at][i] = (uint8_t) ids[i];
        set(held, ids.data() + held, (int64_t) ids.size() - held);
        checkpoint((int64_t) ids.size());
        same = fits;
        for (size_t i = 0; i < ids.size() && fits; ++i) same = same && dev[(size_t) at][i] == (uint8_t) ids[i];
        return held;
    }
    int session = -1;                  // the last request's
    bool fits = false, same = false;   // its cells had room; they are its tokens'
    std::array<std::vector<uint8_t>, kSessions> dev;
    std::vector<std::pair<int, int64_t>> asked;   // each ensure_kv: the engine's session, the cells
    int selected() const { return at; }
    /// The engine turns to session `s`, whose answer goes on
    void decode_in(int s) { at = s; }
    /// make_room() for session `s`, of `cells` cells: whether each session emptied for it was asked for the cells of
    /// its own conversation alone, to be parked
    bool parks_alone(int s, int64_t cells) {
        std::array<int64_t, kSessions> held{};
        for (size_t k = 0; k < held.size(); ++k) held[k] = (int64_t) dev[k].size();
        asked.clear();
        decode_in(s);
        return make_room(s, cells, 0) && asked.size() > 1 &&
               std::all_of(asked.begin(), asked.end(),
                           [&](const auto& a) { return a.first == s || a.second == held[(size_t) a.first]; });
    }

protected:
    void session_select(int s) override { at = s; }
    bool session_holds(int s) const override { return !dev[(size_t) s].empty(); }
    void session_emptied() override { dev[(size_t) at].clear(); }
    bool kv_from(int from, int64_t cells) override {
        if (!grow(cells)) return false;
        std::copy_n(dev[(size_t) from].begin(), cells, dev[(size_t) at].begin());
        return true;
    }
    bool state_save(int64_t pos, void* host, bool) override {
        std::memcpy(host, &pos, sizeof pos);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override { return std::memcmp(host, &pos, sizeof pos) == 0; }
    void state_zero() override {}
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) cells; }
    bool kv_copy(int64_t cells, int64_t, uint8_t* host, bool to_host) override {
        std::vector<uint8_t>& d = dev[(size_t) at];
        if ((int64_t) d.size() < cells) return false;
        if (to_host) std::copy_n(d.begin(), cells, host);
        else std::copy_n(host, cells, d.begin());
        return true;
    }
    void kv_settle() override {}

private:
    int at = 0;
    bool grow(int64_t cells) {
        std::vector<uint8_t>& d = dev[(size_t) at];
        if ((int64_t) d.size() >= cells) return true;
        const int64_t others = std::accumulate(dev.begin(), dev.end(), (int64_t) 0,
                                               [](int64_t n, const auto& v) { return n + (int64_t) v.size(); }) -
                               (int64_t) d.size();
        if (others + cells > kRoom) return false;
        d.resize((size_t) cells);
        return true;
    }
};

std::vector<int64_t> tokens(int64_t first, int64_t n) {
    std::vector<int64_t> t((size_t) n);
    std::iota(t.begin(), t.end(), first);
    return t;
}
std::vector<int64_t> longer(std::vector<int64_t> t, int64_t n) {
    for (int64_t i = 0; i < n; ++i) t.push_back(90000 + i);
    return t;
}
uint64_t decodes(int s) { return 1ull << s; }

/// An answer that goes on in a session that is not the last request's
void lone_answer() {
    Fake c;
    c.ask(tokens(1, 900));
    const int answers = c.session;
    c.ask(tokens(20011, 700), decodes(answers));
    const int idle = c.session;
    c.ask(tokens(40007, 800), decodes(answers) | decodes(idle));
    const int last = c.session;
    c.decode_in(answers);
    check(c.empty_idle(answers, decodes(answers) | decodes(last)) && c.dev[(size_t) idle].empty() &&
              c.selected() == answers,
          "an idle session is emptied for an answer: the engine goes on in the answer's session");
    check(c.empty_idle(answers, decodes(answers)) && c.dev[(size_t) last].empty() && c.selected() == answers,
          "the last request's too, once it has ended");
}
/// A conversation comes back longer than the idle one whose cells go for it
void longer_request() {
    Fake c;
    const std::vector<int64_t> a = tokens(1, 1000), b = tokens(20011, 700), d = tokens(40007, 600);
    c.ask(a);
    c.ask(b);
    c.ask(d);
    check(c.ask(longer(a, 900)) == 1000 && c.fits && c.same, "a conversation goes on far past its cells");
    check(c.ask(longer(d, 10)) == 600 && c.same && c.ask(longer(b, 10)) == 700 && c.same,
          "the idle ones its cells came from were parked");
    // (B came back from the park: the copy it came from is gone)
    check(c.parks_alone(c.session, 2300), "a park after a return asks room for its own cells alone");
}

}   // namespace

int main() {
    std::printf("prompt_cache_room_test\n");
    Fake c;
    const std::vector<int64_t> a = tokens(1, 1500), b = tokens(20011, 1400), d = tokens(40007, 600);
    check(c.ask(a) == 0 && c.fits, "A is read");
    const int first = c.session;
    check(c.ask(b) == 0 && c.fits && c.session != first && c.dev[(size_t) first].empty(),
          "B in another session: A's cells go for B's");
    check(c.ask(longer(a, 20)) == 1500 && c.fits && c.same, "A comes back from the park whole: B's cells go for A's");
    check(c.ask(longer(b, 20)) == 1400 && c.fits && c.same, "and B");
    // a start lent
    std::vector<int64_t> fork = a;
    fork.resize(1500);
    fork = longer(fork, 300);
    fork[1510] = 7;
    check(c.ask(fork) == 1500 && c.fits && c.same, "a sibling of A starts from the parked A's cells");
    // beside a session that decodes
    c.ask(longer(b, 40));
    const int busy = c.session;
    const std::vector<uint8_t> cells = c.dev[(size_t) busy];
    check(c.ask(longer(a, 40), decodes(busy)) == 0 && !c.fits && c.dev[(size_t) busy] == cells,
          "beside B's answer there is no room for A: B's cells stay");
    check(c.ask(d, decodes(busy)) == 0 && c.fits && c.dev[(size_t) busy] == cells, "a shorter request has it");
    check(c.ask(longer(b, 60)) == 1440 && c.same, "B continues whole after its answer");
    // an answer that goes on past its cells
    const int grows = c.session;
    c.ask(d);
    const int idle = c.session;
    c.decode_in(grows);
    check(idle != grows && !c.make_room(grows, 2000, decodes(idle)) && !c.dev[(size_t) idle].empty(),
          "B's answer grows beside another that decodes: no room, and both keep their cells");
    check(c.parks_alone(grows, 2000) && c.dev[(size_t) idle].empty() && c.dev[(size_t) grows].size() == 2000,
          "beside an idle session: its cells go for B's");
    check(c.ask(longer(d, 20)) == 600 && c.fits && c.same, "and its conversation comes back whole");
    lone_answer();
    longer_request();
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
