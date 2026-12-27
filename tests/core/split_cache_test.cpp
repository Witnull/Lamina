// tests/core/split_cache_test.cpp - a layer split's prompt cache (SplitCache, program/split_serve.hpp) on an engine
// stand-in of two cards whose cells lie in host memory: a conversation parked with its first card's share on that card
// and its last card's in RAM comes back whole, and after the park and the return the last card is the current
// one, as everything outside a pass takes it to be.  (A CUDA device: 77 without one.)
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int kCards = 2;
constexpr uint64_t kCell = 64;   // a cell's bytes on a card
constexpr uint64_t kPlenty = 1ull << 40;

/// A split's engine as SplitCache uses it: a cell is its token, written over kCell bytes on each card
struct Engine {
    std::vector<int64_t> cells[kCards];
    std::vector<int32_t> seq;
    int64_t pos = 0;
    int session = 0;
    int current = kCards - 1;   // the card use_card() made current

    int n_cards() const { return kCards; }
    int n_sessions() const { return 1; }
    void use_card(int s) { current = s; }
    bool sync_cards() {
        use_card(kCards - 1);
        return true;
    }
    std::vector<uint64_t> free_vram() {
        use_card(kCards - 1);
        return {kPlenty, kPlenty};
    }
    void select(int) {}
    void reset() { pos = 0; }
    uint64_t state_bytes() const { return sizeof pos; }
    bool state_out(uint8_t* host) {
        std::memcpy(host, &pos, sizeof pos);
        return true;
    }
    bool state_in(int64_t p, const uint8_t* host) {
        std::memcpy(&pos, host, sizeof pos);
        return pos == p;
    }
    uint64_t kv_bytes(int64_t n) const { return kCards * kv_bytes(n, 0); }
    uint64_t kv_bytes(int64_t n, int) const { return (uint64_t) n * kCell; }
    std::vector<lamina::core::KvSpan> kv_spans(int64_t, int64_t, int64_t, uint8_t*) { return {}; }
    void kv_pack(int64_t, int64_t, const uint8_t*, int64_t, uint8_t*) const {}
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
        for (int s = 0; s < kCards; ++s, host += kv_bytes(held, s))
            if (!kv_range(lo, hi, held, host, to_host, s)) return false;
        return true;
    }
    /// card `s`'s share, `at` in VRAM or in RAM
    bool kv_range(int64_t lo, int64_t hi, int64_t, uint8_t* at, bool to_host, int s) {
        std::vector<int64_t> row(kCell / sizeof(int64_t));
        std::vector<int64_t>& mine = cells[s];
        if (!to_host) mine.resize((size_t) hi);
        for (int64_t c = lo; c < hi; ++c) {
            uint8_t* const there = at + (uint64_t) c * kCell;
            if (to_host) std::fill(row.begin(), row.end(), mine[(size_t) c]);
            void* const dst = to_host ? (void*) there : (void*) row.data();
            const void* const src = to_host ? (const void*) row.data() : (const void*) there;
            if (cudaMemcpy(dst, src, kCell, cudaMemcpyDefault) != cudaSuccess) return false;
            if (!to_host) mine[(size_t) c] = row.back();
        }
        return sync_cards();
    }
};
using Cache = lamina::program::SplitCache<Engine>;

/// a request of `ids`: what it continued from, its rest read
int64_t ask(Cache& cache, Engine& e, const std::vector<int64_t>& ids) {
    int session = 0;
    const int64_t held = cache.begin(ids, {}, 0, 0, &session);
    if (held < 0) return held;
    for (auto& c : e.cells) {
        c.resize((size_t) held);
        c.insert(c.end(), ids.begin() + held, ids.end());
    }
    e.pos = (int64_t) ids.size();
    cache.set(held, ids.data() + held, (int64_t) ids.size() - held);
    cache.checkpoint((int64_t) ids.size(), nullptr, true);
    return held;
}

std::vector<int64_t> tokens(int64_t first, int64_t n) {
    std::vector<int64_t> t((size_t) n);
    std::iota(t.begin(), t.end(), first);
    return t;
}

}   // namespace

int main() {
    constexpr int kSkip = 77;   // (CTest's: no CUDA device)
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return kSkip;
    std::printf("split_cache_test\n");
    Engine e;
    lamina::core::CacheOptions opt;
    opt.chain = 4;
    opt.min_tokens = 100;
    opt.ram_reserve_mib = 0;
    Cache cache(e, opt);
    cache.whole_prompt = true;
    cache.reserve = {0, 2 * kPlenty};   // (the last card's shares stay in RAM)
    const std::vector<int64_t> a = tokens(1, 600), b = tokens(5000, 500);
    ask(cache, e, a);
    ask(cache, e, b);
    check(e.current == kCards - 1, "A is parked, its first card's share there: the last card is current");
    const int64_t held = ask(cache, e, a);
    check(held == (int64_t) a.size() && e.cells[0] == a && e.cells[1] == a,
          "A's prompt again: its cells come back on both cards");
    check(e.current == kCards - 1, "its parked copy has gone: the last card is current");
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
