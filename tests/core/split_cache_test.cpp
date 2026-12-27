// tests/core/split_cache_test.cpp - a layer split's prompt cache (SplitCache, program/split_serve.hpp) on an engine
// stand-in of two cards, both the one GPU: a conversation parked with its first card's share on that card and its last
// card's in RAM comes back whole, a prompt's end with its logits, and after the park and the return the last card is
// the current one, as everything outside a pass takes it to be.  (A CUDA device: 77 without one.)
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
constexpr int64_t kCells = 1024;   // the context's
constexpr int64_t kVocab = 4;

/// A split's engine as SplitCache uses it: a cell is its token, written over kCell bytes on each card
struct Engine {
    struct {
        struct {
            int64_t n_vocab = kVocab;
        } g;
    } model, *m = &model;
    uint8_t* cells[kCards] = {};
    cudaStream_t st = nullptr;
    std::vector<int32_t> seq;
    int64_t pos = 0;
    int session = 0;
    int current = kCards - 1;   // the card use_card() made current
    bool logits_held = false;
    std::vector<float> held_logits;
    const std::vector<float>* end_logits = nullptr;

    Engine() {
        for (uint8_t*& c : cells) LAMINA_CK(cudaMalloc(&c, kCells * kCell));
    }
    ~Engine() {
        for (uint8_t* c : cells) (void) cudaFree(c);
    }
    int n_cards() const { return kCards; }
    int n_sessions() const { return 1; }
    void use_card(int s) { current = s; }
    bool sync_cards() {
        use_card(kCards - 1);
        return cudaStreamSynchronize(st) == cudaSuccess;
    }
    std::vector<uint64_t> free_vram() {
        use_card(kCards - 1);
        return {kPlenty, kPlenty};
    }
    void select(int) {}
    void reset() { pos = 0; }
    uint64_t state_bytes() const { return sizeof pos + lamina::core::end_logits_bytes(kVocab); }
    uint8_t* states_copy(uint8_t* host, bool to_host) {
        if (to_host) std::memcpy(host, &pos, sizeof pos);
        else std::memcpy(&pos, host, sizeof pos);
        return host + sizeof pos;
    }
    uint64_t kv_bytes(int64_t n, int card = -1) const { return (card < 0 ? kCards : 1) * (uint64_t) n * kCell; }
    std::vector<lamina::core::KvSpan> kv_spans(int64_t lo, int64_t hi, int64_t held, uint8_t* host, int card = -1) {
        std::vector<lamina::core::KvSpan> spans;
        for (int s = 0; s < kCards; ++s) {
            if (card >= 0 && s != card) continue;
            use_card(s);
            spans.push_back(lamina::core::kv_rows_span(cells[s], 1, kCells, kCell, lo, hi, held, host, st));
        }
        return spans;
    }
    void kv_pack(int64_t, int64_t, const uint8_t*, int64_t, uint8_t*) const {}

    /// the prompt's cells from `from` on, as a read writes them
    void write(const std::vector<int64_t>& ids, int64_t from) {
        std::vector<int64_t> rows;
        for (size_t c = (size_t) from; c < ids.size(); ++c) rows.insert(rows.end(), kCell / sizeof(int64_t), ids[c]);
        for (uint8_t* c : cells)
            LAMINA_CK(cudaMemcpy(c + from * kCell, rows.data(), rows.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        pos = (int64_t) ids.size();
    }
    /// card `s`'s cells hold the prompt's tokens
    bool holds(int s, const std::vector<int64_t>& ids) const {
        std::vector<int64_t> rows(ids.size() * kCell / sizeof(int64_t));
        LAMINA_CK(cudaMemcpy(rows.data(), cells[s], rows.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i] != ids[i / (kCell / sizeof(int64_t))]) return false;
        return true;
    }
};
using Cache = lamina::program::SplitCache<Engine>;

/// a request of `ids`: what it continued from, its rest read, its end's checkpoint with `logits`
int64_t ask(Cache& cache, Engine& e, const std::vector<int64_t>& ids, const std::vector<float>& logits) {
    int session = 0;
    e.logits_held = false;
    const int64_t held = cache.begin(ids, {}, 0, 0, &session);
    if (held < 0 || held == (int64_t) ids.size()) return held;
    e.write(ids, held);
    cache.set(held, ids.data() + held, (int64_t) ids.size() - held);
    e.end_logits = &logits;
    cache.checkpoint((int64_t) ids.size(), nullptr, true);
    e.end_logits = nullptr;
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
    const std::vector<float> after_a{1.f, 2.f, 3.f, 4.f}, after_b{5.f, 6.f, 7.f, 8.f};
    ask(cache, e, a, after_a);
    ask(cache, e, b, after_b);
    check(e.current == kCards - 1, "A is parked, its first card's share there: the last card is current");
    const int64_t held = ask(cache, e, a, after_a);
    check(held == (int64_t) a.size() && e.pos == held && e.holds(0, a) && e.holds(1, a),
          "A's prompt again: its cells come back on both cards");
    check(e.logits_held && e.held_logits == after_a, "its end's logits with them");
    check(e.current == kCards - 1, "its parked copy has gone: the last card is current");
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
