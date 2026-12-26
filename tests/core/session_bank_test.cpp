// tests/core/session_bank_test.cpp - several sequences on one SessionState (session_bank.hpp, --batch) for every
// compiled shape: three sessions, each given a state, cells and pooled keys of its own through the calls and kernels
// the engine uses, then selected in turn, hold what each was given, and are read where they are kept; the indexer's
// appends and block scores of a session are those of a state that has none beside it; a session's cells given back
// leave the others'.  A GPU with virtual memory management, a few seconds; else skipped (77).
#include "lamina/core/geometry.hpp"
#include "lamina/core/session_bank.hpp"

#include "lamina/kernels/exchange.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace lamina::core;
namespace kn = lamina::kernels;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr int kSessions = 3;
constexpr int64_t kContext = 8192;                          // each session's addresses
constexpr int64_t kCells[kSessions] = {1024, 4096, 2048};   // the cells each has mapped
constexpr int64_t kRun = 40;                                // the indexer's run of cells
constexpr int kEpsilonInverse = 1000000;
constexpr uint64_t kDraftBytes = 4096;

std::vector<uint8_t> host_of(const void* dev, uint64_t bytes) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

/// A session's cells through the calls the prompt cache copies them by
std::vector<uint8_t> cells_of(const QsaState& st, const ModelGeometry& g, int64_t cells) {
    std::vector<uint8_t> all;
    for (const KvArray& a : qsa_kv_arrays(st, g)) {
        const auto h = host_of(a.data, (uint64_t) (cells * g.n_head_kv) * a.row_bytes);
        all.insert(all.end(), h.begin(), h.end());
    }
    return all;
}

struct Raw {   // the indexer's inputs of a session, on the device
    DeviceBuffer keys, gamma, query, steps, scores;
    bool make(const ModelGeometry& g, int session) {
        const int64_t D = g.idx_key_dim, IQ = g.idx_q_heads, blocks = kContext / g.idx_block + 2;
        std::vector<float> k((size_t) (kRun * D)), w((size_t) D, 1.0f), q((size_t) (2 * IQ * D));
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = (float) ((int) ((i * 37 + (size_t) session * 101) % 199) - 99) / 64;
        for (size_t i = 0; i < q.size(); ++i) q[i] = (float) ((int) ((i * 53) % 83) - 41) / 32;
        std::vector<int32_t> s(2 * kn::kStepCount);
        const kn::QsaShapes sh = kn::qsa_shapes(g);
        kn::qsa_step_fill(s.data(), kRun - 2, sh);
        kn::qsa_step_fill(s.data() + kn::kStepCount, kRun - 1, sh);
        const auto put = [](DeviceBuffer& b, const auto& v) {
            return b.alloc(v.size() * sizeof v[0]) &&
                   cudaMemcpy(b.get(), v.data(), v.size() * sizeof v[0], cudaMemcpyHostToDevice) == cudaSuccess;
        };
        return put(keys, k) && put(gamma, w) && put(query, q) && put(steps, s) &&
               scores.alloc((size_t) (2 * blocks) * sizeof(float));
    }
    /// The run appended to `st` and the scores of its last two cells' queries
    std::vector<uint8_t> scored(const QsaState& st, const ModelGeometry& g, cudaStream_t cs) {
        const kn::QsaShapes s = kn::qsa_shapes(g);
        const kn::QsaIndexerBuffers b = qsa_indexer_buffers(st);
        const int64_t blocks = kContext / g.idx_block + 2, last = kRun / g.idx_block + 1;
        kn::native_qsa_indexer_append_run(keys.as<float>(), 0, (int) kRun, gamma.as<float>(), 1.0f / kEpsilonInverse, b,
                                          s, st.max_cells, kn::rope_scaling(), cs);
        kn::qsa_block_scores(b.pooled, b.dead, query.as<float>(), steps.as<int32_t>(), 2, blocks, s, scores.as<float>(),
                             cs, last, b.row0);
        cudaStreamSynchronize(cs);
        std::vector<uint8_t> out;
        for (int q = 0; q < 2; ++q) {
            const auto h = host_of(scores.as<float>() + q * blocks, (uint64_t) (kRun / g.idx_block) * sizeof(float));
            out.insert(out.end(), h.begin(), h.end());
        }
        return out;
    }
};

struct Session {
    std::vector<uint8_t> state, cells, scores;
};

/// The engine's session of `n` sequences, given up at the end with its pools
struct Host {
    DeviceBuffer base;
    SessionState ss;
    std::vector<QsaState*> kv;
    bool make(const ModelGeometry& g, int n, cudaStream_t cs) {
        qsa_set_kv_elastic(true, kCells[0], n);
        if (!base.alloc(session_bytes(g, kContext)) || session_init(g, kContext, g.n_expert_used, base.get(), ss) == 0)
            return false;
        for (int64_t i = 0; i < g.n_qsa_layers(); ++i) kv.push_back(&ss.qsa_states[i]);
        session_zero(ss, g, cs);
        return cudaStreamSynchronize(cs) == cudaSuccess;
    }
    ~Host() {
        cudaDeviceSynchronize();
        session_free(ss);
        qsa_kv_elastic_release();
    }
};

/// Every session's states where the bank keeps them, whichever is selected: read by address, and copied out and back
/// by the place a device word names
void test_kept(SessionBank& bank, const SessionState& ss, const ModelGeometry& g, const Session (&want)[kSessions],
               cudaStream_t cs) {
    const std::vector<CkptPart> parts = session_ckpt_parts(ss, g, 0, g.n_layers, 0);
    std::vector<kn::KeptPiece> pieces;
    uint32_t at = 0;
    for (const CkptPart& p : {parts.front(), parts.back()}) {
        const uint32_t bytes = (uint32_t) std::min<uint64_t>(p.bytes, kn::kKeptPiece);
        pieces.push_back({p.dev, bank.kept_at(p.dev), at, bytes});
        at += bytes;
    }
    DeviceBuffer list, copy, place;
    bool ok =
        list.alloc(pieces.size() * sizeof pieces[0]) && copy.alloc(at) && place.alloc(sizeof(int32_t)) &&
        cudaMemcpy(list.get(), pieces.data(), pieces.size() * sizeof pieces[0], cudaMemcpyHostToDevice) == cudaSuccess;
    bool read = true, copied = true, back = true;
    for (int selected = 0; ok && selected < kSessions; ++selected) {
        bank.select(selected);
        for (int s = 0; s < kSessions; ++s) {
            const uint8_t* const state = want[s].state.data();
            for (const CkptPart& p : parts)
                read = read && host_of(bank.kept(s, p.dev), p.bytes) ==
                                   std::vector<uint8_t>(state + p.host, state + p.host + p.bytes);
            const int32_t where = bank.place(s);
            std::vector<uint8_t> small;
            for (const CkptPart& p : {parts.front(), parts.back()})
                small.insert(small.end(), state + p.host, state + p.host + std::min<uint64_t>(p.bytes, kn::kKeptPiece));
            cudaMemcpy(place.get(), &where, sizeof where, cudaMemcpyHostToDevice);
            const auto move = [&](bool to_state) {
                kn::kept_copy(list.as<kn::KeptPiece>(), (int) pieces.size(), bank.stride(), place.as<int32_t>(),
                              copy.get(), to_state, cs);
                cudaStreamSynchronize(cs);
            };
            move(false);
            copied = copied && host_of(copy.get(), at) == small;
            void* const last = const_cast<void*>(bank.kept(s, parts.back().dev));
            cudaMemset(last, 0, pieces.back().bytes);
            move(true);
            back = back && host_of(last, pieces.back().bytes) ==
                               std::vector<uint8_t>(small.end() - pieces.back().bytes, small.end());
        }
    }
    check(ok && read, "every session's states where they are kept, whichever is selected");
    check(ok && copied, "... copied out by their place");
    check(ok && back, "... and back");
}

/// A page table written from the session's first page, a device word, is the one its selection writes
void test_page_table(SessionBank& bank, const QsaState& st, cudaStream_t cs) {
    const uint64_t bytes = (uint64_t) st.n_pages * sizeof(int32_t);
    DeviceBuffer table, start;
    bool ok = table.alloc(bytes) && start.alloc(sizeof(int32_t));
    for (int s = 0; ok && s < kSessions; ++s) {
        bank.select(s);
        const int32_t first = (int32_t) qsa_state_of(st, s).first_page;
        cudaMemcpy(start.get(), &first, sizeof first, cudaMemcpyHostToDevice);
        kn::kv_page_table_from(table.as<int32_t>(), st.n_pages, start.as<int32_t>(), cs);
        cudaStreamSynchronize(cs);
        ok = host_of(table.get(), bytes) == host_of(st.page_table, bytes);
    }
    check(ok, "a session's page table from its first page");
}

/// The drafter's rows change places alone, and with the state
void test_draft(SessionBank& bank, void* draft) {
    const auto holds = [&](int s) {
        const std::vector<uint8_t> rows = host_of(draft, kDraftBytes);
        return std::all_of(rows.begin(), rows.end(), [&](uint8_t v) { return v == s + 1; });
    };
    bank.select(0);
    for (int s = 0; s < kSessions; ++s) {
        bank.select_draft(s);
        cudaMemset(draft, s + 1, kDraftBytes);
    }
    bool ok = bank.selected() == 0;
    for (const int s : {1, 0, 2}) {
        bank.select_draft(s);
        ok = ok && holds(s) && bank.selected() == 0;
    }
    check(ok, "a session's drafter selected alone");
    bank.select(0);
    check(holds(0), "... and with its state");
}

void test_shape(const ModelGeometry& g, cudaStream_t cs) {
    std::vector<uint8_t> alone[kSessions];   // the scores of a state with no session beside it
    Raw raw[kSessions];
    for (int s = 0; s < kSessions; ++s)
        if (!raw[s].make(g, s)) return check(false, "the indexer's inputs");
    for (int s = 0; s < kSessions; ++s) {
        Host h;
        if (!h.make(g, 1, cs)) return check(false, "a session alone");
        alone[s] = raw[s].scored(*h.kv.back(), g, cs);
    }
    check(!alone[0].empty() && alone[0] != alone[1], "the sessions' inputs score apart");

    Host h;
    SessionBank bank;
    std::string err;
    DeviceBuffer draft;   // a drafter's rows
    if (!draft.alloc(kDraftBytes) || !h.make(g, kSessions, cs) ||
        !bank.init(g, h.ss, {h.kv, {}}, {{}, {{draft.get(), kDraftBytes}}}, kSessions, cs, err))
        return check(false, "the sessions: " + err);
    Session want[kSessions];
    for (int s = 0; s < kSessions; ++s) {
        bank.select(s);
        std::vector<uint8_t> state((size_t) session_ckpt_bytes(g));
        check(session_ckpt_save(h.ss, g, state.data(), cs) && h.ss.ple_prev[0] == -1, "a new session's state is read");
        bool zeros = true;
        for (size_t i = 0; i + 2 * sizeof(int32_t) < state.size(); ++i) zeros = zeros && state[i] == 0;
        check(zeros, "... and is empty");
        const bool grown = qsa_kv_elastic_grow(kCells[s], [] { return (VmmChunk) 0; }, s);
        check(grown && qsa_kv_elastic_cells(s) >= kCells[s] && qsa_kv_elastic_need(kCells[s], s) == 0,
              "session " + std::to_string(s) + " holds its cells");
        for (size_t i = 0; i < state.size(); ++i) state[i] = (uint8_t) (i * 7 + (size_t) s * 31 + 1);
        for (size_t i = 0; i < h.kv.size(); ++i)
            for (const KvArray& a : qsa_kv_arrays(*h.kv[i], g))
                cudaMemset(a.data, (int) (i * 5 + (size_t) s * 67 + 3) & 0xff,
                           (size_t) (kCells[s] * g.n_head_kv) * a.row_bytes);
        check(session_ckpt_load(h.ss, g, state.data(), cs), "session " + std::to_string(s) + " takes a state");
        want[s].state = std::move(state);
        want[s].cells = cells_of(*h.kv.front(), g, kCells[s]);
    }
    for (const int s : {1, 0, 2, 1, 2, 0}) {
        bank.select(s);
        std::vector<uint8_t> state(want[s].state.size());
        const bool saved = session_ckpt_save(h.ss, g, state.data(), cs);
        check(saved && state == want[s].state && cells_of(*h.kv.front(), g, kCells[s]) == want[s].cells,
              "session " + std::to_string(s) + " selected again: its state and cells");
    }
    test_kept(bank, h.ss, g, want, cs);
    test_page_table(bank, *h.kv.front(), cs);
    test_draft(bank, draft.get());
    // the indexer's appends and scores land in, and read, the selected session's rows (its tail and open block's key
    // are part of the state written over here)
    for (const int s : {2, 0, 1}) {
        bank.select(s);
        check(raw[s].scored(*h.kv.back(), g, cs) == alone[s], "session " + std::to_string(s) + "'s block scores");
    }
    for (int s = 0; s < kSessions; ++s) {
        const QsaState of = qsa_state_of(*h.kv.back(), s);
        const auto keys = host_of(qsa_pooled(of, g), (uint64_t) (kRun / g.idx_block * g.idx_key_dim) * sizeof(float));
        want[s].scores = keys;
    }
    check(want[0].scores != want[1].scores && want[1].scores != want[2].scores,
          "each session has pooled keys of its own");
    // session 1's cells given back
    int64_t given = 0;
    qsa_kv_elastic_shrink(0, [&](VmmChunk c) { vmm_chunk_free(c), ++given; }, 1);
    bank.select(0);
    check(given > 0 && qsa_kv_elastic_cells(1) == 0 && cells_of(*h.kv.front(), g, kCells[0]) == want[0].cells,
          "session 1 without cells: session 0's as they were");
}

}   // namespace

int main() {
    std::printf("session_bank_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !vmm_available()) {
        std::printf("no CUDA device with virtual memory management: skipped\n");
        return 77;
    }
    Stream cs;
    if (!cs.create(cudaStreamNonBlocking)) {
        std::printf("FAIL: a stream\n");
        return 1;
    }
    for (int shape = 0; shape < kShapeCount; ++shape) {
        std::printf("%s\n", kShapeTitles[shape]);
        test_shape(kCompiledShapes[shape], cs);
    }
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
