// src/core/verify_shared.cpp - windows of several sessions' rows (verify_shared.hpp): their states' copies, a share's
// commit and its rows for the drafter.  The windows themselves are verify.cpp's.
#include "verify_shared.hpp"

#include "lamina/core/graph_capture.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace lamina::core {
using namespace lamina::kernels;

bool Verifier::Shared::init(const ModelGeometry& g, const SessionState& ss, const SessionBank& bank, int max_t,
                            void* stream, std::string& err) {
    bank_ = &bank;
    const QsaShapes s = qsa_shapes(g);
    const auto add = [&](const float* dev, uint64_t floats) {
        const uint64_t bytes = floats * sizeof(float);
        small_.push_back({(const uint8_t*) dev, bytes, copy_bytes_});
        copy_bytes_ += bytes;
    };
    for (int64_t i = 0; i < g.n_gdn_layers(); ++i) {
        const auto [state, conv] = gdn_layer_state(ss, g, i);
        add(conv, gdn_state_floats(g) - (uint64_t) (conv - state));
    }
    for (int64_t i = 0; i < g.n_qsa_layers(); ++i) {
        add(ss.qsa_states[i].idx_tail, (uint64_t) ((s.idx_block - 1) * s.idx_dim));
        add(ss.qsa_states[i].idx_dead, (uint64_t) s.idx_dim);
    }
    if (ss.ple.ready()) add(ss.ple.hist, (uint64_t) (NG_HIST * g.hc_dim()));

    std::vector<KeptPiece> pieces;
    for (const Small& p : small_)
        for (uint64_t o = 0; o < p.bytes; o += kKeptPiece)
            pieces.push_back({(void*) (p.dev + o), (uint8_t*) bank.kept_at(p.dev) + o, (uint32_t) (p.at + o),
                              (uint32_t) std::min<uint64_t>(kKeptPiece, p.bytes - o)});
    n_pieces_ = (int) pieces.size();
    n_pages_ = ss.qsa_states[0].n_pages;
    stride_ = (kCommit + 2 + max_t + 3) & ~3;
    commits.resize((size_t) max_t);
    const size_t words = (size_t) max_t * (size_t) stride_ * sizeof(int32_t);
    if (!pieces_.alloc(pieces.size() * sizeof(KeptPiece)) || !copies_.alloc((size_t) max_t * copy_bytes_) ||
        !pages_.alloc((size_t) max_t * (size_t) n_pages_ * sizeof(int32_t)) || !words_.alloc(words) ||
        !staged_.alloc(words)) {
        err = "verify: the shared windows' buffers do not fit";
        return false;
    }
    if (cudaMemcpyAsync(pieces_.get(), pieces.data(), pieces.size() * sizeof(KeptPiece), cudaMemcpyHostToDevice,
                        (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        err = "verify: the shared windows' states could not be listed";
        return false;
    }
    std::fprintf(stderr, "lamina verify: windows shared by %d sessions, %.1f MiB of device buffers\n", bank.count(),
                 (double) ((uint64_t) max_t * (copy_bytes_ + (uint64_t) n_pages_ * sizeof(int32_t))) / kMiB);
    return true;
}

GraphExec& Verifier::Shared::window_of(const std::vector<int>& rows) {
    if (windows.find(rows) == windows.end() && windows.size() >= kGraphs)
        windows.erase(std::min_element(windows.begin(), windows.end(),
                                       [](const auto& a, const auto& b) { return a.second.used < b.second.used; }));
    Window& w = windows[rows];
    w.used = ++runs;
    return w.graph;
}

void* Verifier::Shared::copy_of(int first, const void* dev) const {
    for (const Small& p : small_)
        if (p.dev == dev) return copies_.as<uint8_t>() + (uint64_t) first * copy_bytes_ + p.at;
    throw std::logic_error("verify: a state the shared windows hold no copy of");
}

void Verifier::Shared::copy_states(int first, bool back, void* stream) const {
    kept_copy(pieces_.as<KeptPiece>(), n_pieces_, bank_->stride(), words(first) + kPlace,
              copies_.as<uint8_t>() + (uint64_t) first * copy_bytes_, back, stream);
}

// several sessions whose cells lie alike in every layer's pools (one page table names a session's)
bool Verifier::make_shared(std::string& err) {
    if (bank_ == nullptr || bank_->count() < 2 || split_ || profile_) return true;
    const QsaState* const st = ss_->qsa_states;
    const int64_t apart = qsa_state_of(st[0], 1).first_page;
    for (int64_t i = 1; i < g_->n_qsa_layers(); ++i)
        if (qsa_state_of(st[i], 1).first_page != apart || st[i].n_pages != st[0].n_pages) return true;
    auto made = std::make_unique<Shared>();
    if (!made->init(*g_, *ss_, *bank_, max_t_, cs_, err)) return false;
    joined_ = std::move(made);
    return true;
}

// the commit of the share whose rows begin at `first`: its states as they were before the window, then the kept rows
bool Verifier::shared_commit_graph(int first, std::string& err) {
    GraphExec& x = joined_->commits[(size_t) first];
    if (x != nullptr) return true;
    const Shared& sh = *joined_;
    const auto record = [&] {
        int32_t* const words = sh.words(first) + Shared::kCommit;
        copy_from_mapped(words, sh.staged_words(first) + Shared::kCommit, sh.commit_words(), cs_);
        sh.copy_states(first, false, cs_);
        record_commit({&sh, first}, words);
        sh.copy_states(first, true, cs_);
        return true;
    };
    const std::string row = std::to_string(first);
    return capture_graph(cs_, x, "verify: the commit from row " + row, err, record, "verify_commit_" + row);
}

bool Verifier::commit_shared(int i, int n_keep, std::string& err) {
    const WindowShare& of = joined_->last.at((size_t) i);
    if (!can_commit(n_keep, of.rows, err) || !shared_commit_graph(of.first, err)) return false;
    commit_words(joined_->host_words(of.first) + Shared::kCommit, n_keep, of.pos0);
    if (!launch_commit(joined_->commits[(size_t) of.first], err)) return false;
    keep_tokens(bank_->ple_prev(of.session), last_tokens_ + of.first, n_keep);
    return true;
}

// (on the copies' stream: the drafter reads the rows, none of which the commits under way touch)
bool Verifier::rows_to_front(int first, int n, std::string& err) {
    if (first == 0) return true;
    const auto front = [&](float* rows, int64_t width) {
        return rows == nullptr ||
               cudaMemcpyAsync(rows, rows + (size_t) (first * width), (size_t) (n * width) * sizeof(float),
                               cudaMemcpyDeviceToDevice, copy_) == cudaSuccess;
    };
    if (n <= first && front(R_, d_.HC * d_.N) && front(taps_, n_taps_ * d_.N) &&
        cudaStreamSynchronize(copy_) == cudaSuccess)
        return true;
    err = "verify: a share's rows could not be handed to the drafter";
    return false;
}

}   // namespace lamina::core
