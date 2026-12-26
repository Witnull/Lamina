// src/core/verify_shared.hpp - what a window of several sessions' rows works with (Verifier::run_shared).
//
// A window's graph is captured once for its shares' numbers of rows, whichever sessions they are.  So the parts that
// read a session's cells and states find them through device memory the share writes as the window starts, one set for
// each row a share can begin at: the session's place in the bank (SessionBank::place), a page table of its cells, and
// copies of its small states (the convolutions' histories, the indexers' tails).  The recurrence's states, most of the
// bytes, are read where the bank keeps them.
#pragma once

#include "lamina/core/layer.hpp"
#include "lamina/core/session_bank.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/kernels/exchange.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lamina::core {

struct Verifier::Shared {
    /// A share's words, written by the host as its window starts and as it is committed
    enum Word : int { kPlace, kFirstPage, kStartWords = 4, kCommit = kStartWords };   // (copied by whole 16 bytes)

    bool init(const ModelGeometry& g, const SessionState& ss, const SessionBank& bank, int max_t, void* stream,
              std::string& err);
    /// The device's side of the share whose rows begin at `first`
    int32_t* words(int first) const { return words_.as<int32_t>() + (size_t) first * stride_; }
    int32_t* host_words(int first) const { return staged_.h + (size_t) first * stride_; }
    const int32_t* staged_words(int first) const { return staged_.d + (size_t) first * stride_; }
    int commit_words() const { return stride_ - kCommit; }
    int32_t* pages(int first) const { return pages_.as<int32_t>() + (size_t) first * (size_t) n_pages_; }
    int64_t n_pages() const { return n_pages_; }
    /// Its copy of the small state the selected session has at `dev`
    void* copy_of(int first, const void* dev) const;
    /// The small states between the session's place and the copies
    void copy_states(int first, bool back, void* stream) const;
    lamina::kernels::GdnKeptState kept(int first, float* state) const {
        return {state, (float*) bank_->kept_at(state), (size_t) (bank_->stride() / sizeof(float)),
                words(first) + kPlace};
    }

    /// The windows' graphs by the shares' numbers of rows, the kGraphs used last: a graph takes about 16 MiB of VRAM
    /// and less than half a window's time to capture, and a few numbers of rows make up most windows
    static constexpr size_t kGraphs = 8;
    struct Window {
        GraphExec graph;
        int64_t used = 0;
    };
    std::map<std::vector<int>, Window> windows;
    int64_t runs = 0;
    /// The graph for `rows`, null where it has to be captured: the one unused the longest makes room
    GraphExec& window_of(const std::vector<int>& rows);
    std::vector<GraphExec> commits;   // by a share's first row
    std::vector<WindowShare> last;    // the last window's shares

private:
    struct Small {
        const uint8_t* dev;
        uint64_t bytes, at;
    };
    const SessionBank* bank_ = nullptr;
    std::vector<Small> small_;
    uint64_t copy_bytes_ = 0;
    int n_pieces_ = 0, stride_ = 0;
    int64_t n_pages_ = 0;
    DeviceBuffer pieces_, copies_, pages_, words_;
    Mapped<int32_t> staged_;
};

/// Where the kernels of a window find the states its rows follow: the state in place, or a share's (`shared`, its rows
/// from `first` on)
struct Verifier::RowStates {
    const Shared* shared = nullptr;
    int first = 0;
    float* small(float* state) const { return shared != nullptr ? (float*) shared->copy_of(first, state) : state; }
    QsaState qsa(const QsaState& st) const {
        QsaState of = st;
        if (shared == nullptr) return of;
        of.page_table = shared->pages(first);
        of.idx_tail = small(st.idx_tail);
        of.idx_dead = small(st.idx_dead);
        return of;
    }
};

}   // namespace lamina::core
