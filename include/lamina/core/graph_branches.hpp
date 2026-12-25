// include/lamina/core/graph_branches.hpp - parts of a captured graph that run at once: each reads what its stream had
// queued at the fork and nothing of the others, so the card starts one while another's last blocks still run.  Outside
// a capture a part's branch is the stream itself, and the parts run in turn.
#pragma once

#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdlib>

namespace lamina::core {

/// `st` another stream while it lives: what a method queues on its engine's stream goes there
class OnStream {
public:
    OnStream(cudaStream_t& st, cudaStream_t on) : st_(st), was_(st) { st_ = on; }
    ~OnStream() { st_ = was_; }
    OnStream(const OnStream&) = delete;
    OnStream& operator=(const OnStream&) = delete;

private:
    cudaStream_t& st_;
    cudaStream_t was_;
};

class GraphBranches {
public:
    static constexpr int kMost = 8;    ///< open at once: a part past them runs on the stream it forks from
    static constexpr int kNone = -1;   ///< no branch: that stream

    /// The branches' streams and events on the current device; without them every part runs in turn
    void start() {
        const char* e = std::getenv("LAMINA_GRAPH_BRANCHES");
        if (e != nullptr && e[0] == '0') return;
        for (Branch& b : branches_) b = {stream_new(), event_new()};
    }
    /// A branch from what `st` has queued so far, open until its join
    int fork(cudaStream_t st) {
        if (!capturing(st)) return kNone;
        for (int i = 0; i < kMost; ++i) {
            Branch& b = branches_[(size_t) i];
            if (b.st == nullptr || b.open) continue;
            LAMINA_CK(cudaEventRecord(b.ev, st));
            LAMINA_CK(cudaStreamWaitEvent(b.st, b.ev, 0));
            b.open = true;
            return i;
        }
        return kNone;
    }
    /// The stream a part forked from `st` goes on
    cudaStream_t stream(int branch, cudaStream_t st) const {
        return branch == kNone ? st : branches_[(size_t) branch].st;
    }
    /// What `st` queues from here on waits for the branch
    void join(int branch, cudaStream_t st) {
        if (branch == kNone) return;
        Branch& b = branches_[(size_t) branch];
        LAMINA_CK(cudaEventRecord(b.ev, b.st));
        LAMINA_CK(cudaStreamWaitEvent(st, b.ev, 0));
        b.open = false;
    }
    /// part() on a branch, `st` that one's stream meanwhile: the branch, for join() (kNone: part() has yet to run)
    template <class Part> int launch(cudaStream_t& st, Part&& part) {
        const int b = fork(st);
        if (b == kNone) return kNone;
        const OnStream on(st, stream(b, st));
        part();
        return b;
    }
    /// part(i, stream) for i < n at once, the last on `st`
    template <class Part> void each(cudaStream_t st, int n, Part&& part) {
        std::array<int, kMost> at{};
        int forked = 0;
        for (int i = 0; i < n; ++i) {
            const int b = i + 1 < n ? fork(st) : kNone;
            part(i, stream(b, st));
            if (b != kNone) at[(size_t) forked++] = b;
        }
        for (int i = 0; i < forked; ++i) join(at[(size_t) i], st);
    }

private:
    struct Branch {
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        bool open = false;
    };
    static bool capturing(cudaStream_t st) {
        cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
        LAMINA_CK(cudaStreamIsCapturing(st, &s));
        return s == cudaStreamCaptureStatusActive;
    }
    std::array<Branch, kMost> branches_;
};

}   // namespace lamina::core
