// include/lamina/core/session_bank.hpp - several sequences on Flash-Next's one SessionState, whose addresses the
// captured graphs hold (--batch): the selected session's state is in it, the others' beside it.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/session.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::core {

/// A session's K/V cells and pooled keys stay where they are, a region of the pools each (qsa_state_select turns the
/// page tables to it).  What folds the whole sequence into a fixed size (a checkpoint's parts) is read by address and
/// changes places at a switch: a hundred MiB on the GPU, well under a millisecond.
class SessionBank {
public:
    /// Device memory a sequence keeps besides the checkpoint's parts (a drafter's rows)
    struct Region {
        void* dev;
        uint64_t bytes;
    };
    /// `n` sessions on `ss`, zeroed as session_zero leaves one, the first selected; `kv`: every state whose cells are
    /// a session's (the QSA layers and the draft layer).  The switches run on `stream`.
    bool init(const ModelGeometry& g, SessionState& ss, std::vector<QsaState*> kv, const std::vector<Region>& more,
              int n, void* stream, std::string& err);
    int count() const { return (int) kept_.size(); }
    int selected() const { return cur_; }
    /// Session `s` into the state, the selected one's kept; nothing may be running on it.  A CUDA failure throws: the
    /// state is then neither's.
    void select(int s);
    uint64_t vram_bytes() const { return vram_; }
    /// Where session `s`, not the selected one, keeps the region the state has at `dev`
    const void* kept(int s, const void* dev) const;

private:
    /// A session out of the state: its parts at `at` (null: the selected one), its token window
    struct Kept {
        uint8_t* at = nullptr;
        int32_t ple_prev[2] = {-1, -1};
    };
    SessionState* ss_ = nullptr;
    std::vector<QsaState*> kv_;
    std::vector<Region> parts_;
    std::vector<Kept> kept_{1};
    DeviceBuffer room_;
    void* stream_ = nullptr;
    uint64_t vram_ = 0;
    int cur_ = 0;
};

}   // namespace lamina::core
