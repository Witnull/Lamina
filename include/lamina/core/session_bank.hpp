// include/lamina/core/session_bank.hpp - several sequences on Flash-Next's one SessionState, whose addresses the
// captured graphs hold (--batch): the selected session's state is in it, the others' beside it.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/session.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::core {

/// A session's K/V cells and pooled keys stay where they are, a region of the pools each (qsa_state_select turns the
/// page tables to it).  What folds the whole sequence into a fixed size (a checkpoint's parts) is read by address and
/// changes places at a switch: a hundred MiB on the GPU, well under a millisecond.  A window of several sessions
/// (Verifier::run_shared) reads each one's where it is kept instead (place(), kept_at()), and the drafter's own state
/// is switched alone (select_draft).
class SessionBank {
public:
    /// Device memory a sequence keeps besides the checkpoint's parts (a drafter's rows)
    struct Region {
        void* dev;
        uint64_t bytes;
    };
    /// States that are switched together: every one whose cells are a session's, and the regions
    struct States {
        std::vector<QsaState*> kv;
        std::vector<Region> regions;
    };
    /// `n` sessions on `ss`, zeroed as session_zero leaves one, the first selected; `trunk`: the QSA layers' states,
    /// `draft`: the drafter's.  The switches run on `stream`.
    bool init(const ModelGeometry& g, SessionState& ss, States trunk, States draft, int n, void* stream,
              std::string& err);
    int count() const { return (int) ple_prev_.size(); }
    int selected() const { return trunk_.cur; }
    /// Session `s` into the state and the drafter's, the selected one's kept; nothing may be running on them.  A CUDA
    /// failure throws: the state is then neither's.
    void select(int s);
    /// ... into the drafter's alone
    void select_draft(int s);
    uint64_t vram_bytes() const { return (trunk_.each + draft_.each) * (uint64_t) (count() - 1); }
    /// Where session `s` keeps the region the state has at `dev`
    const void* kept(int s, const void* dev) const;

    /// Session `s`'s place: 0 where it is the selected one, else the p-th beside the state (1 ..)
    int place(int s) const;
    /// Place 1's copy of the region the state has at `dev`, and the bytes from a place to the next
    void* kept_at(const void* dev) const { return trunk_.at(trunk_.room.as<uint8_t>(), dev); }
    uint64_t stride() const { return trunk_.each; }
    /// Session `s`'s last two tokens (SessionState::ple_prev): until the next select()
    int32_t* ple_prev(int s) { return s == trunk_.cur ? ss_->ple_prev : ple_prev_[(size_t) s].data(); }

private:
    struct Group {
        States of;
        DeviceBuffer room;
        uint64_t each = 0;            // a session's regions
        std::vector<uint8_t*> kept;   // a session's place in `room` (null: the current one)
        int cur = 0;
        bool alloc(int n, void* stream, std::string& err);
        /// `dev`'s place among a session's regions kept at `at` (null: none of them)
        void* at(uint8_t* at, const void* dev) const;
        void move(int s, void* stream);
    };
    void settle(const char* what) const;
    SessionState* ss_ = nullptr;
    Group trunk_, draft_;
    std::vector<std::array<int32_t, 2>> ple_prev_ = std::vector<std::array<int32_t, 2>>(1);   // (but the selected
                                                                                              // one's)
    void* stream_ = nullptr;
};

}   // namespace lamina::core
