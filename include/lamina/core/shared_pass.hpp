// include/lamina/core/shared_pass.hpp - a window whose rows are several sessions' (a shared pass): the products and the
// experts take all its rows at once, the parts that read or write a session's cells and states take each session's
// rows in turn, its position and number in device words (lamina/kernels/session_ref.cuh), so that one captured graph
// serves whichever sessions have rows of these numbers.
#pragma once

#include "lamina/core/run_owned.hpp"
#include "lamina/core/token_stage.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace lamina::core {

/// The rows of a shared pass which are one session's: `rows` of them from row `first` on, at its position `pos`
struct SessionRows {
    int session = 0, first = 0, rows = 0;
    int64_t pos = 0;
};

/// A window's rows as the kernels take them: `rows` from row `first` on, the first one's position in a device word,
/// their session's number in another (null: the selected session's)
struct RowSpan {
    int first = 0, rows = 0;
    const int32_t *pos0 = nullptr, *session = nullptr;
};

/// The pass under way on one card, and its graphs
class SharedPass {
public:
    /// For passes of up to `rows` rows
    void alloc(int rows) {
        words_ = dzero<int32_t>(1 + 2 * (size_t) rows);
        stage_.alloc(2 * rows);
    }
    /// A pass begins: the sessions' words to the card on `st` (by send(to, from, bytes) where given)
    void begin(const std::vector<SessionRows>& of, cudaStream_t st) {
        begin(of, st, [&](int32_t* to, const int32_t* from, size_t bytes) {
            LAMINA_CK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, st));
        });
    }
    template <class Send> void begin(const std::vector<SessionRows>& of, cudaStream_t st, Send send) {
        std::vector<int32_t> words;
        for (const SessionRows& r : of) {
            rows_.push_back(r.rows);
            words.insert(words.end(), {(int32_t) r.pos, r.session});
            cells_ = std::max(cells_, r.pos + r.rows);
        }
        stage_.put((int64_t) of.size(), words.data(), (int) words.size(), st,
                   [&](const int32_t* from, size_t bytes) { send(words_, from, bytes); });
    }
    void end() {
        rows_.clear();
        cells_ = 0;
    }
    bool on() const { return !rows_.empty(); }
    /// The most cells a row sees
    int64_t cells() const { return cells_; }
    /// The T rows of the forward under way by session; not a shared pass's: the selected session's, at *pos0
    std::vector<RowSpan> spans(const int32_t* pos0, int T) const {
        if (!on()) return {{0, T, pos0, nullptr}};
        std::vector<RowSpan> out;
        int first = 0;
        for (size_t s = 0; s < rows_.size(); first += rows_[s++])
            out.push_back({first, rows_[s], words_ + 1 + 2 * s, words_ + 2 + 2 * s});
        return out;
    }
    /// The graph of a pass with the sessions' rows of this one (`variant`: what else its kernels depend on)
    cudaGraphExec_t& graph(int variant = 0) { return graphs_[{variant, rows_}]; }

private:
    std::vector<int> rows_;   // each session's
    int64_t cells_ = 0;
    int32_t* words_ = nullptr;   // the sessions' number, then each one's position and its number
    TokenStage stage_;
    std::map<std::pair<int, std::vector<int>>, cudaGraphExec_t> graphs_;
};

}   // namespace lamina::core
