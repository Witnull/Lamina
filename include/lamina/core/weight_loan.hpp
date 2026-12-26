// include/lamina/core/weight_loan.hpp - a card's weights lent for a while: what the server's image encoder borrows for
// a new picture where the engine has no expert cache whose slots it could lend and the card no VRAM free.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/weight_arena.hpp"

#include <cstdint>
#include <map>
#include <string>

namespace lamina::core {

/// What the encoder takes of its card beside a loan: its kernels' images, MMQ's buffers
inline constexpr uint64_t kLoanBeside = (uint64_t) 64 << 20;
/// The VRAM `dev` keeps free past its reserve for the loan asked of it (gpu_loan_ask; 0: none asked): what the encoder
/// takes beside it, and the loan itself where the weights are in no one range to lend from (vmm_available)
uint64_t loan_keep(int dev);

/// The start of a card's weights (WeightArena::still), copied into pinned RAM at the first loan and copied back at each
/// loan's end.  While one is out no kernel may read the card's weights: the engine runs none.
class WeightLoan {
public:
    /// `bytes` of `dev`'s weights once the card's work is done; null with why where they are fewer or the RAM is
    /// refused
    uint8_t* take(const WeightArena& weights, int dev, uint64_t bytes, std::string& why);
    /// The weights back in their place, the borrower's work done first
    void give_back();
    bool out() const { return at_ != nullptr; }

private:
    struct Copy {
        HostAlloc ram;
        uint64_t bytes = 0;
    };
    std::map<int, Copy> copies_;   // by device
    uint8_t* at_ = nullptr;        // the loan that is out
    uint64_t bytes_ = 0;
    int dev_ = 0;
};

}   // namespace lamina::core
