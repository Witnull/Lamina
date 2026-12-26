// include/lamina/program/encoder_loan.hpp - the VRAM the server's image encoder borrows of the engines without an
// expert cache to lend from (Qwen3.6, Qwen3.8-27B, Gemma 4, Mistral 5 Nano).
#pragma once

#include "lamina/core/warm_up.hpp"
#include "lamina/core/weight_loan.hpp"
#include "lamina/program/serve_io.hpp"

#include <functional>
#include <string>
#include <vector>

namespace lamina::program {

/// Before a request, while a loan is out: its UNLEND waited for, `window`'s decode windows run meanwhile (false: none
/// ran).  True: the line came and is taken, unanswered; false: it did not in kLoanWaitMs, or the input ended, and the
/// engine takes the loan back.
constexpr double kLoanWaitMs = 300000.0;
bool await_unlend(ServeInput& in, const std::function<bool()>& window);

/// The encoder runs in this process and, where its config section says "lend", holds no VRAM between pictures: for a
/// new one it asks for memory on its card, loads its weights there, encodes and gives it back (LEND <device> <bytes> ->
/// LENT or ERR; UNLEND -> UNLENT).  The loan is VRAM the card has free, or a part of the engine's weights
/// (core::WeightLoan), and then no window runs until it is back.  It is made between requests, between the batch
/// slots' windows and between the windows of a request on the control lines; a request that comes while it is out
/// waits.
class EncoderLoan {
public:
    /// Of an engine with `weights` on the GPUs `devs`; `warm`: its warm-up, or null
    EncoderLoan(const core::WeightArena& weights, std::vector<int> devs, core::WarmUp* warm)
        : weights_(weights), devs_(std::move(devs)), warm_(warm) {}
    /// A LEND line, answered
    void lend(const std::string& line);
    /// UNLEND's work: the loan back in the engine's hands (none out: nothing)
    void back();
    /// The LEND and UNLEND lines next in the queue (the slots' BSTOPs apart), answered: between a request's windows
    void poll(ServeInput& in);
    /// Before a request: its loan waited for, `window`'s decode windows run meanwhile where they can (false: no slot
    /// decodes).  One that does not come back in kLoanWaitMs is taken back.
    void await(ServeInput& in, const std::function<bool()>& window);
    /// Before a window: the engine's weights waited for where they are out
    void await_weights(ServeInput& in) {
        if (part_.out()) await(in, [] { return false; });
    }

private:
    bool out() const { return free_ != nullptr || part_.out(); }
    void* take(int dev, uint64_t bytes, std::string& words, std::string& why);
    void answer_unlend();

    const core::WeightArena& weights_;
    std::vector<int> devs_;
    core::WarmUp* warm_;
    void* free_ = nullptr;   // a loan of free VRAM ...
    int free_dev_ = 0;
    core::WeightLoan part_;   // ... or of the weights
};

}   // namespace lamina::program
