// include/lamina/core/pass_hand.hpp - the rows a card hands to the next one of a layer split whose cards work on
// several passes at once: through pinned memory by kernels, since a copy that waits for another card holds up every
// later copy of its card, the other passes' too.
#pragma once

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/expert_exchange.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/expert_exchange.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace lamina::core {

class PassHand {
public:
    /// From card `from` to card `to`: passes of up to `rows` rows of `n` floats, up to `places` of them sent before the
    /// first one's receive is queued
    void start(int from, int to, int n, int rows, int places) {
        n_ = n;
        places_.resize((size_t) places);
        for (Place& p : places_) {
            map_pinned(p.rows, (size_t) rows * n);
            const auto event_on = [](int dev) {
                const OnDevice on(dev);
                return event_new();
            };
            p.sent = event_on(from);
            p.got = event_on(to);
        }
    }
    /// A pass's T rows out, behind the work of the first card's `st`
    void send(const float* rows, int T, cudaStream_t st) {
        const Place& p = places_[sent_++ % places_.size()];
        LAMINA_CK(cudaStreamWaitEvent(st, p.got, 0));
        lamina::kernels::exchange_copy(p.rows.d, rows, bytes(T), st);
        mark_sent(p.sent, st);
    }
    /// ... in, on the second's `st`: the passes in the order they were sent
    void receive(float* rows, int T, cudaStream_t st) {
        const Place& p = places_[received_++ % places_.size()];
        LAMINA_CK(cudaStreamWaitEvent(st, p.sent, 0));
        lamina::kernels::exchange_copy(rows, p.rows.d, bytes(T), st);
        mark_sent(p.got, st);
    }

private:
    struct Place {
        Mapped<float> rows;
        cudaEvent_t sent = nullptr, got = nullptr;   // the first card's: the rows are out; the second's: they are in
    };
    size_t bytes(int T) const { return (size_t) T * (size_t) n_ * sizeof(float); }

    std::vector<Place> places_;
    size_t sent_ = 0, received_ = 0;
    int n_ = 0;
};

}   // namespace lamina::core
