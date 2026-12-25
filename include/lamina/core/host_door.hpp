// include/lamina/core/host_door.hpp - the host's end of a card's door (kernels/ram_experts.hpp): the mapped rows and
// flags over which a captured graph hands the host a layer's rows and takes the CPU's outputs, layer after layer.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/ram_experts.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamina::core {

class HostDoor {
public:
    /// The door of stream `st` on the current card: `rows` rows of n_in floats for the host, `outs` from it.  False:
    /// the pinned RAM was refused
    bool make(size_t rows, size_t outs, int n_in, cudaStream_t st);
    /// What the card's kernels take
    const kernels::RamDoor& card() const { return door_; }
    const float* rows() const { return rows_.h; }
    float* out() const { return out_.h; }

    /// The host waits for the card's next layer, its picks and rows in.  No driver call but the stream's query between
    /// a graph's launch and its last answer: another can wait for the graph, which waits for this thread
    void await_ring();
    /// out() holds that layer's rows (a layer without any is not waited for)
    void answer();
    /// No kernel waits for the host any more: a run that ends on an error
    void open() noexcept;

private:
    void raise(uint32_t number) noexcept;
    Mapped<float> rows_, out_;
    Mapped<uint32_t> flags_;   // rung, then done, a cache line each
    kernels::RamDoor door_;
    cudaStream_t st_ = nullptr;
    uint32_t number_ = 0;   // the last layer's the host has seen or expects
};

}   // namespace lamina::core
