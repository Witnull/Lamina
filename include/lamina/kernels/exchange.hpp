// include/lamina/kernels/exchange.hpp - two regions of device memory exchanged in place, and a kept session's regions
// copied out and back.
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// The `bytes` at `a` and at `b` exchanged on `stream`: both on 16-byte boundaries, whole 16 bytes, not overlapping.
void exchange(void* a, void* b, uint64_t bytes, void* stream);

/// A piece of what core::SessionBank keeps a session: at `selected` for the selected one, at `kept` for the one in the
/// first place beside it (the next place's `stride` bytes on), and `at` bytes into a copy of the pieces.
constexpr uint32_t kKeptPiece = 4096;
struct KeptPiece {
    void *selected, *kept;
    uint32_t at, bytes;   // (whole 16 bytes, kKeptPiece at most)
};
/// The `n` pieces (device memory) of the session in place *place (0: the selected one) into `copy`, or `back`
void kept_copy(const KeptPiece* pieces, int n, uint64_t stride, const int32_t* place, void* copy, bool back,
               void* stream);

}   // namespace lamina::kernels
