// include/lamina/kernels/exchange.hpp - two regions of device memory exchanged in place.
#pragma once

#include <cstdint>

namespace lamina::kernels {

/// The `bytes` at `a` and at `b` exchanged on `stream`: both on 16-byte boundaries, whole 16 bytes, not overlapping.
void exchange(void* a, void* b, uint64_t bytes, void* stream);

}   // namespace lamina::kernels
