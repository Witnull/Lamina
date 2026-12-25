// src/core/host_door.cpp - the host's end of a card's door (the header)
#include "lamina/core/host_door.hpp"

#include "lamina/core/run_owned.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include <cstdio>

namespace lamina::core {
namespace {

/// A line of the CPU's cache, which the card's flag and the host's do not share
constexpr size_t kFlagWords = 64 / sizeof(uint32_t);
constexpr unsigned kSpinsAQuery = 1u << 14;
constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;

uint32_t load(const uint32_t* p) { return *(const volatile uint32_t*) p; }

}   // namespace

bool HostDoor::make(size_t rows, size_t outs, int n_in, cudaStream_t st) {
    const size_t row = (size_t) n_in * sizeof(float);
    if (!rows_.alloc(rows * row, kMapped) || !out_.alloc(outs * row, kMapped) ||
        !flags_.alloc(2 * kFlagWords * sizeof(uint32_t), kMapped))
        return false;
    st_ = st;
    door_ = {rows_.d, out_.d, flags_.d, flags_.d + kFlagWords, dzero<uint32_t>(1)};
    return true;
}

void HostDoor::await_ring() {
    const uint32_t* const rung = flags_.h;
    const uint32_t n = ++number_;
    const auto in = [&] { return (int32_t) (load(rung) - n) >= 0; };
    (void) cudaStreamQuery(st_);   // (submitted now, not at the next call into the driver)
    for (unsigned spins = 1; !in(); ++spins) {
        lamina::platform::cpu_relax();
        if (spins % kSpinsAQuery != 0) continue;
        const cudaError_t q = cudaStreamQuery(st_);   // (a stream that stopped says why: no wait without an end)
        if (q == cudaErrorNotReady) {
            (void) cudaGetLastError();
            continue;
        }
        LAMINA_CK(q);
        if (in()) break;
        std::fprintf(stderr, "lamina: a layer's picks did not reach the host\n");
        throw Fatal{1};
    }
    lamina::platform::device_load_fence();   // (what the card wrote before the ring)
}

void HostDoor::raise(uint32_t number) noexcept {
    lamina::platform::device_store_fence();   // (the outputs before the answer)
    *(volatile uint32_t*) (flags_.h + kFlagWords) = number;
}

void HostDoor::answer() { raise(number_); }

void HostDoor::open() noexcept {
    if (flags_.h == nullptr) return;
    raise(number_ + kernels::kDoorOpen);
    lamina::platform::device_store_fence();
}

}   // namespace lamina::core
