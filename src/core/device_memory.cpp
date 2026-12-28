// src/core/device_memory.cpp - see include/lamina/core/device_memory.hpp.
#include "lamina/core/device_memory.hpp"

#include "lamina/platform/memory.hpp"
#include "lamina/platform/vram_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace lamina::core {

namespace {
#if defined(__linux__)
/// Whether GPU `dev` shares the system's memory: a box can mix an integrated GPU (an APU) with a discrete one
bool integrated(int dev) {
    static std::atomic<int> cache[64];   // 0 unknown, 1 integrated, 2 discrete
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int v = 0;
        c = cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess && v ? 1 : 2;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 1;
}

/// LAMINA_UMA_HEADROOM_GIB: a whole number of GiB, 0..1024; anything else keeps the default 6 (said once)
uint64_t uma_headroom() {
    static const long gib = [] {
        const char* h = std::getenv("LAMINA_UMA_HEADROOM_GIB");
        if (h == nullptr) return 6L;
        char* end = nullptr;
        const long v = std::strtol(h, &end, 10);
        if (end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
        std::fprintf(stderr, "lamina: LAMINA_UMA_HEADROOM_GIB=%s is not a whole number of GiB (0-1024): using 6\n", h);
        return 6L;
    }();
    return (uint64_t) gib << 30;
}

// NVIDIA's DGX Spark Porting Guide (section 5.5, "Memory reporting on UMA systems") recommends the same: not to rely on
// cudaMemGetInfo alone but to count the memory the OS can reclaim.  Swap is not counted here (unlike NVIDIA's reference
// snippet): buffers that push the system into swap would be far slower than smaller ones.
size_t free_by_os(int dev, size_t cuda_free) {
    uint64_t avail = 0;
    return integrated(dev) && platform::available_ram(avail) ? uma_free(cuda_free, avail, uma_headroom()) : cuda_free;
}
#else
size_t free_by_os(int dev, size_t cuda_free) {
    platform::VramReading r;
    return platform::read_vram(dev, r) && r.budget > r.usage ? std::max<size_t>(cuda_free, r.budget - r.usage)
                                                             : cuda_free;
}
#endif
}   // namespace

cudaError_t device_mem_info(size_t* free_b, size_t* total_b) {
    const cudaError_t e = cudaMemGetInfo(free_b, total_b);
    if (e != cudaSuccess) return e;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) *free_b = free_by_os(dev, *free_b);
    // a capped card's free memory less what it lacks of its own (under WDDM another process's allocations do not lower
    // a process's free memory)
    const uint64_t cap = vram_cap_bytes();
    if (cap > 0 && *total_b > cap) {
        const size_t lack = *total_b - (size_t) cap;
        *free_b = *free_b > lack ? *free_b - lack : 0;
        *total_b = (size_t) cap;
    }
    return cudaSuccess;
}

}   // namespace lamina::core
