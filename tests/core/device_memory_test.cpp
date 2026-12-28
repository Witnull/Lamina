// tests/core/device_memory_test.cpp - the free VRAM the engine sizes its buffers by (device_memory.hpp) does not fall
// with the addresses a process has: ranges with nothing mapped, more than a big model's pinned experts and caches take.
// Under Windows, on every GPU whose budget the OS reports; without one: skipped (77).
#include "../check.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/platform/units.hpp"
#include "lamina/platform/vram_budget.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

int main() {
    std::printf("device_memory_test\n");
    constexpr int kRanges = 40;
    constexpr uint64_t kRange = 4ull << 30, kNoise = 256ull << 20;   // (another program's use may move meanwhile)
    int devices = 0, seen = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
    for (int dev = 0; dev < devices; ++dev) {
        const lamina::core::OnDevice on(dev);
        lamina::platform::VramReading r;
        if (!on.ok || !lamina::core::vmm_available() || !lamina::platform::read_vram(dev, r)) continue;
        size_t before = 0, after = 0, total = 0;
        check(lamina::core::device_mem_info(&before, &total) == cudaSuccess, "the free VRAM is read");
        std::vector<std::unique_ptr<lamina::core::VmmRange>> ranges;
        for (int i = 0; i < kRanges; ++i) {
            ranges.push_back(std::make_unique<lamina::core::VmmRange>());
            if (!ranges.back()->reserve(kRange)) break;
        }
        const bool read = lamina::core::device_mem_info(&after, &total) == cudaSuccess;
        check(read && after + kNoise >= before, "GPU " + std::to_string(dev) + ": " + std::to_string(before >> 20) +
                                                    " MiB free, " + std::to_string(after >> 20) +
                                                    " with 160 GiB of addresses reserved");
        ++seen;
    }
    if (seen == 0) {
        std::printf("no GPU whose VRAM budget the OS reports: skipped\n");
        return 77;
    }
    return finish();
}
