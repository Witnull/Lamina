// src/platform/vram_budget.cpp - see include/lamina/platform/vram_budget.hpp.
#include "lamina/platform/vram_budget.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>

#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

#include <cuda_runtime.h>
#endif

namespace lamina::platform {

#if defined(_WIN32)

namespace {
/// The adapter of CUDA device `device`, by its LUID (null: none; a TCC card has no LUID)
IDXGIAdapter3* find_adapter(int device) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess || p.luidDeviceNodeMask == 0) {
        (void) cudaGetLastError();
        return nullptr;
    }
    LUID luid;
    static_assert(sizeof luid == sizeof p.luid);
    std::memcpy(&luid, p.luid, sizeof luid);
    IDXGIFactory4* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&f)))) return nullptr;
    IDXGIAdapter3* a = nullptr;
    const HRESULT hr = f->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a));
    f->Release();
    return SUCCEEDED(hr) ? a : nullptr;
}

/// find_adapter, asked once a device and kept as long as the process
IDXGIAdapter3* adapter_of(int device) {
    static std::mutex mu;
    static std::map<int, IDXGIAdapter3*> found;
    const std::lock_guard<std::mutex> lk(mu);
    const auto at = found.find(device);
    return at != found.end() ? at->second : found.emplace(device, find_adapter(device)).first->second;
}
}   // namespace

bool read_vram(int device, VramReading& r) {
    IDXGIAdapter3* const a = adapter_of(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (a == nullptr || FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) || info.Budget == 0)
        return false;
    r.budget = info.Budget;
    r.usage = info.CurrentUsage;
    return true;
}

VramBudget::~VramBudget() {
    if (stream_ != nullptr) (void) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (word_ != nullptr) (void) cudaFree(word_);
}

bool VramBudget::open(int device) {
    if (is_open()) return true;
    VramReading r;
    cudaStream_t s = nullptr;
    if (!read_vram(device, r)) return false;
    if (cudaMalloc(&word_, sizeof(uint32_t)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        if (word_ != nullptr) (void) cudaFree(word_);
        word_ = nullptr;
        return false;
    }
    device_ = device;
    stream_ = s;
    return true;
}

bool VramBudget::read(VramReading& r) const { return is_open() && read_vram(device_, r); }

bool VramBudget::read_settled(VramReading& r) const {
    if (!is_open()) return false;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    if (cudaMemsetAsync(word_, 0, sizeof(uint32_t), s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        return read(r);
    }
    const bool slow = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() >= kVramSlowWriteMs;
    bool ok = read(r);
    for (int waited = 0; ok && slow && r.usage <= r.budget && waited < kVramSettleMs; waited += kVramSettleStepMs) {
        std::this_thread::sleep_for(std::chrono::milliseconds(kVramSettleStepMs));
        ok = read(r);
    }
    return ok;
}

#else

bool read_vram(int, VramReading&) { return false; }

VramBudget::~VramBudget() = default;

bool VramBudget::open(int) { return false; }

bool VramBudget::read(VramReading&) const { return false; }

bool VramBudget::read_settled(VramReading&) const { return false; }

#endif

}   // namespace lamina::platform
