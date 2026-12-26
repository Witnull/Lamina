// src/core/weight_loan.cpp - see include/lamina/core/weight_loan.hpp.
#include "lamina/core/weight_loan.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/vmm.hpp"

#include <cuda_runtime.h>

namespace lamina::core {

uint64_t loan_keep(int dev) {
    const uint64_t asked = gpu_loan_asked(dev);
    if (asked == 0) return 0;
    return kLoanBeside + (vmm_available() ? 0 : asked);
}

uint8_t* WeightLoan::take(const WeightArena& weights, int dev, uint64_t bytes, std::string& why) {
    const WeightArena::Still s = weights.still(dev);
    if (s.bytes < bytes) {
        why = "the weights of GPU " + std::to_string(dev) + " that stay in place take " +
              std::to_string(s.bytes >> 20) + " MiB, " + std::to_string(bytes >> 20) + " needed";
        return nullptr;
    }
    const OnDevice on(dev);
    LAMINA_CK(cudaDeviceSynchronize());   // (no kernel reads them any more)
    Copy& c = copies_[dev];
    if (c.bytes < bytes) {
        c.bytes = 0;
        if (!c.ram.alloc((size_t) bytes, cudaHostAllocDefault)) {
            why = std::to_string(bytes >> 20) + " MiB of pinned RAM for the weights' copy were refused";
            return nullptr;
        }
        LAMINA_CK(cudaMemcpy(c.ram.get(), s.at, (size_t) bytes, cudaMemcpyDeviceToHost));
        c.bytes = bytes;
    }
    dev_ = dev;
    bytes_ = bytes;
    return at_ = s.at;
}

void WeightLoan::give_back() {
    if (at_ == nullptr) return;
    const OnDevice on(dev_);
    LAMINA_CK(cudaDeviceSynchronize());
    LAMINA_CK(cudaMemcpy(at_, copies_[dev_].ram.get(), (size_t) bytes_, cudaMemcpyHostToDevice));
    at_ = nullptr;
}

}   // namespace lamina::core
