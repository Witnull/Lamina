// The weights lent to the image encoder (core/weight_loan.hpp) on a GPU: what the borrower writes over them is gone
// after the loan, every loan alike; the weights that move after the load are never lent.
#include "lamina/core/run_owned.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/core/weight_loan.hpp"

#include "../server/check.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int kSkipped = 77;   // ctest's SKIP_RETURN_CODE
constexpr uint64_t kStill = 5 << 20, kMoving = 3 << 20;

std::vector<uint32_t> read(const uint8_t* at, uint64_t bytes) {
    std::vector<uint32_t> h((size_t) (bytes / sizeof(uint32_t)));
    LAMINA_CK(cudaMemcpy(h.data(), at, (size_t) bytes, cudaMemcpyDeviceToHost));
    return h;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !lamina::core::vmm_available()) return kSkipped;
    lamina::core::WeightArena arena;
    std::vector<uint32_t> values((size_t) (kStill / sizeof(uint32_t)));
    std::iota(values.begin(), values.end(), 1u);
    const uint8_t* const weights = arena.copy(values.data(), kStill);
    CHECK(arena.still(0).at == weights && arena.still(0).bytes == kStill);
    arena.moving();
    const uint8_t* const experts = arena.copy(values.data(), kMoving);
    CHECK(arena.still(0).bytes == kStill);   // (what came after moving() is not lent)
    CHECK(arena.still(1).bytes == 0);

    lamina::core::WeightLoan loan;
    std::string why;
    CHECK(loan.take(arena, 0, kStill + 1, why) == nullptr && !why.empty() && !loan.out());
    for (const uint64_t bytes : {kStill / 2, kStill, kStill / 4}) {   // (a larger one than the copy, a smaller one)
        uint8_t* const at = loan.take(arena, 0, bytes, why);
        CHECK(at == weights && loan.out());
        LAMINA_CK(cudaMemset(at, 0xff, (size_t) bytes));
        loan.give_back();
        CHECK(!loan.out() && read(weights, kStill) == values);
    }
    CHECK(read(experts, kMoving) == std::vector<uint32_t>(values.begin(), values.begin() + kMoving / sizeof(uint32_t)));
    std::printf("weight_loan_test: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails != 0;
}
