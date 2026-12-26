// src/program/encoder_loan.cpp - see include/lamina/program/encoder_loan.hpp.
#include "lamina/program/encoder_loan.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace lamina::program {

namespace {
std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }
}   // namespace

void* EncoderLoan::take(int dev, uint64_t bytes, std::string& words, std::string& why) {
    if (std::find(devs_.begin(), devs_.end(), dev) == devs_.end()) {
        why = "the engine has no weights on GPU " + std::to_string(dev);
        return nullptr;
    }
    const core::OnDevice on(dev);
    // asked of the driver first: an allocation past the free memory does not fail under WDDM, it pages
    size_t fr = 0, total = 0;
    LAMINA_CK(core::device_mem_info(&fr, &total));
    if (fr >= bytes + core::kLoanBeside) {
        if (core::dmalloc(&free_, (size_t) bytes) == cudaSuccess) {
            free_dev_ = dev;
            words = "VRAM the engine leaves free (" + mib(fr) + " now)";
            return free_;
        }
        (void) cudaGetLastError();
        free_ = nullptr;
    }
    const core::WarmUp::Pause pause(warm_);   // (the device's sync would wait for its rest)
    words = "a part of the engine's weights";
    return part_.take(weights_, dev, bytes, why);
}

void EncoderLoan::lend(const std::string& line) {
    long long dev = -1;
    unsigned long long bytes = 0;
    std::string words, why = lend_refusal(line, serve_io().in_process, out(), dev, bytes);
    void* const at = why.empty() ? take((int) dev, bytes, words, why) : nullptr;
    if (at != nullptr) print_lent(at, bytes, 0, 0, words);
    else print_no_loan(why);
}

void EncoderLoan::back() {
    if (!out()) return;
    const core::WarmUp::Pause pause(warm_);
    part_.give_back();
    if (free_ == nullptr) return;
    const core::OnDevice on(free_dev_);
    LAMINA_CK(cudaDeviceSynchronize());   // (the encoder's last kernels)
    LAMINA_CK(core::dfree(std::exchange(free_, nullptr)));
}

void EncoderLoan::answer_unlend() {
    back();
    print_unlent();
}

void EncoderLoan::poll(ServeInput& in) {
    for (;;) {
        std::string line;
        in.locked([&](auto& q) {
            auto it = q.lines.begin();
            while (it != q.lines.end() && proto::has_fields(it->text, proto::kBStop)) ++it;
            if (it == q.lines.end() || !(it->text == proto::kUnlend || proto::has_fields(it->text, proto::kLend)))
                return;
            line = std::move(it->text);
            q.lines.erase(it);
        });
        if (line.empty()) return;
        if (line == proto::kUnlend) answer_unlend();
        else lend(line);
    }
}

bool await_unlend(ServeInput& in, const std::function<bool()>& window) {
    constexpr int kPollMs = 20;
    const auto t0 = std::chrono::steady_clock::now();
    bool came = false, over = false;
    while (!came && !over) {
        const bool ran = window();
        in.locked([&](auto& q) {
            const auto find = [&] {
                return std::find_if(q.lines.begin(), q.lines.end(),
                                    [](const auto& x) { return x.text == proto::kUnlend; });
            };
            auto it = find();
            if (it == q.lines.end() && !ran && !q.eof) {
                q.wait_for(std::chrono::milliseconds(kPollMs));
                it = find();
            }
            came = it != q.lines.end();
            if (came) q.lines.erase(it);
            else over = q.eof || core::ms_since(t0) > kLoanWaitMs;
        });
    }
    std::fprintf(stderr, "lamina serve: the engine waited %.0f ms for the image encoder's loan%s\n", core::ms_since(t0),
                 came ? "" : ", which did not come back: taken back");
    return came;
}

void EncoderLoan::await(ServeInput& in, const std::function<bool()>& window) {
    if (!out()) return;
    if (await_unlend(in, [&] { return !part_.out() && window(); })) answer_unlend();
    else back();
}

}   // namespace lamina::program
