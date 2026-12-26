// src/core/session_bank.cpp - several sequences on one SessionState (session_bank.hpp).
#include "lamina/core/session_bank.hpp"

#include "lamina/kernels/exchange.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace lamina::core {

bool SessionBank::init(const ModelGeometry& g, SessionState& ss, std::vector<QsaState*> kv,
                       const std::vector<Region>& more, int n, void* stream, std::string& err) {
    ss_ = &ss;
    kv_ = std::move(kv);
    stream_ = stream;
    kept_.assign((size_t) std::max(n, 1), Kept{});
    if (n < 2) return true;
    parts_.clear();
    const auto add = [&](void* dev, uint64_t bytes) {   // (the layers' states follow each other: one part)
        if (!parts_.empty() && (uint8_t*) parts_.back().dev + parts_.back().bytes == (uint8_t*) dev)
            parts_.back().bytes += bytes;
        else parts_.push_back({dev, bytes});
    };
    for (const CkptPart& p : session_ckpt_parts(ss, g, 0, g.n_layers, 0)) add(p.dev, p.bytes);
    for (const Region& r : more) add(r.dev, r.bytes);
    uint64_t each = 0;
    for (const Region& p : parts_) each += p.bytes;
    vram_ = each * (uint64_t) (n - 1);
    if (!room_.alloc(vram_)) {
        err = "no VRAM for " + std::to_string(n) + " sessions' states (" + std::to_string(vram_ >> 20) + " MiB)";
        return false;
    }
    cudaMemsetAsync(room_.get(), 0, vram_, (cudaStream_t) stream_);
    if (const cudaError_t e = cudaStreamSynchronize((cudaStream_t) stream_); e != cudaSuccess) {
        err = std::string("the sessions' states: ") + cudaGetErrorString(e);
        return false;
    }
    for (int s = 1; s < n; ++s) kept_[(size_t) s].at = room_.as<uint8_t>() + each * (uint64_t) (s - 1);
    return true;
}

const void* SessionBank::kept(int s, const void* dev) const {
    const uint8_t* at = kept_[(size_t) s].at;
    for (const Region& p : parts_) {
        const uint8_t* const from = (const uint8_t*) p.dev;
        if ((const uint8_t*) dev >= from && (const uint8_t*) dev < from + p.bytes)
            return at + ((const uint8_t*) dev - from);
        at += p.bytes;
    }
    return nullptr;
}

void SessionBank::select(int s) {
    if (s == cur_) return;
    Kept &in = kept_[(size_t) s], &out = kept_[(size_t) cur_];
    for (QsaState* st : kv_)
        if (!qsa_state_select(*st, s, stream_)) throw std::runtime_error("a session's K/V could not be selected");
    uint8_t* at = in.at;
    for (const Region& p : parts_) {
        lamina::kernels::exchange(p.dev, at, p.bytes, stream_);
        at += p.bytes;
    }
    if (const cudaError_t e = cudaStreamSynchronize((cudaStream_t) stream_); e != cudaSuccess)
        throw std::runtime_error(std::string("a session's state could not be selected: ") + cudaGetErrorString(e));
    out.at = std::exchange(in.at, nullptr);
    std::copy(ss_->ple_prev, ss_->ple_prev + 2, out.ple_prev);
    std::copy(in.ple_prev, in.ple_prev + 2, ss_->ple_prev);
    cur_ = s;
}

}   // namespace lamina::core
