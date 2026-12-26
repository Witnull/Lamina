// src/core/session_bank.cpp - several sequences on one SessionState (session_bank.hpp).
#include "lamina/core/session_bank.hpp"

#include "lamina/kernels/exchange.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace lamina::core {

bool SessionBank::Group::alloc(int n, void* stream, std::string& err) {
    kept.assign((size_t) n, nullptr);
    each = 0;
    for (const Region& p : of.regions) each += p.bytes;
    const uint64_t bytes = each * (uint64_t) (n - 1);
    if (bytes == 0) return true;
    if (!room.alloc(bytes)) {
        err = "no VRAM for " + std::to_string(n) + " sessions' states (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    cudaMemsetAsync(room.get(), 0, bytes, (cudaStream_t) stream);
    for (int s = 1; s < n; ++s) kept[(size_t) s] = room.as<uint8_t>() + each * (uint64_t) (s - 1);
    return true;
}

void* SessionBank::Group::at(uint8_t* at, const void* dev) const {
    for (const Region& p : of.regions) {
        const uint8_t* const from = (const uint8_t*) p.dev;
        if ((const uint8_t*) dev >= from && (const uint8_t*) dev < from + p.bytes)
            return at + ((const uint8_t*) dev - from);
        at += p.bytes;
    }
    return nullptr;
}

void SessionBank::Group::move(int s, void* stream) {
    if (s == cur) return;
    for (QsaState* st : of.kv)
        if (!qsa_state_select(*st, s, stream)) throw std::runtime_error("a session's K/V could not be selected");
    uint8_t* at = kept[(size_t) s];
    for (const Region& p : of.regions) {
        lamina::kernels::exchange(p.dev, at, p.bytes, stream);
        at += p.bytes;
    }
    kept[(size_t) cur] = std::exchange(kept[(size_t) s], nullptr);
    cur = s;
}

bool SessionBank::init(const ModelGeometry& g, SessionState& ss, States trunk, States draft, int n, void* stream,
                       std::string& err) {
    ss_ = &ss;
    stream_ = stream;
    trunk_.of = std::move(trunk);
    draft_.of = std::move(draft);
    ple_prev_.assign((size_t) std::max(n, 1), std::array<int32_t, 2>{-1, -1});
    if (n < 2) return true;
    std::vector<Region>& parts = trunk_.of.regions;
    const auto add = [&](void* dev, uint64_t bytes) {   // (the layers' states follow each other: one part)
        if (!parts.empty() && (uint8_t*) parts.back().dev + parts.back().bytes == (uint8_t*) dev)
            parts.back().bytes += bytes;
        else parts.push_back({dev, bytes});
    };
    for (const CkptPart& p : session_ckpt_parts(ss, g, 0, g.n_layers, 0)) add(p.dev, p.bytes);
    if (!trunk_.alloc(n, stream_, err) || !draft_.alloc(n, stream_, err)) return false;
    if (const cudaError_t e = cudaStreamSynchronize((cudaStream_t) stream_); e != cudaSuccess) {
        err = std::string("the sessions' states: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

const void* SessionBank::kept(int s, const void* dev) const {
    for (const Group* g : {&trunk_, &draft_})
        if (s != g->cur)
            if (const void* const at = g->at(g->kept[(size_t) s], dev)) return at;
    return dev;
}

int SessionBank::place(int s) const {
    return s == trunk_.cur ? 0
                           : 1 + (int) ((uint64_t) (trunk_.kept[(size_t) s] - trunk_.room.as<uint8_t>()) / trunk_.each);
}

void SessionBank::settle(const char* what) const {
    if (const cudaError_t e = cudaStreamSynchronize((cudaStream_t) stream_); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + " could not be selected: " + cudaGetErrorString(e));
}

void SessionBank::select(int s) {
    if (s == trunk_.cur && s == draft_.cur) return;
    const int out = trunk_.cur;
    trunk_.move(s, stream_);
    draft_.move(s, stream_);
    settle("a session's state");
    if (out == s) return;
    std::copy(ss_->ple_prev, ss_->ple_prev + 2, ple_prev_[(size_t) out].begin());
    std::copy(ple_prev_[(size_t) s].begin(), ple_prev_[(size_t) s].end(), ss_->ple_prev);
}

void SessionBank::select_draft(int s) {
    if (s == draft_.cur) return;
    draft_.move(s, stream_);
    settle("a session's drafter");
}

}   // namespace lamina::core
