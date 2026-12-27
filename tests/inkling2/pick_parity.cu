// tests/inkling2/pick_parity.cu - Inkling 2's kernels that pick a row's experts from its router scores: pick_one_kernel
// (a decode forward of one row) and pick_kernel (a prompt chunk's rows) against pick_plan_kernel, bitwise, on synthetic
// scores.  A row that is not finite takes top_k experts like any other, each once: the host counts those without a slot
// from the picks and ends the run where the card's count is another.
#include "../../src/inkling2/inkling2_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        const cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "%s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);           \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

/// What a kernel makes of one row
struct Plan {
    std::vector<int32_t> ids, start, dst, tok;
    std::vector<float> w;
    std::vector<unsigned long long> ptr;
    int32_t groups = 0, miss = 0;
    /// (what lies past the groups in use is no one's)
    bool operator==(const Plan& o) const {
        return same(ids, o.ids) && same(w, o.w) && groups == o.groups && miss == o.miss && same(start, o.start) &&
               same(dst, o.dst) && same(tok, o.tok) && same(ptr, o.ptr);
    }
};

Plan planned(ik::PlanIn a, bool one) {
    const size_t k = (size_t) a.top_k;
    a.ids = dev(std::vector<int32_t>(k, -1));
    a.w = dev(std::vector<float>(k, 0.f));
    a.grp_ptr = dev(std::vector<unsigned long long>(k, 0));
    a.grp_start = dev(std::vector<int32_t>(k + 1, 0));
    a.n_groups = dev(std::vector<int32_t>(1, -1));
    a.n_miss = dev(std::vector<int32_t>(1, -1));
    a.ent_dst = dev(std::vector<int32_t>(k, -1));
    a.ent_tok = dev(std::vector<int32_t>(k, -1));
    if (one) ik::pick_one_kernel<<<1, ik::kTB>>>(a);
    else ik::pick_plan_kernel<<<1, ik::kTB>>>(a);
    CK(cudaDeviceSynchronize());
    Plan p;
    p.ids = host(a.ids, k);
    p.w = host(a.w, k);
    p.groups = host(a.n_groups, 1)[0];
    p.miss = host(a.n_miss, 1)[0];
    const size_t g = (size_t) std::max(0, p.groups);
    p.ptr = host(a.grp_ptr, g);
    p.start = host(a.grp_start, g + 1);
    p.dst = host(a.ent_dst, g);
    p.tok = host(a.ent_tok, g);
    for (void* q : {(void*) a.ids, (void*) a.w, (void*) a.grp_ptr, (void*) a.grp_start, (void*) a.n_groups,
                    (void*) a.n_miss, (void*) a.ent_dst, (void*) a.ent_tok})
        CK(cudaFree(q));
    return p;
}

/// A row of router products (`raw`) over E experts, a third of them without a slot, through the three kernels
int row_case(const char* what, const std::vector<float>& raw, int top_k, std::mt19937& rng) {
    const int E = (int) raw.size();
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    std::vector<float> bias(raw.size());
    for (float& b : bias) b = u(rng);
    std::vector<int32_t> slot(raw.size());
    int slots = 0;
    for (int32_t& s : slot) s = rng() % 3 == 0 ? -1 : slots++;
    // the chunk's kernel makes the scores of the products, which the decode's then take
    float* const prob = dev(raw);
    float* const bias_d = dev(bias);
    int32_t* const slot_d = dev(slot);
    int32_t* const ids = dev(std::vector<int32_t>((size_t) top_k, -1));
    float* const w = dev(std::vector<float>((size_t) top_k, 0.f));
    ik::pick_kernel<<<1, 32>>>(ik::PickIn{prob, bias_d, ids, w, E, top_k, 0.5f});
    CK(cudaDeviceSynchronize());
    ik::PlanIn a{};
    a.prob = prob;
    a.bias = bias_d;
    a.slot_of = slot_d;
    a.slots = 4096;
    a.stride = 256;
    a.T = 1;
    a.E = E;
    a.top_k = top_k;
    a.scale = 0.5f;
    const Plan plan = planned(a, false), one = planned(a, true);
    const std::vector<int32_t> chunk_ids = host(ids, (size_t) top_k);
    const std::vector<float> chunk_w = host(w, (size_t) top_k);
    int32_t miss = 0;
    bool in_range = true;
    for (const int32_t e : one.ids) {
        in_range = in_range && e >= 0 && e < E;
        if (in_range) miss += slot[(size_t) e] < 0;
    }
    const bool once = std::set<int32_t>(one.ids.begin(), one.ids.end()).size() == one.ids.size();
    const bool ok =
        in_range && once && one.miss == miss && one == plan && same(chunk_ids, plan.ids) && same(chunk_w, plan.w);
    std::printf("%s, %d of %d experts: %s\n", what, top_k, E, ok ? "the same" : "DIFFER");
    if (!ok)
        std::printf("  each once %d, without a slot %d (the card counts %d), the plan's %d, the chunk's %d\n",
                    (int) once, miss, one.miss, (int) (one == plan),
                    (int) (same(chunk_ids, plan.ids) && same(chunk_w, plan.w)));
    for (void* q : {(void*) prob, (void*) bias_d, (void*) slot_d, (void*) ids, (void*) w}) CK(cudaFree(q));
    return ok ? 0 : 1;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(-1.f, 2.f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    int bad = 0;
    // (128 experts and fewer are ranked by two threads each, more by one)
    for (const int E : {64, 97, 128, 256})
        for (const int top_k : {4, 6}) {
            std::vector<float> row((size_t) E);
            for (float& x : row) x = nd(rng);
            bad += row_case("a row", row, top_k, rng);
            std::vector<float> some = row, equal(row.size(), 0.25f);
            for (size_t i = 0; i < some.size(); i += 2) some[i] = nan;
            bad += row_case("a row half NaN", some, top_k, rng);
            bad += row_case("a row of equals", equal, top_k, rng);
            bad += row_case("a row of NaN", std::vector<float>(row.size(), nan), top_k, rng);
        }
    std::printf("%s\n", bad ? "FAILED" : "all the same");
    return bad ? 1 : 0;
}
