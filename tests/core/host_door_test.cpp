// tests/core/host_door_test.cpp - HostDoor (host_door.hpp) on the first GPU: a captured graph that hands the host the
// rows without a slot and takes its outputs, launch after launch; a stream that ends without its ring is an error, not
// a wait without an end; a graph that waits for an answer ends once the door is open.  No device: skipped (77).
#include "lamina/core/fatal.hpp"
#include "lamina/core/host_door.hpp"
#include "lamina/core/run_owned.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

namespace K = lamina::kernels;
using namespace lamina::core;

constexpr int kRows = 3, kTopK = 2, kIn = 64, kEntries = kRows * kTopK;
constexpr float kCard = 1.0f, kHost = 100.0f;   // the products' values: the card's, the host's from here up

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

template <class T> T* on_card(const std::vector<T>& h) {
    T* const d = dzero<T>(h.size());
    LAMINA_CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

/// Three rows of two picks each; expert 1 has no slot: rows 0 and 2 need the host
struct Window {
    const std::vector<int32_t> picks{0, 1, 2, 0, 1, 2}, slot_of{0, -1, 1};
    cudaStream_t st = stream_new();
    int32_t *ids = on_card(picks), *slots = on_card(slot_of);
    float *x = nullptr, *parts = dzero<float>(kEntries * kIn);
    Mapped<int32_t> seen;
    HostDoor door;
    cudaGraphExec_t gx = nullptr;

    Window() {
        std::vector<float> rows(kRows * kIn);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) i;
        x = on_card(rows);
        check(seen.alloc(kEntries * sizeof(int32_t)) && door.make(kRows, kEntries, kIn, st), "the door made");
    }
    bool misses(int e) const { return slot_of[(size_t) picks[(size_t) e]] < 0; }
    void launch() {
        const std::vector<float> card(kEntries * kIn, kCard);
        LAMINA_CK(cudaMemcpy(parts, card.data(), card.size() * sizeof(float), cudaMemcpyHostToDevice));
        graph_launch(st, gx, [&] {
            K::ram_publish(ids, kEntries, kTopK, slots, x, kIn, seen.d, door.card(), st);
            K::ram_merge(parts, ids, kEntries, slots, kIn, door.card(), st);
        });
    }
    /// The host's turn: whether the picks and the rows it needs came, its outputs written
    bool serve(float base) {
        door.await_ring();
        bool ok = true;
        for (int e = 0; e < kEntries; ++e) {
            ok = ok && seen.h[e] == picks[(size_t) e];
            if (!misses(e)) continue;
            const int row = e / kTopK;
            for (int i = 0; i < kIn; ++i) {
                ok = ok && door.rows()[row * kIn + i] == (float) (row * kIn + i);
                door.out()[e * kIn + i] = base + (float) e;
            }
        }
        door.answer();
        return ok;
    }
    bool merged(float base) {
        LAMINA_CK(cudaStreamSynchronize(st));
        std::vector<float> got(kEntries * kIn);
        LAMINA_CK(cudaMemcpy(got.data(), parts, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int e = 0; e < kEntries; ++e)
            for (int i = 0; i < kIn; ++i)
                if (got[(size_t) (e * kIn + i)] != (misses(e) ? base + (float) e : kCard)) return false;
        return true;
    }
};

void answers() {
    Window w;
    bool came = true, right = true;
    for (int turn = 1; turn <= 3; ++turn) {
        w.launch();
        came = w.serve(kHost * (float) turn) && came;
        right = w.merged(kHost * (float) turn) && right;
    }
    check(came, "a graph's picks and rows at the host, each launch");
    check(right, "the host's outputs in their entries, the card's kept");
}

void no_ring() {
    Window w;
    bool said = false;
    try {
        w.door.await_ring();
    } catch (const Fatal&) {
        said = true;
    }
    check(said, "a stream without the ring: an error");
}

void opened() {
    Window w;
    w.launch();
    w.door.await_ring();
    w.door.open();
    check(cudaStreamSynchronize(w.st) == cudaSuccess, "an open door: the waiting graph ends");
}

}   // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    answers();
    no_ring();
    opened();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
